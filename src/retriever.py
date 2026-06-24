"""
混合检索模块 - 结合BM25关键词检索和向量语义检索
- BM25确保财务术语精确匹配
- 向量检索确保语义相关
- 融合排序提高召回精度
"""
import re
import math
from typing import Optional
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi
from rich.console import Console

from .config import TOP_K_RETRIEVAL, BM25_WEIGHT, VECTOR_WEIGHT
from .embedder import VectorStore

console = Console()


@dataclass
class RetrievalResult:
    """检索结果"""
    id: str
    content: str
    metadata: dict
    score: float  # 0-1 归一化得分
    bm25_score: float = 0.0
    vector_score: float = 0.0


class BM25Index:
    """BM25关键词检索索引"""

    def __init__(self, documents: list[dict]):
        """
        Args:
            documents: 文档列表，每个文档包含 id, content, metadata
        """
        self.documents = documents
        self._tokenized_docs: list[list[str]] = []
        self._bm25: Optional[BM25Okapi] = None
        self._build_index()

    def _tokenize(self, text: str) -> list[str]:
        """
        分词 - 中英文混合分词

        策略：
        1. 英文：对常见财务缩写做特殊保留（FCF, R&D, SG&A, EPS, EBITDA等）
        2. 英文：保留年份和季度（2022 Q3, FY2022等）
        3. 中文：使用jieba分词
        4. 数字做特殊token处理
        """
        if not text:
            return []

        # 保留关键缩写
        text = re.sub(r"\b(FCF|Free\s+Cash\s+Flow)\b", "FCF", text, flags=re.I)
        text = re.sub(r"\b(R&D|RnD)\b", "RD", text, flags=re.I)
        text = re.sub(r"\b(SG&A|SGandA)\b", "SGA", text, flags=re.I)
        text = re.sub(r"\bEBITDA\b", "EBITDA", text, flags=re.I)
        text = re.sub(r"\bEPS\b", "EPS", text, flags=re.I)
        text = re.sub(r"\bGigafactory\b", "Gigafactory", text, flags=re.I)

        # 保留年份-季度模式
        text = re.sub(r"(\d{4})\s+Q([1-4])", r"\1Q\2", text)

        # 保留大数字
        text = re.sub(r"(\d{1,3}(?:,\d{3})*(?:\.\d+)?)\s*(million|billion|万|亿)",
                      r"\1\2", text, flags=re.I)

        tokens = []

        # 分离中英文部分
        chinese_chars = re.findall(r"[一-鿿]+", text)
        non_chinese = re.sub(r"[一-鿿]+", " ", text)

        # 中文分词
        if chinese_chars:
            try:
                import jieba
                for ch in chinese_chars:
                    tokens.extend([t for t in jieba.cut(ch) if len(t.strip()) > 1])
            except ImportError:
                # 回退：按单字
                tokens.extend([t for t in chinese_chars if len(t) > 1])

        # 英文分词
        en_tokens = re.findall(r"[A-Za-z0-9,.%$]+", non_chinese.lower())
        tokens.extend([t for t in en_tokens if len(t) > 1])

        return tokens

    def _build_index(self):
        """构建BM25索引"""
        for doc in self.documents:
            content = doc.get("content", "")
            # Tokenize search_text (包含元数据) 以提升上下文匹配
            tokens = self._tokenize(content)
            self._tokenized_docs.append(tokens)

        self._bm25 = BM25Okapi(self._tokenized_docs)

    def search(self, query: str, top_k: int = 30) -> list[tuple[int, float]]:
        """
        BM25检索

        Returns:
            [(doc_index, score), ...] 按得分降序排列
        """
        query_tokens = self._tokenize(query)
        scores = self._bm25.get_scores(query_tokens)

        # 获取top-k索引
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices if scores[idx] > 0]


class HybridRetriever:
    """
    混合检索器 - 融合BM25和向量检索结果

    策略：
    1. 并行执行BM25和向量检索
    2. 使用加权融合(weighted sum)合并得分
    3. 对表格类型的块给予额外加权（财务数据查询偏好）
    """

    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store

        # 构建BM25索引
        docs = vector_store.get_all_documents()
        self.bm25_index = BM25Index(docs)
        self.all_docs = {d["id"]: d for d in docs}
        console.print(f"[green]BM25索引构建完成: {len(docs)} 文档[/]")

    def search(
        self,
        query: str,
        top_k: int = TOP_K_RETRIEVAL,
        filter_dict: dict | None = None,
        prefer_tables: bool = False,
        prefer_sections: list[str] | None = None,
    ) -> list[RetrievalResult]:
        """
        混合检索

        Args:
            query: 查询文本
            top_k: 最终返回结果数
            filter_dict: ChromaDB过滤器（向量检索使用）
            prefer_tables: 是否偏好表格结果
            prefer_sections: 偏好的章节类型列表

        Returns:
            融合排序后的检索结果列表
        """
        # 1. BM25检索
        bm25_results = self.bm25_index.search(query, top_k=top_k * 2)

        # 2. 向量检索
        vector_results = self.vector_store.search(
            query, top_k=top_k * 2, filter_dict=filter_dict
        )

        # 3. 融合得分
        fused = self._fuse_results(bm25_results, vector_results)

        # 4. 应用偏好加权
        fused = self._apply_preferences(
            fused, prefer_tables=prefer_tables, prefer_sections=prefer_sections
        )

        # 5. 排序并返回top_k
        fused.sort(key=lambda x: x.score, reverse=True)
        return fused[:top_k]

    def _fuse_results(
        self,
        bm25_results: list[tuple[int, float]],
        vector_results: dict,
    ) -> list[RetrievalResult]:
        """融合BM25和向量检索结果"""

        # 归一化BM25得分
        bm25_max = max(s for _, s in bm25_results) if bm25_results else 1.0
        bm25_scores = {}
        for idx, score in bm25_results:
            if idx < len(self.bm25_index.documents):
                doc_id = self.bm25_index.documents[idx]["id"]
                bm25_scores[doc_id] = score / bm25_max if bm25_max > 0 else 0

        # 归一化向量得分（ChromaDB返回距离，越小越相关）
        vector_scores = {}
        if vector_results.get("ids") and vector_results["ids"][0]:
            ids = vector_results["ids"][0]
            distances = vector_results.get("distances", [[]])[0]

            if distances:
                # 将距离转换为相似度得分 (1 - distance)
                vec_max = max(distances) if distances else 1.0
                for doc_id, dist in zip(ids, distances):
                    vector_scores[doc_id] = 1.0 - (dist / vec_max if vec_max > 0 else 0)

        # 合并所有文档ID
        all_ids = set(bm25_scores.keys()) | set(vector_scores.keys())

        # 加权融合
        results = []
        for doc_id in all_ids:
            bm25_s = bm25_scores.get(doc_id, 0)
            vec_s = vector_scores.get(doc_id, 0)

            # 加权和
            fused_score = BM25_WEIGHT * bm25_s + VECTOR_WEIGHT * vec_s

            doc = self.all_docs.get(doc_id, {})
            results.append(RetrievalResult(
                id=doc_id,
                content=doc.get("content", ""),
                metadata=doc.get("metadata", {}),
                score=fused_score,
                bm25_score=bm25_s,
                vector_score=vec_s,
            ))

        return results

    def _apply_preferences(
        self,
        results: list[RetrievalResult],
        prefer_tables: bool = False,
        prefer_sections: list[str] | None = None,
    ) -> list[RetrievalResult]:
        """应用查询偏好加权"""

        for r in results:
            boost = 1.0

            # 表格偏好
            if prefer_tables and r.metadata.get("chunk_type") == "table":
                boost *= 1.3

            # 章节偏好
            if prefer_sections:
                section = r.metadata.get("section_title", "")
                if section in prefer_sections:
                    boost *= 1.2

            r.score *= boost

        return results

    def search_by_year_range(
        self,
        query: str,
        start_year: int,
        end_year: int,
        report_type: str | None = None,
        top_k: int = TOP_K_RETRIEVAL,
    ) -> list[RetrievalResult]:
        """
        按年份范围检索 - 用于跨年比较问题

        为每一年分别检索，然后合并结果
        """
        all_results = []
        for year in range(start_year, end_year + 1):
            filter_dict = {"report_year": year}
            if report_type:
                filter_dict["report_type"] = report_type

            results = self.search(query, top_k=max(5, top_k // (end_year - start_year + 1)),
                                 filter_dict=filter_dict)
            all_results.extend(results)

        # 去重并重新排序
        seen = set()
        unique = []
        for r in sorted(all_results, key=lambda x: x.score, reverse=True):
            if r.id not in seen:
                seen.add(r.id)
                unique.append(r)

        return unique[:top_k]


def query_analyzer(query: str) -> dict:
    """
    查询分析器 - 识别查询意图以优化检索策略（支持中英文）
    """
    analysis = {
        "has_year_constraint": False,
        "years": [],
        "has_quarter": False,
        "quarters": [],
        "prefer_tables": False,
        "likely_needs_calculation": False,
        "key_terms": [],
        "sections_to_prefer": [],
    }

    # 检测年份
    year_pattern = r"\b(20[1-2]\d)\b"
    years_found = re.findall(year_pattern, query)
    if years_found:
        analysis["has_year_constraint"] = True
        analysis["years"] = list(set(int(y) for y in years_found))

    # 检测季度（中英文）
    q_pattern = r"\bQ([1-4])\b"
    q_cn_pattern = r"第?([一二三四1-4])\s*季度?"
    quarters_found = re.findall(q_pattern, query)
    cn_quarters_found = re.findall(q_cn_pattern, query)
    if quarters_found:
        analysis["has_quarter"] = True
        analysis["quarters"] = list(set(quarters_found))
    if cn_quarters_found:
        analysis["has_quarter"] = True
        cn_map = {"一": "1", "二": "2", "三": "3", "四": "4"}
        analysis["quarters"].extend([cn_map.get(q, q) for q in cn_quarters_found])

    # 检测表格/数值需求（中英文）
    calc_patterns = [
        r"(?i)(计算|总和|合计|总计|total|sum|average|平均|增长率|增长率)",
        r"(?i)(最高|最低|最大|最小|highest|lowest|maximum|minimum)",
        r"(?i)(变化|对比|比较|趋势|compare|change|increase|decrease)",
        r"(?i)(多少|是多少|是多少|how much|what is the)",
    ]
    for pat in calc_patterns:
        if re.search(pat, query):
            analysis["prefer_tables"] = True
            analysis["likely_needs_calculation"] = True
            break

    # 检测关键财务术语（中英文对照）
    financial_terms = {
        # 自由现金流
        "free cash flow": ["free_cash_flow"],
        "fcf": ["free_cash_flow"],
        "自由现金流": ["free_cash_flow"],
        "现金流": ["free_cash_flow", "liquidity"],
        # 毛利
        "gross margin": ["gross_margin"],
        "gross profit": ["gross_margin"],
        "毛利率": ["gross_margin"],
        "毛利": ["gross_margin"],
        "汽车毛利": ["gross_margin"],
        # 营收
        "revenue": ["revenue", "operating_results"],
        "营收": ["revenue", "operating_results"],
        "收入": ["revenue", "operating_results"],
        "销售收入": ["revenue"],
        # 研发
        "r&d": ["r_and_d"],
        "研发": ["r_and_d"],
        "研发费用": ["r_and_d"],
        # 供应链
        "supply chain": ["supply_chain"],
        "供应链": ["supply_chain"],
        # 中国
        "china": ["china_risk"],
        "中国": ["china_risk"],
        "中国市场": ["china_risk"],
        # 流动性
        "liquidity": ["liquidity"],
        "流动性": ["liquidity"],
        # 产能
        "production": ["production"],
        "产能": ["production"],
        "产量": ["production"],
        # 交付
        "deliveries": ["revenue"],
        "交付": ["revenue"],
        "交付量": ["revenue"],
        # 经营现金流
        "operating cash flow": ["free_cash_flow", "liquidity"],
        "经营活动现金流": ["free_cash_flow", "liquidity"],
        # 资本支出
        "capital expenditure": ["free_cash_flow"],
        "capex": ["free_cash_flow"],
        "资本支出": ["free_cash_flow"],
        # 净利润
        "net income": ["financial_statements"],
        "净利润": ["financial_statements"],
        # 运营费用
        "operating expense": ["operating_results"],
        "运营费用": ["operating_results"],
    }
    for term, sections in financial_terms.items():
        if term in query.lower():
            analysis["key_terms"].append(term)
            analysis["sections_to_prefer"].extend(sections)

    analysis["sections_to_prefer"] = list(set(analysis["sections_to_prefer"]))

    return analysis
