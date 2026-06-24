"""
多步推理问答Agent - 基于LangGraph的复杂问题回答流程

支持的处理流程：
1. 查询分析 -> 分解为子问题
2. 多轮检索（初始检索 -> 信息缺口分析 -> 补充检索）
3. 跨文档数据整合
4. 数字计算与验证
5. 答案生成与引用
"""
import re
import json
import operator
from typing import TypedDict, Annotated, Literal
from dataclasses import dataclass, field
from collections import defaultdict

from langgraph.graph import StateGraph, END
from rich.console import Console

from .config import (
    DASHSCOPE_API_KEY,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    LLM_PROVIDER,
    LLM_MODEL,
    TOP_K_RETRIEVAL,
)
from .retriever import HybridRetriever, RetrievalResult, query_analyzer

console = Console()


# =========== LLM 客户端 ===========

class LLMClient:
    """LLM客户端 - 支持DashScope和OpenAI"""

    def __init__(self):
        self.provider = LLM_PROVIDER
        if self.provider == "dashscope" and DASHSCOPE_API_KEY:
            import dashscope
            dashscope.api_key = DASHSCOPE_API_KEY
            self._client = dashscope
        elif self.provider == "deepseek" and DEEPSEEK_API_KEY:
            from openai import OpenAI
            self._client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
        elif OPENAI_API_KEY:
            from openai import OpenAI
            self._client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
        else:
            raise ValueError("需要设置 LLM API Key")

    def chat(self, messages: list[dict], temperature: float = 0.1) -> str:
        """调用LLM对话"""
        if self.provider == "dashscope":
            return self._dashscope_chat(messages, temperature)
        else:
            return self._openai_chat(messages, temperature)

    def _dashscope_chat(self, messages: list[dict], temperature: float) -> str:
        """DashScope (Qwen) 调用"""
        # 转换消息格式
        dashscope_messages = []
        for m in messages:
            role = m["role"]
            if role == "system":
                dashscope_messages.append({"role": "system", "content": m["content"]})
            elif role == "user":
                dashscope_messages.append({"role": "user", "content": m["content"]})
            elif role == "assistant":
                dashscope_messages.append({"role": "assistant", "content": m["content"]})

        resp = self._client.Generation.call(
            model=LLM_MODEL,
            messages=dashscope_messages,
            temperature=temperature,
            result_format="message",
            max_tokens=4096,
        )

        if resp.status_code == 200:
            return resp.output.choices[0].message.content
        else:
            console.print(f"[red]LLM调用失败:[/] {resp.code} - {resp.message}")
            return ""

    def _openai_chat(self, messages: list[dict], temperature: float) -> str:
        """OpenAI调用"""
        resp = self._client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            temperature=temperature,
            max_tokens=4096,
        )
        return resp.choices[0].message.content


# =========== Agent状态定义 ===========

class AgentState(TypedDict):
    """LangGraph Agent状态"""
    query: str  # 原始查询
    query_analysis: dict  # 查询分析结果
    sub_questions: list[str]  # 分解的子问题
    retrieval_rounds: list[dict]  # 多轮检索结果
    retrieved_context: str  # 合并后的检索上下文
    calculation_results: dict  # 计算结果
    answer: str  # 最终答案
    references: list[dict]  # 引用列表
    debug_info: dict  # 调试信息


# =========== 系统提示词 ===========

QUERY_DECOMPOSITION_PROMPT = """你是一个财务分析专家。你需要将复杂的财务问题分解为子问题，以便系统地检索和回答。

原始问题: {query}

查询分析:
- 涉及年份: {years}
- 涉及季度: {quarters}
- 可能需要表格数据: {needs_tables}
- 关键术语: {key_terms}

请将问题分解为2-5个子问题。每个子问题应该是独立的、可以通过查找财报文档回答的问题。
对于需要计算的问题，请单独列出一个计算子问题。

输出格式（严格JSON）:
{{
  "sub_questions": [
    "子问题1",
    "子问题2"
  ],
  "reasoning": "分解思路"
}}
"""

ANSWER_GENERATION_PROMPT = """你是一个特斯拉（Tesla）财务分析专家。请基于以下检索到的财报信息，回答用户的问题。

用户问题: {query}

相关财报信息:
{context}

回答规则:
1. 如果信息包含具体数字，请引用精确数值并注明来源（文件名、年份、季度）
2. 如果涉及计算，请展示计算过程
3. 如果检索信息不足以完全回答问题，请明确指出哪些部分缺乏数据
4. 使用中文回答
5. 在答案末尾列出所有引用的来源

请给出专业、准确、全面的回答。
"""

CALCULATION_PROMPT = """你是一个财务计算专家。请基于以下数据进行计算并给出结果。

计算要求: {calc_query}

可用数据:
{data}

请:
1. 展示计算步骤
2. 给出最终结果
3. 注明数据来源

输出格式（严格JSON）:
{{
  "calculation_steps": ["步骤1", "步骤2"],
  "result": "计算结果",
  "result_numeric": 数值,
  "unit": "单位",
  "sources": ["来源1", "来源2"]
}}
"""


# =========== Agent节点 ===========

class FinancialQAAgent:
    """特斯拉财报智能问答Agent"""

    def __init__(self, retriever: HybridRetriever):
        self.retriever = retriever
        self.llm = LLMClient()
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """构建LangGraph工作流"""
        workflow = StateGraph(AgentState)

        # 添加节点
        workflow.add_node("analyze_query", self._analyze_query)
        workflow.add_node("decompose_question", self._decompose_question)
        workflow.add_node("initial_retrieve", self._initial_retrieve)
        workflow.add_node("gap_analysis", self._gap_analysis)
        workflow.add_node("supplementary_retrieve", self._supplementary_retrieve)
        workflow.add_node("perform_calculations", self._perform_calculations)
        workflow.add_node("generate_answer", self._generate_answer)
        workflow.add_node("finalize", self._finalize)

        # 设置流程
        workflow.set_entry_point("analyze_query")
        workflow.add_edge("analyze_query", "decompose_question")
        workflow.add_edge("decompose_question", "initial_retrieve")
        workflow.add_edge("initial_retrieve", "gap_analysis")

        # 条件分支：是否需要补充检索
        workflow.add_conditional_edges(
            "gap_analysis",
            self._should_supplement,
            {
                "supplement": "supplementary_retrieve",
                "skip": "perform_calculations",
            },
        )
        workflow.add_edge("supplementary_retrieve", "perform_calculations")
        workflow.add_edge("perform_calculations", "generate_answer")
        workflow.add_edge("generate_answer", "finalize")
        workflow.add_edge("finalize", END)

        return workflow.compile()

    def answer(self, query: str, filter_10k_only: bool = False) -> dict:
        """回答用户问题"""
        console.print(f"\n[bold cyan]问题:[/] {query}")

        initial_state: AgentState = {
            "query": query,
            "query_analysis": {},
            "sub_questions": [],
            "retrieval_rounds": [],
            "retrieved_context": "",
            "calculation_results": {},
            "answer": "",
            "references": [],
            "debug_info": {},
        }

        # 添加过滤器
        if filter_10k_only:
            initial_state["query_analysis"] = {"report_type_filter": "10-K"}

        result = self.graph.invoke(initial_state)
        return result

    # ===== 节点实现 =====

    def _analyze_query(self, state: AgentState) -> AgentState:
        """查询分析节点"""
        console.print("[dim]  -> 分析查询...[/]")
        analysis = query_analyzer(state["query"])

        # 合并已有的过滤器
        if "report_type_filter" in state.get("query_analysis", {}):
            analysis["report_type_filter"] = state["query_analysis"]["report_type_filter"]

        state["query_analysis"] = analysis
        state["debug_info"]["query_analysis"] = analysis
        return state

    def _decompose_question(self, state: AgentState) -> AgentState:
        """问题分解节点"""
        console.print("[dim]  -> 分解问题...[/]")

        analysis = state["query_analysis"]

        # 对于简单问题，跳过LLM分解
        if not analysis.get("likely_needs_calculation") and not analysis.get("has_year_constraint"):
            # 简单问题，直接使用原问题
            state["sub_questions"] = [state["query"]]
            return state

        # 使用LLM分解复杂问题
        prompt = QUERY_DECOMPOSITION_PROMPT.format(
            query=state["query"],
            years=analysis.get("years", []),
            quarters=analysis.get("quarters", []),
            needs_tables=analysis.get("prefer_tables", False),
            key_terms=analysis.get("key_terms", []),
        )

        messages = [
            {"role": "system", "content": "你是一个专业的财务分析问题分解专家。"},
            {"role": "user", "content": prompt},
        ]

        try:
            response = self.llm.chat(messages)
            # 提取JSON
            json_match = re.search(r"\{[\s\S]*\}", response)
            if json_match:
                result = json.loads(json_match.group())
                state["sub_questions"] = result.get("sub_questions", [state["query"]])
            else:
                state["sub_questions"] = [state["query"]]
        except Exception:
            state["sub_questions"] = [state["query"]]

        state["debug_info"]["sub_questions"] = state["sub_questions"]
        console.print(f"    [dim]子问题: {state['sub_questions']}[/]")
        return state

    def _translate_to_english(self, text: str) -> str:
        """将中文查询翻译为英文（所有召回文档都是英文，必须翻译）"""
        has_chinese = bool(re.search(r"[一-鿿]", text))
        if not has_chinese:
            return text

        try:
            messages = [
                {"role": "system", "content": "Translate the following Chinese financial query into English. Output ONLY the English translation, nothing else. Keep financial terms accurate (自由现金流=free cash flow, 毛利率=gross margin, 研发=R&D, 营收=revenue, 交付量=deliveries, 现金流=cash flow, 净利润=net income, 资本支出=capital expenditure, 运营费用=operating expenses, 经营活动=operating activities)."},
                {"role": "user", "content": text},
            ]
            translation = self.llm.chat(messages, temperature=0.0)
            if translation and len(translation.strip()) > 3:
                console.print(f"[dim]    翻译: {translation.strip()}[/]")
                return translation.strip()
        except Exception:
            pass
        return text

    def _initial_retrieve(self, state: AgentState) -> AgentState:
        """初始检索节点"""
        console.print("[dim]  -> 初始检索...[/]")

        analysis = state["query_analysis"]
        all_results = []

        # 构建过滤器
        filter_dict = None
        if "report_type_filter" in analysis:
            filter_dict = {"report_type": analysis["report_type_filter"]}

        # 为每个子问题检索（先翻译成英文，因为所有文档都是英文）
        for sq in state["sub_questions"]:
            # 翻译中文查询为英文（文档全是英文，中文查询检索不到）
            search_query = self._translate_to_english(sq)
            results = self.retriever.search(
                search_query,
                top_k=TOP_K_RETRIEVAL // max(1, len(state["sub_questions"])),
                filter_dict=filter_dict,
                prefer_tables=analysis.get("prefer_tables", False),
                prefer_sections=analysis.get("sections_to_prefer"),
            )
            all_results.extend(results)

        # 如果指定了年份范围，额外按年份检索
        if analysis.get("years") and len(analysis["years"]) > 1:
            years = sorted(analysis["years"])
            year_results = self.retriever.search_by_year_range(
                self._translate_to_english(state["query"]),
                years[0],
                years[-1],
                report_type=analysis.get("report_type_filter"),
            )
            all_results.extend(year_results)

        # 去重
        seen = set()
        unique_results = []
        for r in sorted(all_results, key=lambda x: x.score, reverse=True):
            if r.id not in seen:
                seen.add(r.id)
                unique_results.append(r)

        retrieval_round = {
            "round": 1,
            "description": "初始检索",
            "results": unique_results,
        }
        state["retrieval_rounds"] = [retrieval_round]
        state["debug_info"]["initial_results_count"] = len(unique_results)
        return state

    def _gap_analysis(self, state: AgentState) -> AgentState:
        """信息缺口分析节点"""
        console.print("[dim]  -> 分析信息缺口...[/]")

        current_results = state["retrieval_rounds"][-1]["results"]
        analysis = state["query_analysis"]

        # 检查缺口
        gaps = []

        # 检查是否有跨年数据
        if analysis.get("years") and len(analysis["years"]) > 1:
            years_covered = set()
            for r in current_results:
                y = r.metadata.get("report_year", 0)
                years_covered.add(y)
            missing_years = set(analysis["years"]) - years_covered
            if missing_years:
                gaps.append(f"缺少年份: {missing_years}")

        # 检查是否有表格数据（当需要计算时）
        if analysis.get("likely_needs_calculation"):
            has_table = any(
                r.metadata.get("chunk_type") == "table" for r in current_results
            )
            if not has_table:
                gaps.append("缺少财务表格数据")

        # 检查季度覆盖
        if analysis.get("has_quarter"):
            has_q_results = False
            for r in current_results:
                content = r.content.lower()
                for q in analysis["quarters"]:
                    if f"q{q}" in content or f"q{q}" in r.metadata.get("report_date", ""):
                        has_q_results = True
                        break
            if not has_q_results:
                gaps.append(f"缺少季度特定数据: Q{analysis['quarters']}")

        state["debug_info"]["gaps"] = gaps
        console.print(f"    [dim]发现 {len(gaps)} 个信息缺口[/]")
        return state

    def _should_supplement(self, state: AgentState) -> Literal["supplement", "skip"]:
        """判断是否需要补充检索"""
        gaps = state["debug_info"].get("gaps", [])
        if gaps and len(state["retrieval_rounds"]) < 3:
            return "supplement"
        return "skip"

    def _supplementary_retrieve(self, state: AgentState) -> AgentState:
        """补充检索节点"""
        console.print("[dim]  -> 补充检索...[/]")

        gaps = state["debug_info"].get("gaps", [])
        analysis = state["query_analysis"]
        all_new_results = []

        # 针对缺口补充检索（先翻译查询）
        search_query = self._translate_to_english(state['query'])
        for gap in gaps:
            if "缺少年份" in str(gap):
                year_match = re.search(r"\{([^}]+)\}", str(gap))
                if year_match:
                    years_str = year_match.group(1)
                    missing_years = [
                        int(y.strip()) for y in years_str.split(",") if y.strip().isdigit()
                    ]
                    for y in missing_years:
                        results = self.retriever.search(
                            search_query,
                            top_k=5,
                            filter_dict={"report_year": y},
                        )
                        all_new_results.extend(results)

            elif "缺少财务表格数据" in str(gap):
                results = self.retriever.search(
                    search_query,
                    top_k=10,
                    filter_dict={"chunk_type": "table"},
                    prefer_tables=True,
                )
                all_new_results.extend(results)

            elif "缺少季度特定数据" in str(gap):
                q_match = re.search(r"Q\[([^\]]+)\]", str(gap))
                if q_match:
                    quarters = q_match.group(1).strip("'").split(",")
                    for q in quarters:
                        q_clean = q.strip().strip("'")
                        results = self.retriever.search(
                            f"{search_query} Q{q_clean}",
                            top_k=5,
                        )
                        all_new_results.extend(results)

        # 合并到现有结果
        existing_ids = {
            r.id for round_data in state["retrieval_rounds"] for r in round_data["results"]
        }
        new_unique = []
        for r in sorted(all_new_results, key=lambda x: x.score, reverse=True):
            if r.id not in existing_ids:
                new_unique.append(r)
                existing_ids.add(r.id)

        retrieval_round = {
            "round": len(state["retrieval_rounds"]) + 1,
            "description": f"补充检索 (缺口: {len(gaps)})",
            "results": new_unique,
        }
        state["retrieval_rounds"].append(retrieval_round)
        state["debug_info"]["supplementary_results_count"] = len(new_unique)
        return state

    def _perform_calculations(self, state: AgentState) -> AgentState:
        """执行计算节点"""
        analysis = state["query_analysis"]

        if not analysis.get("likely_needs_calculation"):
            return state

        console.print("[dim]  -> 执行数值计算...[/]")

        # 收集所有检索结果中的表格和数值数据
        all_results = []
        for round_data in state["retrieval_rounds"]:
            all_results.extend(round_data["results"])

        tables = [r for r in all_results if r.metadata.get("chunk_type") == "table"]
        texts = [r for r in all_results if r.metadata.get("chunk_type") != "table"]

        # 构建计算上下文
        data_context = "表格数据:\n\n"
        for t in tables[:10]:
            data_context += f"来源: {t.metadata.get('source_file')} (Page {t.metadata.get('page_number')})\n"
            data_context += f"{t.content[:2000]}\n\n"

        data_context += "文本数据:\n\n"
        for t in texts[:5]:
            data_context += f"来源: {t.metadata.get('source_file')} (Page {t.metadata.get('page_number')})\n"
            data_context += f"{t.content[:1000]}\n\n"

        prompt = CALCULATION_PROMPT.format(
            calc_query=state["query"],
            data=data_context,
        )

        messages = [
            {"role": "system", "content": "你是一个精确的财务计算专家。请基于数据给出计算结果。"},
            {"role": "user", "content": prompt},
        ]

        try:
            response = self.llm.chat(messages)
            json_match = re.search(r"\{[\s\S]*\}", response)
            if json_match:
                state["calculation_results"] = json.loads(json_match.group())
            else:
                state["calculation_results"] = {"raw_response": response}
        except Exception as e:
            state["calculation_results"] = {"error": str(e)}

        state["debug_info"]["calculation_results"] = state["calculation_results"]
        return state

    def _generate_answer(self, state: AgentState) -> AgentState:
        """生成答案节点"""
        console.print("[dim]  -> 生成答案...[/]")

        # 构建上下文
        all_results = []
        for round_data in state["retrieval_rounds"]:
            all_results.extend(round_data["results"])

        # 合并上下文（优先保留表格）
        tables = [r for r in all_results if r.metadata.get("chunk_type") == "table"]
        texts = [r for r in all_results if r.metadata.get("chunk_type") != "table"]

        # 构建上下文字符串
        context_parts = []

        # 表格优先
        seen_ids = set()
        for t in tables[:8]:
            if t.id not in seen_ids:
                context_parts.append(
                    f"[TABLE] 来源: {t.metadata.get('source_file')}, "
                    f"年份: {t.metadata.get('report_year')}, "
                    f"页码: {t.metadata.get('page_number')}, "
                    f"章节: {t.metadata.get('section_title')}\n"
                    f"{t.content[:1500]}"
                )
                seen_ids.add(t.id)

        # 文本补充
        for t in texts[:10]:
            if t.id not in seen_ids:
                context_parts.append(
                    f"[TEXT] 来源: {t.metadata.get('source_file')}, "
                    f"年份: {t.metadata.get('report_year')}, "
                    f"页码: {t.metadata.get('page_number')}, "
                    f"章节: {t.metadata.get('section_title')}\n"
                    f"{t.content[:1000]}"
                )
                seen_ids.add(t.id)

        # 添加计算结果
        if state.get("calculation_results"):
            calc = state["calculation_results"]
            if isinstance(calc, dict) and "result" in calc:
                context_parts.append(f"\n[计算中间结果] {json.dumps(calc, ensure_ascii=False)}")

        context = "\n\n---\n\n".join(context_parts)
        state["retrieved_context"] = context

        # 生成答案
        prompt = ANSWER_GENERATION_PROMPT.format(
            query=state["query"],
            context=context,
        )

        messages = [
            {
                "role": "system",
                "content": "你是一个专业的特斯拉财报分析专家，擅长从多份财报中提取、整合和对比信息。请用中文回答，并引用具体来源。",
            },
            {"role": "user", "content": prompt},
        ]

        answer = self.llm.chat(messages, temperature=0.2)
        state["answer"] = answer

        # 提取引用
        state["references"] = self._extract_references(all_results[:20])

        return state

    def _extract_references(self, results: list[RetrievalResult]) -> list[dict]:
        """提取引用列表"""
        refs = []
        seen_files = set()
        for r in results:
            filename = r.metadata.get("source_file", "unknown")
            if filename not in seen_files:
                refs.append({
                    "file": filename,
                    "report_type": r.metadata.get("report_type"),
                    "year": r.metadata.get("report_year"),
                    "page": r.metadata.get("page_number"),
                    "section": r.metadata.get("section_title", ""),
                    "chunk_type": r.metadata.get("chunk_type"),
                    "score": round(r.score, 3),
                })
                seen_files.add(filename)
        return refs

    def _finalize(self, state: AgentState) -> AgentState:
        """最终化节点"""
        console.print("[dim]  -> 完成[/]")
        return state


def create_agent(retriever: HybridRetriever) -> FinancialQAAgent:
    """创建Agent实例"""
    return FinancialQAAgent(retriever)
