"""
向量嵌入与存储模块
- 本地模型（sentence-transformers）：免费、本地运行、无需API Key
- DashScope API：阿里云百炼
- OpenAI API：兼容接口
- 存入ChromaDB向量数据库
"""
import time
import json
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.utils import embedding_functions
from rich.console import Console

from .config import (
    DASHSCOPE_API_KEY,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    EMBEDDING_PROVIDER,
    EMBEDDING_MODEL,
    CHROMA_DIR,
)
from .parser import Chunk

console = Console()

# 本地Embedding配置
LOCAL_EMBEDDING_MODELS = {
    "mini-multi": "paraphrase-multilingual-MiniLM-L12-v2",  # 384维, ~420MB, 支持中英文
    "bge-small": "BAAI/bge-small-en-v1.5",                   # 384维, ~130MB, 纯英文
    "bge-base": "BAAI/bge-base-en-v1.5",                     # 768维, ~440MB, 纯英文
}


class DashScopeEmbeddingFunction(embedding_functions.EmbeddingFunction):
    """
    基于阿里云DashScope的Embedding函数
    支持 text-embedding-v1 / v2 / v3
    """

    def __init__(self, api_key: str = DASHSCOPE_API_KEY, model: str = EMBEDDING_MODEL):
        self.api_key = api_key
        self.model = model
        self._dimension = None
        # 延迟导入
        self._dashscope = None

    @property
    def _client(self):
        if self._dashscope is None:
            import dashscope
            dashscope.api_key = self.api_key
            self._dashscope = dashscope
        return self._dashscope

    def __call__(self, texts: list[str]) -> list[list[float]]:
        """批量生成嵌入向量"""
        if not self.api_key:
            raise ValueError("DASHSCOPE_API_KEY 未设置")

        # DashScope API限制：单条文本最多2048 tokens（约8000字符）
        # 截断过长的文本避免 API 报错
        MAX_CHARS = 7500
        truncated = []
        for t in texts:
            if len(t) > MAX_CHARS:
                truncated.append(t[:MAX_CHARS])
            else:
                truncated.append(t)

        embeddings = []

        # DashScope批量API一次最多处理25条
        batch_size = 20
        for i in range(0, len(truncated), batch_size):
            batch = truncated[i : i + batch_size]
            resp = self._client.TextEmbedding.call(
                model=self.model,
                input=batch,
            )

            if resp.status_code == 200:
                batch_embeddings = [
                    emb.get("embedding", []) for emb in resp.output.get("embeddings", [])
                ]
                embeddings.extend(batch_embeddings)
            else:
                console.print(f"[red]Embedding错误:[/] {resp.code} - {resp.message}")
                # 返回零向量作为占位
                dim = self._get_dimension()
                embeddings.extend([[0.0] * dim for _ in batch])

            # 速率限制
            if i + batch_size < len(truncated):
                time.sleep(0.5)

        return embeddings

    def _get_dimension(self) -> int:
        """获取嵌入维度"""
        if self._dimension is None:
            dims = {
                "text-embedding-v1": 1536,
                "text-embedding-v2": 1536,
                "text-embedding-v3": 1024,
            }
            self._dimension = dims.get(self.model, 1536)
        return self._dimension


class OpenAIEmbeddingFunction(embedding_functions.EmbeddingFunction):
    """基于OpenAI的Embedding函数"""

    def __init__(self, api_key: str = OPENAI_API_KEY, base_url: str = OPENAI_BASE_URL):
        self.api_key = api_key
        self.base_url = base_url
        self._client = None

    @property
    def _openai_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    def __call__(self, texts: list[str]) -> list[list[float]]:
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY 未设置")

        resp = self._openai_client.embeddings.create(
            model="text-embedding-3-small",
            input=texts,
        )
        return [d.embedding for d in resp.data]


class VectorStore:
    """向量数据库管理器"""

    def __init__(
        self,
        persist_dir: Path = CHROMA_DIR,
        collection_name: str = "tesla_financial_chunks",
    ):
        self.persist_dir = persist_dir
        self.collection_name = collection_name

        self.client = chromadb.PersistentClient(
            path=str(persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )

        # 选择嵌入函数
        if EMBEDDING_PROVIDER == "local":
            model_name = LOCAL_EMBEDDING_MODELS.get(EMBEDDING_MODEL, LOCAL_EMBEDDING_MODELS["mini-multi"])
            console.print(f"[cyan]使用本地Embedding模型:[/] {model_name}")
            self.ef = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=model_name,
            )
        elif EMBEDDING_PROVIDER == "openai" and OPENAI_API_KEY:
            self.ef = OpenAIEmbeddingFunction()
        elif DASHSCOPE_API_KEY:
            self.ef = DashScopeEmbeddingFunction()
        else:
            raise ValueError(
                "至少需要设置 DASHSCOPE_API_KEY 或 OPENAI_API_KEY 之一，"
                "或设置 EMBEDDING_PROVIDER=local 使用本地免费模型"
            )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.ef,
            metadata={"description": "Tesla financial report chunks"},
        )

    def add_chunks(self, chunks: list[Chunk], batch_size: int = 50):
        """批量添加文档块到向量数据库"""
        existing_ids = set(self.collection.get()["ids"])
        new_chunks = [c for c in chunks if c.id not in existing_ids]

        if not new_chunks:
            console.print("[yellow]所有块已存在，跳过[/]")
            return

        console.print(f"[cyan]添加 {len(new_chunks)} 个新块到向量数据库[/]")

        for i in range(0, len(new_chunks), batch_size):
            batch = new_chunks[i : i + batch_size]

            self.collection.add(
                ids=[c.id for c in batch],
                documents=[c.search_text for c in batch],
                metadatas=[
                    {
                        "source_file": c.metadata.source_file,
                        "report_type": c.metadata.report_type,
                        "report_year": c.metadata.report_year,
                        "report_date": c.metadata.report_date,
                        "page_number": c.metadata.page_number,
                        "chunk_type": c.metadata.chunk_type,
                        "section_title": c.metadata.section_title,
                        "subsection_title": c.metadata.subsection_title[:200],
                        "table_caption": c.metadata.table_caption[:200],
                        "is_financial_table": c.metadata.is_financial_table,
                    }
                    for c in batch
                ],
            )

            console.print(f"  批次 {i // batch_size + 1}: {len(batch)} 块")
            time.sleep(0.3)  # API速率限制

        console.print(f"[green]总计添加 {len(new_chunks)} 块[/]")

    def search(
        self, query: str, top_k: int = 15, filter_dict: dict | None = None
    ) -> dict:
        """
        向量检索

        Args:
            query: 查询文本
            top_k: 返回结果数
            filter_dict: ChromaDB元数据过滤器
                        例如: {"report_type": "10-K"}
                             {"report_year": 2023}
                             {"chunk_type": "table"}
                             {"$and": [{"report_year": 2023}, {"report_type": "10-K"}]}

        Returns:
            ChromaDB查询结果
        """
        return self.collection.query(
            query_texts=[query],
            n_results=top_k,
            where=filter_dict,
        )

    def get_stats(self) -> dict:
        """获取数据库统计信息"""
        data = self.collection.get()
        total = len(data["ids"])
        metadatas = data["metadatas"] or []

        report_types = {}
        years = {}
        chunk_types = {}

        for m in metadatas:
            rt = m.get("report_type", "unknown")
            report_types[rt] = report_types.get(rt, 0) + 1

            y = m.get("report_year", 0)
            years[y] = years.get(y, 0) + 1

            ct = m.get("chunk_type", "unknown")
            chunk_types[ct] = chunk_types.get(ct, 0) + 1

        return {
            "total_chunks": total,
            "by_report_type": report_types,
            "by_year": years,
            "by_chunk_type": chunk_types,
        }

    def get_all_documents(self) -> list[dict]:
        """获取所有文档（用于BM25索引）"""
        data = self.collection.get()
        return [
            {
                "id": data["ids"][i],
                "content": data["documents"][i] if data["documents"] else "",
                "metadata": data["metadatas"][i] if data["metadatas"] else {},
                "chunk_type": (
                    data["metadatas"][i].get("chunk_type", "text")
                    if data["metadatas"]
                    else "text"
                ),
            }
            for i in range(len(data["ids"]))
        ]


def build_vector_store(chunks: list[Chunk]) -> VectorStore:
    """便捷函数：构建向量数据库"""
    store = VectorStore()
    store.add_chunks(chunks)
    stats = store.get_stats()
    console.print(f"\n[bold]数据库统计:[/]")
    console.print(f"  总块数: {stats['total_chunks']}")
    console.print(f"  报告类型: {stats['by_report_type']}")
    console.print(f"  年份分布: {stats['by_year']}")
    console.print(f"  块类型: {stats['by_chunk_type']}")
    return store


if __name__ == "__main__":
    # 测试
    store = VectorStore()
    stats = store.get_stats()
    console.print(stats)
