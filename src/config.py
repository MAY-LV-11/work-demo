"""
配置管理模块 - 管理所有API密钥、路径和系统参数
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PDF_DIR = DATA_DIR / "pdfs"
CHROMA_DIR = DATA_DIR / "chroma_db"
TEST_DIR = PROJECT_ROOT / "tests"

# 加载环境变量
load_dotenv(PROJECT_ROOT / ".env")

# API配置
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")

# Embedding配置
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "dashscope")  # dashscope / openai
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-v2")  # dashscope: text-embedding-v1/v2/v3; openai: text-embedding-3-small

# LLM配置
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "dashscope")  # dashscope / openai / deepseek
LLM_MODEL = os.getenv("LLM_MODEL", "qwen-plus")  # deepseek: deepseek-chat / deepseek-reasoner

# 检索配置
TOP_K_RETRIEVAL = int(os.getenv("TOP_K_RETRIEVAL", "15"))
BM25_WEIGHT = float(os.getenv("BM25_WEIGHT", "0.3"))
VECTOR_WEIGHT = float(os.getenv("VECTOR_WEIGHT", "0.7"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))

# Tesla SEC CIK编号
TESLA_CIK = "0001318605"

# 财报年份和类型
REPORT_YEARS = [2021, 2022, 2023, 2024, 2025]
REPORT_TYPES = ["10-K", "10-Q"]

# 确保数据目录存在
for d in [DATA_DIR, PDF_DIR, CHROMA_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# 表格结构化提示词
TABLE_STRUCTURING_PROMPT = """
You are a financial data extraction expert. Convert the following table into a structured Markdown format.
Preserve ALL numbers exactly as they appear. Include column headers and row labels precisely.

Rules:
1. Output ONLY the formatted table, no explanations
2. Use | for column separators
3. Align numbers to the right where appropriate
4. Preserve units (millions, billions, %, etc.)
5. If the table has merged cells, note it in [brackets]

Table content:
{table_content}
"""
