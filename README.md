# 🚗 特斯拉跨年财报智能问答系统

基于 SEC EDGAR 10-K 年报和 10-Q 季报构建的智能财务分析 RAG 系统，支持复杂跨年趋势、多文档对比、数字计算与文本关联问题。

## ✨ 核心功能

- 📥 **SEC EDGAR 自动下载**: 自动获取特斯拉 2020-2025 年 10-K 和 10-Q 财报
- 📊 **iXBRL 智能解析**: 基于 BeautifulSoup + lxml 的 iXBRL (.htm) 文本+表格提取（SEC 自 2020 年起已不再提供传统 PDF 格式）
- 🧩 **语义分块**: 基于章节标题的智能分块，表格作为独立完整单元保留
- 🔢 **向量索引**: 本地多语言 Embedding（paraphrase-multilingual-MiniLM-L12-v2）+ ChromaDB 向量数据库，支持中英文混合检索
- 🔍 **混合检索**: BM25（jieba 中文分词 + 英文关键词） + 向量语义检索，加权融合排序
- 🌐 **中译英查询桥接**: 中文查询自动经 DeepSeek 翻译为英文后再执行检索（所有财报文档为英文）
- 🧠 **多步推理**: 基于 LangGraph 的 Agent 工作流：查询分析 → 问题分解 → 查询翻译 → 初始检索 → 缺口分析 → 补充检索 → 计算 → 生成
- 🌐 **Web 界面**: Streamlit 交互式问答界面，支持报告类型过滤和调试信息

## 🏗️ 系统架构

```
tesla_financial_qa/
├── src/
│   ├── config.py          # 配置管理（API密钥、路径、参数）
│   ├── downloader.py      # SEC EDGAR iXBRL 财报下载器
│   ├── parser.py          # iXBRL .htm 智能解析与语义分块
│   ├── embedder.py        # 本地多语言Embedding + ChromaDB存储
│   ├── retriever.py       # BM25(中英文)+向量混合检索+查询分析
│   ├── agent.py           # LangGraph多步推理Agent + 中译英桥接
│   ├── test_set.py        # 高阶测试集与评估
│   ├── ui.py              # Streamlit Web界面
│   └── cli.py             # CLI入口
├── data/
│   ├── pdfs/              # 下载的财报文件（.htm iXBRL格式）
│   └── chroma_db/         # ChromaDB持久化存储
├── tests/                 # 测试相关
├── .env.example           # 环境变量模板
├── pyproject.toml         # 项目依赖
├── README.md              # 本文档
└── FAILURE_ANALYSIS.md    # 失败案例深度剖析
```

## 📊 数据处理流水线

```
 SEC EDGAR  ──→  iXBRL下载  ──→  HTML解析  ──→  语义分块  ──→  本地Embedding  ──→  ChromaDB
 (download)     (downloader)    (parser)        (parser)       (embedder)          (embedder)
```

## 🚀 快速开始

### 环境准备

- Python 3.10+
- DeepSeek API Key（[注册](https://platform.deepseek.com/)，按量付费，约 1 元 / 百万 tokens）
- HuggingFace 镜像访问（国内用户需设置 `HF_ENDPOINT=https://hf-mirror.com` 下载本地 Embedding 模型）

### 安装

```bash
# 1. 进入项目目录
cd tesla_financial_qa

# 2. 创建虚拟环境
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# 3. 安装依赖
pip install pdfplumber chromadb sentence-transformers rank-bm25 streamlit langgraph openai pydantic python-dotenv tiktoken numpy rich requests beautifulsoup4 lxml jieba

# 4. 配置环境
cp .env.example .env
# 编辑 .env 文件，填入你的 DeepSeek API Key
```

### 配置 .env

```env
# LLM（问答推理）
LLM_PROVIDER=deepseek
LLM_MODEL=deepseek-chat
DEEPSEEK_API_KEY=sk-your-deepseek-key-here

# Embedding（纯本地免费）
EMBEDDING_PROVIDER=local
EMBEDDING_MODEL=mini-multi
```

### 运行完整流水线

```bash
# 一步完成：下载 → 解析 → 索引
python -m src.cli pipeline
```

或分步执行：

```bash
# 第一步：下载 iXBRL 财报
python -m src.cli download

# 第二步：解析生成文档块
python -m src.cli parse

# 第三步：构建向量索引
python -m src.cli index
```

### 启动问答

```bash
# Web界面（推荐）
python -m src.cli ui
# 访问 http://localhost:8501

# 命令行交互问答
python -m src.cli query

# 直接提问
python -m src.cli query -q "2022年特斯拉的自由现金流是多少？"
```

## 📈 数据概览

### 实际处理数据

| 报告类型 | 说明 | 实际年份 | 文件数 |
|---------|------|---------|------|
| 10-K | 年度报告 | 2020, 2021, 2022, 2023, 2024 | 5 |
| 10-Q | 季度报告 | 2021-2025（每年 3 份） | 15 |

> **说明**: SEC EDGAR 自 2020 年起不再提供传统 PDF，所有特斯拉财报均为 iXBRL (.htm) 格式。系统已将 primaryDocument 从 PDF 切换为 .htm。2025 年 10-K 在运行时尚不可用（该年尚未结束）。

### 索引统计（实际运行数据）

| 指标 | 数值 |
|------|------|
| 下载文件数 | 20 |
| 生成文本块 | 4,288 |
| 生成表格块 | 1,210 |
| 总计文档块 | 5,498 |
| 向量维度 | 384（paraphrase-multilingual-MiniLM-L12-v2） |
| Embedding 模型大小 | ~420 MB |

### 年份分布

| 年份 | 文档块数 |
|------|---------|
| 2020 | 557 |
| 2021 | 1,313 |
| 2022 | 1,253 |
| 2023 | 938 |
| 2024 | 912 |
| 2025 | 525 |

## 🔧 系统设计抉择

### 1. 文件格式：iXBRL (.htm) 替代 PDF

**最终方案**: 下载 iXBRL .htm 文件，用 BeautifulSoup + lxml 解析

**理由**:
- SEC EDGAR 从 2020 年起将所有 Tesla 财报的 primaryDocument 改为 iXBRL (.htm)，传统 PDF 已不存在于提交目录中
- 通过 SEC 的 `index.json` 验证：申报目录下仅有 .htm / .xml / .txt 文件，无任何 .pdf
- iXBRL 格式可完整提取文本和 HTML `<table>` 元素，保留财务表格结构
- 无法使用 pdfplumber（无 PDF），改用 lxml 解析 HTML + 剥离 XBRL 命名空间标签

### 2. Embedding 选择：本地多语言模型

**最终方案**: `paraphrase-multilingual-MiniLM-L12-v2`（384 维，~420MB）

**理由**:
- 用户使用中文提问，但所有财报文档为英文。纯英文模型（如 all-MiniLM-L6-v2）无法将中文查询映射到英文文档的语义空间
- 多语言模型同时支持中英文，无需 API Key，纯本地免费运行
- DashScope 免费额度（100 万 tokens/月）在 ~5500 个文档块的索引过程中耗尽，本地模型无此限制
- 首次下载需设置 HuggingFace 镜像（`HF_ENDPOINT=https://hf-mirror.com`）

### 3. 中文查询处理：翻译桥接 + BM25 中文分词

**最终方案**: 检索前将中文查询经 DeepSeek 翻译为英文 + BM25 接入 jieba 中文分词

**理由**:
- 财报文档全部为英文，中文查询直接做 Embedding 匹配效果差
- BM25 原始实现只支持英文正则分词，接入 jieba 后支持中文关键词匹配
- 查询分析器扩充了 30+ 中文财务术语（自由现金流、毛利率、研发费用…）到英文章节的映射
- 翻译 + 分词双保险：翻译覆盖语义检索，jieba 覆盖 BM25 关键词检索

### 4. 分块策略

**最终方案**: 基于文档章节标题的语义分块 + 表格独立单元

**理由**:
- 传统按长度切分会破坏语义完整性，10-K 中完整论点可能跨越多页
- 基于 SEC 标准章节标题（如 "Item 7. Management's Discussion and Analysis"、"Liquidity and Capital Resources"）分块，保留财务文档逻辑结构
- 每个 HTML `<table>` 作为独立完整单元处理，转换为 Markdown 格式 + 自然语言描述补充
- 分块时在 search_text 中加入元数据（文件名、年份、章节标题），增强向量检索上下文感知

### 5. 检索策略

**最终方案**: BM25（jieba 中英文分词） + 向量混合检索（加权融合）

**理由**:
- 纯向量检索在处理精确财务术语（如 "Free Cash Flow"、"Q3 2022"）时召回率不足
- BM25 对关键词精确匹配有天然优势
- 加权融合策略（BM25:0.3 + Vector:0.7）平衡精确匹配和语义理解
- 查询分析器自动识别查询意图（是否涉及计算、跨年对比等），动态调整检索参数

### 6. 问答流程设计

**最终方案**: 基于 LangGraph 的多步推理 Agent + 查询翻译桥接

**流程**:
1. **查询分析** - 识别年份约束、计算需求、关键术语、中文财务术语
2. **问题分解** - 将复杂问题分解为 2-5 个子问题
3. **查询翻译** - 中文查询经 DeepSeek 翻译为英文（所有文档为英文）
4. **初始检索** - 为每个子问题执行混合检索（英文查询 + jieba 分词）
5. **缺口分析** - 检查年份覆盖、数据类型等缺口
6. **补充检索** - 针对缺口定向检索
7. **数值计算** - 对需要计算的问题提取表格数据并计算
8. **答案生成** - 基于所有检索结果生成中文最终回答

## 🧪 测试集

### 测试问题设计

| ID | 问题 | 类别 | 难度 |
|----|------|------|------|
| Q1 | 对比2021年至2023年，特斯拉在哪个季度的汽车毛利率最高？当时的宏观背景在管理层讨论中是如何描述的？ | 跨年趋势+文本关联 | 高 |
| Q2 | 计算2022年四个季度研发费用(R&D Expense)的总和，并与2021年全年研发费用对比，分析变化趋势 | 数字计算+跨年对比 | 高 |
| Q3 | 比较2021年10-K和2023年10-K中关于"中国市场风险"的描述变化 | 跨文档文本对比 | 中高 |
| Q4 | 从2021年到2023年，特斯拉的自由现金流是如何在每个季度波动的？哪份文件首次提到了特定工厂的产能瓶颈？ | 时间序列+隐含信息 | 高 |
| Q5 | 找到汽车毛利率最低的季度，提取MD&A部分解释利润率下降的关键句子，并说明前后季度变化 | 表格定位+文本提取+上下文 | 高 |
| Q6 | 2022 Q3汽车交付量与销售收入的关系？相比Q2有何变化？ | 多指标关联+环比分析 | 中高 |
| Q7 | 2021-2023年储能业务收入增长多少？哪年10-K首次将其作为独立增长驱动因素重点讨论？ | 跨年趋势+首次提及 | 中高 |

### 测试结果摘要

| ID | 状态 | 通过标准 | 说明 |
|----|------|---------|------|
| Q1 | 待运行 | - | 需在完整索引后运行 `python -m src.cli test` |
| Q2 | 待运行 | - | 同上 |
| Q3 | 待运行 | - | 同上 |
| Q4 | 待运行 | - | 同上 |
| Q5 | 待运行 | - | 同上 |
| Q6 | 待运行 | - | 同上 |
| Q7 | 待运行 | - | 同上 |

> **运行测试**: `python -m src.cli test` 会在实际数据上运行测试并自动生成 FAILURE_ANALYSIS.md。

## 📋 失败案例深度剖析

详细的失败案例分析请参考 [FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md)。

系统在以下方面进行了预分析：

1. **跨年检索覆盖不足** - 跨年问题可能只返回部分年份数据，需引入跨年显式检索策略
2. **iXBRL 表格解析局限** - 复杂财务表格（合并单元格、嵌套结构）的 HTML 提取可能不完整
3. **文本与表格关联断裂** - 表格和文本分布在独立块中，缺乏跨块类型的显式关联
4. **多步计算中的上下文限制** - Top-K 检索不保证覆盖所有所需数据点
5. **中文查询 → 英文文档的语义鸿沟** - 多语言 Embedding + 查询翻译是当前方案，需实际验证效果

### 已规划的改进方向

| 优先级 | 改进项 | 预期影响 | 实现复杂度 |
|--------|--------|---------|-----------|
| 🔴 P0 | 建立结构化指标数据库（SQLite） | 解决数值查询精度 | 中 |
| 🔴 P0 | 表格-文本关联索引 | 解决跨块类型关联 | 低 |
| 🟡 P1 | 查询扩展（同义词+翻译） | 提升检索召回率 | 低 |
| 🟡 P1 | 确定性计算模块 | 解决 LLM 计算不可靠 | 中 |
| 🟡 P1 | 层级检索（ParentDocument） | 解决跨文档覆盖 | 中 |
| 🟢 P2 | 多策略 HTML 表格提取 | 提升表格解析准确率 | 高 |
| 🟢 P2 | HyDE 检索增强 | 提升语义匹配精度 | 低 |

## 🛠️ 技术栈

| 组件 | 技术选型 | 说明 |
|------|---------|------|
| 文档解析 | BeautifulSoup + lxml | iXBRL .htm 格式，剥离 XBRL 标签 |
| 文本分块 | 章节语义分块 | 基于 SEC 标准标题模式匹配 |
| 向量数据库 | ChromaDB | 轻量级、支持持久化 |
| Embedding | paraphrase-multilingual-MiniLM-L12-v2 | 384维，中英文，~420MB，本地免费 |
| BM25 分词 | jieba + 英文正则 | 中英文混合分词 |
| LLM | DeepSeek (deepseek-chat) | OpenAI 兼容 API，推理+翻译 |
| Agent 框架 | LangGraph | StateGraph 工作流 |
| Web UI | Streamlit | 快速原型界面 |
| 环境管理 | pip + venv | 标准 Python 环境 |

## 📝 使用示例

```python
from src.embedder import VectorStore
from src.retriever import HybridRetriever
from src.agent import create_agent

# 初始化
vector_store = VectorStore()
retriever = HybridRetriever(vector_store)
agent = create_agent(retriever)

# 提问（支持中文）
result = agent.answer(
    "2022年哪份季报提到了供应链挑战，并且该季度的营收环比变化如何？"
)

print(result["answer"])
print(f"引用来源: {len(result['references'])}")
```

## ⚠️ 注意事项

1. **API 速率限制**: SEC EDGAR 要求每秒不超过 10 个请求，下载器已内置 0.2 秒延迟
2. **文件格式**: 下载的是 iXBRL .htm（非 PDF），在 `data/pdfs/` 目录下（历史命名遗留）
3. **HuggingFace 访问**: 国内需设置 `HF_ENDPOINT=https://hf-mirror.com` 下载 Embedding 模型
4. **模型首次下载**: `paraphrase-multilingual-MiniLM-L12-v2` 约 420MB，仅首次运行 index 时下载
5. **中文查询机制**: 所有中文查询会先经 DeepSeek 翻译为英文再检索，增加一次 API 调用
6. **数据准确性**: 系统生成的答案基于 iXBRL 解析结果，可能存在格式误差，不构成投资建议

## 📄 许可

CC BY-NC-SA 4.0

---

**特斯拉跨年财报智能问答系统** — 让 AI 帮你读懂复杂的上市公司财报 📊
