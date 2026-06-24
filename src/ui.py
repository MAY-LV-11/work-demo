"""
Streamlit UI - 特斯拉财报智能问答系统界面
"""
import sys
from pathlib import Path

import streamlit as st

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import REPORT_YEARS, REPORT_TYPES
from src.embedder import VectorStore
from src.retriever import HybridRetriever
from src.agent import FinancialQAAgent


def init_session_state():
    """初始化会话状态"""
    if "retriever" not in st.session_state:
        st.session_state.retriever = None
    if "agent" not in st.session_state:
        st.session_state.agent = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "system_ready" not in st.session_state:
        st.session_state.system_ready = False


def init_system():
    """初始化检索器和Agent"""
    with st.spinner("正在加载向量数据库和BM25索引..."):
        try:
            vector_store = VectorStore()
            stats = vector_store.get_stats()

            if stats["total_chunks"] == 0:
                st.error(
                    "向量数据库为空！请先运行数据处理流水线：\n\n"
                    "```bash\npython src/cli.py download\npython src/cli.py parse\npython src/cli.py index\n```"
                )
                return None, None, stats

            retriever = HybridRetriever(vector_store)
            agent = FinancialQAAgent(retriever)
            return retriever, agent, stats
        except Exception as e:
            st.error(f"系统初始化失败: {e}")
            return None, None, {"total_chunks": 0}


def render_sidebar(stats: dict):
    """渲染侧边栏"""
    with st.sidebar:
        st.header("📊 数据概览")

        if stats:
            col1, col2 = st.columns(2)
            with col1:
                st.metric("总文档块", stats.get("total_chunks", 0))
            with col2:
                st.metric("向量维度", "1536")

            st.subheader("按报告类型")
            by_type = stats.get("by_report_type", {})
            for rt, count in by_type.items():
                st.text(f"  {rt}: {count}")

            st.subheader("按年份")
            by_year = stats.get("by_year", {})
            for year in sorted(by_year.keys()):
                st.text(f"  {year}: {by_year[year]}")

            st.subheader("按块类型")
            by_ct = stats.get("by_chunk_type", {})
            for ct, count in by_ct.items():
                st.text(f"  {ct}: {count}")

        st.divider()

        st.header("⚙️ 检索设置")
        filter_type = st.selectbox(
            "报告类型过滤",
            ["全部", "仅10-K", "仅10-Q"],
            index=0,
        )

        top_k = st.slider(
            "检索结果数",
            min_value=5,
            max_value=30,
            value=15,
            step=5,
            help="每次检索返回的文档块数量",
        )

        show_debug = st.checkbox("显示调试信息", value=False)

        st.divider()

        st.header("📝 示例问题")
        example_questions = [
            "对比2021年至2023年，特斯拉在哪个季度的汽车毛利率最高？",
            "2022年哪份季报提到了供应链挑战，并且该季度的营收环比变化如何？",
            "计算2022年四个季度研发费用的总和，并与2021年全年对比",
            "从2021年到2023年，特斯拉的自由现金流是如何波动的？",
            "比较2021年10-K和2023年10-K中关于中国市场风险的描述变化",
            "找到汽车利润率最低的季度，并提取该季度管理层讨论与分析部分的关键句子",
        ]
        for q in example_questions:
            if st.button(q, key=f"example_{q[:20]}"):
                st.session_state.current_query = q

        st.divider()
        st.caption("特斯拉财报智能问答系统 v0.1")
        st.caption(f"支持年份: {REPORT_YEARS}")

    return {
        "filter_type": filter_type,
        "top_k": top_k,
        "show_debug": show_debug,
    }


def render_main():
    """渲染主界面"""
    st.title("🚗 特斯拉跨年财报智能问答系统")
    st.caption("基于 SEC EDGAR 10-K 年报和 10-Q 季报的智能财务分析")

    # 初始化系统
    if not st.session_state.system_ready:
        retriever, agent, stats = init_system()
        if retriever and agent:
            st.session_state.retriever = retriever
            st.session_state.agent = agent
            st.session_state.system_ready = True
            st.success(f"系统就绪！已加载 {stats['total_chunks']} 个文档块")
        else:
            return

    # 渲染侧边栏
    settings = render_sidebar(
        {"total_chunks": st.session_state.agent.retriever.vector_store.get_stats()["total_chunks"]}
    )

    # 查询输入
    st.divider()

    default_query = st.session_state.get("current_query", "")
    query = st.text_area(
        "输入你的财务问题",
        value=default_query,
        height=80,
        placeholder="例如：对比2021年至2023年，特斯拉在哪个季度的汽车毛利率最高？",
        key="query_input",
    )

    col1, col2, col3 = st.columns([1, 1, 3])
    with col1:
        submit = st.button("🔍 查询", type="primary", use_container_width=True)
    with col2:
        clear = st.button("🗑️ 清空历史", use_container_width=True)

    if clear:
        st.session_state.chat_history = []
        st.rerun()

    # 处理查询
    if submit and query:
        filter_10k = settings["filter_type"] == "仅10-K"
        filter_10q = settings["filter_type"] == "仅10-Q"

        with st.spinner("正在分析问题和检索相关财报信息..."):
            # 执行查询
            result = st.session_state.agent.answer(
                query,
                filter_10k_only=filter_10k,
            )

            # 保存到历史
            st.session_state.chat_history.append({
                "query": query,
                "answer": result["answer"],
                "references": result["references"],
                "debug_info": result.get("debug_info", {}),
            })

            # 清除当前查询
            if "current_query" in st.session_state:
                del st.session_state.current_query

            st.rerun()

    # 显示对话历史
    st.divider()
    for i, item in enumerate(reversed(st.session_state.chat_history)):
        with st.chat_message("user"):
            st.write(item["query"])

        with st.chat_message("assistant"):
            st.markdown(item["answer"])

            # 引用
            if item.get("references"):
                with st.expander("📚 引用来源"):
                    for ref in item["references"]:
                        st.caption(
                            f"📄 {ref['file']} | "
                            f"年份: {ref['year']} | "
                            f"页码: {ref['page']} | "
                            f"类型: {ref['chunk_type']} | "
                            f"相关度: {ref['score']}"
                        )

            # 调试信息
            if settings.get("show_debug") and item.get("debug_info"):
                with st.expander("🔍 调试信息"):
                    st.json(item["debug_info"])

        st.divider()


def main():
    """主入口"""
    st.set_page_config(
        page_title="特斯拉财报智能问答",
        page_icon="🚗",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_session_state()
    render_main()


if __name__ == "__main__":
    main()
