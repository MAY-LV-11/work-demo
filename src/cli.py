"""
CLI入口 - 数据处理流水线和交互式问答
"""
import sys
import argparse
import json
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.table import Table
from rich.panel import Panel

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import PDF_DIR, CHROMA_DIR
from src.downloader import SECDownloader, download_tesla_reports
from src.parser import SmartReportParser, parse_all_reports, Chunk
from src.embedder import VectorStore, build_vector_store
from src.retriever import HybridRetriever
from src.agent import FinancialQAAgent, create_agent

console = Console()


def cmd_download():
    """下载特斯拉财报PDF"""
    console.print("[bold]📥 下载特斯拉SEC财报[/]\n")
    downloader = SECDownloader()
    downloaded = downloader.download_all()

    console.print(f"\n[green]下载完成: {len(downloaded)} 个文件[/]")
    for f in downloaded:
        console.print(f"  - {f.name}")


def cmd_parse():
    """解析PDF并生成文档块"""
    console.print("[bold]📄 解析财报文件[/]\n")
    parser = SmartReportParser()
    chunks = parser.parse_all()

    # 保存chunks到文件
    chunks_file = Path(PDF_DIR).parent / "chunks.json"
    chunks_data = [
        {
            "id": c.id,
            "content": c.content,
            "search_text": c.search_text,
            "metadata": {
                "source_file": c.metadata.source_file,
                "report_type": c.metadata.report_type,
                "report_year": c.metadata.report_year,
                "report_date": c.metadata.report_date,
                "page_number": c.metadata.page_number,
                "chunk_type": c.metadata.chunk_type,
                "section_title": c.metadata.section_title,
                "subsection_title": c.metadata.subsection_title,
                "table_caption": c.metadata.table_caption,
                "is_financial_table": c.metadata.is_financial_table,
            },
        }
        for c in chunks
    ]

    with open(chunks_file, "w", encoding="utf-8") as f:
        json.dump(chunks_data, f, ensure_ascii=False, indent=2)

    console.print(f"\n[green]解析完成: {len(chunks)} 个文档块 -> {chunks_file}[/]")

    # 统计信息
    table_types = {}
    section_types = {}
    for c in chunks:
        ct = c.metadata.chunk_type
        table_types[ct] = table_types.get(ct, 0) + 1
        st = c.metadata.section_title
        section_types[st] = section_types.get(st, 0) + 1

    console.print("\n[bold]块类型分布:[/]")
    for ct, count in table_types.items():
        console.print(f"  {ct}: {count}")

    console.print("\n[bold]章节分布 (Top 10):[/]")
    for st, count in sorted(section_types.items(), key=lambda x: x[1], reverse=True)[:10]:
        console.print(f"  {st}: {count}")


def cmd_index():
    """构建向量索引"""
    console.print("[bold]🔢 构建向量索引[/]\n")

    # 从chunks.json加载
    chunks_file = Path(PDF_DIR).parent / "chunks.json"
    if not chunks_file.exists():
        console.print("[red]未找到chunks.json，请先运行 parse 命令[/]")
        return

    with open(chunks_file, "r", encoding="utf-8") as f:
        chunks_data = json.load(f)

    # 重建Chunk对象
    chunks = []
    for cd in chunks_data:
        c = Chunk(
            id=cd["id"],
            content=cd["content"],
            metadata=cd["metadata"],
            search_text=cd.get("search_text", cd["content"]),
        )
        chunks.append(c)

    console.print(f"加载 {len(chunks)} 个文档块")

    # 构建向量存储
    store = build_vector_store(chunks)

    console.print(f"\n[green]索引构建完成![/]")


def cmd_pipeline():
    """运行完整数据处理流水线"""
    console.print("[bold]🚀 运行完整数据处理流水线[/]\n")

    console.print(Panel("1/3 下载财报PDF", title="Step"))
    cmd_download()

    console.print(Panel("\n2/3 解析PDF", title="Step"))
    cmd_parse()

    console.print(Panel("\n3/3 构建向量索引", title="Step"))
    cmd_index()

    console.print("\n[bold green]✅ 流水线完成！现在可以运行 query 或 ui 命令[/]")


def cmd_query(question: Optional[str] = None):
    """交互式问答"""
    console.print("[bold]💬 特斯拉财报智能问答[/]\n")

    # 初始化
    console.print("[dim]加载向量数据库...[/]")
    vector_store = VectorStore()
    stats = vector_store.get_stats()
    console.print(f"[green]已加载 {stats['total_chunks']} 个文档块[/]")

    retriever = HybridRetriever(vector_store)
    agent = create_agent(retriever)

    if question:
        result = agent.answer(question)
        console.print(f"\n[bold cyan]回答:[/]\n{result['answer']}\n")

        if result.get("references"):
            console.print("[bold]引用来源:[/]")
            for ref in result["references"]:
                console.print(
                    f"  📄 {ref['file']} (年份: {ref['year']}, 页码: {ref['page']})"
                )
        return

    # 交互模式
    console.print("\n输入问题（输入 'quit' 退出）\n")
    while True:
        try:
            q = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if q.lower() in ("quit", "exit", "q"):
            break
        if not q:
            continue

        result = agent.answer(q)
        console.print(f"\n[bold cyan]回答:[/]\n{result['answer']}\n")

        if result.get("references"):
            console.print("[bold]引用来源:[/]")
            table = Table(show_header=True, header_style="bold")
            table.add_column("文件")
            table.add_column("年份")
            table.add_column("页码")
            table.add_column("类型")

            for ref in result["references"][:8]:
                table.add_row(
                    ref["file"][:40],
                    str(ref["year"]),
                    str(ref["page"]),
                    ref["chunk_type"],
                )
            console.print(table)


def cmd_ui():
    """启动Streamlit UI"""
    import subprocess

    ui_path = Path(__file__).parent / "ui.py"
    console.print(f"[bold]🎨 启动 Streamlit UI[/]")
    console.print(f"访问 http://localhost:8501\n")

    subprocess.run([
        sys.executable, "-m", "streamlit", "run",
        str(ui_path),
        "--server.port", "8501",
    ])


def cmd_test():
    """运行测试集"""
    console.print("[bold]🧪 运行测试集[/]\n")

    from .test_set import run_test_suite
    run_test_suite()


def cmd_stats():
    """显示数据库统计信息"""
    console.print("[bold]📊 数据库统计[/]\n")

    try:
        vector_store = VectorStore()
        stats = vector_store.get_stats()

        console.print(f"总文档块: {stats['total_chunks']}")

        table = Table(title="报告类型分布")
        table.add_column("类型")
        table.add_column("数量")
        for rt, count in stats.get("by_report_type", {}).items():
            table.add_row(rt, str(count))
        console.print(table)

        table2 = Table(title="年份分布")
        table2.add_column("年份")
        table2.add_column("数量")
        for year in sorted(stats.get("by_year", {}).keys()):
            table2.add_row(str(year), str(stats["by_year"][year]))
        console.print(table2)

    except Exception as e:
        console.print(f"[red]错误: {e}[/]")


def main():
    parser = argparse.ArgumentParser(
        description="特斯拉跨年财报智能问答系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m src.cli download    # 下载财报PDF
  python -m src.cli parse       # 解析PDF
  python -m src.cli index       # 构建向量索引
  python -m src.cli pipeline    # 运行完整流水线
  python -m src.cli query       # 交互式问答
  python -m src.cli ui          # 启动Web界面
  python -m src.cli stats       # 查看数据库统计
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    subparsers.add_parser("download", help="下载特斯拉SEC财报PDF")
    subparsers.add_parser("parse", help="解析PDF并生成文档块")
    subparsers.add_parser("index", help="构建向量索引")
    subparsers.add_parser("pipeline", help="运行完整数据处理流水线")
    subparsers.add_parser("ui", help="启动Streamlit Web界面")
    subparsers.add_parser("stats", help="查看数据库统计信息")
    subparsers.add_parser("test", help="运行测试集")

    query_parser = subparsers.add_parser("query", help="交互式问答")
    query_parser.add_argument("-q", "--question", help="直接提问（非交互模式）")

    args = parser.parse_args()

    if args.command == "download":
        cmd_download()
    elif args.command == "parse":
        cmd_parse()
    elif args.command == "index":
        cmd_index()
    elif args.command == "pipeline":
        cmd_pipeline()
    elif args.command == "query":
        cmd_query(getattr(args, "question", None))
    elif args.command == "ui":
        cmd_ui()
    elif args.command == "stats":
        cmd_stats()
    elif args.command == "test":
        cmd_test()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
