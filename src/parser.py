"""
智能财报解析器 - 基于文档结构的语义分块
- 支持 iXBRL .htm 格式（SEC EDGAR 主要格式）
- 支持传统 .pdf 格式（向后兼容）
- 提取文本段落（保留章节结构）
- 提取表格（转换为Markdown格式）
- 基于章节标题进行语义分块
- 每个表格作为独立完整单元
"""
import re
import json
import warnings
from pathlib import Path
from typing import Iterator
from dataclasses import dataclass, field, asdict
from rich.console import Console

from bs4 import BeautifulSoup, FeatureNotFound

from .config import CHUNK_SIZE, PDF_DIR

console = Console()

# 静默pdfplumber导入警告（pdfplumber仅用于.pdf文件）
try:
    import pdfplumber
    HAS_PDFPLUMBER = True
except ImportError:
    HAS_PDFPLUMBER = False


@dataclass
class ChunkMetadata:
    """文本块/表格的元数据"""
    source_file: str
    report_type: str  # "10-K" or "10-Q"
    report_year: int
    report_date: str  # e.g. "2024-12-31"
    page_number: int
    chunk_type: str  # "section_text", "table", "table_description", "management_discussion"
    section_title: str = ""
    subsection_title: str = ""
    table_caption: str = ""
    is_financial_table: bool = False


@dataclass
class Chunk:
    """文档块"""
    id: str
    content: str
    metadata: ChunkMetadata
    # 用于检索的增强文本（包含上下文）
    search_text: str = ""

    def __post_init__(self):
        if isinstance(self.metadata, dict):
            self.metadata = ChunkMetadata(**self.metadata)


# 10-K/10-Q 常见章节标题模式（用于语义分块）
SECTION_PATTERNS = {
    "business_overview": [
        r"(?i)Item\s+1[\.:]?\s*Business",
        r"(?i)Business\s+Overview",
        r"(?i)Company\s+Overview",
    ],
    "risk_factors": [
        r"(?i)Item\s+1A[\.:]?\s*Risk\s+Factors",
        r"(?i)Risk\s+Factors",
    ],
    "management_discussion": [
        r"(?i)Item\s+7[\.:]?\s*Management.*Discussion.*Analysis",
        r"(?i)Management.*Discussion.*Analysis.*Financial.*Condition",
        r"(?i)MD&A",
    ],
    "financial_statements": [
        r"(?i)Item\s+8[\.:]?\s*Financial\s+Statements",
        r"(?i)Consolidated\s+Financial\s+Statements",
        r"(?i)Financial\s+Statements\s+and\s+Supplementary\s+Data",
    ],
    "market_risk": [
        r"(?i)Item\s+7A[\.:]?\s*Quantitative.*Market\s+Risk",
        r"(?i)Quantitative.*Qualitative.*Disclosures.*Market\s+Risk",
    ],
    "controls": [
        r"(?i)Item\s+9A[\.:]?\s*Controls\s+and\s+Procedures",
    ],
    "executive_compensation": [
        r"(?i)Item\s+11[\.:]?\s*Executive\s+Compensation",
    ],
    "properties": [
        r"(?i)Item\s+2[\.:]?\s*Properties",
    ],
    "legal_proceedings": [
        r"(?i)Item\s+3[\.:]?\s*Legal\s+Proceedings",
    ],
    "operating_results": [
        r"(?i)Results\s+of\s+Operations",
        r"(?i)Operating\s+Results",
    ],
    "liquidity": [
        r"(?i)Liquidity\s+and\s+Capital\s+Resources",
        r"(?i)Cash\s+Flow\s+Summary",
    ],
    "revenue": [
        r"(?i)Automotive\s+Sales\s+and\s+Revenue",
        r"(?i)Automotive\s+Revenue",
        r"(?i)Total\s+Revenue",
    ],
    "gross_margin": [
        r"(?i)Gross\s+(Profit|Margin)",
        r"(?i)Automotive\s+Gross\s+Margin",
        r"(?i)Cost\s+of\s+Revenues",
    ],
    "r_and_d": [
        r"(?i)Research\s+and\s+Development",
        r"(?i)R&D\s+Expense",
    ],
    "china_risk": [
        r"(?i)China.*(Market|Risk|Operation)",
        r"(?i)Gigafactory\s+Shanghai",
    ],
    "supply_chain": [
        r"(?i)Supply\s+Chain",
        r"(?i)Component\s+Shortage",
        r"(?i)Procurement",
    ],
    "production": [
        r"(?i)Production\s+(Capacity|Volume|Rate)",
        r"(?i)Manufacturing\s+(Capacity|Facilities)",
        r"(?i)Gigafactory",
    ],
    "free_cash_flow": [
        r"(?i)Free\s+Cash\s+Flow",
        r"(?i)Cash\s+Flow\s+(from|Summary)",
    ],
    "outlook": [
        r"(?i)Outlook",
        r"(?i)Future\s+Trends",
        r"(?i)Forward.Looking",
    ],
}

# 表格识别候选词 - 用于判断表格是否包含财务数据
FINANCIAL_TABLE_KEYWORDS = [
    "revenue", "gross profit", "gross margin", "operating income",
    "net income", "earnings per share", "free cash flow", "cash and cash equivalents",
    "total assets", "total liabilities", "shareholders equity", "r&d",
    "research and development", "sg&a", "selling, general",
    "cost of revenue", "income from operations", "ebitda",
    "capital expenditure", "depreciation", "amortization",
    "automotive sales", "automotive revenue", "automotive gross margin",
    "energy generation", "services and other",
    "vehicle deliveries", "production",
]


def is_financial_table(table_text: str) -> bool:
    """判断表格是否包含财务数据"""
    text_lower = table_text.lower()
    return any(kw in text_lower for kw in FINANCIAL_TABLE_KEYWORDS)


def detect_section_type(text: str) -> str:
    """检测文本属于哪个章节类型"""
    for section_name, patterns in SECTION_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, text):
                return section_name
    return "general"


def extract_metadata_from_filename(filename: str) -> dict:
    """从文件名提取元数据"""
    # 文件名格式: 10-K_2024_2024-12-31.htm 或 10-K_2024_2024-12-31.pdf
    match = re.match(r"(10-[KQ])_(\d{4})_(\d{4}-\d{2}-\d{2})\.(?:htm|pdf)", filename)
    if match:
        return {
            "report_type": match.group(1),
            "report_year": int(match.group(2)),
            "report_date": match.group(3),
        }
    return {"report_type": "unknown", "report_year": 0, "report_date": "unknown"}


# ============================================================
# iXBRL HTML 解析器
# ============================================================

class iXBRLParser:
    """SEC EDGAR iXBRL .htm 文件解析器"""

    # 需要去除的XBRL命名空间前缀
    XBRL_NS_PREFIXES = [
        "ix:", "xbrli:", "xbrldi:", "link:", "ixt:", "ixt-sec:",
    ]

    def __init__(self, html_content: str):
        # 尝试lxml（更快），不可用时回退到html.parser
        try:
            self.soup = BeautifulSoup(html_content, "lxml")
        except FeatureNotFound:
            self.soup = BeautifulSoup(html_content, "html.parser")
        self._clean_xbrl()

    def _clean_xbrl(self):
        """清理XBRL标记，保留可读文本"""
        # 1. 删除隐藏的元数据div
        for tag in self.soup.find_all("div", style=re.compile(r"display\s*:\s*none", re.I)):
            tag.decompose()

        # 2. 删除 <ix:header> 等纯元数据容器
        for tag_name in ["ix:header", "ix:references", "ix:resources"]:
            for tag in self.soup.find_all(tag_name):
                tag.decompose()

        # 3. unwrap inline XBRL标签（保留内部文本）
        for tag in self.soup.find_all(True):
            if tag.name:
                ns = tag.name.split(":")[0] + ":" if ":" in tag.name else ""
                if ns in self.XBRL_NS_PREFIXES or tag.name.startswith("ix:"):
                    tag.unwrap()

    def get_text_lines(self) -> list[str]:
        """获取清理后的文本行"""
        # 获取body内容（或整个soup）
        body = self.soup.find("body") or self.soup

        # 按HTML结构分段
        text_parts = []
        for element in body.descendants:
            if isinstance(element, str):
                text = element.strip()
                if text and len(text) > 1:
                    text_parts.append(text)

        # 合并过短的连续片段
        merged = []
        buffer = ""
        for part in text_parts:
            if buffer and len(buffer) + len(part) < 150:
                buffer += " " + part
            else:
                if buffer:
                    merged.append(buffer)
                buffer = part
        if buffer:
            merged.append(buffer)

        return merged

    def get_tables(self) -> list[list[list[str]]]:
        """
        从HTML中提取表格
        返回: 表格列表，每个表格为二维数组 [[row1], [row2], ...]
        """
        tables = []
        for table_elem in self.soup.find_all("table"):
            rows = []
            for tr in table_elem.find_all("tr"):
                cells = []
                for cell in tr.find_all(["td", "th"]):
                    # 获取单元格文本（去除XBRL标记后）
                    text = cell.get_text(separator=" ", strip=True)
                    cells.append(text)
                if cells:
                    rows.append(cells)

            # 过滤：至少2行（表头+数据），每行至少1个有内容的单元格
            valid_rows = [r for r in rows if any(c.strip() for c in r)]
            if len(valid_rows) >= 2:
                tables.append(valid_rows)

        return tables


# ============================================================
# 主解析器
# ============================================================

class SmartReportParser:
    """
    智能财报解析器 - 基于文档结构进行语义分块
    支持 iXBRL .htm 和传统 .pdf 格式
    """

    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        report_dir: Path = PDF_DIR,
    ):
        self.chunk_size = chunk_size
        self.report_dir = report_dir

    def parse_all(self) -> list[Chunk]:
        """解析所有财报文件（.htm 优先，.pdf 兼容）"""
        htm_files = sorted(self.report_dir.glob("*.htm"))
        pdf_files = sorted(self.report_dir.glob("*.pdf"))

        all_files = htm_files + pdf_files
        if not all_files:
            console.print("[red]没有找到任何财报文件！请先运行 'python -m src.cli download'[/]")
            return []

        console.print(f"[bold]找到 {len(all_files)} 个财报文件[/] "
                       f"({len(htm_files)} iXBRL, {len(pdf_files)} PDF)")

        all_chunks = []
        for file_path in all_files:
            ext = file_path.suffix.lower()
            console.print(f"[cyan]解析:[/] {file_path.name}")

            if ext == ".htm":
                chunks = self.parse_html(file_path)
            else:
                chunks = self.parse_pdf(file_path)

            all_chunks.extend(chunks)
            console.print(f"  -> 生成 {len(chunks)} 个块")

        console.print(f"\n[bold green]总计生成 {len(all_chunks)} 个文档块[/]")
        return all_chunks

    def parse_html(self, file_path: Path) -> list[Chunk]:
        """解析iXBRL .htm文件"""
        file_meta = extract_metadata_from_filename(file_path.name)
        html_content = file_path.read_text(encoding="utf-8", errors="replace")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parser = iXBRLParser(html_content)

        chunks = []

        # 1. 提取表格
        tables = parser.get_tables()
        for table_idx, table in enumerate(tables):
            table_chunk = self._process_table(
                table, 1, table_idx, file_meta, file_path.name
            )
            if table_chunk:
                chunks.append(table_chunk)

        # 2. 提取文本
        text_lines = parser.get_text_lines()
        text = "\n\n".join(text_lines)
        if text.strip():
            text_chunks = self._process_text(text, 1, file_meta, file_path.name)
            chunks.extend(text_chunks)

        return chunks

    def parse_pdf(self, pdf_path: Path) -> list[Chunk]:
        """解析传统PDF文件（向后兼容）"""
        if not HAS_PDFPLUMBER:
            console.print(f"[red]  需要安装pdfplumber来解析PDF: pip install pdfplumber[/]")
            return []

        file_meta = extract_metadata_from_filename(pdf_path.name)
        chunks = []

        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                page_chunks = self._parse_page(page, page_num, file_meta, pdf_path.name)
                chunks.extend(page_chunks)

        return chunks

    def _parse_page(
        self, page, page_num: int, file_meta: dict, filename: str
    ) -> list[Chunk]:
        """解析单页PDF"""
        chunks = []

        # 1. 提取表格
        tables = page.extract_tables()
        for table_idx, table in enumerate(tables):
            if table and len(table) > 1:
                table_chunk = self._process_table(
                    table, page_num, table_idx, file_meta, filename
                )
                if table_chunk:
                    chunks.append(table_chunk)

        # 2. 提取文本
        text = page.extract_text()
        if text:
            text_chunks = self._process_text(text, page_num, file_meta, filename)
            chunks.extend(text_chunks)

        return chunks

    def _process_table(
        self,
        table: list[list[str | None]],
        page_num: int,
        table_idx: int,
        file_meta: dict,
        filename: str,
    ) -> Chunk | None:
        """处理表格 - 转换为Markdown格式，作为独立完整单元"""
        # 清理表格数据
        cleaned = []
        for row in table:
            cleaned_row = [str(cell).strip() if cell else "" for cell in row]
            cleaned.append(cleaned_row)

        # 过滤完全空白的行
        cleaned = [row for row in cleaned if any(cell for cell in row)]
        if len(cleaned) < 2:
            return None

        # 转换为Markdown表格
        table_md = self._table_to_markdown(cleaned)

        # 提取表格标题（表头第一行）
        header = cleaned[0]
        caption = " | ".join(h for h in header if h)

        # 检测章节类型
        table_text = " ".join(" ".join(row) for row in cleaned)
        section_type = detect_section_type(table_text)
        is_fin = is_financial_table(table_text)

        # 生成表格式内容的自然语言描述（用于向量化）
        nl_description = self._table_to_natural_language(cleaned, caption)

        chunk_id = f"{filename}_p{page_num}_t{table_idx}"

        metadata = ChunkMetadata(
            source_file=filename,
            report_type=file_meta.get("report_type", "unknown"),
            report_year=file_meta.get("report_year", 0),
            report_date=file_meta.get("report_date", "unknown"),
            page_number=page_num,
            chunk_type="table",
            section_title=section_type,
            table_caption=caption[:200],
            is_financial_table=is_fin,
        )

        # 搜索文本包含表格Markdown + 自然语言描述
        search_text = f"[TABLE] {caption}\n{table_md}\n\n{nl_description}"

        return Chunk(
            id=chunk_id,
            content=table_md,
            metadata=metadata,
            search_text=search_text,
        )

    def _process_text(
        self, text: str, page_num: int, file_meta: dict, filename: str
    ) -> list[Chunk]:
        """处理文本 - 基于章节标题进行语义分块"""
        chunks = []

        # 按段落分割
        paragraphs = text.split("\n\n")

        # 合并短段落，以章节标题为分界
        current_section = "general"
        current_subsection = ""
        current_lines = []
        current_start_page = page_num

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # 检测是否为章节标题
            new_section = detect_section_type(para)
            if new_section != "general" and len(para) < 200:
                # 保存前一个块
                if current_lines:
                    chunk = self._create_text_chunk(
                        current_lines,
                        current_start_page,
                        current_section,
                        current_subsection,
                        file_meta,
                        filename,
                        len(chunks),
                    )
                    if chunk:
                        chunks.append(chunk)
                    current_lines = []

                current_section = new_section
                current_subsection = para[:100]
                current_start_page = page_num
                current_lines.append(para)
                continue

            # 检测是否为子标题（较短、大写字母较多或常见模式）
            if len(para) < 150 and (
                para.isupper()
                or re.match(r"^[A-Z][a-z].{0,80}$", para)
                or re.match(r"^(Consolidated|Key|Critical|Non-GAAP|GAAP)", para, re.I)
            ):
                current_subsection = para[:100]

            current_lines.append(para)

            # 当累积内容超过chunk_size时，创建块
            combined = " ".join(current_lines)
            if len(combined) > self.chunk_size:
                chunk = self._create_text_chunk(
                    current_lines,
                    current_start_page,
                    current_section,
                    current_subsection,
                    file_meta,
                    filename,
                    len(chunks),
                )
                if chunk:
                    chunks.append(chunk)
                current_lines = []

        # 保存最后一个块
        if current_lines:
            chunk = self._create_text_chunk(
                current_lines,
                current_start_page,
                current_section,
                current_subsection,
                file_meta,
                filename,
                len(chunks),
            )
            if chunk:
                chunks.append(chunk)

        return chunks

    def _create_text_chunk(
        self,
        lines: list[str],
        page_num: int,
        section: str,
        subsection: str,
        file_meta: dict,
        filename: str,
        idx: int,
    ) -> Chunk | None:
        """创建文本块"""
        content = "\n\n".join(lines)
        if len(content.strip()) < 50:  # 过滤太短的块
            return None

        chunk_id = f"{filename}_p{page_num}_s{idx}"

        metadata = ChunkMetadata(
            source_file=filename,
            report_type=file_meta.get("report_type", "unknown"),
            report_year=file_meta.get("report_year", 0),
            report_date=file_meta.get("report_date", "unknown"),
            page_number=page_num,
            chunk_type="section_text",
            section_title=section,
            subsection_title=subsection,
        )

        # 搜索文本增强：包含元数据上下文
        search_text = (
            f"[{file_meta.get('report_type')}] "
            f"[{file_meta.get('report_year')}] "
            f"[{file_meta.get('report_date')}] "
            f"[Section: {section}] "
            f"[{subsection}]\n"
            f"{content}"
        )

        return Chunk(
            id=chunk_id,
            content=content,
            metadata=metadata,
            search_text=search_text,
        )

    def _table_to_markdown(self, rows: list[list[str]]) -> str:
        """将表格转换为Markdown格式"""
        if not rows:
            return ""

        # 确保所有行有相同列数
        max_cols = max(len(row) for row in rows)
        padded_rows = [row + [""] * (max_cols - len(row)) for row in rows]

        # 计算每列最大宽度（限制最大宽度避免畸形表格）
        col_widths = []
        for i in range(max_cols):
            widths = [min(len(row[i]), 40) for row in padded_rows]
            col_widths.append(max(widths))

        lines = []
        # 表头
        header = padded_rows[0]
        lines.append("| " + " | ".join(h[:40].ljust(w) for h, w in zip(header, col_widths)) + " |")
        # 分隔线
        lines.append("|" + "|".join("-" * (w + 2) for w in col_widths) + "|")
        # 数据行
        for row in padded_rows[1:]:
            row_padded = [cell[:40].ljust(w) for cell, w in zip(row, col_widths)]
            lines.append("| " + " | ".join(row_padded) + " |")

        return "\n".join(lines)

    def _table_to_natural_language(self, rows: list[list[str]], caption: str) -> str:
        """将表格转换为自然语言描述（用于向量化检索）"""
        header = rows[0]
        descriptions = [f"This table shows: {caption}."]

        # 提取关键数值行
        for row in rows[1:]:
            numeric_count = sum(1 for cell in row if re.search(r"[\d,]+\.?\d*", cell))
            if numeric_count >= 2:
                parts = []
                for i, cell in enumerate(row):
                    if i < len(header) and cell:
                        parts.append(f"{header[i]}: {cell}")
                if parts:
                    descriptions.append("; ".join(parts))

        return ". ".join(descriptions[:5])


def parse_all_reports(report_dir: Path | None = None) -> list[Chunk]:
    """便捷函数：解析所有财报"""
    if report_dir is None:
        report_dir = PDF_DIR
    parser = SmartReportParser(report_dir=report_dir)
    return parser.parse_all()


if __name__ == "__main__":
    chunks = parse_all_reports()
    for c in chunks[:5]:
        print(f"\n{'='*60}")
        print(f"ID: {c.id}")
        print(f"Type: {c.metadata.chunk_type}")
        print(f"Section: {c.metadata.section_title}")
        print(f"Content (first 300 chars): {c.content[:300]}")
