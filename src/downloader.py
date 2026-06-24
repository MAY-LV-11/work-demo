"""
SEC EDGAR财报下载器
从SEC EDGAR下载特斯拉10-K年报和10-Q季报（iXBRL .htm格式）
"""
import requests
import time
import re
from pathlib import Path
from typing import Optional
from bs4 import BeautifulSoup
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn

from .config import PDF_DIR, TESLA_CIK, REPORT_YEARS, REPORT_TYPES

console = Console()

# SEC EDGAR API headers
HEADERS = {
    "User-Agent": "Tesla Financial Research Bot (contact@example.com)",
    "Accept": "application/json, text/html",
}


class SECDownloader:
    """SEC EDGAR财报下载器 - 下载iXBRL格式(.htm)财报文件"""

    def __init__(self, cik: str = TESLA_CIK, output_dir: Path = PDF_DIR):
        self.cik = cik
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _get_submissions(self) -> dict:
        """获取公司提交的所有文件列表"""
        url = f"https://data.sec.gov/submissions/CIK{self.cik}.json"
        resp = requests.get(url, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        return resp.json()

    def _get_company_facts(self) -> dict:
        """获取公司财务事实数据"""
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{self.cik}.json"
        resp = requests.get(url, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        return resp.json()

    def find_filings(
        self, report_type: str, years: list[int] | None = None
    ) -> list[dict]:
        """
        查找特定类型的财报文件

        Args:
            report_type: 报告类型 ("10-K" or "10-Q")
            years: 年份列表，默认使用配置中的年份

        Returns:
            包含accessionNumber, filingDate, reportDate, primaryDocument等信息的列表
        """
        if years is None:
            years = REPORT_YEARS

        submissions = self._get_submissions()
        filings = submissions.get("filings", {}).get("recent", {})
        results = []

        form_list = filings.get("form", [])
        date_list = filings.get("filingDate", [])
        acc_list = filings.get("accessionNumber", [])
        primary_doc_list = filings.get("primaryDocument", [])
        report_date_list = filings.get("reportDate", [])

        for i, form in enumerate(form_list):
            if form != report_type:
                continue

            filing_date = date_list[i]
            filing_year = int(filing_date[:4])

            if filing_year not in years:
                continue

            results.append({
                "form": form,
                "filingDate": filing_date,
                "reportDate": report_date_list[i] if i < len(report_date_list) else "",
                "accessionNumber": acc_list[i],
                "primaryDocument": primary_doc_list[i],
                "url": f"https://www.sec.gov/Archives/edgar/data/{self.cik.lstrip('0')}/{acc_list[i].replace('-', '')}/{primary_doc_list[i]}",
            })

        # 去重：按报告日期去重，保留最新的申报
        seen_dates = set()
        unique_results = []
        for r in sorted(results, key=lambda x: x["filingDate"], reverse=True):
            report_month = r["reportDate"][:7] if r["reportDate"] else r["filingDate"][:7]
            if report_month not in seen_dates:
                seen_dates.add(report_month)
                unique_results.append(r)

        return sorted(unique_results, key=lambda x: x["reportDate"])

    def download_filing(self, filing: dict) -> Optional[Path]:
        """
        下载单个财报文件（iXBRL .htm格式）

        Args:
            filing: find_filings返回的filing字典

        Returns:
            下载文件的路径，失败返回None
        """
        report_date = filing["reportDate"] or filing["filingDate"]
        form = filing["form"]
        # 文件名: 10-K_2024_2024-12-31.htm
        filename = f"{form}_{report_date[:4]}_{report_date}.htm"
        filepath = self.output_dir / filename

        if filepath.exists():
            console.print(f"[yellow]已存在:[/] {filename}")
            return filepath

        url = filing["url"]
        console.print(f"[cyan]下载:[/] {filename}")

        try:
            resp = requests.get(url, headers=HEADERS, timeout=120)
            resp.raise_for_status()

            # 验证下载内容是有效的iXBRL/HTML文件
            content_start = resp.text[:100].strip()
            is_valid = (
                content_start.startswith("<?xml")
                or content_start.startswith("<html")
                or content_start.startswith("<!DOCTYPE")
            )
            if not is_valid:
                console.print(
                    f"[red]  错误:[/] 下载的不是有效的HTML/XML文件 "
                    f"(开头: {content_start[:80]!r})"
                )
                return None

            # 保存为UTF-8
            filepath.write_text(resp.text, encoding="utf-8")
            file_size_kb = len(resp.text.encode("utf-8")) / 1024
            console.print(f"[green]完成:[/] {filename} ({file_size_kb:.0f} KB)")
            time.sleep(0.2)  # SEC速率限制
            return filepath

        except Exception as e:
            console.print(f"[red]下载失败:[/] {filename} - {e}")
            return None

    def download_all(self, report_types: list[str] | None = None) -> list[Path]:
        """
        下载所有配置的财报

        Args:
            report_types: 报告类型列表，默认["10-K", "10-Q"]

        Returns:
            成功下载的文件路径列表
        """
        if report_types is None:
            report_types = REPORT_TYPES

        all_filings = []
        for rt in report_types:
            filings = self.find_filings(rt)
            all_filings.extend(filings)
            console.print(
                f"[bold]找到 {len(filings)} 份 {rt} 报告[/]"
            )

        console.print(f"\n[bold]共需下载 {len(all_filings)} 份报告[/]\n")

        downloaded = []
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            console=console,
        ) as progress:
            task = progress.add_task("下载中...", total=len(all_filings))

            for filing in all_filings:
                result = self.download_filing(filing)
                if result:
                    downloaded.append(result)
                progress.advance(task)

        console.print(f"\n[bold green]成功下载 {len(downloaded)}/{len(all_filings)} 份报告[/]")
        return downloaded


def download_tesla_reports():
    """便捷函数：下载特斯拉财报"""
    downloader = SECDownloader()
    return downloader.download_all()


if __name__ == "__main__":
    download_tesla_reports()
