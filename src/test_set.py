"""
高阶测试集 - 5+复杂问题及自动化评估
"""
import json
import time
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field

from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from .embedder import VectorStore
from .retriever import HybridRetriever
from .agent import FinancialQAAgent, create_agent

console = Console()

# =========== 测试问题定义 ===========

TEST_QUESTIONS = [
    {
        "id": "Q1",
        "question": "对比2021年至2023年，特斯拉在哪个季度的汽车毛利率最高？当时的宏观背景在管理层讨论中是如何描述的？",
        "category": "跨年趋势+文本关联",
        "difficulty": "高",
        "requires": ["多年份表格", "季度级数据", "管理层讨论文本"],
        "expected_elements": [
            "具体季度（如2022 Q1）",
            "汽车毛利率具体数值",
            "管理层讨论描述",
        ],
        "evaluation_criteria": [
            "准确定位到具体季度和毛利率数值",
            "提供了管理层讨论的相关描述",
            "覆盖了2021-2023的时间范围",
        ],
    },
    {
        "id": "Q2",
        "question": "计算2022年四个季度研发费用(R&D Expense)的总和，并与2021年全年研发费用对比，分析变化趋势。",
        "category": "数字计算+跨年对比",
        "difficulty": "高",
        "requires": ["各季度R&D费用数据", "汇总计算", "年度对比"],
        "expected_elements": [
            "2022年各季度R&D数值",
            "2022年全年R&D总和",
            "2021年全年R&D数值",
            "同比变化率",
            "趋势分析",
        ],
        "evaluation_criteria": [
            "计算了2022年四个季度R&D总和",
            "正确对比了2021年数据",
            "给出了变化趋势分析",
        ],
    },
    {
        "id": "Q3",
        "question": "比较2021年10-K和2023年10-K中关于'中国市场风险'（China Market Risk）的描述变化，特斯拉对中国市场的依赖程度有何变化？",
        "category": "跨文档文本对比",
        "difficulty": "中高",
        "requires": ["2021 10-K risk factors", "2023 10-K risk factors", "文本对比"],
        "expected_elements": [
            "2021年关于中国市场的描述要点",
            "2023年关于中国市场的描述要点",
            "变化对比分析",
            "依赖程度变化判断",
        ],
        "evaluation_criteria": [
            "引用了两份不同年份的10-K",
            "识别了描述的具体变化",
            "给出了依赖程度变化的分析",
        ],
    },
    {
        "id": "Q4",
        "question": "从2021年到2023年，特斯拉的自由现金流(Free Cash Flow)是如何在每个季度波动的？哪份文件首次提到了某个特定工厂（如Gigafactory Berlin或Texas）的产能瓶颈？",
        "category": "时间序列+隐含信息",
        "difficulty": "高",
        "requires": ["各季度FCF数据", "时序分析", "产能瓶颈提及"],
        "expected_elements": [
            "各季度FCF数值或趋势描述",
            "波动模式分析",
            "产能瓶颈首次提及的文件",
        ],
        "evaluation_criteria": [
            "描述了FCF的季度波动情况",
            "找到了产能瓶颈相关的文件",
            "正确关联了时间和文件",
        ],
    },
    {
        "id": "Q5",
        "question": "找到特斯拉汽车毛利率(Automotive Gross Margin)最低的季度，提取该季度'管理层讨论与分析'(MD&A)部分中解释利润率下降的关键句子，并说明该季度前后两个季度的毛利率变化。",
        "category": "表格定位+文本提取+上下文",
        "difficulty": "高",
        "requires": ["所有季度毛利率数据", "最低值定位", "MD&A文本提取", "前后季度对比"],
        "expected_elements": [
            "最低毛利率的季度和数值",
            "MD&A中的关键解释句子",
            "前后季度毛利率对比",
        ],
        "evaluation_criteria": [
            "准确定位了最低毛利率季度",
            "提供了MD&A中的解释文本",
            "给出了前后季度变化",
        ],
    },
    {
        "id": "Q6",
        "question": "2022年第三季度的汽车交付量(vehicle deliveries)与汽车销售收入(automotive revenue)之间的关系是怎样的？相比于2022年第二季度有何变化？",
        "category": "多指标关联+环比分析",
        "difficulty": "中高",
        "requires": ["交付量数据", "销售收入数据", "QoQ对比"],
        "expected_elements": [
            "Q3交付量和销售收入",
            "Q2交付量和销售收入",
            "环比变化分析",
            "量价关系分析",
        ],
        "evaluation_criteria": [
            "提供了Q2和Q3的具体数据",
            "正确分析了环比变化",
            "讨论了交付量与收入的关系",
        ],
    },
    {
        "id": "Q7",
        "question": "在2021-2023年期间，特斯拉的储能业务(Energy Generation and Storage)收入增长了多少？该业务在哪一年的10-K中首次被作为独立增长驱动因素进行重点讨论？",
        "category": "跨年趋势+文本首次提及",
        "difficulty": "中高",
        "requires": ["储能收入数据", "年度增长率计算", "10-K战略讨论"],
        "expected_elements": [
            "2021年储能收入",
            "2023年储能收入",
            "增长率",
            "首次重点讨论的年份",
        ],
        "evaluation_criteria": [
            "计算了储能业务收入增长",
            "定位了首次重点讨论的年份",
            "提供了相关文本证据",
        ],
    },
]


@dataclass
class TestResult:
    """单个测试结果"""
    question_id: str
    question: str
    category: str
    answer: str
    references: list[dict]
    passed_criteria: list[str]
    failed_criteria: list[str]
    status: str  # "成功" / "部分成功" / "失败"
    notes: str = ""
    debug_info: dict = field(default_factory=dict)


class TestSuite:
    """测试套件"""

    def __init__(self, agent: FinancialQAAgent):
        self.agent = agent
        self.results: list[TestResult] = []

    def run_all(self) -> list[TestResult]:
        """运行所有测试"""
        console.print("[bold]🧪 开始运行测试集[/]\n")

        for i, test in enumerate(TEST_QUESTIONS, 1):
            console.print(
                f"\n[bold yellow]测试 {i}/{len(TEST_QUESTIONS)}: {test['id']}[/]"
            )
            console.print(f"[dim]{test['question']}[/]")
            console.print(f"类别: {test['category']} | 难度: {test['difficulty']}")

            try:
                result = self.run_single_test(test)
                self.results.append(result)

                # 显示结果
                status_color = {
                    "成功": "green",
                    "部分成功": "yellow",
                    "失败": "red",
                }
                console.print(
                    f"状态: [{status_color.get(result.status, 'white')}]{result.status}[/]"
                )

            except Exception as e:
                console.print(f"[red]测试异常: {e}[/]")
                self.results.append(TestResult(
                    question_id=test["id"],
                    question=test["question"],
                    category=test["category"],
                    answer="",
                    references=[],
                    passed_criteria=[],
                    failed_criteria=test["evaluation_criteria"],
                    status="失败",
                    notes=f"系统异常: {str(e)}",
                ))

            time.sleep(1)  # API 速率限制

        return self.results

    def run_single_test(self, test: dict) -> TestResult:
        """运行单个测试"""
        # 执行查询
        raw_result = self.agent.answer(test["question"])

        answer = raw_result.get("answer", "")
        references = raw_result.get("references", [])
        debug_info = raw_result.get("debug_info", {})

        # 自动评估
        passed = []
        failed = []
        for criteria in test["evaluation_criteria"]:
            if self._evaluate_criteria(criteria, answer, references):
                passed.append(criteria)
            else:
                failed.append(criteria)

        # 判断状态
        pass_rate = len(passed) / len(test["evaluation_criteria"]) if test["evaluation_criteria"] else 0
        if pass_rate >= 0.8:
            status = "成功"
        elif pass_rate >= 0.4:
            status = "部分成功"
        else:
            status = "失败"

        return TestResult(
            question_id=test["id"],
            question=test["question"],
            category=test["category"],
            answer=answer,
            references=references,
            passed_criteria=passed,
            failed_criteria=failed,
            status=status,
            debug_info=debug_info,
        )

    def _evaluate_criteria(
        self, criteria: str, answer: str, references: list[dict]
    ) -> bool:
        """评估单个标准是否满足（基于启发式规则）"""
        answer_lower = answer.lower()

        if "具体季度" in criteria or "季度" in criteria:
            return bool(
                any(q in answer for q in ["Q1", "Q2", "Q3", "Q4"])
                or any(q.lower() in answer_lower for q in ["一季度", "二季度", "三季度", "四季度"])
            )

        if "具体数值" in criteria or "数值" in criteria:
            return bool(
                any(c.isdigit() for c in answer) and ("%" in answer or "亿" in answer or "million" in answer_lower or "billion" in answer_lower)
            )

        if "描述了" in criteria or "提供了" in criteria or "提取" in criteria or "关键句子" in criteria:
            return len(answer) > 100  # 是否有实质性描述

        if "计算" in criteria or "总和" in criteria:
            return any(word in answer_lower for word in ["sum", "总计", "总和", "合计", "="])

        if "对比" in criteria or "比较" in criteria or "变化" in criteria:
            return any(word in answer_lower for word in ["对比", "比较", "变化", "增加", "减少", "增长", "下降", "vs", "versus"])

        if "引用了" in criteria or "来源" in criteria:
            return len(references) >= 2

        if "分析" in criteria or "趋势" in criteria or "模式" in criteria:
            return len(answer) > 200

        if "首次" in criteria or "first" in criteria.lower():
            return any(word in answer_lower for word in ["首次", "first", "最初", "initial"])

        # 默认: 有足够长度且包含引用
        return len(answer) > 50 and len(references) > 0

    def print_summary(self):
        """打印测试摘要"""
        table = Table(title="测试结果摘要")
        table.add_column("ID", style="cyan")
        table.add_column("问题", style="white", max_width=50)
        table.add_column("类别", style="dim")
        table.add_column("状态", style="bold")
        table.add_column("通过/总标准")

        success = 0
        partial = 0
        failed = 0

        for r in self.results:
            status_style = {
                "成功": "green",
                "部分成功": "yellow",
                "失败": "red",
            }
            table.add_row(
                r.question_id,
                r.question[:40] + "...",
                r.category,
                f"[{status_style.get(r.status, 'white')}]{r.status}[/]",
                f"{len(r.passed_criteria)}/{len(r.passed_criteria) + len(r.failed_criteria)}",
            )

            if r.status == "成功":
                success += 1
            elif r.status == "部分成功":
                partial += 1
            else:
                failed += 1

        console.print(table)
        console.print(f"\n[bold]总计:[/] {success} 成功, {partial} 部分成功, {failed} 失败")

        return {
            "total": len(self.results),
            "success": success,
            "partial": partial,
            "failed": failed,
        }

    def generate_failure_analysis(self) -> str:
        """
        生成失败案例分析报告

        对每个失败或部分成功的案例进行深度剖析：
        - 失败表象
        - 溯源排查
        - 根本原因
        - 具体改进方案
        """
        failed_cases = [r for r in self.results if r.status in ("失败", "部分成功")]

        analysis_parts = [
            "# 失败案例深度剖析\n\n",
            f"生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n",
            f"共 {len(failed_cases)} 个需要分析的案例\n\n",
            "---\n\n",
        ]

        for i, case in enumerate(failed_cases, 1):
            analysis_parts.extend(self._analyze_single_case(i, case))

        return "".join(analysis_parts)

    def _analyze_single_case(self, index: int, case: TestResult) -> list[str]:
        """分析单个失败案例"""
        parts = [
            f"## 案例 {index}: {case.question_id}\n\n",
            f"**问题**: {case.question}\n\n",
            f"**类别**: {case.category}\n\n",
            f"**状态**: {case.status}\n\n",
        ]

        # 系统回答
        answer_preview = case.answer[:500] if case.answer else "(无回答)"
        parts.append(f"**系统回答（前500字）**:\n> {answer_preview}\n\n")

        # 1. 失败表象
        parts.append("### 1. 失败表象\n\n")
        if case.status == "失败":
            parts.append("系统未能提供满足评估标准的完整回答。")
        else:
            parts.append("系统提供了部分正确的信息，但存在遗漏或错误。")

        parts.append("\n\n**未满足的标准**:\n")
        for fc in case.failed_criteria:
            parts.append(f"- ❌ {fc}\n")
        parts.append("\n**已满足的标准**:\n")
        for pc in case.passed_criteria:
            parts.append(f"- ✅ {pc}\n")

        parts.append("\n")

        # 2. 溯源排查
        parts.append("### 2. 溯源排查\n\n")

        # 分析检索结果
        ref_count = len(case.references) if case.references else 0
        table_refs = sum(
            1 for r in (case.references or [])
            if r.get("chunk_type") == "table"
        )
        years_covered = set(
            r.get("year", 0) for r in (case.references or [])
        )

        debug = case.debug_info or {}
        sub_questions = debug.get("sub_questions", [])
        gaps = debug.get("gaps", [])
        initial_count = debug.get("initial_results_count", 0)
        supp_count = debug.get("supplementary_results_count", 0)

        parts.append(f"- 检索结果总数: {ref_count}\n")
        parts.append(f"- 其中表格块: {table_refs}\n")
        parts.append(f"- 覆盖年份: {sorted(years_covered)}\n")
        parts.append(f"- 初始检索结果: {initial_count}\n")
        parts.append(f"- 补充检索结果: {supp_count}\n")
        parts.append(f"- 子问题分解: {sub_questions}\n")
        parts.append(f"- 信息缺口: {gaps}\n\n")

        # 推断可能的原因
        possible_causes = self._diagnose_causes(case, ref_count, table_refs, years_covered)

        parts.append("**可能原因**:\n\n")
        for cause in possible_causes:
            parts.append(f"- {cause}\n")

        parts.append("\n")

        # 3. 根本原因
        parts.append("### 3. 根本原因\n\n")
        root_cause = self._identify_root_cause(case, possible_causes)
        parts.append(f"{root_cause}\n\n")

        # 4. 改进方案
        parts.append("### 4. 具体改进方案\n\n")
        improvements = self._propose_improvements(case, root_cause)
        for imp in improvements:
            parts.append(f"- **{imp['title']}**: {imp['description']}\n")

        parts.append("\n---\n\n")
        return parts

    def _diagnose_causes(
        self,
        case: TestResult,
        ref_count: int,
        table_refs: int,
        years_covered: set,
    ) -> list[str]:
        """诊断失败的可能原因"""
        causes = []

        if ref_count < 3:
            causes.append("🔍 **检索阶段遗漏**: 检索返回结果过少，未能覆盖问题所需的关键信息")

        if table_refs == 0:
            causes.append("📊 **表格数据缺失**: 未检索到包含财务数据的表格，无法回答需要数字的问题")

        question = case.question

        # 检测跨年需求
        if any(word in question for word in ["2021", "2022", "2023", "2024", "年"]):
            if len(years_covered) < 2:
                causes.append("📅 **跨年数据不足**: 检索结果未能覆盖多个年份，无法进行跨年对比")

        # 检测是否回答为空或过短
        if len(case.answer) < 100:
            causes.append("🤖 **生成阶段失败**: LLM未能从检索结果中生成有意义的回答")

        # 检测引用问题
        if case.answer and any(
            word in case.answer for word in ["not found", "无法找到", "没有找到", "not available"]
        ):
            causes.append("❓ **信息确认失败**: 系统无法从检索结果中找到相关信息")

        if not causes:
            causes.append("⚠️ **综合原因**: 多个阶段均存在问题，需要系统性排查")

        return causes

    def _identify_root_cause(self, case: TestResult, causes: list[str]) -> str:
        """识别根本原因"""
        # 基于模式识别最常见的根本原因
        if not causes:
            return "无法确定根本原因"

        if "检索阶段遗漏" in causes[0]:
            return (
                "**根因: 分块策略导致关键信息丢失或无法定位。** "
                "当问题涉及跨文档、跨年份的复杂查询时，单一的向量检索+BM25无法有效定位"
                "所有相关的信息片段。特别是当表格数据和文本描述分布在不同的文档块中时，"
                "系统缺乏将它们关联起来的能力。"
            )
        elif "表格数据缺失" in causes[0]:
            return (
                "**根因: PDF表格解析不完整或表格索引不足。** "
                "表格数据未能被完整提取或正确索引，导致数值查询失效。"
            )
        elif "跨年数据不足" in causes[0]:
            return (
                "**根因: 跨文档检索策略不够精准。** "
                "系统需要更智能的跨年检索策略，能够同时定位多个年份的对应数据。"
            )
        else:
            return (
                "**根因: 多步推理能力不足。** "
                "复杂问题需要先定位文档范围、再提取数据、最后进行对比或计算。"
                "当前流水线的线性检索-生成模式无法很好处理这种多步依赖关系。"
            )

    def _propose_improvements(self, case: TestResult, root_cause: str) -> list[dict]:
        """提出改进方案"""
        improvements = []

        if "分块策略" in root_cause:
            improvements.append({
                "title": "引入基于文档结构的层级索引",
                "description": "为每个文档构建章节树，允许先定位到正确的章节（如'流动性'、'汽车毛利率'），再在该章节范围内精确检索。使用LangChain的ParentDocumentRetriever实现层级检索。",
            })
            improvements.append({
                "title": "表格与文本关联索引",
                "description": "为表格创建独立索引的同时，记录表格所在页面的文本块ID。检索时可以同时返回表格和相关讨论文本。在元数据中添加时间戳（报告日期、季度）便于按时间过滤。",
            })

        if "表格" in root_cause:
            improvements.append({
                "title": "增强表格解析和描述生成",
                "description": "使用LLM为每个表格生成详细的自然语言描述（包含所有关键数值），使向量检索能更好地匹配数值查询。同时为表格列名和行标签建立倒排索引。",
            })
            improvements.append({
                "title": "建立表格数值索引",
                "description": "将表格中的关键数值（如毛利率、收入）提取为结构化JSON，存入独立的数值数据库（如SQLite），支持精确的数值查询和排序。",
            })

        if "跨文档" in root_cause or "跨年" in root_cause:
            improvements.append({
                "title": "设计Agent流程：先定位文档再提取数据",
                "description": "使用LangGraph构建多步Agent：第一步确定相关文档范围（如'所有2022年的10-Q'），第二步在限定范围内提取数据，第三步执行计算或对比。",
            })

        # 通用改进
        improvements.append({
            "title": "引入查询重写和扩展",
            "description": "使用LLM对用户查询进行重写和扩展：识别同义词（如'营收'='收入'='Revenue'）、添加年份变体（'2022 Q3' → 'Q3 2022', 'three months ended September 30, 2022'）。",
        })

        improvements.append({
            "title": "增强答案验证机制",
            "description": "生成答案后，使用独立的验证步骤：检查答案中的数字是否与检索到的表格数据一致，引用的来源是否存在且正确。如发现不一致，触发修正流程。",
        })

        return improvements


def run_test_suite():
    """运行测试套件（CLI入口）"""
    console.print("[bold]初始化系统...[/]")

    try:
        vector_store = VectorStore()
        retriever = HybridRetriever(vector_store)
        agent = create_agent(retriever)
    except Exception as e:
        console.print(f"[red]系统初始化失败: {e}[/]")
        console.print("[yellow]请先运行 pipeline 命令完成数据处理[/]")
        return

    suite = TestSuite(agent)
    results = suite.run_all()
    suite.print_summary()

    # 生成失败分析
    failure_analysis = suite.generate_failure_analysis()
    analysis_path = Path(__file__).parent.parent / "FAILURE_ANALYSIS.md"
    with open(analysis_path, "w", encoding="utf-8") as f:
        f.write(failure_analysis)
    console.print(f"\n[green]失败案例分析已保存到: {analysis_path}[/]")


if __name__ == "__main__":
    run_test_suite()
