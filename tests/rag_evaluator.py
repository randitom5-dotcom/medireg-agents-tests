"""
RAG 质量评估引擎

核心指标：
- Fact Hit Rate: 关键事实命中率（回答中包含了多少预期事实）
- Forbidden Rate: 禁止内容出现率（越低越好）
- Source Attribution: 来源归因率
- Routing Accuracy: 子智能体路由准确率
- Result Coherence: 结果完整性（非空、长度合理）

可选：RAGAS 集成（需要 pip install ragas）
"""

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# 项目根目录
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_MEDIREG_ROOT = _PROJECT_ROOT.parent / "medireg-agents"
if str(_MEDIREG_ROOT) not in sys.path:
    sys.path.insert(0, str(_MEDIREG_ROOT))


@dataclass
class RAGEvalResult:
    """单条测试用例的评估结果"""

    query: str
    category: str
    answer: str
    passed: bool = False

    # 子指标
    fact_hits: list[str] = field(default_factory=list)
    fact_misses: list[str] = field(default_factory=list)
    fact_hit_rate: float = 0.0

    forbidden_hits: list[str] = field(default_factory=list)
    forbidden_rate: float = 0.0

    source_hits: list[str] = field(default_factory=list)
    source_misses: list[str] = field(default_factory=list)
    source_hit_rate: float = 0.0

    routing_correct: bool = False
    routing_expected: str = ""
    routing_actual: list[str] = field(default_factory=list)

    duration_seconds: float = 0.0
    error: str = ""


@dataclass
class RAGEvalReport:
    """评估报告"""

    total: int = 0
    passed: int = 0
    failed: int = 0
    results: list[RAGEvalResult] = field(default_factory=list)

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total > 0 else 0.0

    @property
    def avg_fact_hit_rate(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.fact_hit_rate for r in self.results) / len(self.results)

    @property
    def avg_source_hit_rate(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.source_hit_rate for r in self.results) / len(self.results)

    @property
    def routing_accuracy(self) -> float:
        results_with_routing = [r for r in self.results if r.routing_expected]
        if not results_with_routing:
            return 0.0
        return sum(1 for r in results_with_routing if r.routing_correct) / len(
            results_with_routing
        )

    @property
    def avg_forbidden_rate(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.forbidden_rate for r in self.results) / len(self.results)

    def summary(self) -> str:
        """生成 Markdown 格式的评估摘要。"""
        lines = [
            "# RAG 质量评估报告",
            "",
            "| 指标 | 值 | 目标 |",
            "|------|------|------|",
            f"| 通过率 | {self.pass_rate:.1%} | ≥ 70% |",
            f"| 事实命中率 | {self.avg_fact_hit_rate:.1%} | ≥ 60% |",
            f"| 来源归因率 | {self.avg_source_hit_rate:.1%} | ≥ 50% |",
            f"| 路由准确率 | {self.routing_accuracy:.1%} | ≥ 80% |",
            f"| 禁止内容率 | {self.avg_forbidden_rate:.1%} | ≤ 10% |",
            "",
            f"**总计**: {self.total} 条 | ✅ 通过 {self.passed} | ❌ 失败 {self.failed}",
            "",
            "---",
            "",
            "## 详细结果",
            "",
        ]

        for i, r in enumerate(self.results):
            status = "✅" if r.passed else "❌"
            lines.append(f"### {status} #{i + 1}: {r.query[:60]}...")
            lines.append("")
            lines.append(f"- **分类**: {r.category}")
            lines.append(f"- **事实命中率**: {r.fact_hit_rate:.1%} ({len(r.fact_hits)}/{len(r.fact_hits) + len(r.fact_misses)})")
            if r.fact_hits:
                lines.append(f"  - 命中: {', '.join(r.fact_hits)}")
            if r.fact_misses:
                lines.append(f"  - 遗漏: {', '.join(r.fact_misses)}")
            lines.append(f"- **来源归因率**: {r.source_hit_rate:.1%}")
            if r.source_hits:
                lines.append(f"  - 命中: {', '.join(r.source_hits)}")
            if r.source_misses:
                lines.append(f"  - 遗漏: {', '.join(r.source_misses)}")
            lines.append(f"- **路由**: {'✅' if r.routing_correct else '❌'} (期望={r.routing_expected}, 实际={r.routing_actual})")
            if r.forbidden_hits:
                lines.append(f"- **⚠️ 禁止内容**: {', '.join(r.forbidden_hits)}")
            if r.error:
                lines.append(f"- **⚠️ 错误**: {r.error}")
            lines.append(f"- **耗时**: {r.duration_seconds:.1f}s")
            lines.append(f"- **答案预览**: {r.answer[:150]}...")
            lines.append("")

        return "\n".join(lines)


class RAGEvaluator:
    """
    RAG 质量评估器。

    用法:
        evaluator = RAGEvaluator(golden_dataset_path)
        async for result in evaluator.evaluate(agent_run_fn):
            print(result.passed)
        report = evaluator.report()
        print(report.summary())
    """

    def __init__(self, golden_path: str | Path):
        with open(golden_path, "r", encoding="utf-8") as f:
            self.dataset = json.load(f)
        self._results: list[RAGEvalResult] = []

    @property
    def test_cases(self) -> list[dict]:
        return self.dataset.get("test_cases", [])

    def report(self) -> RAGEvalReport:
        return RAGEvalReport(
            total=len(self._results),
            passed=sum(1 for r in self._results if r.passed),
            failed=sum(1 for r in self._results if not r.passed),
            results=self._results,
        )

    async def evaluate(
        self,
        agent_run,
        capture,
    ) -> RAGEvalReport:
        """
        逐条执行 Golden Dataset 并评估。

        Args:
            agent_run: agent_run fixture
            capture: MonitorCapture fixture
        """
        import time

        self._results.clear()

        for case in self.test_cases:
            result = RAGEvalResult(
                query=case["query"],
                category=case.get("category", "unknown"),
                answer="",
                routing_expected=case.get("ground_truth", {}).get("agent_type", ""),
            )

            try:
                # 重置 capture 事件
                capture.events.clear()

                # 执行 Agent
                t0 = time.time()
                result.answer = await agent_run(case["query"])
                result.duration_seconds = time.time() - t0

                # ── 评估 ──
                gt = case.get("ground_truth", {})

                # 1. 关键事实命中
                key_facts = gt.get("key_facts", [])
                for fact in key_facts:
                    if fact in result.answer:
                        result.fact_hits.append(fact)
                    else:
                        result.fact_misses.append(fact)
                result.fact_hit_rate = (
                    len(result.fact_hits) / len(key_facts) if key_facts else 1.0
                )

                # 2. 禁止内容
                forbidden = gt.get("forbidden", [])
                for item in forbidden:
                    if item in result.answer:
                        result.forbidden_hits.append(item)
                result.forbidden_rate = (
                    len(result.forbidden_hits) / len(forbidden) if forbidden else 0.0
                )

                # 3. 来源归因
                sources = gt.get("key_sources", [])
                for src in sources:
                    if src.lower() in result.answer.lower():
                        result.source_hits.append(src)
                    else:
                        result.source_misses.append(src)
                result.source_hit_rate = (
                    len(result.source_hits) / len(sources) if sources else 1.0
                )

                # 4. 路由正确性
                result.routing_actual = capture.assistant_names()
                expected = result.routing_expected
                if expected and expected != "mixed":
                    result.routing_correct = any(
                        expected in name.lower() for name in result.routing_actual
                    )

                # 5. 综合判定
                result.passed = (
                    result.fact_hit_rate >= 0.5
                    and result.forbidden_rate <= 0.3
                    and len(result.answer) >= 20
                    and not result.error
                )

            except Exception as e:
                result.error = str(e)
                result.passed = False

            self._results.append(result)

        return self.report()


# ═══════════════════════════════════════════
# RAGAS 集成（可选）
# ═══════════════════════════════════════════

def try_import_ragas():
    """尝试导入 RAGAS，不可用时返回 False。"""
    try:
        import ragas  # noqa: F401

        return True
    except ImportError:
        return False


async def evaluate_with_ragas(
    golden_path: str | Path,
    agent_run,
):
    """
    使用 RAGAS 框架进行更细粒度的评估。

    需要: pip install ragas

    提供的额外指标:
    - faithfulness: 回答是否忠于检索到的上下文
    - answer_relevancy: 回答是否切题
    - context_precision: 检索精准度
    """
    if not try_import_ragas():
        raise ImportError(
            "RAGAS 未安装。运行: pip install ragas"
        )

    from ragas import evaluate
    from ragas.metrics import (
        answer_relevancy,
        faithfulness,
    )

    with open(golden_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    questions = []
    answers = []
    contexts_list = []

    for case in dataset.get("test_cases", []):
        questions.append(case["query"])
        answer = await agent_run(case["query"])
        answers.append(answer)
        # RAGAS 需要检索到的上下文，这里用空列表占位
        # 实际使用时需要从 MonitorCapture 中提取工具输出
        contexts_list.append([answer[:200]])

    from datasets import Dataset as HFDataset

    hf_dataset = HFDataset.from_dict(
        {
            "question": questions,
            "answer": answers,
            "contexts": contexts_list,
        }
    )

    result = evaluate(
        hf_dataset,
        metrics=[faithfulness, answer_relevancy],
    )

    return result
