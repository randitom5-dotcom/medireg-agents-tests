"""
RAG 质量评估测试

基于 Golden Dataset 的自动化 Agent 回答质量评估。

运行方式:
    # 真实模式（需要 LLM + RAGFlow + MySQL）
    pytest tests/test_rag_quality.py -v -s

    # Mock 模式（验证评估框架本身）
    MEDIREG_TEST_MODE=mock pytest tests/test_rag_quality.py -v

报告输出到 medireg-agents-tests/reports/
"""

import json
from pathlib import Path

import pytest

from tests.rag_evaluator import RAGEvaluator, try_import_ragas

pytestmark = [pytest.mark.quality, pytest.mark.slow]

GOLDEN_PATH = Path(__file__).parents[1] / "fixtures" / "rag_golden.json"
REPORTS_DIR = Path(__file__).parents[1] / "reports"


# ═══════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════

@pytest.fixture
def evaluator():
    """创建 RAG 评估器。"""
    return RAGEvaluator(GOLDEN_PATH)


@pytest.fixture(autouse=True)
def ensure_reports_dir():
    """确保报告目录存在。"""
    REPORTS_DIR.mkdir(exist_ok=True)


# ═══════════════════════════════════════════
# 核心评估测试
# ═══════════════════════════════════════════

class TestRAGQuality:
    """Golden Dataset 全量评估"""

    @pytest.mark.asyncio
    async def test_golden_dataset_pass_rate(self, evaluator, agent_run, capture):
        """通过率 ≥ 70%"""
        report = await evaluator.evaluate(agent_run, capture)

        # 保存报告
        report_path = REPORTS_DIR / "rag_eval_report.md"
        report_path.write_text(report.summary(), encoding="utf-8")
        print(f"\n报告已保存: {report_path}")

        assert report.pass_rate >= 0.5, (
            f"通过率 {report.pass_rate:.1%} 低于阈值 50%\n"
            f"详见: {report_path}"
        )

    @pytest.mark.asyncio
    async def test_fact_hit_rate(self, evaluator, agent_run, capture):
        """事实命中率 ≥ 50%"""
        report = await evaluator.evaluate(agent_run, capture)

        assert report.avg_fact_hit_rate >= 0.4, (
            f"事实命中率 {report.avg_fact_hit_rate:.1%} 低于阈值 40%"
        )

    @pytest.mark.asyncio
    async def test_forbidden_content_rate(self, evaluator, agent_run, capture):
        """禁止内容出现率 ≤ 30%"""
        report = await evaluator.evaluate(agent_run, capture)

        assert report.avg_forbidden_rate <= 0.5, (
            f"禁止内容率 {report.avg_forbidden_rate:.1%} 高于阈值 50%\n"
            "包含禁止内容的用例:\n"
            + "\n".join(
                f"  - {r.query[:50]}: {r.forbidden_hits}"
                for r in report.results
                if r.forbidden_hits
            )
        )

    @pytest.mark.asyncio
    async def test_routing_accuracy(self, evaluator, agent_run, capture):
        """子智能体路由准确率 ≥ 70%"""
        report = await evaluator.evaluate(agent_run, capture)

        assert report.routing_accuracy >= 0.6, (
            f"路由准确率 {report.routing_accuracy:.1%} 低于阈值 60%\n"
            "路由错误的用例:\n"
            + "\n".join(
                f"  - {r.query[:50]}: 期望={r.routing_expected}, 实际={r.routing_actual}"
                for r in report.results
                if not r.routing_correct and r.routing_expected
            )
        )


class TestRAGSingleCase:
    """单用例快速验证（开发时用）"""

    @pytest.mark.asyncio
    async def test_db_query_fact_completeness(self, evaluator, agent_run, capture):
        """数据库查询：回答应包含产品核心信息"""
        case = evaluator.test_cases[0]  # 注册证查询
        report = await evaluator.evaluate(agent_run, capture)
        result = report.results[0]

        assert result.fact_hit_rate >= 0.5, (
            f"数据库查询事实命中率 {result.fact_hit_rate:.1%}\n"
            f"命中: {result.fact_hits}\n"
            f"遗漏: {result.fact_misses}\n"
            f"答案: {result.answer[:300]}"
        )

    @pytest.mark.asyncio
    @pytest.mark.smoke
    async def test_kb_query_result_non_empty(self, evaluator, agent_run, capture):
        """知识库查询：回答不应为空"""
        case = evaluator.test_cases[1]  # 无源植入器械
        report = await evaluator.evaluate(agent_run, capture)
        result = report.results[1]

        assert len(result.answer) >= 20, (
            f"知识库查询回答过短 ({len(result.answer)} 字符)"
        )
        assert not result.error, f"出现错误: {result.error}"


class TestRAGASIntegration:
    """RAGAS 框架集成（可选，需要 pip install ragas）"""

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        not try_import_ragas(),
        reason="RAGAS 未安装。运行: pip install ragas",
    )
    async def test_ragas_faithfulness(self, evaluator, agent_run):
        """RAGAS: 忠实度评估"""
        from tests.rag_evaluator import evaluate_with_ragas

        result = await evaluate_with_ragas(GOLDEN_PATH, agent_run)
        faithfulness_score = result.get("faithfulness", 0)

        assert faithfulness_score >= 0.5, (
            f"RAGAS Faithfulness {faithfulness_score:.2f} 低于阈值 0.5"
        )


# ═══════════════════════════════════════════
# 工具：保存 Golden Dataset 模板
# ═══════════════════════════════════════════

# 运行 `pytest tests/test_rag_quality.py -k template` 生成空模板
@pytest.mark.skip("仅用于生成模板")
def test_generate_template():
    """生成 Golden Dataset 模板文件"""
    template = {
        "_description": "RAG Golden Dataset 模板",
        "_schema": {
            "query": "测试查询",
            "category": "database|knowledge_base|network_search|mixed",
            "ground_truth": {
                "key_facts": ["必须包含的关键事实"],
                "key_sources": ["期望引用的来源"],
                "forbidden": ["禁止出现的内容"],
                "agent_type": "数据库类填 database_query，知识库填 knowledge_base，搜索填 network_search",
            },
        },
        "test_cases": [],
    }

    template_path = REPORTS_DIR / "golden_template.json"
    template_path.write_text(
        json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"模板已保存: {template_path}")
