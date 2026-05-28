"""
Agent 回答质量测试

验证 Agent 最终输出的质量：
- 是否非空、有一定长度
- 是否包含来源引用
- 是否能在异常时优雅降级
"""

import pytest

pytestmark = [pytest.mark.quality, pytest.mark.slow]


class TestResultQuality:
    """结果基本质量"""

    @pytest.mark.asyncio
    async def test_result_is_non_empty_and_reasonable_length(
        self, agent_run, capture, db_queries
    ):
        """结果应非空且长度合理（至少 20 字符）"""
        query = db_queries[0]["query"]
        result = await agent_run(query)

        assert result, "结果不应为空"
        assert len(result) >= 20, (
            f"结果过短 ({len(result)} 字符): {result[:200]}"
        )

    @pytest.mark.asyncio
    async def test_result_contains_source_references(self, agent_run, capture, queries):
        """回答应包含来源引用或证据标记"""
        query = queries["smoke"][1]["query"]
        result = await agent_run(query)

        # 检查是否有来源标记
        source_patterns = [
            "来源", "参考", "引用",
            "根据", "依据", "按照",
            "【", "】",
            "http", "www.",
            "注册证", "指导原则",
        ]
        has_source = any(pattern in result for pattern in source_patterns)
        assert has_source, (
            f"期望回答包含来源或引用标记\n"
            f"结果预览: {result[:300]}"
        )

    @pytest.mark.asyncio
    async def test_result_does_not_contain_error_markers(self, agent_run, capture, queries):
        """结果中不应包含未处理的错误标记"""
        query = queries["smoke"][1]["query"]
        result = await agent_run(query)

        error_markers = [
            "[MAIN_AGENT_ERROR]",
            "Traceback",
            "Exception:",
        ]
        for marker in error_markers:
            assert marker not in result, (
                f"结果中包含错误标记 '{marker}': {result[:300]}"
            )


class TestMultiTurnQuality:
    """多轮对话质量"""

    @pytest.mark.asyncio
    async def test_agent_has_no_errors_on_simple_qa(
        self, agent_run, capture, queries
    ):
        """简单问答不应产生任何错误事件"""
        query = queries["smoke"][0]["query"]
        result = await agent_run(query)

        assert result, "结果不应为空"
        assert not capture.has_errors(), (
            f"简单问答不应报错\n{capture.summary()}"
        )


class TestDegradation:
    """降级场景测试"""

    @pytest.mark.asyncio
    async def test_agent_produces_result_even_with_partial_failures(
        self, agent_run, capture
    ):
        """即使部分工具不可用，Agent 应给出合理降级回答"""
        # 一个同时需要 DB + 搜索的查询
        query = "查询某类产品的注册情况，同时搜索最新的政策变化"
        result = await agent_run(query)

        assert result, "即使部分工具失败，Agent 不应返回空结果"
        # 不应是纯错误信息
        assert len(result) > 10, f"降级回答过短: {result}"


class TestEventIntegrity:
    """监控事件完整性"""

    @pytest.mark.asyncio
    async def test_task_result_event_emitted(self, agent_run, capture, queries):
        """任务完成后应发送 task_result 事件"""
        query = queries["smoke"][0]["query"]
        await agent_run(query)

        assert len(capture.task_results()) >= 1, (
            f"期望至少一次 task_result 事件\n{capture.summary()}"
        )

    @pytest.mark.asyncio
    async def test_session_created_event_emitted(self, agent_run, capture, queries):
        """Agent 启动时应发送 session_created 事件"""
        query = queries["smoke"][0]["query"]
        await agent_run(query)

        session_events = [
            e for e in capture.events if e["event"] == "session_created"
        ]
        assert len(session_events) >= 1, (
            f"期望 session_created 事件\n{capture.summary()}"
        )
