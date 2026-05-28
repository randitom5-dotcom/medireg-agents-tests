"""
Mock 模式验证测试

这些测试验证 mock 基础设施本身是否正确工作。
在 mock 模式下，它们测试关键字路由、事件生成和 MonitorCapture 集成。
"""

import os

import pytest

pytestmark = [pytest.mark.smoke]


class TestMockModeDetection:
    """验证 mock 模式开关"""

    def test_mock_mode_enabled(self):
        """当前应为 mock 模式"""
        from tests.mock_agent import is_mock_mode

        assert is_mock_mode(), (
            "此测试应该在 MEDIREG_TEST_MODE=mock 下运行"
        )


class TestMockRouting:
    """验证关键字路由逻辑"""

    @pytest.mark.asyncio
    async def test_db_query_routes_correctly(self, agent_run, capture):
        """「注册证」关键字 → database_query"""
        result = await agent_run("查询注册证编号为国械注准20240001的产品信息")

        assert len(capture.assistant_calls()) > 0, "应触发子智能体调用"
        assert "database_query" in capture.assistant_names(), (
            f"路由错误，期望 database_query，实际: {capture.assistant_names()}"
        )
        assert "数据库表名" in capture.tool_names()[0], (
            f"工具错误，期望数据库工具，实际: {capture.tool_names()}"
        )
        assert "[Mock]" in result

    @pytest.mark.asyncio
    async def test_kb_query_routes_correctly(self, agent_run, capture):
        """「指导原则」关键字 → knowledge_base"""
        result = await agent_run("根据指导原则，列出了无源植入器械的要求")

        assert "knowledge_base" in capture.assistant_names(), (
            f"路由错误: {capture.assistant_names()}"
        )
        assert any("ragflow" in t.lower() for t in capture.tool_names()), (
            f"期望 RAGFlow 工具: {capture.tool_names()}"
        )
        assert "[Mock]" in result

    @pytest.mark.asyncio
    async def test_search_query_routes_correctly(self, agent_run, capture):
        """「搜索」关键字 → network_search"""
        result = await agent_run("搜索最新的医疗器械注册政策公告")

        assert "network_search" in capture.assistant_names(), (
            f"路由错误: {capture.assistant_names()}"
        )
        assert any("搜索" in t for t in capture.tool_names()), (
            f"期望搜索工具: {capture.tool_names()}"
        )
        assert "[Mock]" in result


class TestMockEvents:
    """验证 mock 模式生成的事件完整性"""

    @pytest.mark.asyncio
    async def test_session_created_event(self, agent_run, capture):
        await agent_run("查询注册证")

        sessions = [e for e in capture.events if e["event"] == "session_created"]
        assert len(sessions) == 1, f"期望 1 个 session_created，实际 {len(sessions)}"

    @pytest.mark.asyncio
    async def test_tool_start_events_in_order(self, agent_run, capture):
        await agent_run("查询注册证编号")

        tools = capture.tool_calls()
        assert len(tools) >= 1, "至少应有一次工具调用"

        # 验证 list 工具在查询工具之前
        names = [t["data"].get("tool_name", "") for t in tools]
        list_idx = next((i for i, n in enumerate(names) if "list_sql" in n.lower() or "表名" in n), -1)
        query_idx = next((i for i, n in enumerate(names) if "get_table" in n.lower() or "表数据" in n), -1)

        if list_idx >= 0 and query_idx >= 0:
            assert list_idx < query_idx, f"list({list_idx}) 应在 query({query_idx}) 之前"

    @pytest.mark.asyncio
    async def test_task_result_event(self, agent_run, capture):
        await agent_run("查询")

        results = capture.task_results()
        assert len(results) == 1, f"期望 1 个 task_result，实际 {len(results)}"
        assert len(results[0]["data"].get("result", "")) > 0

    @pytest.mark.asyncio
    async def test_no_errors_in_normal_flow(self, agent_run, capture):
        await agent_run("查询注册证信息")

        assert not capture.has_errors(), (
            f"正常流程不应有错误: {capture.summary()}"
        )
