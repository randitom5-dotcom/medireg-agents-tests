"""
Agent 子智能体路由测试

验证对于不同类型的查询，Agent 是否将任务委托给正确的子智能体。
这是 Agent 最核心的行为——路由错了，后续工具调用全错。
"""

import pytest

# 标记：这些测试需要真实的 LLM 和外部服务，属于慢速测试
pytestmark = [pytest.mark.routing, pytest.mark.slow]


class TestDatabaseRouting:
    """数据库类查询 → database_query_agent"""

    @pytest.mark.asyncio
    async def test_registration_cert_query_dispatches_to_db_agent(
        self, agent_run, capture, db_queries
    ):
        """查询注册证编号 → 应调用 database_query_agent"""
        query = db_queries[0]["query"]
        result = await agent_run(query)

        # 断言
        assert len(capture.assistant_calls()) > 0, (
            f"期望至少一次子智能体调用，但实际为 0。\n{capture.summary()}"
        )

        assistant_names = capture.assistant_names()
        assert any("database" in name.lower() for name in assistant_names), (
            f"期望调用 database_query_agent，实际调用: {assistant_names}\n{capture.summary()}"
        )

        assert result, "Agent 应返回非空结果"

    @pytest.mark.asyncio
    async def test_db_query_triggers_table_discovery(self, agent_run, capture, db_queries):
        """数据库查询 → 应先调用 list_sql_tables 发现表结构"""
        query = db_queries[0]["query"]
        await agent_run(query)

        tool_names = capture.tool_names()
        assert any("list_sql_tables" in name or "表名" in name for name in tool_names), (
            f"期望先调用表名查询工具，实际: {tool_names}\n{capture.summary()}"
        )


class TestKnowledgeBaseRouting:
    """知识库/RAGFlow 查询 → knowledge_base_agent"""

    @pytest.mark.asyncio
    async def test_guideline_query_dispatches_to_kb_agent(
        self, agent_run, capture, rag_queries
    ):
        """指导原则查询 → 应调用 knowledge_base_agent"""
        query = rag_queries[0]["query"]
        await agent_run(query)

        assistant_names = capture.assistant_names()
        assert any(
            "knowledge_base" in name.lower() or "ragflow" in name.lower()
            for name in assistant_names
        ), (
            f"期望调用 knowledge_base_agent，实际: {assistant_names}\n{capture.summary()}"
        )


class TestNetworkSearchRouting:
    """网络搜索查询 → network_search_agent"""

    @pytest.mark.asyncio
    async def test_web_search_dispatches_to_search_agent(
        self, agent_run, capture, search_queries
    ):
        """搜索最新公告 → 应触发网络搜索"""
        query = search_queries[0]["query"]
        await agent_run(query)

        assistant_names = capture.assistant_names()
        tool_names = capture.tool_names()

        has_search = any(
            "network_search" in name.lower() or "搜索" in name
            for name in assistant_names
        ) or any("搜索" in name or "tavily" in name.lower() for name in tool_names)

        assert has_search, (
            f"期望触发网络搜索，子智能体: {assistant_names}, 工具: {tool_names}\n{capture.summary()}"
        )


class TestSmokeRouting:
    """冒烟测试：基础对话不崩溃"""

    @pytest.mark.asyncio
    @pytest.mark.smoke
    async def test_greeting_does_not_crash(self, agent_run, capture, queries):
        """简单打招呼 → 不应报错"""
        q = queries["smoke"][0]["query"]
        result = await agent_run(q)

        assert not capture.has_errors(), (
            f"简单问候不应报错\n{capture.summary()}"
        )
        assert result, "应有非空响应"


class TestMultiAgentRouting:
    """多智能体协作场景"""

    @pytest.mark.asyncio
    async def test_complex_query_may_invoke_multiple_assistants(
        self, agent_run, capture, mixed_queries
    ):
        """复杂查询 → 可能触发多个子智能体"""
        query = mixed_queries[0]["query"]
        result = await agent_run(query)

        assert result, "应返回非空结果"
        assert not capture.has_errors(), (
            f"复杂查询不应崩溃\n{capture.summary()}"
        )

        # 复杂查询至少应调了一个子智能体
        assert len(capture.assistant_calls()) > 0, (
            f"复杂查询至少应触发一个子智能体\n{capture.summary()}"
        )
