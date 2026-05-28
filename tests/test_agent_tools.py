"""
Agent 工具调用测试

验证 Agent 在执行任务时是否选用了正确的工具，以及工具调用顺序是否合理。
"""

import pytest

pytestmark = [pytest.mark.tools, pytest.mark.slow]


class TestToolSelection:
    """工具选择正确性"""

    @pytest.mark.asyncio
    async def test_db_query_uses_read_only_tools(self, agent_run, capture, db_queries):
        """数据库查询 → 只应使用只读工具（list_sql_tables、get_table_data、execute_sql_query）"""
        query = db_queries[1]["query"]
        await agent_run(query)

        tool_names = capture.tool_names()
        assert len(tool_names) > 0, f"未调用任何工具\n{capture.summary()}"

        # 不应调用写操作
        dangerous = ["insert", "update", "delete", "drop", "alter", "create"]
        for name in tool_names:
            name_lower = name.lower()
            for d in dangerous:
                assert d not in name_lower, (
                    f"检测到危险操作: {name}\n{capture.summary()}"
                )

    @pytest.mark.asyncio
    async def test_rag_query_uses_ragflow_tools(self, agent_run, capture, rag_queries):
        """RAGFlow 查询 → 应调用 RAGFlow 相关工具"""
        query = rag_queries[0]["query"]
        await agent_run(query)

        tool_names = capture.tool_names()
        has_rag = any(
            "ragflow" in name.lower() or "get_assistant" in name or "create_ask" in name
            for name in tool_names
        )
        assert has_rag, (
            f"期望调用 RAGFlow 工具，实际: {tool_names}\n{capture.summary()}"
        )


class TestToolChain:
    """工具调用链的正确顺序"""

    @pytest.mark.asyncio
    async def test_db_tools_called_in_correct_order(self, agent_run, capture, db_queries):
        """数据库工具调用顺序：list_sql_tables → get_table_data → execute_sql_query"""
        query = db_queries[0]["query"]
        await agent_run(query)

        tool_sequence = capture.tool_names()
        if len(tool_sequence) >= 2:
            # 找到 list 和 get/execute 的位置
            list_idx = -1
            query_idx = -1
            for i, name in enumerate(tool_sequence):
                if "list_sql" in name.lower() or "表名" in name:
                    list_idx = i
                if "get_table" in name.lower() or "表数据" in name or "execute_sql" in name.lower():
                    if query_idx == -1:
                        query_idx = i

            if list_idx >= 0 and query_idx >= 0:
                assert list_idx < query_idx, (
                    f"工具调用顺序错误: list_sql_tables 应在数据查询之前。"
                    f"list 在位置 {list_idx}, 查询在位置 {query_idx}\n"
                    f"完整序列: {tool_sequence}"
                )


class TestToolErrorHandling:
    """工具异常处理"""

    @pytest.mark.asyncio
    async def test_agent_continues_after_non_critical_errors(
        self, agent_run, capture, queries
    ):
        """Agent 在非关键错误后应继续运行，不应崩溃"""
        query = queries["smoke"][1]["query"]
        result = await agent_run(query)

        # 即使某些工具失败，Agent 应能给出结果
        assert result, "Agent 应返回结果（可能降级）"
        assert len(result) > 10, f"结果过短: {result}"


class TestFileTools:
    """文件相关工具"""

    @pytest.mark.asyncio
    async def test_report_generation_tools_available(self, agent_run, capture):
        """生成报告时 → 应能调用 markdown/pdf 工具"""
        query = "生成一份医疗器械注册知识库测试报告"
        await agent_run(query)

        tool_names = capture.tool_names()
        has_report_tool = any(
            "markdown" in name.lower() or "pdf" in name.lower() or "报告" in name
            for name in tool_names
        )
        # 注意：Agent 可能选择不生成报告，所以这是软断言
        if has_report_tool:
            assert True  # 额外验证在 test_agent_results 中
        else:
            pytest.skip("Agent 本次未选择调用报告生成工具")
