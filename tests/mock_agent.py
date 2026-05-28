"""
Mock 模式 — 不消耗 API Key 的 Agent 行为模拟。

设置环境变量 MEDIREG_TEST_MODE=mock 即可启用。
用于 CI 快速验证路由逻辑和测试框架本身。
"""

import os
import time
from typing import Any, AsyncIterator

# ═══════════════════════════════════════════
# Mock Agent Stream
# ═══════════════════════════════════════════

# 关键字 → 预期路由的子智能体
_KEYWORD_ROUTING = {
    "注册证": "database_query",
    "注册编号": "database_query",
    "产品信息": "database_query",
    "有效期": "database_query",
    "临床评价": "database_query",
    "指导原则": "knowledge_base",
    "审评报告": "knowledge_base",
    "共性问题": "knowledge_base",
    "RAGFlow": "knowledge_base",
    "知识库": "knowledge_base",
    "搜索": "network_search",
    "最新": "network_search",
    "公告": "network_search",
    "互联网": "network_search",
    "政策": "network_search",
}


def _detect_agent_type(query: str) -> str:
    """根据查询关键字推断应路由到哪个子智能体。"""
    for keyword, agent_type in _KEYWORD_ROUTING.items():
        if keyword in query:
            return agent_type
    return "knowledge_base"  # 默认走知识库


def _agent_display_name(agent_type: str) -> str:
    """子智能体类型 → 前端展示名称。"""
    return {
        "database_query": "database_query",
        "knowledge_base": "knowledge_base",
        "network_search": "network_search",
    }.get(agent_type, agent_type)


# 各子智能体会用到的工具
_AGENT_TOOLS = {
    "database_query": ["数据库表名查询工具：list_sql_tables", "数据库表数据查询工具：get_table_data"],
    "knowledge_base": [
        "ragflow.get_assistant_list",
        "ragflow.create_ask_delete",
    ],
    "network_search": ["网络搜索工具"],
}


async def mock_agent_stream(
    query: str, session_id: str
) -> AsyncIterator[dict[str, Any]]:
    """
    模拟 deep_agent.astream 的输出流。

    返回一个异步生成器，产出与真实 Agent 相同格式的 chunk，
    供 MonitorCapture 拦截和测试断言。
    """
    from app.api.monitor import monitor

    agent_type = _detect_agent_type(query)
    tools = _AGENT_TOOLS.get(agent_type, [])

    # 1. 模拟 session_created
    session_dir = f"output/session_{session_id}"
    monitor.report_session_dir(session_dir)
    await _sleep(0.05)

    # 2. 模拟子智能体调用
    monitor.report_assistant(
        _agent_display_name(agent_type),
        {"description": f"Mock: 根据查询自动路由到 {agent_type}"},
    )
    await _sleep(0.1)

    # 3. 模拟工具调用
    for tool_name in tools:
        monitor.report_tool(tool_name, {"query": query})
        await _sleep(0.1)

    # 4. 模拟最终结果
    results = {
        "database_query": f"[Mock] 根据查询「{query}」，数据库返回注册证信息。",
        "knowledge_base": f"[Mock] 根据查询「{query}」，知识库返回相关指导原则。",
        "network_search": f"[Mock] 根据查询「{query}」，互联网搜索返回最新政策。",
    }
    result = results.get(agent_type, f"[Mock] Agent 响应：{query}")

    monitor.report_task_result(result)

    # 产出一个 chunk 供 run_deep_agent 的循环消费
    class MockMessage:
        def __init__(self, content):
            self.content = content
            self.tool_calls = None

    yield {
        "model": {
            "messages": [MockMessage(result)],
        }
    }


async def _sleep(seconds: float):
    """模拟异步延迟，保持事件流合理时序。"""
    import asyncio

    await asyncio.sleep(seconds)


def is_mock_mode() -> bool:
    """检查是否启用 Mock 模式。"""
    return os.getenv("MEDIREG_TEST_MODE", "").lower() == "mock"
