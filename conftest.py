"""
共享测试夹具 — Monitor 事件捕获、Agent 执行、测试查询加载。

所有 Agent 行为测试都依赖此模块提供的 fixture。
"""

import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

# 将 medireg-agents 加入 import path
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_MEDIREG_ROOT = _PROJECT_ROOT.parent / "medireg-agents"
if str(_MEDIREG_ROOT) not in sys.path:
    sys.path.insert(0, str(_MEDIREG_ROOT))


# ═══════════════════════════════════════════
# Monitor 事件捕获器
# ═══════════════════════════════════════════

class MonitorCapture:
    """拦截 ToolMonitor._emit 调用，收集所有监控事件用于测试断言。"""

    def __init__(self):
        self.events: list[dict[str, Any]] = []
        self._original_emit = None

    def start(self):
        from app.api.monitor import monitor

        self._original_emit = monitor._emit
        self.events.clear()

        def _capture(event_type, message, data=None):
            event = {
                "type": "monitor_event",
                "event": event_type,
                "message": message,
                "data": data or {},
            }
            self.events.append(event)
            self._original_emit(event_type, message, data)

        monitor._emit = _capture

    def stop(self):
        from app.api.monitor import monitor

        if self._original_emit:
            monitor._emit = self._original_emit
            self._original_emit = None

    def tool_calls(self) -> list[dict]:
        return [e for e in self.events if e["event"] == "tool_start"]

    def assistant_calls(self) -> list[dict]:
        return [e for e in self.events if e["event"] == "assistant_call"]

    def task_results(self) -> list[dict]:
        return [e for e in self.events if e["event"] == "task_result"]

    def errors(self) -> list[dict]:
        return [e for e in self.events if e["event"] == "error"]

    def tool_names(self) -> list[str]:
        return [e["data"].get("tool_name", "") for e in self.tool_calls()]

    def assistant_names(self) -> list[str]:
        return [e["data"].get("assistant_name", "") for e in self.assistant_calls()]

    def last_result(self) -> str:
        results = self.task_results()
        return results[-1]["data"].get("result", "") if results else ""

    def has_errors(self) -> bool:
        return len(self.errors()) > 0

    def summary(self) -> str:
        lines = [f"Events: {len(self.events)}"]
        lines.append(f"  tool_start: {len(self.tool_calls())}")
        for tc in self.tool_calls():
            lines.append(f"    - {tc['data'].get('tool_name', '?')}")
        lines.append(f"  assistant_call: {len(self.assistant_calls())}")
        for ac in self.assistant_calls():
            lines.append(f"    - {ac['data'].get('assistant_name', '?')}")
        lines.append(f"  task_result: {len(self.task_results())}")
        lines.append(f"  error: {len(self.errors())}")
        result = self.last_result()
        if result:
            lines.append(f"  result preview: {result[:120]}...")
        return "\n".join(lines)


# ═══════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════

@pytest.fixture
def capture():
    cap = MonitorCapture()
    cap.start()
    yield cap
    cap.stop()


@pytest_asyncio.fixture
async def agent_run(capture: MonitorCapture):
    """执行一次 Agent 任务。mock 模式下自动切换。"""

    from tests.mock_agent import is_mock_mode

    async def _run(query: str, session_id: str | None = None) -> str:
        sid = session_id or f"test_{int(time.time() * 1000)}"
        final = ""

        if is_mock_mode():
            from tests.mock_agent import mock_agent_stream

            async for chunk in mock_agent_stream(query, sid):
                for _node_name, state in chunk.items():
                    if state and "messages" in state and state["messages"]:
                        msg = state["messages"][-1]
                        if hasattr(msg, "content") and msg.content:
                            final = msg.content
        else:
            from app.agent.main_agent import run_deep_agent
            final = await run_deep_agent(query, sid)

        return final

    return _run


@pytest.fixture
def queries():
    queries_path = Path(__file__).parent / "fixtures" / "test_queries.json"
    if queries_path.exists():
        with open(queries_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


@pytest.fixture
def db_queries(queries):
    return queries.get("database", [])


@pytest.fixture
def rag_queries(queries):
    return queries.get("knowledge_base", [])


@pytest.fixture
def search_queries(queries):
    return queries.get("network_search", [])


@pytest.fixture
def mixed_queries(queries):
    return queries.get("mixed", [])
