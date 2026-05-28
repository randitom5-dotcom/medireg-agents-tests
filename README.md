# MediReg Agents 测试工程

专门为 [medireg-agents](../medireg-agents) 开发的 **Agent 行为测试** 项目。

不是测接口、不是测工具——**测的是智能体本身的行为是否正确**。

## 测试维度

| 维度 | 文件 | 测什么 |
|------|------|--------|
| 🔀 路由 | `test_agent_routing.py` | 查询是否委派给正确的子智能体 |
| 🔧 工具 | `test_agent_tools.py` | 工具选择是否正确、调用顺序是否合理 |
| ✅ 质量 | `test_agent_results.py` | 回答是否非空、含来源、不崩溃 |

## 核心机制

```
测试查询 → run_deep_agent() → MonitorCapture 拦截事件
                                    ↓
                          tool_start: 调了什么工具？
                          assistant_call: 调了哪个子智能体？
                          task_result: 回答是否合格？
                          error: 有没有异常？
```

`MonitorCapture` 在 `conftest.py` 中实现，它透明地拦截 `ToolMonitor._emit`，收集所有监控事件供测试断言。

## 快速开始

```bash
cd medireg-agents-tests

# 安装依赖
uv sync

# 运行冒烟测试（最快，验证基本可用）
pytest tests/ -m smoke -v

# 运行路由测试
pytest tests/ -m routing -v

# 运行工具测试
pytest tests/ -m tools -v

# 运行质量测试
pytest tests/ -m quality -v

# 运行全部测试
pytest tests/ -v
```

## 测试查询数据集

`fixtures/test_queries.json` 包含按类型分组的测试查询：

- `database` — 结构化数据查询（注册证、产品信息）
- `knowledge_base` — RAGFlow 知识库查询（指导原则、审评报告）
- `network_search` — 互联网搜索查询（最新政策公告）
- `mixed` — 需要多智能体协作的复杂查询
- `smoke` — 基础冒烟测试

添加新测试用例只需编辑 JSON 文件，然后在对应测试文件中引用。

## 前提条件

测试需要以下服务可用：

| 服务 | 用途 | 必需？ |
|------|------|--------|
| LLM API (DeepSeek) | Agent 推理 | ✅ 必需 |
| RAGFlow | 知识库检索 | ⚠️ routing/tools 测试需要 |
| MySQL | 结构化数据查询 | ⚠️ routing/tools 测试需要 |
| Tavily | 网络搜索 | ⚠️ network_search 测试需要 |

> 可以先跑 `smoke` 标记的测试，只验证 Agent 基本能跑通。

## 工程结构

```
medireg-agents-tests/
├── pyproject.toml              # 项目配置 + pytest 设置
├── conftest.py                 # 共享 fixture：MonitorCapture、agent_run
├── fixtures/
│   └── test_queries.json       # 测试查询数据集
├── tests/
│   ├── test_agent_routing.py   # 子智能体路由测试
│   ├── test_agent_tools.py     # 工具调用测试
│   └── test_agent_results.py   # 回答质量测试
└── README.md
```
