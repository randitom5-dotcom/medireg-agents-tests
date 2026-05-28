     1|.PHONY: help test test-mock test-smoke test-routing test-tools test-quality test-all install clean
     2|
     3|help: ## 显示帮助
     4|	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'
     5|
     6|install: ## 安装依赖
     7|	uv sync
     8|
     9|# ── Mock 模式（不消耗 API Key）──
    10|
    11|test-mock: ## Mock 模式：验证路由逻辑 + 测试框架（不消耗 API）
    12|	MEDIREG_TEST_MODE=mock pytest tests/ -v --tb=short
    13|
    14|test-infra: ## Mock 模式：只跑框架验证
    15|	MEDIREG_TEST_MODE=mock pytest tests/test_mock_mode.py -v
    16|
    17|# ── 真实模式（需要 API Key）──
    18|
    19|test-smoke: ## 真实模式：冒烟测试（2 个基础用例）
    20|	pytest tests/ -m smoke -v --tb=long
    21|
    22|test-routing: ## 真实模式：路由测试
    23|	pytest tests/test_agent_routing.py -v --tb=long
    24|
    25|test-tools: ## 真实模式：工具调用测试
    26|	pytest tests/test_agent_tools.py -v --tb=long
    27|
    28|test-quality: ## 真实模式：回答质量测试
    29|	pytest tests/test_agent_results.py -v --tb=long
    30|
    31|test-all: ## 真实模式：全部测试
    32|	pytest tests/ -v --tb=long
    33|
    34|# ── RAG 质量评估 ──

test-rag: ## RAG 质量评估（Golden Dataset 全量）
	pytest tests/test_rag_quality.py -v -s --tb=long

test-rag-smoke: ## RAG 快速验证（前2条）
	pytest tests/test_rag_quality.py::TestRAGSingleCase -v -s

install-ragas: ## 安装 RAGAS 评估框架
	uv sync --extra ragas

# ── 工具 ──
    35|
    36|coverage: ## 生成覆盖率报告
    37|	pytest tests/ --cov=. --cov-report=html --cov-report=term
    38|
    39|clean: ## 清理临时文件
    40|	rm -rf .pytest_cache htmlcov .coverage
    41|	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
    42|/bin/bash: line 5: C:/Users/Administrator/AppData/Local/hermes/cache/terminal/hermes-snap-750df5515b78.sh: No such file or directory
    43|/bin/bash: line 6: C:/Users/Administrator/AppData/Local/hermes/cache/terminal/hermes-cwd-750df5515b78.txt: No such file or directory
    44|