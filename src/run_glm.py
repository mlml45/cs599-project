"""
使用 GLM-5 运行 TradingAgents

使用前请设置环境变量:
    Windows: set ZHIPUAI_API_KEY=your_api_key
    Linux/Mac: export ZHIPUAI_API_KEY=your_api_key
"""

import os
import sys

# 检查 API Key
if not os.getenv("ZHIPUAI_API_KEY"):
    print("=" * 60)
    print("错误: 未设置 ZHIPUAI_API_KEY 环境变量")
    print("=" * 60)
    print("\n请先设置环境变量:")
    print("  Windows: set ZHIPUAI_API_KEY=your_api_key")
    print("  Linux/Mac: export ZHIPUAI_API_KEY=your_api_key")
    print("\n获取 API Key: https://open.bigmodel.cn/")
    sys.exit(1)

from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.default_config import DEFAULT_CONFIG

print("=" * 60)
print("TradingAgents - 多智能体交易框架 (GLM-5)")
print("=" * 60)

# 创建自定义配置 - 使用 GLM-5
config = DEFAULT_CONFIG.copy()
config["llm_provider"] = "zhipu"
config["backend_url"] = "https://open.bigmodel.cn/api/paas/v4/"
config["deep_think_llm"] = "glm-5"  # 或 "glm-4-plus" 用于深度分析
config["quick_think_llm"] = "glm-5-flash"  # 快速响应，更省钱
config["api_key"] = os.getenv("ZHIPUAI_API_KEY")
config["max_debate_rounds"] = 1
config["online_tools"] = True

print(f"\n配置信息:")
print(f"  - LLM 提供商: {config['llm_provider']}")
print(f"  - 深度思考模型: {config['deep_think_llm']}")
print(f"  - 快速思考模型: {config['quick_think_llm']}")
print(f"  - API 端点: {config['backend_url']}")

# 初始化 TradingAgentsGraph
print("\n正在初始化 TradingAgentsGraph...")
ta = TradingAgentsGraph(debug=True, config=config)
print("初始化完成!")

# 设置分析参数
ticker = "AAPL"  # 股票代码 (可修改为: NVDA, MSFT, GOOGL 等)
trade_date = "2024-05-10"  # 交易日期

print(f"\n开始分析: {ticker} @ {trade_date}")
print("-" * 60)

# 执行分析
try:
    final_state, decision = ta.propagate(ticker, trade_date)

    print("\n" + "=" * 60)
    print("交易决策结果")
    print("=" * 60)
    print(f"\n{decision}")

    print("\n" + "-" * 60)
    print("分析完成!")

except Exception as e:
    print(f"\n分析过程中出错: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 可选: 反思并记住错误 (需要传入实际收益)
# ta.reflect_and_remember(1000)  # 参数是持仓收益
