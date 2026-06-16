"""
使用 GLM-5 模型运行 TradingAgents

使用前请确保:
1. 已安装依赖: pip install -r requirements.txt
2. 设置 API Key 环境变量:
   Windows: set ZHIPUAI_API_KEY=your_api_key
   Linux/Mac: export ZHIPUAI_API_KEY=your_api_key

或 运行:
   python run_with_glm.py
"""

import os
import sys

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

# 导入
from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.default_config import DEFAULT_CONFIG

print("=" * 60)
print("TradingAgents - GLM-5 Edition")
print("=" * 60)

# 配置 - 使用 GLM-5
config = DEFAULT_CONFIG.copy()
config["llm_provider"] = "zhipu"
config["backend_url"] = "https://open.bigmodel.cn/api/paas/v4/"
config["deep_think_llm"] = "glm-4-flash"
config["quick_think_llm"] = "glm-4-flash"
# 直接使用配置中的 API Key
from tradingagents.default_config import DEFAULT_CONFIG
config["api_key"] = DEFAULT_CONFIG.get("api_key", "")
config["max_debate_rounds"] = 1
config["max_risk_discuss_rounds"] = 1
config["online_tools"] = True

print(f"\n[Config]")
print(f"  LLM Provider: {config['llm_provider']}")
print(f"  Deep Think Model: {config['deep_think_llm']}")
print(f"  Quick Think Model: {config['quick_think_llm']}")
print(f"  Backend URL: {config['backend_url']}")
print(f"  API Key: {'Set' if config.get('api_key') else 'None'}")
print("=" * 60)

# 刣查查 API Key
if not config["api_key"]:
    print("\n[ERROR] ZHIPUAI_API_KEY environment variable is not set!")
    print("Please set it using:")
    print("  Windows: set ZHIPUAI_API_KEY=your_api_key")
    print("  Linux/Mac: export ZHIPUAI_API_KEY=your_api_key")
    print("\nGet your API key from: https://open.bigmodel.cn/")
    sys.exit(1)

print("\nInitializing TradingAgentsGraph...")
try:
    ta = TradingAgentsGraph(debug=True, config=config)
    print("[OK] TradingAgentsGraph initialized!")

    # 运行分析
    ticker = "AAPL"  # 可修改为其他股票代码
    trade_date = "2024-05-10"

    print(f"\n[Running Analysis]")
    print(f"  Ticker: {ticker}")
    print(f"  Date: {trade_date}")
    print("-" * 60)

    _, decision = ta.propagate(ticker, trade_date)

    print("\n" + "=" * 60)
    print("[RESULT] Trading Decision")
    print("=" * 60)
    print(decision)

except Exception as e:
    print(f"\n[ERROR] {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
