"""
TradingAgents 主入口文件 - 使用智谱AI GLM-4 模型

使用方法:
1. CLI 单股票分析:  python main.py
2. 启动 Web 服务:   python main.py --web [--host 0.0.0.0] [--port 8000]
"""

import argparse
import sys


def parse_args():
    parser = argparse.ArgumentParser(description="TradingAgents - 多智能体交易框架")
    parser.add_argument("--web", action="store_true", help="启动 Web 服务模式")
    parser.add_argument("--host", default="0.0.0.0", help="Web 服务监听地址")
    parser.add_argument("--port", type=int, default=8000, help="Web 服务监听端口")
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    return parser.parse_args()


def run_web_mode(host, port, no_browser):
    """启动 Web 服务"""
    import webbrowser
    import uvicorn

    url = f"http://localhost:{port}"
    print(f"TradingAgents Web 服务启动中...")
    print(f"访问地址: {url}")

    if not no_browser:
        webbrowser.open(url)

    uvicorn.run(
        "web.server:create_app",
        factory=True,
        host=host,
        port=port,
        reload=False,
    )


def run_cli_mode():
    """CLI 单股票分析模式"""
    import os
    from tradingagents.graph.trading_graph import TradingAgentsGraph
    from tradingagents.default_config import DEFAULT_CONFIG

    # 创建自定义配置 - 使用智谱AI GLM-4
    config = DEFAULT_CONFIG.copy()
    config["llm_provider"] = "zhipu"
    config["backend_url"] = "https://open.bigmodel.cn/api/paas/v4/"
    config["deep_think_llm"] = "glm-4-flash"
    config["quick_think_llm"] = "glm-4-flash"
    config["max_debate_rounds"] = 1
    config["max_risk_discuss_rounds"] = 1
    config["online_tools"] = True

    print("=" * 50)
    print("TradingAgents - 多智能体交易框架")
    print(f"LLM 提供商: {config['llm_provider']}")
    print(f"深度思考模型: {config['deep_think_llm']}")
    print(f"快速思考模型: {config['quick_think_llm']}")
    print("=" * 50)

    ta = TradingAgentsGraph(debug=True, config=config)

    ticker = "NVDA"
    trade_date = "2024-05-10"

    print(f"\n开始分析: {ticker} @ {trade_date}")
    print("-" * 50)

    _, decision = ta.propagate(ticker, trade_date)

    print("\n" + "=" * 50)
    print("交易决策:")
    print("=" * 50)
    print(decision)


def main():
    args = parse_args()
    if args.web:
        run_web_mode(args.host, args.port, args.no_browser)
    else:
        run_cli_mode()


if __name__ == "__main__":
    main()
