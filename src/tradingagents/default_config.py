import os
from dotenv import load_dotenv

# 获取项目根目录 (tradingagents 的父目录)
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
load_dotenv(os.path.join(_PROJECT_ROOT, ".env"), override=True)

DEFAULT_CONFIG = {
    "project_dir": _PROJECT_ROOT,
    "results_dir": os.getenv("TRADINGAGENTS_RESULTS_DIR", os.path.join(_PROJECT_ROOT, "results")),
    "data_dir": os.path.join(_PROJECT_ROOT, "data"),
    "data_cache_dir": os.path.join(
        os.path.dirname(__file__),
        "dataflows/data_cache",
    ),
    # LLM settings
    "llm_provider": "zhipu",  # 支持: openai, anthropic, google, ollama, openrouter, zhipu
    "deep_think_llm": "glm-4.5",  # 深度思考模型
    "quick_think_llm": "glm-4.5-air",  # 快速思考模型
    "backend_url": "https://open.bigmodel.cn/api/paas/v4/",  # 智谱AI API
    "api_key": os.getenv("ZHIPUAI_API_KEY", ""),  # API Key (set via .env)
    # Debate and discussion settings
    "max_debate_rounds": 1,
    "max_risk_discuss_rounds": 1,
    "max_recur_limit": 100,
    # Tool settings
    "online_tools": True,
    "finnhub_api_key": os.getenv("FINNHUB_API_KEY", ""),
    # 本地CSV数据源配置
    "use_local_data": False,  # 是否使用本地CSV数据
    "local_data_dir": os.path.join(_PROJECT_ROOT, "test_data"),  # 本地数据目录
    "local_csv_path": None,   # 具体的CSV文件路径 (可选)
}
