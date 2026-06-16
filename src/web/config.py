"""扩展配置模型 - 100% 兼容 DEFAULT_CONFIG + 多股票模式新增字段"""

import os
from typing import Optional, List
from pydantic import BaseModel, Field
from pydantic.json import timedelta_isoformat

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


class AnalysisConfig(BaseModel):
    """扩展配置模型，支持三大模式所有配置项"""

    # === 原生 DEFAULT_CONFIG 字段（100% 向后兼容） ===
    project_dir: str = Field(default_factory=lambda: _PROJECT_ROOT)
    results_dir: str = Field(
        default_factory=lambda: os.getenv(
            "TRADINGAGENTS_RESULTS_DIR",
            os.path.join(_PROJECT_ROOT, "results")
        )
    )
    data_dir: str = Field(default_factory=lambda: os.path.join(_PROJECT_ROOT, "data"))
    data_cache_dir: str = Field(
        default_factory=lambda: os.path.join(_PROJECT_ROOT, "tradingagents", "dataflows", "data_cache")
    )

    # LLM 配置
    llm_provider: str = "zhipu"
    deep_think_llm: str = "glm-4.5"
    quick_think_llm: str = "glm-4.5-air"
    backend_url: str = "https://open.bigmodel.cn/api/paas/v4/"

    # API Keys — 必须通过环境变量 / .env 文件提供，不得硬编码
    zhipu_api_key: str = Field(
        default_factory=lambda: os.getenv("ZHIPUAI_API_KEY", "")
    )
    openai_api_key: str = Field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "")
    )
    deepseek_api_key: str = Field(
        default_factory=lambda: os.getenv("DEEPSEEK_API_KEY", "")
    )
    qwen_api_key: str = Field(
        default_factory=lambda: os.getenv("QWEN_API_KEY", "")
    )
    moonshot_api_key: str = Field(
        default_factory=lambda: os.getenv("MOONSHOT_API_KEY", "")
    )
    minimax_api_key: str = Field(
        default_factory=lambda: os.getenv("MINIMAX_API_KEY", "")
    )
    api_key: str = ""  # 运行时自动填充，见 resolve_api_key()

    # 辩论配置
    max_debate_rounds: int = 1
    max_risk_discuss_rounds: int = 1
    max_recur_limit: int = 100

    # 工具配置
    online_tools: bool = True

    # 本地数据配置
    use_local_data: bool = False
    local_data_dir: str = Field(
        default_factory=lambda: os.path.join(_PROJECT_ROOT, "test_data")
    )
    local_csv_path: Optional[str] = None

    # === 多股票模式新增字段 ===
    selected_analysts: List[str] = Field(
        default_factory=lambda: ["market", "social", "news", "fundamentals"]
    )

    # 模式一配置
    fail_fast: bool = False  # 首个标的失败时是否终止

    # 模式二配置
    max_cross_debate_rounds: int = 1  # 跨股票辩论轮次
    portfolio_risk_tolerance: str = "moderate"  # conservative / moderate / aggressive
    max_single_position_pct: float = 0.55  # 单票仓位上限 55%
    min_position_pct: float = 0.02  # 最小仓位 2%
    weight_softmax_temperature: float = 1.0

    # Web 服务配置
    web_host: str = "0.0.0.0"
    web_port: int = 8000

    model_config = {"extra": "allow"}  # 允许额外字段

    def resolve_api_key(self) -> str:
        """根据 llm_provider 自动选择对应的 API Key"""
        if self.api_key:
            return self.api_key
        provider = self.llm_provider
        if provider in ("openai", "openrouter"):
            return self.openai_api_key
        elif provider == "zhipu":
            return self.zhipu_api_key
        elif provider == "deepseek":
            return self.deepseek_api_key
        elif provider == "qwen":
            return self.qwen_api_key
        elif provider == "moonshot":
            return self.moonshot_api_key
        elif provider == "minimax":
            return self.minimax_api_key
        elif provider == "anthropic":
            return os.getenv("ANTHROPIC_API_KEY", "")
        elif provider == "google":
            return os.getenv("GOOGLE_API_KEY", "")
        else:
            return self.zhipu_api_key  # 默认回退到智谱

    def resolve_backend_url(self) -> str:
        """根据 llm_provider 自动选择 backend_url"""
        if self.backend_url:
            return self.backend_url
        provider = self.llm_provider
        if provider == "zhipu":
            return "https://open.bigmodel.cn/api/paas/v4/"
        elif provider == "openai":
            return "https://api.openai.com/v1"
        elif provider == "deepseek":
            return "https://api.deepseek.com/v1"
        elif provider == "qwen":
            return "https://dashscope.aliyuncs.com/compatible-mode/v1"
        elif provider == "moonshot":
            return "https://api.moonshot.cn/v1"
        elif provider == "minimax":
            return "https://api.minimax.chat/v1"
        elif provider == "anthropic":
            return ""
        elif provider == "ollama":
            return "http://localhost:11434/v1"
        return ""

    def to_dict(self) -> dict:
        """转换为与 DEFAULT_CONFIG 完全兼容的字典"""
        return {
            "project_dir": self.project_dir,
            "results_dir": self.results_dir,
            "data_dir": self.data_dir,
            "data_cache_dir": self.data_cache_dir,
            "llm_provider": self.llm_provider,
            "deep_think_llm": self.deep_think_llm,
            "quick_think_llm": self.quick_think_llm,
            "backend_url": self.resolve_backend_url(),
            "api_key": self.resolve_api_key(),
            "max_debate_rounds": self.max_debate_rounds,
            "max_risk_discuss_rounds": self.max_risk_discuss_rounds,
            "max_recur_limit": self.max_recur_limit,
            "online_tools": self.online_tools,
            "use_local_data": self.use_local_data,
            "local_data_dir": self.local_data_dir,
            "local_csv_path": self.local_csv_path,
        }

    def to_core_dict(self) -> dict:
        """别名，与 to_dict 一致"""
        return self.to_dict()


def get_default_config() -> dict:
    """获取与 DEFAULT_CONFIG 兼容的默认配置"""
    return AnalysisConfig().to_dict()
