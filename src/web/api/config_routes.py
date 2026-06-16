"""配置管理 API 路由"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

from web.services.config_manager import ConfigManager

router = APIRouter()

config_manager: ConfigManager = None


class CreateTemplateRequest(BaseModel):
    name: str
    description: str = ""
    config: dict


class UpdateTemplateRequest(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    config: Optional[dict] = None


def set_config_manager(cm: ConfigManager):
    global config_manager
    config_manager = cm


@router.get("/templates")
async def list_templates():
    """列出所有配置模板"""
    return config_manager.list_templates()


@router.post("/templates")
async def create_template(request: CreateTemplateRequest):
    """创建配置模板"""
    try:
        tid = config_manager.create_template(request.name, request.description, request.config)
        return {"template_id": tid, "message": "创建成功"}
    except Exception as e:
        raise HTTPException(400, str(e))


@router.get("/templates/{template_id}")
async def get_template(template_id: int):
    """获取配置模板"""
    t = config_manager.get_template(template_id)
    if t is None:
        raise HTTPException(404, "模板不存在")
    return t


@router.put("/templates/{template_id}")
async def update_template(template_id: int, request: UpdateTemplateRequest):
    """更新配置模板"""
    config_manager.update_template(
        template_id, request.name, request.description, request.config
    )
    return {"message": "更新成功"}


@router.delete("/templates/{template_id}")
async def delete_template(template_id: int):
    """删除配置模板"""
    if config_manager.delete_template(template_id):
        return {"message": "删除成功"}
    raise HTTPException(404, "模板不存在")


@router.get("/defaults")
async def get_defaults():
    """获取默认配置"""
    return config_manager.get_defaults()


# --- API Key 管理 ---

class ApiKeysRequest(BaseModel):
    zhipu_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    deepseek_api_key: Optional[str] = None
    qwen_api_key: Optional[str] = None
    moonshot_api_key: Optional[str] = None
    minimax_api_key: Optional[str] = None


@router.get("/api-keys")
async def get_api_keys():
    """获取当前内置 API Keys（脱敏显示）"""
    from web.config import AnalysisConfig
    cfg = AnalysisConfig()
    def mask(key):
        return key[:8] + "..." + key[-4:] if key and len(key) > 12 else ""
    return {
        "zhipu_api_key": mask(cfg.zhipu_api_key),
        "openai_api_key": mask(cfg.openai_api_key),
        "deepseek_api_key": mask(cfg.deepseek_api_key),
        "qwen_api_key": mask(cfg.qwen_api_key),
        "moonshot_api_key": mask(cfg.moonshot_api_key),
        "minimax_api_key": mask(cfg.minimax_api_key),
    }


@router.put("/api-keys")
async def update_api_keys(request: ApiKeysRequest):
    """更新 API Keys（写入 .env 文件）"""
    import os
    env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), ".env")

    lines = []
    if os.path.exists(env_path):
        with open(env_path, 'r') as f:
            lines = f.readlines()

    key_map = {
        "ZHIPUAI_API_KEY": request.zhipu_api_key,
        "OPENAI_API_KEY": request.openai_api_key,
        "DEEPSEEK_API_KEY": request.deepseek_api_key,
        "QWEN_API_KEY": request.qwen_api_key,
        "MOONSHOT_API_KEY": request.moonshot_api_key,
        "MINIMAX_API_KEY": request.minimax_api_key,
    }

    updated = {k: False for k in key_map}
    for i, line in enumerate(lines):
        for env_key, value in key_map.items():
            if value and line.startswith(f"{env_key}="):
                lines[i] = f"{env_key}={value}\n"
                updated[env_key] = True

    for env_key, value in key_map.items():
        if value and not updated[env_key]:
            lines.append(f"{env_key}={value}\n")

    with open(env_path, 'w') as f:
        f.writelines(lines)

    return {"message": "API Keys 已更新（重启后生效）"}


@router.get("/llm-providers")
async def get_llm_providers():
    """获取支持的 LLM 提供商和模型"""
    return {
        "providers": [
            {
                "id": "zhipu",
                "name": "智谱 AI",
                "backend_url": "https://open.bigmodel.cn/api/paas/v4/",
                "models": {
                    "deep": ["glm-5.1", "glm-5", "glm-4.7", "glm-4.6", "glm-4.5"],
                    "quick": ["glm-5-turbo", "glm-4.6", "glm-4.5"],
                },
            },
            {
                "id": "qwen",
                "name": "通义千问",
                "backend_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                "models": {
                    "deep": ["qwen3.6-plus", "qwen3.6-max-preview"],
                    "quick": ["qwen3.6-flash"],
                },
            },
            {
                "id": "deepseek",
                "name": "DeepSeek",
                "backend_url": "https://api.deepseek.com/v1",
                "models": {
                    "deep": ["deepseek-chat", "deepseek-reasoner"],
                    "quick": ["deepseek-chat"],
                },
            },
            {
                "id": "moonshot",
                "name": "月之暗面 (Kimi)",
                "backend_url": "https://api.moonshot.cn/v1",
                "models": {
                    "deep": ["kimi-k2.6", "kimi-k2.5"],
                    "quick": ["moonshot-v1-8k", "moonshot-v1-32k", "moonshot-v1-128k"],
                },
            },
            {
                "id": "minimax",
                "name": "MiniMax",
                "backend_url": "https://api.minimax.chat/v1",
                "models": {
                    "deep": ["MiniMax-M2.7", "MiniMax-M2.5"],
                    "quick": ["MiniMax-M2.7-highspeed", "MiniMax-M2.5-highspeed"],
                },
            },
            {
                "id": "openai",
                "name": "OpenAI",
                "backend_url": "https://api.openai.com/v1",
                "models": {
                    "deep": ["gpt-4o", "gpt-4-turbo", "o1", "o3-mini"],
                    "quick": ["gpt-4o-mini", "gpt-3.5-turbo"],
                },
            },
            {
                "id": "anthropic",
                "name": "Anthropic",
                "backend_url": "",
                "models": {
                    "deep": ["claude-sonnet-4-20250514", "claude-opus-4-20250514"],
                    "quick": ["claude-haiku-4-20250514"],
                },
            },
            {
                "id": "ollama",
                "name": "Ollama (本地)",
                "backend_url": "http://localhost:11434/v1",
                "models": {
                    "deep": ["qwen2.5:14b", "llama3.1:70b"],
                    "quick": ["qwen2.5:7b", "llama3.1:8b"],
                },
            },
        ],
    }
