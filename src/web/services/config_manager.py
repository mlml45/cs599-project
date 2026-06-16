"""配置管理器 - 配置模板 CRUD"""

import json
from typing import Optional
from web.storage.config_store import ConfigStore
from web.storage.models import ConfigTemplate
from web.config import AnalysisConfig


class ConfigManager:
    """配置模板管理"""

    def __init__(self):
        self._store = ConfigStore()

    def list_templates(self) -> list[dict]:
        """列出所有配置模板"""
        templates = self._store.list_all()
        result = []
        for t in templates:
            d = t.to_dict()
            # 解析 config JSON
            try:
                d["config"] = json.loads(d["config"])
            except (json.JSONDecodeError, TypeError):
                d["config"] = {}
            result.append(d)
        return result

    def get_template(self, template_id: int) -> Optional[dict]:
        """获取配置模板"""
        t = self._store.get(template_id)
        if t is None:
            return None
        d = t.to_dict()
        try:
            d["config"] = json.loads(d["config"])
        except (json.JSONDecodeError, TypeError):
            d["config"] = {}
        return d

    def create_template(self, name: str, description: str, config: dict) -> int:
        """创建配置模板"""
        config_obj = AnalysisConfig(**config) if isinstance(config, dict) else config
        template = ConfigTemplate(
            template_id=None,
            name=name,
            description=description,
            config=config_obj.model_dump_json() if hasattr(config_obj, "model_dump_json") else json.dumps(config),
        )
        return self._store.create(template)

    def update_template(self, template_id: int, name: str = None,
                        description: str = None, config: dict = None) -> bool:
        """更新配置模板"""
        config_json = None
        if config is not None:
            config_obj = AnalysisConfig(**config) if isinstance(config, dict) else config
            config_json = config_obj.model_dump_json() if hasattr(config_obj, "model_dump_json") else json.dumps(config)
        self._store.update(template_id, name, description, config_json)
        return True

    def delete_template(self, template_id: int) -> bool:
        """删除配置模板"""
        return self._store.delete(template_id)

    def get_defaults(self) -> dict:
        """获取默认配置"""
        config = AnalysisConfig()
        return config.model_dump()
