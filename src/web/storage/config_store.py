"""配置模板 CRUD"""

from typing import Optional
from .database import get_connection
from .models import ConfigTemplate


class ConfigStore:
    """配置模板存储"""

    def create(self, template: ConfigTemplate) -> int:
        """创建配置模板，返回 template_id"""
        conn = get_connection()
        try:
            cursor = conn.execute(
                """INSERT INTO config_templates (name, description, config)
                   VALUES (?, ?, ?)""",
                (template.name, template.description, template.config)
            )
            conn.commit()
            return cursor.lastrowid
        finally:
            conn.close()

    def get(self, template_id: int) -> Optional[ConfigTemplate]:
        """根据 ID 获取模板"""
        conn = get_connection()
        try:
            row = conn.execute(
                "SELECT * FROM config_templates WHERE template_id = ?",
                (template_id,)
            ).fetchone()
            return ConfigTemplate.from_row(dict(row)) if row else None
        finally:
            conn.close()

    def get_by_name(self, name: str) -> Optional[ConfigTemplate]:
        """根据名称获取模板"""
        conn = get_connection()
        try:
            row = conn.execute(
                "SELECT * FROM config_templates WHERE name = ?",
                (name,)
            ).fetchone()
            return ConfigTemplate.from_row(dict(row)) if row else None
        finally:
            conn.close()

    def list_all(self) -> list[ConfigTemplate]:
        """列出所有模板"""
        conn = get_connection()
        try:
            rows = conn.execute(
                "SELECT * FROM config_templates ORDER BY updated_at DESC"
            ).fetchall()
            return [ConfigTemplate.from_row(dict(r)) for r in rows]
        finally:
            conn.close()

    def update(self, template_id: int, name: str = None, description: str = None, config: str = None):
        """更新模板"""
        conn = get_connection()
        try:
            updates = []
            params = []
            if name is not None:
                updates.append("name = ?")
                params.append(name)
            if description is not None:
                updates.append("description = ?")
                params.append(description)
            if config is not None:
                updates.append("config = ?")
                params.append(config)
            updates.append("updated_at = CURRENT_TIMESTAMP")
            params.append(template_id)
            conn.execute(
                f"UPDATE config_templates SET {', '.join(updates)} WHERE template_id = ?",
                params
            )
            conn.commit()
        finally:
            conn.close()

    def delete(self, template_id: int) -> bool:
        """删除模板"""
        conn = get_connection()
        try:
            cursor = conn.execute(
                "DELETE FROM config_templates WHERE template_id = ?",
                (template_id,)
            )
            conn.commit()
            return cursor.rowcount > 0
        finally:
            conn.close()
