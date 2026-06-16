"""WebSocket 实时进度推送"""

import asyncio
import json
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

router = APIRouter()

# 全局任务管理器（由 server.py 注入）
_task_manager = None


def set_task_manager(tm):
    """注入任务管理器"""
    global _task_manager
    _task_manager = tm


class ConnectionManager:
    """WebSocket 连接管理器"""

    def __init__(self):
        self.active_connections: dict[str, list[WebSocket]] = {}

    async def connect(self, task_id: str, ws: WebSocket):
        """接受连接"""
        await ws.accept()
        if task_id not in self.active_connections:
            self.active_connections[task_id] = []
        self.active_connections[task_id].append(ws)

    def disconnect(self, task_id: str, ws: WebSocket):
        """断开连接"""
        if task_id in self.active_connections:
            self.active_connections[task_id] = [
                c for c in self.active_connections[task_id] if c != ws
            ]
            if not self.active_connections[task_id]:
                del self.active_connections[task_id]

    async def broadcast(self, task_id: str, message: dict):
        """向指定任务的所有连接广播消息"""
        connections = self.active_connections.get(task_id, [])
        disconnected = []
        for ws in connections:
            try:
                await ws.send_json(message)
            except Exception:
                disconnected.append(ws)
        for ws in disconnected:
            self.disconnect(task_id, ws)


manager = ConnectionManager()


async def create_progress_callback(task_id: str):
    """创建进度回调函数（供 TaskManager 使用）"""
    async def callback(event: dict):
        await manager.broadcast(task_id, event)
    return callback


@router.websocket("/tasks/{task_id}")
async def task_websocket(ws: WebSocket, task_id: str):
    """任务进度 WebSocket 端点"""
    await manager.connect(task_id, ws)

    # 注册进度回调
    callback = await create_progress_callback(task_id)
    if _task_manager:
        _task_manager.add_progress_callback(task_id, callback)

    try:
        # 发送当前任务状态
        task = await _task_manager.get_task(task_id) if _task_manager else None
        if task:
            await ws.send_json({
                "type": "task_status",
                "task_id": task_id,
                "status": task.status,
                "progress": json.loads(task.progress) if task.progress else {},
            })

        # 发送历史进度事件（解决连接前已发出的日志丢失问题）
        if _task_manager:
            for evt in _task_manager.get_event_history(task_id):
                try:
                    await ws.send_json(evt)
                except Exception:
                    break

        # 保持连接，等待客户端消息（心跳）
        while True:
            data = await ws.receive_text()
            if data == "ping":
                await ws.send_json({"type": "pong"})
    except WebSocketDisconnect:
        pass
    finally:
        if _task_manager:
            _task_manager.remove_progress_callback(task_id, callback)
        manager.disconnect(task_id, ws)
