"""FastAPI 搴旂敤鍏ュ彛 - 搴旂敤宸ュ巶 + 鍚姩鏈嶅姟"""

import os
import sys
import webbrowser
import argparse
from dotenv import load_dotenv

# Ensure the project root is importable.
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

load_dotenv(os.path.join(_PROJECT_ROOT, ".env"), override=True)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from web.storage.database import init_database
from web.services.task_manager import TaskManager
from web.services.config_manager import ConfigManager
from web.api import tasks as tasks_api
from web.api import results as results_api
from web.api import config_routes as config_api
from web.api import system as system_api
from web.api import websocket as ws_api
from web.api import backtest as backtest_api
from web.api import gat_model as gat_api
from web.api import deeparies_model as deeparies_api
from web.api import kline as kline_api


# 鍏ㄥ眬鍗曚緥
task_manager: TaskManager = None
config_manager: ConfigManager = None


def create_app() -> FastAPI:
    """鍒涘缓 FastAPI 搴旂敤瀹炰緥"""
    global task_manager, config_manager

    app = FastAPI(
        title="TradingAgents Web",
        version="0.1.0",
        description="TradingAgents multi-mode analysis platform",
    )

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Initialize services
    task_manager = TaskManager()
    config_manager = ConfigManager()

    # 娉ㄥ叆渚濊禆
    tasks_api.set_task_manager(task_manager)
    results_api.set_task_manager(task_manager)
    system_api.set_task_manager(task_manager)
    ws_api.set_task_manager(task_manager)
    config_api.set_config_manager(config_manager)
    backtest_api.set_task_manager(task_manager)
    gat_api.init_service(task_manager)
    deeparies_api.init_service()

    # 瑙ｅ喅 websocket 妯″潡寰幆寮曠敤闂
    ws_api.task_manager = task_manager

    # 鎸傝浇璺敱
    app.include_router(tasks_api.router, prefix="/api/tasks", tags=["浠诲姟绠＄悊"])
    app.include_router(results_api.router, prefix="/api/results", tags=["缁撴灉鏌ヨ"])
    app.include_router(config_api.router, prefix="/api/config", tags=["閰嶇疆绠＄悊"])
    app.include_router(system_api.router, prefix="/api/system", tags=["绯荤粺绠＄悊"])
    app.include_router(backtest_api.router, prefix="/api/backtest", tags=["鍥炴祴鍒嗘瀽"])
    app.include_router(gat_api.router, prefix="/api/gat-model", tags=["GAT妯″瀷"])
    app.include_router(deeparies_api.router, prefix="/api/deeparies-model", tags=["DeepAries"])
    app.include_router(kline_api.router, prefix="/api/kline", tags=["K线数据"])
    app.include_router(ws_api.router, prefix="/ws", tags=["WebSocket"])

    # Static frontend
    static_dir = os.path.join(os.path.dirname(__file__), "static")
    if os.path.exists(static_dir):
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="frontend")

    # 鍚姩浜嬩欢
    @app.on_event("startup")
    async def startup():
        init_database()

    return app


def main():
    """鍛戒护琛屽叆鍙ｏ細鍚姩 Web 鏈嶅姟"""
    parser = argparse.ArgumentParser(description="TradingAgents Web 鏈嶅姟")
    parser.add_argument("--host", default="0.0.0.0", help="鐩戝惉鍦板潃")
    parser.add_argument("--port", type=int, default=8000, help="鐩戝惉绔彛")
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser automatically")
    args = parser.parse_args()

    import uvicorn

    # Auto-open browser
    if not args.no_browser:
        url = f"http://localhost:{args.port}"
        print(f"TradingAgents Web 鏈嶅姟鍚姩涓?..")
        print(f"璁块棶鍦板潃: {url}")
        webbrowser.open(url)

    uvicorn.run(
        "web.server:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        reload=False,
    )


if __name__ == "__main__":
    main()



