"""GAT 模型 API 路由 — 模型状态、训练、推理"""

import asyncio
import json
import logging
import os
import subprocess
import sys
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Query
from pydantic import BaseModel

logger = logging.getLogger(__name__)

router = APIRouter()

_task_manager = None
_predictor = None
_training_lock = asyncio.Lock()
_training_process: Optional[subprocess.Popen] = None
_training_task: Optional[asyncio.Task] = None


def _project_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _progress_file() -> str:
    return os.path.join(_project_root(), "models", "gat_training_progress.json")


def _training_log_file() -> str:
    return os.path.join(_project_root(), "models", "gat_training.log")


def _write_progress(status: str, **extra):
    path = _progress_file()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "status": status,
        "updated_at": datetime.now().isoformat(),
    }
    payload.update(extra)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False)


def _read_progress() -> Optional[dict]:
    path = _progress_file()
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def init_service(task_manager):
    global _task_manager, _predictor
    _task_manager = task_manager
    from web.services.gat_predictor import GATPredictorService
    _predictor = GATPredictorService()
    if _predictor.load_model():
        logger.info("GAT model auto-loaded on startup")
    else:
        logger.warning("GAT model auto-load failed, model may not be trained yet")


class GATPredictRequest(BaseModel):
    tickers: list[str]
    target_date: str
    temperature: float = 2.0
    min_weight: float = 0.01
    max_weight: float = 0.55


@router.get("/status")
async def get_status():
    if _predictor is None:
        return {"loaded": False, "model_exists": False}
    return _predictor.get_model_status()


@router.get("/training-status")
async def get_training_status():
    progress = _read_progress()
    if progress is None:
        return {"status": "not_started"}

    process_alive = _training_process is not None and _training_process.poll() is None
    if progress.get("status") in {"training", "starting"} and not process_alive:
        progress["status"] = "interrupted"
        progress.setdefault("error", "Training process is not running")
    return progress


async def _run_training_process():
    global _training_process, _training_task
    async with _training_lock:
        project_root = _project_root()
        script = os.path.join(project_root, "train_gat_qlib.py")
        log_file = _training_log_file()
        os.makedirs(os.path.dirname(log_file), exist_ok=True)

        _write_progress("starting", current_epoch=0, total_epochs=80, loss=0.0, val_ic=0.0, val_acc=0.0)

        with open(log_file, "a", encoding="utf-8") as output:
            output.write(f"\n[{datetime.now().isoformat()}] Starting GAT training\n")
            output.flush()
            process = subprocess.Popen(
                [
                    sys.executable, script,
                    "--epochs", "80",
                    "--trials", "3",
                    "--max-stocks-per-slice", "800",
                ],
                cwd=project_root,
                stdout=output,
                stderr=subprocess.STDOUT,
                text=True,
            )
            _training_process = process
            return_code = await asyncio.to_thread(process.wait)

        _training_process = None
        _training_task = None

        if return_code == 0:
            if _predictor:
                _predictor.load_model(force=True)
            logger.info("GAT training completed successfully")
            return

        logger.error("GAT training process exited with code %s", return_code)
        _write_progress(
            "failed",
            current_epoch=0,
            total_epochs=80,
            loss=0.0,
            val_ic=0.0,
            val_acc=0.0,
            error=f"Training process exited with code {return_code}",
        )


@router.post("/train")
async def start_training():
    global _training_task
    if _training_process is not None and _training_process.poll() is None:
        return {"status": "already_training", "message": "训练正在进行中"}
    if _training_task is not None and not _training_task.done():
        return {"status": "already_training", "message": "训练正在进行中"}

    _training_task = asyncio.create_task(_run_training_process())
    return {"status": "training_started"}


@router.post("/predict")
async def predict(request: GATPredictRequest):
    if _predictor is None:
        return {"error": "Service not initialized"}
    if not _predictor.is_loaded() and not _predictor.load_model():
        return {"error": "Model not trained yet. Please train first."}
    try:
        return _predictor.predict_initial_weights(
            tickers=request.tickers,
            target_date=request.target_date,
            temperature=request.temperature,
            min_weight=request.min_weight,
            max_weight=request.max_weight,
        )
    except Exception as exc:
        logger.error(f"Prediction failed: {exc}")
        return {"error": str(exc)}


@router.get("/stock-list")
async def get_stock_list(market: str = Query(default="a_stock")):
    data_dir = os.path.join(_project_root(), "test_data")
    stocks = []
    if os.path.isdir(data_dir):
        for filename in os.listdir(data_dir):
            if not filename.endswith(".csv"):
                continue
            parts = filename.replace(".csv", "").split("_")
            if len(parts) >= 3:
                cn_name = "_".join(parts[:-2])
                mkt = parts[-2].lower()
                code = parts[-1]
                ticker = f"{code}.{mkt}"
                stocks.append({
                    "ticker": ticker,
                    "name": cn_name,
                    "market": "A_STOCK",
                    "file": filename,
                })
    return stocks
