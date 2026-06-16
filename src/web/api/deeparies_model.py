"""DeepAries model API."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Optional

from fastapi import APIRouter
from pydantic import BaseModel, Field

from web.services.deeparies_service import DeepAriesService

logger = logging.getLogger(__name__)

router = APIRouter()

_service: Optional[DeepAriesService] = None
_training_lock = asyncio.Lock()
_training_task: Optional[asyncio.Task] = None
_training_state: dict = {"status": "not_started"}


def init_service():
    global _service
    _service = DeepAriesService()


def _set_training_state(status: str, **extra):
    _training_state.clear()
    _training_state.update(
        {
            "status": status,
            "updated_at": datetime.now().isoformat(),
            **extra,
        }
    )


class DeepAriesPrepareRequest(BaseModel):
    market: str = Field(description="Dataset key used under ./data/<market>/")
    tickers: list[str]
    start_date: str
    end_date: str
    threshold: float = 0.1
    force_download: bool = False


class DeepAriesTrainRequest(BaseModel):
    market: str
    data_type: str = "general"
    model: str = "iTransformer"
    horizons: list[int] = Field(default_factory=lambda: [1, 5, 20])
    seq_len: int = 20
    label_len: int = 5
    train_epochs: int = 3
    valid_year: str = "2023-10-01"
    test_year: str = "2024-01-01"
    learning_rate: float = 1e-5
    num_stocks: Optional[int] = None
    use_gpu: bool = True


class DeepAriesPredictRequest(BaseModel):
    market: str
    data_type: str = "general"
    model: str = "iTransformer"
    horizons: list[int] = Field(default_factory=lambda: [1, 5, 20])
    seq_len: int = 20
    label_len: int = 5
    valid_year: str = "2023-10-01"
    test_year: str = "2024-01-01"
    num_stocks: Optional[int] = None
    checkpoint_dir: Optional[str] = None
    use_gpu: bool = True


@router.get("/status")
async def get_status(market: Optional[str] = None):
    if _service is None:
        return {"loaded": False, "error": "Service not initialized"}
    return {
        "loaded": True,
        "checkpoints": _service.list_checkpoints(market=market),
        "training": dict(_training_state),
    }


@router.post("/prepare-data")
async def prepare_data(request: DeepAriesPrepareRequest):
    if _service is None:
        return {"error": "Service not initialized"}
    try:
        return await asyncio.to_thread(
            _service.prepare_market_data,
            request.market,
            request.tickers,
            request.start_date,
            request.end_date,
            request.threshold,
            request.force_download,
        )
    except Exception as exc:
        logger.exception("DeepAries data preparation failed")
        return {"error": str(exc)}


async def _run_training(request: DeepAriesTrainRequest):
    async with _training_lock:
        _set_training_state("running", market=request.market)
        try:
            result = await asyncio.to_thread(
                _service.train_model,
                request.market,
                data_type=request.data_type,
                model=request.model,
                horizons=request.horizons,
                seq_len=request.seq_len,
                label_len=request.label_len,
                train_epochs=request.train_epochs,
                valid_year=request.valid_year,
                test_year=request.test_year,
                learning_rate=request.learning_rate,
                num_stocks=request.num_stocks,
                use_gpu=request.use_gpu,
            )
            _set_training_state("completed", result=result)
        except Exception as exc:
            logger.exception("DeepAries training failed")
            _set_training_state("failed", error=str(exc))


@router.post("/train")
async def train_model(request: DeepAriesTrainRequest):
    global _training_task
    if _service is None:
        return {"error": "Service not initialized"}
    if _training_task is not None and not _training_task.done():
        return {"status": "already_training"}

    _set_training_state("starting", market=request.market)
    _training_task = asyncio.create_task(_run_training(request))
    return {"status": "training_started", "market": request.market}


@router.get("/training-status")
async def get_training_status():
    return dict(_training_state)


@router.post("/predict")
async def predict_portfolio(request: DeepAriesPredictRequest):
    if _service is None:
        return {"error": "Service not initialized"}
    try:
        return await asyncio.to_thread(
            _service.predict_portfolio,
            request.market,
            data_type=request.data_type,
            model=request.model,
            horizons=request.horizons,
            seq_len=request.seq_len,
            label_len=request.label_len,
            valid_year=request.valid_year,
            test_year=request.test_year,
            num_stocks=request.num_stocks,
            checkpoint_dir=request.checkpoint_dir,
            use_gpu=request.use_gpu,
        )
    except Exception as exc:
        logger.exception("DeepAries prediction failed")
        return {"error": str(exc)}
