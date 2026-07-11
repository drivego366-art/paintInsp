"""Training API route."""
from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, BackgroundTasks, HTTPException

from paintinsp.api.schemas import TrainingJobResponse, TrainingRequest, TrainingStatusResponse
from paintinsp.utils.logging import get_logger

router = APIRouter()
logger = get_logger("paintinsp.api.training")

_jobs: dict[str, dict] = {}


@router.post("/", response_model=TrainingJobResponse)
async def start_training(req: TrainingRequest, bg: BackgroundTasks) -> TrainingJobResponse:
    """Launch a background training job."""
    job_id = str(uuid.uuid4())
    _jobs[job_id] = {
        "status": "queued",
        "progress": 0.0,
        "current_epoch": 0,
        "total_epochs": req.epochs,
        "best_metric": None,
        "elapsed_seconds": 0.0,
        "message": "Training queued",
        "model_type": req.model_type,
    }
    bg.add_task(_run_training, job_id, req)
    return TrainingJobResponse(
        job_id=job_id,
        status="queued",
        model_type=req.model_type,
        started_at=datetime.now(tz=timezone.utc),
        message="Training job queued",
    )


@router.get("/{job_id}", response_model=TrainingStatusResponse)
async def get_status(job_id: str) -> TrainingStatusResponse:
    """Check training job status."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(404, f"Job {job_id} not found")
    return TrainingStatusResponse(
        job_id=job_id,
        status=job["status"],
        progress=job["progress"],
        current_epoch=job["current_epoch"],
        total_epochs=job["total_epochs"],
        best_metric=job["best_metric"],
        elapsed_seconds=job["elapsed_seconds"],
        message=job["message"],
    )


async def _run_training(job_id: str, req: TrainingRequest) -> None:
    job = _jobs[job_id]
    t0 = time.time()
    try:
        job["status"] = "running"
        from paintinsp.training.trainer import DefectTrainer
        from paintinsp.config.loader import get_config
        from pathlib import Path

        config = get_config()
        config.training.model_type = req.model_type  # type: ignore[attr-defined]
        config.training.dataset_path = Path(req.dataset_path)  # type: ignore[attr-defined]
        config.training.epochs = req.epochs  # type: ignore[attr-defined]

        trainer = DefectTrainer(config)

        def _cb(epoch: int, metrics: dict) -> None:
            job["current_epoch"] = epoch
            job["progress"] = epoch / req.epochs
            job["elapsed_seconds"] = round(time.time() - t0, 1)
            job["best_metric"] = metrics.get("mAP50", metrics.get("val_loss"))
            job["message"] = f"Epoch {epoch}/{req.epochs}"

        trainer.train(progress_callback=_cb)
        job["status"] = "completed"
        job["progress"] = 1.0
        job["message"] = "Training completed"
    except Exception as exc:
        job["status"] = "failed"
        job["message"] = f"Failed: {exc}"
        logger.error(f"training_failed job={job_id} error={exc}")
    finally:
        job["elapsed_seconds"] = round(time.time() - t0, 1)
