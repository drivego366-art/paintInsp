"""Health check route."""
from __future__ import annotations

import time

from fastapi import APIRouter, Request

from paintinsp.api.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request) -> HealthResponse:
    """System health and model status."""
    engine = getattr(request.app.state, "engine", None)
    config = getattr(request.app.state, "config", None)
    start_time = getattr(request.app.state, "start_time", time.time())

    models_status: dict = {}
    if engine:
        models_status = {
            "detector": engine._detector.is_loaded if engine._detector else False,
            "segmentation": engine._seg_model.is_loaded if engine._seg_model else False,
            "classifier": engine._classifier.is_loaded if engine._classifier else False,
            "anomaly": engine._anomaly_model.is_loaded if engine._anomaly_model else False,
        }

    return HealthResponse(
        status="ok",
        version=config.version if config else "1.0.0",
        models=models_status,
        uptime_seconds=round(time.time() - start_time, 1),
    )
