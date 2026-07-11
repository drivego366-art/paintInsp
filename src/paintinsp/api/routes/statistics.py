"""Statistics, Reports, and Training API routes."""
from __future__ import annotations

import asyncio
import time
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, BackgroundTasks, HTTPException
from fastapi.responses import JSONResponse

from paintinsp.api.schemas import (
    ReportRequest,
    StatisticsResponse,
    TrainingJobResponse,
    TrainingRequest,
    TrainingStatusResponse,
)
from paintinsp.database.connection import get_session
from paintinsp.database.repository import DefectRepository, InspectionRepository
from paintinsp.utils.logging import get_logger

# ── Statistics ───────────────────────────────────────────────
router = APIRouter()
logger = get_logger("paintinsp.api.statistics")


@router.get("/", response_model=StatisticsResponse)
async def get_statistics(days: int = 30) -> StatisticsResponse:
    """Aggregated inspection statistics for the past N days."""
    async with get_session() as session:
        stats = await InspectionRepository(session).statistics(days=days)
        freq = await DefectRepository(session).defect_frequency(days=days)
    return StatisticsResponse(**stats, defect_frequency=freq, timestamp=datetime.now(tz=timezone.utc))


@router.get("/inspections")
async def list_inspections(
    limit: int = 50,
    offset: int = 0,
    decision: str | None = None,
) -> dict:
    """List recent inspection records."""
    async with get_session() as session:
        repo = InspectionRepository(session)
        records = await repo.list_recent(limit=limit, offset=offset, decision=decision)
        total = await repo.count(decision=decision)
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "records": [
            {
                "id": r.id,
                "panel_id": r.panel_id,
                "decision": r.decision,
                "grade": r.grade,
                "defect_count": r.total_defect_count,
                "severity": r.overall_severity,
                "repair_cost": r.estimated_repair_cost,
                "created_at": r.created_at.isoformat(),
            }
            for r in records
        ],
    }
