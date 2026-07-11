"""Database repository layer — CRUD operations."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from paintinsp.database.models import DefectRecord, InspectionRecord, RuleViolationRecord


class InspectionRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._s = session

    async def create(self, record: InspectionRecord) -> InspectionRecord:
        self._s.add(record)
        await self._s.flush()
        return record

    async def get(self, inspection_id: str) -> InspectionRecord | None:
        result = await self._s.execute(
            select(InspectionRecord).where(InspectionRecord.id == inspection_id)
        )
        return result.scalar_one_or_none()

    async def list_recent(
        self,
        limit: int = 50,
        offset: int = 0,
        decision: str | None = None,
    ) -> list[InspectionRecord]:
        q = select(InspectionRecord).order_by(InspectionRecord.created_at.desc())
        if decision:
            q = q.where(InspectionRecord.decision == decision.upper())
        q = q.limit(limit).offset(offset)
        result = await self._s.execute(q)
        return list(result.scalars().all())

    async def count(self, decision: str | None = None) -> int:
        q = select(func.count()).select_from(InspectionRecord)
        if decision:
            q = q.where(InspectionRecord.decision == decision.upper())
        result = await self._s.execute(q)
        return result.scalar_one()

    async def statistics(self, days: int = 30) -> dict[str, Any]:
        since = datetime.now(tz=timezone.utc) - timedelta(days=days)
        q = select(InspectionRecord).where(InspectionRecord.created_at >= since)
        result = await self._s.execute(q)
        records = list(result.scalars().all())

        total = len(records)
        passed = sum(1 for r in records if r.decision == "PASS")
        failed = total - passed
        avg_sev = sum(r.overall_severity for r in records) / max(total, 1)
        avg_cost = sum(r.estimated_repair_cost for r in records) / max(total, 1)

        return {
            "total_inspections": total,
            "passed": passed,
            "failed": failed,
            "pass_rate": round(passed / max(total, 1) * 100, 1),
            "avg_severity": round(avg_sev, 3),
            "avg_repair_cost": round(avg_cost, 2),
            "period_days": days,
        }


class DefectRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._s = session

    async def create_batch(self, records: list[DefectRecord]) -> None:
        self._s.add_all(records)
        await self._s.flush()

    async def defect_frequency(self, days: int = 30) -> dict[str, int]:
        since = datetime.now(tz=timezone.utc) - timedelta(days=days)
        q = (
            select(DefectRecord.defect_class, func.count().label("count"))
            .join(InspectionRecord)
            .where(InspectionRecord.created_at >= since)
            .group_by(DefectRecord.defect_class)
            .order_by(func.count().desc())
        )
        result = await self._s.execute(q)
        return {row.defect_class: row.count for row in result}
