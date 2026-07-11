"""Reports API route."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from paintinsp.api.schemas import ReportRequest
from paintinsp.database.connection import get_session
from paintinsp.database.repository import InspectionRepository

router = APIRouter()


@router.post("/generate")
async def generate_report(req: ReportRequest) -> dict:
    """Generate inspection report files in requested formats."""
    async with get_session() as session:
        record = await InspectionRepository(session).get(req.inspection_id)
    if record is None:
        raise HTTPException(404, f"Inspection {req.inspection_id} not found")

    out_dir = Path("results") / req.inspection_id
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}

    if "json" in req.formats:
        p = out_dir / "report.json"
        data = {
            "inspection_id": record.id,
            "panel_id": record.panel_id,
            "decision": record.decision,
            "grade": record.grade,
            "overall_severity": record.overall_severity,
            "defect_count": record.total_defect_count,
            "total_defect_area_mm2": record.total_defect_area_mm2,
            "estimated_repair_cost": record.estimated_repair_cost,
            "created_at": record.created_at.isoformat(),
        }
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        paths["json"] = str(p)

    if "txt" in req.formats:
        p = out_dir / "report.txt"
        p.write_text(
            f"INSPECTION REPORT\n"
            f"Decision: {record.decision}\n"
            f"Grade: {record.grade}\n"
            f"Defects: {record.total_defect_count}\n"
            f"Severity: {record.overall_severity:.2f}\n"
            f"Repair Cost: Rs. {record.estimated_repair_cost:.2f}\n",
            encoding="utf-8",
        )
        paths["txt"] = str(p)

    return {"inspection_id": req.inspection_id, "reports": paths}


@router.get("/{inspection_id}/download/{fmt}")
async def download_report(inspection_id: str, fmt: str) -> FileResponse:
    """Download a generated report file."""
    path = Path("results") / inspection_id / f"report.{fmt}"
    if not path.exists():
        raise HTTPException(404, f"Report not found for {inspection_id}")
    media_types = {
        "pdf": "application/pdf",
        "json": "application/json",
        "csv": "text/csv",
        "txt": "text/plain",
    }
    return FileResponse(
        path=str(path),
        media_type=media_types.get(fmt, "application/octet-stream"),
        filename=f"inspection_{inspection_id}.{fmt}",
    )
