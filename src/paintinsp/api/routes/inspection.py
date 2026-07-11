"""
Inspection API routes — single image, batch, URL, WebSocket stream.
"""
from __future__ import annotations

import asyncio
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect, Header
from fastapi.responses import JSONResponse

from paintinsp.api.schemas import BatchInspectionResponse, DefectResponse, InspectionResponse
from paintinsp.database.connection import get_session
from paintinsp.database.models import DefectRecord, InspectionRecord, RuleViolationRecord
from paintinsp.database.repository import DefectRepository, InspectionRepository
from paintinsp.utils.image_utils import image_to_base64
from paintinsp.utils.logging import get_logger

router = APIRouter()
logger = get_logger("paintinsp.api.inspection")


def _result_to_response(
    result: Any,
    inspection_id: str,
    panel_id: str | None,
    include_annotated: bool = True,
) -> InspectionResponse:
    defects = [
        DefectResponse(
            defect_class=d.defect_class,
            display_name=d.display_name,
            confidence=d.confidence,
            source_model=d.source_model,
            bbox=list(d.bbox) if d.bbox else None,
            area_mm2=d.area_mm2,
            length_mm=d.length_mm,
            width_mm=d.width_mm,
            perimeter_mm=d.perimeter_mm,
            circularity=d.circularity,
            aspect_ratio=d.aspect_ratio,
            distance_from_edge_mm=d.distance_from_edge_mm,
            severity_score=d.severity_score,
            estimated_repair_cost=d.estimated_repair_cost,
            anomaly_score=d.anomaly_score,
        )
        for d in result.defects
    ]

    annotated_b64 = None
    if include_annotated and result.annotated_image is not None:
        annotated_b64 = image_to_base64(result.annotated_image)

    h, w = result.image_size
    return InspectionResponse(
        inspection_id=inspection_id,
        panel_id=panel_id,
        decision=result.decision,
        grade=result.grade,
        overall_severity=round(result.overall_severity, 4),
        quality_score=result.quality_score,
        ai_summary=result.ai_summary,
        defect_count=result.defect_count,
        total_defect_area_mm2=round(result.total_defect_area_mm2, 2),
        estimated_repair_cost=round(result.estimated_repair_cost, 2),
        rule_violations=result.rule_violations,
        defects=defects,
        inference_time_ms=round(result.inference_time_ms, 2),
        preprocessing_time_ms=round(result.preprocessing_time_ms, 2),
        total_time_ms=round(result.total_time_ms, 2),
        image_width=w,
        image_height=h,
        annotated_image_base64=annotated_b64,
        timestamp=datetime.now(tz=timezone.utc),
    )


async def _save_to_db(result: Any, inspection_id: str, panel_id: str | None, operator: str | None) -> None:
    try:
        async with get_session() as session:
            repo = InspectionRepository(session)
            defect_repo = DefectRepository(session)
            h, w = result.image_size
            record = InspectionRecord(
                id=inspection_id,
                panel_id=panel_id,
                operator=operator,
                image_path=result.image_path,
                decision=result.decision,
                grade=result.grade,
                overall_severity=result.overall_severity,
                total_defect_count=result.defect_count,
                total_defect_area_mm2=result.total_defect_area_mm2,
                estimated_repair_cost=result.estimated_repair_cost,
                inference_time_ms=result.inference_time_ms,
                preprocessing_time_ms=result.preprocessing_time_ms,
                total_time_ms=result.total_time_ms,
                image_width=w,
                image_height=h,
            )
            await repo.create(record)

            defect_records = [
                DefectRecord(
                    inspection_id=inspection_id,
                    defect_class=d.defect_class,
                    display_name=d.display_name,
                    confidence=d.confidence,
                    source_model=d.source_model,
                    bbox_x1=d.bbox[0] if d.bbox else None,
                    bbox_y1=d.bbox[1] if d.bbox else None,
                    bbox_x2=d.bbox[2] if d.bbox else None,
                    bbox_y2=d.bbox[3] if d.bbox else None,
                    area_mm2=d.area_mm2,
                    length_mm=d.length_mm,
                    width_mm=d.width_mm,
                    perimeter_mm=d.perimeter_mm,
                    circularity=d.circularity,
                    aspect_ratio=d.aspect_ratio,
                    distance_from_edge_mm=d.distance_from_edge_mm,
                    severity_score=d.severity_score,
                    estimated_repair_cost=d.estimated_repair_cost,
                )
                for d in result.defects
            ]
            if defect_records:
                await defect_repo.create_batch(defect_records)

            for v in result.rule_violations:
                session.add(RuleViolationRecord(
                    inspection_id=inspection_id,
                    rule_name="rule_violation",
                    description=v,
                ))

    except Exception as exc:
        logger.error(f"db_save_failed inspection_id={inspection_id} error={exc}")


@router.post("/", response_model=InspectionResponse)
async def inspect_single(
    request: Request,
    file: UploadFile = File(..., description="JPG/PNG image of painted surface"),
    panel_id: str | None = Form(default=None),
    operator: str | None = Form(default=None),
    include_annotated: bool = Form(default=True),
    engine_type: str = Form(default="edge"),
    x_gemini_api_key: str | None = Header(default=None, alias="X-Gemini-API-Key"),
) -> InspectionResponse:
    """
    Inspect a single paint panel image.

    Upload a JPG or PNG image and receive:
    - PASS/FAIL decision + Grade A–D
    - All detected defects with bounding boxes
    - Physical measurements (area, length, width, severity)
    - Annotated image as base64
    - Repair cost estimate
    """
    engine = request.app.state.engine
    config = request.app.state.config

    content = await file.read()
    max_bytes = config.api.max_upload_size_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(413, f"File too large. Max {config.api.max_upload_size_mb}MB.")

    inspection_id = str(uuid.uuid4())

    if engine_type == "gemini":
        api_key = x_gemini_api_key
        if not api_key:
            import os
            api_key = os.environ.get("GEMINI_API_KEY")

        if not api_key:
            raise HTTPException(
                status_code=400,
                detail="Gemini API Key is required for Gemini 3 Flash VLM. Please enter your API Key in the Settings (gear icon in the topbar)."
            )

        try:
            import cv2
            import numpy as np
            nparr = np.frombuffer(content, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            result = await engine.inspect_image_vlm(img, api_key=api_key, panel_id=panel_id, operator=operator)
        except Exception as exc:
            logger.error(f"gemini_vlm_failed: {exc}")
            raise HTTPException(
                status_code=502,
                detail=f"Gemini VLM call failed: {exc}"
            )
    else:
        result = engine.inspect_bytes(content, panel_id=panel_id, operator=operator)

    asyncio.create_task(_save_to_db(result, inspection_id, panel_id, operator))

    return _result_to_response(result, inspection_id, panel_id, include_annotated)


@router.post("/batch", response_model=BatchInspectionResponse)
async def inspect_batch(
    request: Request,
    files: list[UploadFile] = File(...),
    operator: str | None = Form(default=None),
    include_annotated: bool = Form(default=False),
) -> BatchInspectionResponse:
    """Inspect multiple images in one request."""
    engine = request.app.state.engine
    t0 = time.perf_counter()
    responses, passed, failed = [], 0, 0

    for f in files:
        content = await f.read()
        iid = str(uuid.uuid4())
        result = engine.inspect_bytes(content, operator=operator)
        if result.decision == "PASS":
            passed += 1
        else:
            failed += 1
        asyncio.create_task(_save_to_db(result, iid, None, operator))
        responses.append(_result_to_response(result, iid, None, include_annotated))

    total = len(files)
    return BatchInspectionResponse(
        total=total,
        passed=passed,
        failed=failed,
        pass_rate=round(passed / max(total, 1) * 100, 1),
        results=responses,
        total_time_ms=round((time.perf_counter() - t0) * 1000, 2),
    )


@router.get("/{inspection_id}")
async def get_inspection(inspection_id: str) -> JSONResponse:
    """Retrieve a past inspection by ID."""
    async with get_session() as session:
        repo = InspectionRepository(session)
        record = await repo.get(inspection_id)
        if record is None:
            raise HTTPException(404, f"Inspection {inspection_id} not found")
    return JSONResponse({
        "inspection_id": record.id,
        "panel_id": record.panel_id,
        "decision": record.decision,
        "grade": record.grade,
        "overall_severity": record.overall_severity,
        "defect_count": record.total_defect_count,
        "total_defect_area_mm2": record.total_defect_area_mm2,
        "estimated_repair_cost": record.estimated_repair_cost,
        "inference_time_ms": record.inference_time_ms,
        "image_width": record.image_width,
        "image_height": record.image_height,
        "timestamp": record.created_at.isoformat(),
    })


@router.websocket("/stream/{camera_id}")
async def camera_stream(websocket: WebSocket, camera_id: str) -> None:
    """WebSocket live camera stream — sends inspection results as JSON."""
    await websocket.accept()
    engine = websocket.app.state.engine
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            await websocket.send_json({"error": "Camera not available"})
            await websocket.close()
            return

        logger.info(f"websocket_stream_started camera_id={camera_id}")
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            result = engine.inspect_image(frame)
            await websocket.send_json({
                "decision": result.decision,
                "grade": result.grade,
                "defect_count": result.defect_count,
                "severity": round(result.overall_severity, 3),
                "inference_ms": round(result.inference_time_ms, 1),
                "defects": [
                    {"class": d.defect_class, "confidence": round(d.confidence, 3)}
                    for d in result.defects
                ],
            })
            if result.annotated_image is not None:
                _, buf = cv2.imencode(".jpg", result.annotated_image, [cv2.IMWRITE_JPEG_QUALITY, 70])
                await websocket.send_bytes(buf.tobytes())

    except WebSocketDisconnect:
        logger.info(f"websocket_disconnected camera_id={camera_id}")
    except Exception as exc:
        logger.error(f"websocket_error error={exc}")
    finally:
        try:
            cap.release()
        except Exception:
            pass
