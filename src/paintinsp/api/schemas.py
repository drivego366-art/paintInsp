"""Pydantic schemas for FastAPI request/response."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


# ── Defect ────────────────────────────────────────────────────

class DefectResponse(BaseModel):
    defect_class: str
    display_name: str
    confidence: float
    source_model: str
    bbox: list[float] | None = None
    area_mm2: float | None = None
    length_mm: float | None = None
    width_mm: float | None = None
    perimeter_mm: float | None = None
    circularity: float | None = None
    aspect_ratio: float | None = None
    distance_from_edge_mm: float | None = None
    severity_score: float = 0.0
    estimated_repair_cost: float = 0.0
    anomaly_score: float | None = None


# ── Inspection ───────────────────────────────────────────────

class InspectionResponse(BaseModel):
    inspection_id: str
    panel_id: str | None = None
    decision: str
    grade: str
    overall_severity: float
    quality_score: int = 100
    ai_summary: str = ""
    defect_count: int
    total_defect_area_mm2: float
    estimated_repair_cost: float
    rule_violations: list[str] = Field(default_factory=list)
    defects: list[DefectResponse] = Field(default_factory=list)
    inference_time_ms: float
    preprocessing_time_ms: float
    total_time_ms: float = 0.0
    image_width: int | None = None
    image_height: int | None = None
    annotated_image_base64: str | None = None
    timestamp: datetime | None = None


class BatchInspectionResponse(BaseModel):
    total: int
    passed: int
    failed: int
    pass_rate: float
    results: list[InspectionResponse]
    total_time_ms: float


# ── Statistics ───────────────────────────────────────────────

class StatisticsResponse(BaseModel):
    total_inspections: int
    passed: int
    failed: int
    pass_rate: float
    avg_severity: float
    avg_repair_cost: float
    period_days: int
    defect_frequency: dict[str, int] = Field(default_factory=dict)
    timestamp: datetime | None = None


# ── Training ─────────────────────────────────────────────────

class TrainingRequest(BaseModel):
    model_type: str = "detection"
    dataset_path: str = "data/synthetic"
    epochs: int = 50
    batch_size: int = 16
    learning_rate: float = 0.001
    device: str = "auto"
    export_onnx: bool = True


class TrainingJobResponse(BaseModel):
    job_id: str
    status: str
    model_type: str
    started_at: datetime
    message: str


class TrainingStatusResponse(BaseModel):
    job_id: str
    status: str
    progress: float
    current_epoch: int
    total_epochs: int
    best_metric: float | None = None
    elapsed_seconds: float
    message: str


# ── Reports ──────────────────────────────────────────────────

class ReportRequest(BaseModel):
    inspection_id: str
    formats: list[str] = Field(default_factory=lambda: ["json", "txt"])


# ── Health ───────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    version: str
    models: dict[str, Any] = Field(default_factory=dict)
    uptime_seconds: float
