"""
Pydantic v2 configuration schema.
Every field maps 1-to-1 with configs/default.yaml.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator


# ── Defect class ────────────────────────────────────────────

class DefectClassConfig(BaseModel):
    id: int
    name: str
    display_name: str
    color: list[int] = Field(default_factory=lambda: [255, 0, 0])
    severity_weight: float = 1.0
    repair_cost_per_cm2: float = 10.0
    description: str = ""


class DefectsConfig(BaseModel):
    classes: list[DefectClassConfig] = Field(default_factory=list)

    def by_name(self, name: str) -> DefectClassConfig | None:
        for c in self.classes:
            if c.name == name:
                return c
        return None

    def by_id(self, idx: int) -> DefectClassConfig | None:
        for c in self.classes:
            if c.id == idx:
                return c
        return None

    @property
    def names(self) -> list[str]:
        return [c.name for c in self.classes]

    @property
    def id_to_name(self) -> dict[int, str]:
        return {c.id: c.name for c in self.classes}


# ── Model configs ────────────────────────────────────────────

class DetectionModelConfig(BaseModel):
    model_name: str = "yolo11n"
    weights_path: str = "weights/yolo11n.pt"
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    input_size: int = 640
    half_precision: bool = False
    device: str = "auto"


class SegmentationModelConfig(BaseModel):
    model_name: str = "yolo11n-seg"
    weights_path: str = "weights/yolo11n-seg.pt"
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    input_size: int = 640
    device: str = "auto"


class ClassificationModelConfig(BaseModel):
    backbone: str = "efficientnet_b4"
    weights_path: str = "weights/classifier.pth"
    confidence_threshold: float = 0.5
    input_size: int = 380
    device: str = "auto"


class AnomalyModelConfig(BaseModel):
    algorithm: str = "patchcore"
    backbone: str = "wide_resnet50_2"
    weights_path: str = "weights/patchcore.pt"
    score_threshold: float = 0.5
    input_size: list[int] = Field(default_factory=lambda: [256, 256])
    device: str = "auto"


class ModelsConfig(BaseModel):
    backend: str = "pytorch"
    weights_dir: str = "weights"
    enable_detection: bool = True
    enable_segmentation: bool = False
    enable_classification: bool = False
    enable_anomaly: bool = False
    detection: DetectionModelConfig = Field(default_factory=DetectionModelConfig)
    segmentation: SegmentationModelConfig = Field(default_factory=SegmentationModelConfig)
    classification: ClassificationModelConfig = Field(default_factory=ClassificationModelConfig)
    anomaly: AnomalyModelConfig = Field(default_factory=AnomalyModelConfig)


# ── Preprocessing ────────────────────────────────────────────

class PreprocessingConfig(BaseModel):
    resize_to: list[int] | None = None
    clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: list[int] = Field(default_factory=lambda: [8, 8])
    denoise: bool = False
    sharpen: bool = False
    bilateral_filter: bool = False
    normalize: bool = False


# ── Camera ───────────────────────────────────────────────────

class CalibrationConfig(BaseModel):
    enabled: bool = False
    pixels_per_mm: float = 10.0


class CameraConfig(BaseModel):
    camera_id: str = "cam_0"
    camera_type: str = "usb"
    device_index: int = 0
    width: int = 1920
    height: int = 1080
    fps: float = 30.0
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)


# ── Database ─────────────────────────────────────────────────

class DatabaseConfig(BaseModel):
    backend: str = "sqlite"
    sqlite_path: str = "database/paintinsp.db"
    postgresql_url: str = "postgresql+asyncpg://user:pass@localhost:5432/paintinsp"
    pool_size: int = 5
    echo: bool = False

    @property
    def url(self) -> str:
        if self.backend == "sqlite":
            return f"sqlite+aiosqlite:///{self.sqlite_path}"
        return self.postgresql_url


# ── API ──────────────────────────────────────────────────────

class ApiConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1
    reload: bool = False
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    max_upload_size_mb: int = 100
    dashboard_dir: str = "dashboard"


# ── Logging ──────────────────────────────────────────────────

class LoggingConfig(BaseModel):
    level: str = "INFO"
    log_dir: str = "logs"
    json_format: bool = False


# ── Reporting ────────────────────────────────────────────────

class ReportingConfig(BaseModel):
    output_dir: str = "results"
    formats: list[str] = Field(default_factory=lambda: ["json", "txt"])
    include_annotated_image: bool = True
    company_name: str = "PaintInsp AI"


# ── Root config ──────────────────────────────────────────────

class AppConfig(BaseModel):
    environment: str = "production"
    version: str = "1.0.0"
    data_dir: str = "data"

    defects: DefectsConfig = Field(default_factory=DefectsConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    camera: CameraConfig = Field(default_factory=CameraConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    reporting: ReportingConfig = Field(default_factory=ReportingConfig)
