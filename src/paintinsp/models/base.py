"""
Core domain data-classes shared across all pipeline stages.

DefectPrediction — a single detected defect from any model.
InspectionResult  — aggregated result for one full panel inspection.
BaseModel         — abstract interface all AI models must implement.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


# ── Defect prediction ────────────────────────────────────────

@dataclass
class DefectPrediction:
    """
    Unified result object for any defect detection, segmentation,
    classification, or anomaly model output.
    """

    # Core classification
    defect_class: str                           # e.g. "scratch"
    display_name: str                           # e.g. "Scratch"
    confidence: float                           # 0.0–1.0
    source_model: str                           # "yolo_detector" | "patchcore" | …

    # Localisation (pixel coords, xyxy format)
    bbox: tuple[float, float, float, float] | None = None

    # Pixel-level mask (H×W binary uint8)
    mask: np.ndarray | None = field(default=None, repr=False)

    # Anomaly-specific
    anomaly_score: float | None = None
    anomaly_map: np.ndarray | None = field(default=None, repr=False)

    # Physical measurements (set by MeasurementAnalyzer)
    area_px: float | None = None
    area_mm2: float | None = None
    length_mm: float | None = None
    width_mm: float | None = None
    perimeter_mm: float | None = None
    circularity: float | None = None
    aspect_ratio: float | None = None
    distance_from_edge_mm: float | None = None

    # Quality scores
    severity_score: float = 0.0
    estimated_repair_cost: float = 0.0

    @property
    def bbox_area_px(self) -> float | None:
        if self.bbox is None:
            return None
        x1, y1, x2, y2 = self.bbox
        return max(0.0, (x2 - x1) * (y2 - y1))

    @property
    def bbox_wh(self) -> tuple[float, float] | None:
        if self.bbox is None:
            return None
        x1, y1, x2, y2 = self.bbox
        return abs(x2 - x1), abs(y2 - y1)

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-friendly dict."""
        return {
            "class": self.defect_class,
            "display_name": self.display_name,
            "confidence": round(self.confidence, 4),
            "source_model": self.source_model,
            "bbox": list(self.bbox) if self.bbox else None,
            "area_mm2": round(self.area_mm2, 3) if self.area_mm2 is not None else None,
            "length_mm": round(self.length_mm, 3) if self.length_mm is not None else None,
            "width_mm": round(self.width_mm, 3) if self.width_mm is not None else None,
            "perimeter_mm": round(self.perimeter_mm, 3) if self.perimeter_mm is not None else None,
            "circularity": round(self.circularity, 4) if self.circularity is not None else None,
            "aspect_ratio": round(self.aspect_ratio, 4) if self.aspect_ratio is not None else None,
            "distance_from_edge_mm": round(self.distance_from_edge_mm, 2)
            if self.distance_from_edge_mm is not None else None,
            "severity_score": round(self.severity_score, 4),
            "estimated_repair_cost": round(self.estimated_repair_cost, 2),
            "anomaly_score": round(self.anomaly_score, 4) if self.anomaly_score is not None else None,
        }


# ── Inspection result ─────────────────────────────────────────

@dataclass
class InspectionResult:
    """Complete result for one panel inspection pass."""

    image_path: str | None = None
    image_size: tuple[int, int] = (0, 0)          # (H, W)
    defects: list[DefectPrediction] = field(default_factory=list)

    decision: str = "UNKNOWN"                      # PASS | FAIL
    grade: str = "A"
    overall_severity: float = 0.0
    total_defect_area_mm2: float = 0.0
    estimated_repair_cost: float = 0.0
    rule_violations: list[str] = field(default_factory=list)

    preprocessing_time_ms: float = 0.0
    inference_time_ms: float = 0.0
    total_time_ms: float = 0.0

    quality_score: int = 100
    ai_summary: str = ""

    # Visual outputs
    annotated_image: np.ndarray | None = field(default=None, repr=False)

    @property
    def defect_count(self) -> int:
        return len(self.defects)

    @property
    def is_pass(self) -> bool:
        return self.decision == "PASS"

    def to_dict(self) -> dict[str, Any]:
        h, w = self.image_size
        return {
            "image_path": self.image_path,
            "image_size": {"height": h, "width": w},
            "decision": self.decision,
            "grade": self.grade,
            "overall_severity": round(self.overall_severity, 4),
            "quality_score": self.quality_score,
            "ai_summary": self.ai_summary,
            "defect_count": self.defect_count,
            "total_defect_area_mm2": round(self.total_defect_area_mm2, 2),
            "estimated_repair_cost": round(self.estimated_repair_cost, 2),
            "rule_violations": self.rule_violations,
            "preprocessing_time_ms": round(self.preprocessing_time_ms, 2),
            "inference_time_ms": round(self.inference_time_ms, 2),
            "total_time_ms": round(self.total_time_ms, 2),
            "defects": [d.to_dict() for d in self.defects],
        }


# ── Abstract model base ──────────────────────────────────────

class BaseModel(ABC):
    """Abstract base class all AI inspection models must implement."""

    def __init__(self, model_type: str, algorithm: str) -> None:
        self.model_type = model_type
        self.algorithm = algorithm
        self._loaded = False

    @abstractmethod
    def load(self, model_path: Path | str | None = None) -> None:
        """Load model weights into memory."""
        ...

    @abstractmethod
    def predict(self, image: np.ndarray, **kwargs: Any) -> list[DefectPrediction]:
        """
        Run inference on a single BGR uint8 image.

        Returns:
            List of DefectPrediction objects (may be empty).
        """
        ...

    def predict_batch(
        self,
        images: list[np.ndarray],
        **kwargs: Any,
    ) -> list[list[DefectPrediction]]:
        """Batch prediction — default calls predict() sequentially."""
        return [self.predict(img, **kwargs) for img in images]

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"type={self.model_type}, algo={self.algorithm}, loaded={self._loaded})"
        )
