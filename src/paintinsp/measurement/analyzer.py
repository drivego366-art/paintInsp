"""
Physical defect measurement analyzer.

Converts pixel-level detections into real-world measurements:
area, length, width, perimeter, circularity, aspect ratio,
distance from edge, severity score, and repair cost estimate.
"""
from __future__ import annotations

import logging
import math

import cv2
import numpy as np

from paintinsp.config.schema import CalibrationConfig, DefectsConfig
from paintinsp.models.base import DefectPrediction

logger = logging.getLogger("paintinsp.measurement")

_MM_PER_PIXEL_DEFAULT = 0.1   # 10 pixels/mm = 0.1 mm/pixel


class MeasurementAnalyzer:
    """
    Enriches DefectPrediction objects with physical measurements.

    Measurement flow for each defect:
      1. Extract contour from mask (or approximate from bbox)
      2. Compute pixel-space measurements
      3. Convert to mm using pixels_per_mm calibration
      4. Compute severity score (0–10)
      5. Estimate repair cost in USD
    """

    def __init__(
        self,
        pixels_per_mm: float = 10.0,
        defect_configs: DefectsConfig | None = None,
    ) -> None:
        self._ppm = pixels_per_mm
        self._mm_per_px = 1.0 / max(pixels_per_mm, 1e-6)
        self._defect_configs = defect_configs

    @classmethod
    def from_config(
        cls,
        defect_configs: DefectsConfig,
        calibration: CalibrationConfig,
    ) -> "MeasurementAnalyzer":
        ppm = calibration.pixels_per_mm if calibration.enabled else 10.0
        return cls(pixels_per_mm=ppm, defect_configs=defect_configs)

    # ── Public API ───────────────────────────────────────────

    def analyze(
        self,
        image: np.ndarray,
        predictions: list[DefectPrediction],
    ) -> list[DefectPrediction]:
        """Enrich each prediction with physical measurements in-place."""
        h, w = image.shape[:2]
        for pred in predictions:
            try:
                self._measure_one(pred, image_shape=(h, w))
            except Exception as exc:
                logger.debug("measurement_failed", extra={"class": pred.defect_class, "error": str(exc)})
        return predictions

    # ── Per-defect measurement ───────────────────────────────

    def _measure_one(self, pred: DefectPrediction, image_shape: tuple[int, int]) -> None:
        h, w = image_shape

        # Build binary mask from segmentation or approximate from bbox
        mask = self._get_mask(pred, image_shape)

        # ── Pixel measurements via contour ─────────────────
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            # Fall back to bbox
            if pred.bbox is not None:
                x1, y1, x2, y2 = pred.bbox
                bw, bh = abs(x2 - x1), abs(y2 - y1)
                area_px = bw * bh
                pred.area_px = area_px
                pred.area_mm2 = area_px * self._mm_per_px ** 2
                pred.length_mm = max(bw, bh) * self._mm_per_px
                pred.width_mm = min(bw, bh) * self._mm_per_px
                pred.perimeter_mm = 2 * (bw + bh) * self._mm_per_px
                pred.circularity = 1.0 if bw == bh else bw / max(bh, 1e-6)
                pred.aspect_ratio = max(bw, bh) / max(min(bw, bh), 1e-6)
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                dist_px = min(cx, w - cx, cy, h - cy)
                pred.distance_from_edge_mm = dist_px * self._mm_per_px
            self._compute_severity_cost(pred)
            return

        cnt = max(contours, key=cv2.contourArea)
        area_px = float(cv2.contourArea(cnt))
        perimeter_px = float(cv2.arcLength(cnt, True))

        pred.area_px = area_px
        pred.area_mm2 = area_px * self._mm_per_px ** 2
        pred.perimeter_mm = perimeter_px * self._mm_per_px

        # Circularity: 4π·Area / Perimeter²
        if perimeter_px > 0:
            pred.circularity = (4 * math.pi * area_px) / (perimeter_px ** 2)
        else:
            pred.circularity = 0.0

        # Oriented bounding rectangle for L/W
        rect = cv2.minAreaRect(cnt)
        rw, rh = rect[1]
        pred.length_mm = max(rw, rh) * self._mm_per_px
        pred.width_mm = min(rw, rh) * self._mm_per_px
        pred.aspect_ratio = max(rw, rh) / max(min(rw, rh), 1e-6)

        # Distance from nearest image edge
        M = cv2.moments(cnt)
        if M["m00"] > 0:
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
        elif pred.bbox is not None:
            cx = (pred.bbox[0] + pred.bbox[2]) / 2
            cy = (pred.bbox[1] + pred.bbox[3]) / 2
        else:
            cx, cy = w / 2, h / 2
        dist_px = min(cx, w - cx, cy, h - cy)
        pred.distance_from_edge_mm = max(0.0, dist_px * self._mm_per_px)

        self._compute_severity_cost(pred)

    def _get_mask(self, pred: DefectPrediction, image_shape: tuple[int, int]) -> np.ndarray:
        h, w = image_shape
        if pred.mask is not None:
            mask = pred.mask.astype(np.uint8)
            if mask.shape != (h, w):
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            return (mask * 255).astype(np.uint8)

        # Approximate from bbox
        mask = np.zeros((h, w), dtype=np.uint8)
        if pred.bbox is not None:
            x1, y1, x2, y2 = [int(v) for v in pred.bbox]
            mask[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = 255
        return mask

    def _compute_severity_cost(self, pred: DefectPrediction) -> None:
        """Compute severity score (0–10) and repair cost estimate."""
        cfg = None
        if self._defect_configs:
            cfg = self._defect_configs.by_name(pred.defect_class)

        severity_weight = cfg.severity_weight if cfg else 2.0
        repair_cost_per_cm2 = cfg.repair_cost_per_cm2 if cfg else 10.0

        area_cm2 = (pred.area_mm2 or 0.0) / 100.0
        area_factor = math.log1p(area_cm2 * 10) / math.log1p(100)
        severity = min(10.0, severity_weight * (1.0 + area_factor) * pred.confidence)

        pred.severity_score = round(severity, 4)
        pred.estimated_repair_cost = round(area_cm2 * repair_cost_per_cm2 * 84.0, 2)
