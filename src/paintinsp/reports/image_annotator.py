"""
Image annotator — draws defect overlays on inspection images.

Produces professional annotated images with:
- Colour-coded bounding boxes per defect class
- Semi-transparent filled regions
- Labels with class name, confidence, and severity
- Summary header bar
- Grade badge
"""
from __future__ import annotations

import logging

import cv2
import numpy as np

from paintinsp.config.schema import DefectsConfig
from paintinsp.models.base import DefectPrediction, InspectionResult

logger = logging.getLogger("paintinsp.reports.annotator")

_FONT = cv2.FONT_HERSHEY_DUPLEX
_FONT_SCALE = 0.55
_FONT_THICK = 1
_BOX_THICK = 2
_ALPHA = 0.25   # fill transparency

_GRADE_COLORS = {
    "A": (50, 220, 50),
    "B": (50, 200, 220),
    "C": (220, 200, 50),
    "D": (50, 50, 220),
}

_DECISION_COLORS = {
    "PASS": (50, 220, 50),
    "FAIL": (50, 50, 220),
}


class ImageAnnotator:
    """Draws defect detection results onto the source image."""

    def __init__(self, defect_configs: DefectsConfig) -> None:
        self._defect_configs = defect_configs

    def annotate(self, image: np.ndarray, result: InspectionResult) -> np.ndarray:
        """Return a new annotated copy of `image`."""
        out = image.copy()

        # Draw each defect
        for pred in result.defects:
            self._draw_defect(out, pred)

        # Draw header bar
        self._draw_header(out, result)

        return out

    # ── Per-defect drawing ───────────────────────────────────

    def _draw_defect(self, img: np.ndarray, pred: DefectPrediction) -> None:
        color = self._get_color(pred.defect_class)

        if pred.bbox is not None:
            x1, y1, x2, y2 = (int(v) for v in pred.bbox)
            h, w = img.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)

            # Semi-transparent fill
            overlay = img.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
            cv2.addWeighted(overlay, _ALPHA, img, 1 - _ALPHA, 0, img)

            # Bounding box outline
            cv2.rectangle(img, (x1, y1), (x2, y2), color, _BOX_THICK)

            # Label background
            label = f"{pred.display_name} {pred.confidence:.0%}"
            if pred.severity_score > 0:
                label += f" | sev:{pred.severity_score:.1f}"

            (tw, th), _ = cv2.getTextSize(label, _FONT, _FONT_SCALE, _FONT_THICK)
            tag_y1 = max(0, y1 - th - 8)
            tag_y2 = y1
            cv2.rectangle(img, (x1, tag_y1), (x1 + tw + 8, tag_y2), color, -1)
            cv2.putText(img, label, (x1 + 4, tag_y2 - 3), _FONT, _FONT_SCALE,
                        (255, 255, 255), _FONT_THICK, cv2.LINE_AA)

        # Segmentation mask overlay
        if pred.mask is not None:
            mask = pred.mask.astype(np.uint8)
            if mask.shape != img.shape[:2]:
                mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            colored_mask = np.zeros_like(img)
            colored_mask[mask > 0] = color
            cv2.addWeighted(colored_mask, 0.35, img, 1.0, 0, img)

    # ── Header bar ───────────────────────────────────────────

    def _draw_header(self, img: np.ndarray, result: InspectionResult) -> None:
        h, w = img.shape[:2]
        bar_h = 48

        # Dark semi-transparent header
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, bar_h), (20, 20, 30), -1)
        cv2.addWeighted(overlay, 0.80, img, 0.20, 0, img)

        # Decision badge
        dec_color = _DECISION_COLORS.get(result.decision, (180, 180, 180))
        dec_text = f" {result.decision} "
        (dw, dh), _ = cv2.getTextSize(dec_text, _FONT, 0.75, 2)
        cv2.rectangle(img, (8, 6), (8 + dw + 4, 6 + dh + 8), dec_color, -1)
        cv2.putText(img, dec_text, (10, 6 + dh + 2), _FONT, 0.75, (10, 10, 10), 2, cv2.LINE_AA)

        # Grade badge
        grade_color = _GRADE_COLORS.get(result.grade, (180, 180, 180))
        grade_text = f" Grade {result.grade} "
        x_off = 8 + dw + 16
        (gw, gh), _ = cv2.getTextSize(grade_text, _FONT, 0.65, 1)
        cv2.rectangle(img, (x_off, 6), (x_off + gw + 4, 6 + gh + 8), grade_color, -1)
        cv2.putText(img, grade_text, (x_off + 2, 6 + gh + 2), _FONT, 0.65, (10, 10, 10), 1, cv2.LINE_AA)

        # Stats text
        stats = (
            f"Defects: {result.defect_count}  |  "
            f"Severity: {result.overall_severity:.1f}  |  "
            f"Area: {result.total_defect_area_mm2:.0f}mm²  |  "
            f"Cost: INR {result.estimated_repair_cost:.2f}  |  "
            f"{result.inference_time_ms:.0f}ms"
        )
        cv2.putText(img, stats, (x_off + gw + 24, bar_h - 14), _FONT, 0.45,
                    (200, 200, 200), 1, cv2.LINE_AA)

    # ── Helper ───────────────────────────────────────────────

    def _get_color(self, defect_class: str) -> tuple[int, int, int]:
        cfg = self._defect_configs.by_name(defect_class)
        if cfg:
            r, g, b = cfg.color
            return (b, g, r)   # BGR for OpenCV
        # fallback hash-based color
        h = hash(defect_class) % (256 ** 3)
        return (h & 0xFF, (h >> 8) & 0xFF, (h >> 16) & 0xFF)
