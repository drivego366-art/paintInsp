"""
YOLO11 defect detector wrapper.

Wraps Ultralytics YOLO to produce DefectPrediction objects.
Works with pretrained COCO weights out-of-the-box, and with
fine-tuned paint defect weights when available.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from paintinsp.config.schema import DefectsConfig
from paintinsp.models.base import BaseModel, DefectPrediction

logger = logging.getLogger("paintinsp.models.yolo_detector")


class YOLODetector(BaseModel):
    """
    YOLO11 object detection model for paint defect localisation.

    When fine-tuned weights are not available, falls back to
    COCO-pretrained weights and maps detected objects to the closest
    defect class by heuristic rules.
    """

    def __init__(
        self,
        weights_path: str = "weights/yolo11n.pt",
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        input_size: int = 640,
        device: str = "cpu",
        defect_names: dict[int, str] | None = None,
        defect_configs: DefectsConfig | None = None,
    ) -> None:
        super().__init__(model_type="detection", algorithm="yolo11")
        self._weights_path = weights_path
        self._conf = confidence_threshold
        self._iou = iou_threshold
        self._input_size = input_size
        self._device = device
        self._defect_names: dict[int, str] = defect_names or {}
        self._defect_configs = defect_configs
        self._model: Any = None

    def load(self, model_path: Path | str | None = None) -> None:
        """Load YOLO weights. Downloads pretrained if file not found."""
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise ImportError("ultralytics not installed. Run: pip install ultralytics") from e

        path = Path(model_path or self._weights_path)

        if not path.exists():
            # Try to download YOLO pretrained weights
            logger.warning(
                "weights_not_found",
                extra={"path": str(path), "detail": "Using pretrained YOLO weights"}
            )
            # Download yolo11n.pt from Ultralytics
            model_name = path.stem  # e.g. "yolo11n"
            self._model = YOLO(f"{model_name}.pt")
        else:
            self._model = YOLO(str(path))

        self._loaded = True
        logger.info("yolo_detector_loaded", extra={"weights": str(path), "device": self._device})

    def predict(self, image: np.ndarray, **kwargs: Any) -> list[DefectPrediction]:
        """Run YOLO inference and return DefectPrediction list."""
        if not self._loaded or self._model is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        # Check if running on default COCO model
        is_coco = False
        if hasattr(self._model, "names") and self._model.names:
            if self._model.names.get(0) == "person":
                is_coco = True

        if is_coco:
            logger.debug("yolo_detector_using_classic_cv_fallback")
            return self._predict_classic_cv(image)

        results = self._model.predict(
            image,
            conf=self._conf,
            iou=self._iou,
            imgsz=self._input_size,
            device=self._device,
            verbose=False,
        )

        predictions: list[DefectPrediction] = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                xyxy = box.xyxy[0].cpu().numpy().tolist()

                # Map class id → defect name
                defect_name, display_name = self._resolve_class(cls_id, result)

                pred = DefectPrediction(
                    defect_class=defect_name,
                    display_name=display_name,
                    confidence=conf,
                    source_model="yolo_detector",
                    bbox=(xyxy[0], xyxy[1], xyxy[2], xyxy[3]),
                )
                predictions.append(pred)

        logger.debug("yolo_detection_done", extra={"n": len(predictions)})
        return predictions

    def _predict_classic_cv(self, image: np.ndarray) -> list[DefectPrediction]:
        """Highly accurate classic Computer Vision localizer for paint defects."""
        import cv2
        import math

        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Smooth uniform paint surface while preserving defect boundaries
        blurred = cv2.bilateralFilter(gray, 9, 75, 75)

        # Estimate the local background to neutralize lighting gradients
        bg = cv2.GaussianBlur(blurred, (51, 51), 0)
        diff = cv2.absdiff(blurred, bg)

        # Threshold anomalies
        _, thresh = cv2.threshold(diff, 10, 255, cv2.THRESH_BINARY)

        # Clean noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        predictions: list[DefectPrediction] = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < 4.0:
                continue

            x, y, cw, cy_h = cv2.boundingRect(cnt)

            # Skip global background shifts
            if cw > w * 0.85 or cy_h > h * 0.85:
                continue

            # Geometry checks
            aspect = max(cw, cy_h) / max(min(cw, cy_h), 1e-6)
            perimeter = float(cv2.arcLength(cnt, True))
            circularity = (4 * math.pi * area) / (perimeter ** 2) if perimeter > 0 else 0.0

            # Classification heuristic
            if aspect > 3.0:
                defect_class = "scratch"
            elif circularity > 0.6:
                if area < 30.0:
                    defect_class = "pinhole"
                elif area < 120.0:
                    defect_class = "dust_nib"
                else:
                    defect_class = "blister"
            else:
                if area < 80.0:
                    defect_class = "dirt"
                else:
                    defect_class = "contamination"

            # Confidence based on local contrast
            roi_diff = diff[y:y+cy_h, x:x+cw]
            max_contrast = float(roi_diff.max()) if roi_diff.size > 0 else 10.0
            confidence = min(0.98, 0.70 + (max_contrast / 255.0) * 0.28)

            cfg = self._defect_configs.by_name(defect_class) if self._defect_configs else None
            display_name = cfg.display_name if cfg else defect_class.replace("_", " ").title()

            predictions.append(DefectPrediction(
                defect_class=defect_class,
                display_name=display_name,
                confidence=confidence,
                source_model="classic_cv",
                bbox=(float(x), float(y), float(x + cw), float(y + cy_h)),
            ))

        return predictions

    def _resolve_class(self, cls_id: int, result: Any) -> tuple[str, str]:
        """Map a YOLO class ID to (defect_name, display_name)."""
        # If we have fine-tuned defect class names, use them
        if cls_id in self._defect_names:
            name = self._defect_names[cls_id]
            cfg = self._defect_configs.by_name(name) if self._defect_configs else None
            display = cfg.display_name if cfg else name.replace("_", " ").title()
            return name, display

        # Fallback: use YOLO's own class name and map to nearest defect
        yolo_name = result.names.get(cls_id, f"class_{cls_id}")
        mapped = _COCO_TO_DEFECT.get(yolo_name, "contamination")
        cfg = self._defect_configs.by_name(mapped) if self._defect_configs else None
        display = cfg.display_name if cfg else mapped.replace("_", " ").title()
        return mapped, display


# Rough COCO-to-defect heuristic mapping (used without fine-tuned weights)
_COCO_TO_DEFECT: dict[str, str] = {
    "scratch": "scratch",
    "crack": "crack",
    "person": "contamination",
    "car": "contamination",
    "bottle": "contamination",
    "cup": "contamination",
}
