"""
YOLO11 segmentation model wrapper.

Provides pixel-level segmentation masks in addition to bounding boxes.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from paintinsp.config.schema import DefectsConfig
from paintinsp.models.base import BaseModel, DefectPrediction

logger = logging.getLogger("paintinsp.models.yolo_seg")


class YOLOSegmentation(BaseModel):
    """YOLO11-Seg — segmentation model producing bitmask + bbox predictions."""

    def __init__(
        self,
        weights_path: str = "weights/yolo11n-seg.pt",
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: str = "cpu",
        defect_names: dict[int, str] | None = None,
        defect_configs: DefectsConfig | None = None,
    ) -> None:
        super().__init__(model_type="segmentation", algorithm="yolo11_seg")
        self._weights_path = weights_path
        self._conf = confidence_threshold
        self._iou = iou_threshold
        self._device = device
        self._defect_names = defect_names or {}
        self._defect_configs = defect_configs
        self._model: Any = None

    def load(self, model_path: Path | str | None = None) -> None:
        from ultralytics import YOLO

        path = Path(model_path or self._weights_path)
        if not path.exists():
            self._model = YOLO("yolo11n-seg.pt")
        else:
            self._model = YOLO(str(path))

        self._loaded = True
        logger.info("yolo_seg_loaded")

    def predict(self, image: np.ndarray, **kwargs: Any) -> list[DefectPrediction]:
        if not self._loaded or self._model is None:
            raise RuntimeError("Model not loaded.")

        results = self._model.predict(
            image, conf=self._conf, iou=self._iou, device=self._device, verbose=False
        )

        predictions: list[DefectPrediction] = []
        for result in results:
            if result.boxes is None:
                continue
            masks = result.masks
            for i, box in enumerate(result.boxes):
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                xyxy = box.xyxy[0].cpu().numpy().tolist()

                name = self._defect_names.get(cls_id, f"class_{cls_id}")
                cfg = self._defect_configs.by_name(name) if self._defect_configs else None
                display = cfg.display_name if cfg else name.replace("_", " ").title()

                mask = None
                if masks is not None and i < len(masks.data):
                    mask = masks.data[i].cpu().numpy().astype(np.uint8)

                pred = DefectPrediction(
                    defect_class=name,
                    display_name=display,
                    confidence=conf,
                    source_model="yolo_seg",
                    bbox=(xyxy[0], xyxy[1], xyxy[2], xyxy[3]),
                    mask=mask,
                )
                predictions.append(pred)

        return predictions
