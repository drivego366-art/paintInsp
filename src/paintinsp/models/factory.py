"""
Model factory — creates and configures AI models from AppConfig.
"""
from __future__ import annotations

import logging
from pathlib import Path

from paintinsp.config.schema import AppConfig
from paintinsp.models.base import BaseModel

logger = logging.getLogger("paintinsp.models.factory")


class ModelFactory:
    """Instantiates AI models from config without tight coupling."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config

    # ── Detection ────────────────────────────────────────────

    def create_detector(self, load: bool = True) -> BaseModel:
        from paintinsp.models.detection.yolo_detector import YOLODetector

        det_cfg = self._config.models.detection
        defect_names = self._config.defects.id_to_name

        model = YOLODetector(
            weights_path=det_cfg.weights_path,
            confidence_threshold=det_cfg.confidence_threshold,
            iou_threshold=det_cfg.iou_threshold,
            input_size=det_cfg.input_size,
            device=self._resolve_device(det_cfg.device),
            defect_names=defect_names,
            defect_configs=self._config.defects,
        )
        if load:
            model.load()
        return model

    # ── Segmentation ─────────────────────────────────────────

    def create_segmentation_model(self, load: bool = True) -> BaseModel:
        from paintinsp.models.segmentation.yolo_seg import YOLOSegmentation

        seg_cfg = self._config.models.segmentation
        model = YOLOSegmentation(
            weights_path=seg_cfg.weights_path,
            confidence_threshold=seg_cfg.confidence_threshold,
            iou_threshold=seg_cfg.iou_threshold,
            device=self._resolve_device(seg_cfg.device),
            defect_names=self._config.defects.id_to_name,
            defect_configs=self._config.defects,
        )
        if load:
            model.load()
        return model

    # ── Classification ───────────────────────────────────────

    def create_classifier(self, load: bool = True) -> BaseModel:
        from paintinsp.models.classification.efficientnet import EfficientNetClassifier

        cls_cfg = self._config.models.classification
        model = EfficientNetClassifier(
            weights_path=cls_cfg.weights_path,
            num_classes=len(self._config.defects.classes),
            backbone=cls_cfg.backbone,
            input_size=cls_cfg.input_size,
            device=self._resolve_device(cls_cfg.device),
            defect_configs=self._config.defects,
        )
        if load:
            model.load()
        return model

    # ── Anomaly ──────────────────────────────────────────────

    def create_anomaly_model(self, load: bool = True) -> BaseModel:
        algo = self._config.models.anomaly.algorithm.lower()
        an_cfg = self._config.models.anomaly
        device = self._resolve_device(an_cfg.device)

        if algo == "padim":
            from paintinsp.models.anomaly.padim import PaDiM
            model = PaDiM(
                weights_path=an_cfg.weights_path,
                backbone=an_cfg.backbone,
                input_size=tuple(an_cfg.input_size),  # type: ignore[arg-type]
                score_threshold=an_cfg.score_threshold,
                device=device,
            )
        else:  # default patchcore
            from paintinsp.models.anomaly.patchcore import PatchCore
            model = PatchCore(
                weights_path=an_cfg.weights_path,
                backbone=an_cfg.backbone,
                input_size=tuple(an_cfg.input_size),  # type: ignore[arg-type]
                score_threshold=an_cfg.score_threshold,
                device=device,
            )

        if load:
            model.load()
        return model

    # ── Helpers ──────────────────────────────────────────────

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device == "auto":
            try:
                import torch
                return "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return device
