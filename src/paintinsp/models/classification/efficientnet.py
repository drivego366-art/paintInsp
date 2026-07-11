"""
EfficientNet-B4 paint defect classifier.

Fine-grained classification of defect types from cropped ROI images.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from paintinsp.config.schema import DefectsConfig
from paintinsp.models.base import BaseModel, DefectPrediction

logger = logging.getLogger("paintinsp.models.efficientnet")


class EfficientNetClassifier(BaseModel):
    """EfficientNet-B4 classifier for fine-grained defect type classification."""

    def __init__(
        self,
        weights_path: str = "weights/classifier.pth",
        num_classes: int = 27,
        backbone: str = "efficientnet_b4",
        input_size: int = 380,
        device: str = "cpu",
        defect_configs: DefectsConfig | None = None,
    ) -> None:
        super().__init__(model_type="classification", algorithm="efficientnet_b4")
        self._weights_path = Path(weights_path)
        self._num_classes = num_classes
        self._backbone = backbone
        self._input_size = input_size
        self._device = device
        self._defect_configs = defect_configs
        self._model: Any = None

    def load(self, model_path: Path | str | None = None) -> None:
        try:
            import timm
            import torch

            self._model = timm.create_model(
                self._backbone,
                pretrained=True,
                num_classes=self._num_classes,
            ).to(self._device)
            self._model.eval()

            path = Path(model_path or self._weights_path)
            if path.exists():
                state = torch.load(str(path), map_location=self._device)
                self._model.load_state_dict(state, strict=False)
                logger.info("efficientnet_loaded", extra={"weights": str(path)})
            else:
                logger.warning("efficientnet_no_finetuned_weights",
                               extra={"detail": "Using ImageNet pretrained backbone"})

            self._loaded = True
        except ImportError as e:
            raise ImportError("timm not installed. Run: pip install timm") from e

    def predict(self, image: np.ndarray, **kwargs: Any) -> list[DefectPrediction]:
        if not self._loaded or self._model is None:
            raise RuntimeError("Model not loaded.")

        try:
            import torch
            import torchvision.transforms.functional as TF
            from PIL import Image as PILImage

            pil = PILImage.fromarray(image[..., ::-1]).resize((self._input_size, self._input_size))
            tensor = TF.to_tensor(pil).unsqueeze(0).to(self._device)

            with torch.no_grad():
                logits = self._model(tensor)
                probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

            top_idx = int(np.argmax(probs))
            top_conf = float(probs[top_idx])

            if self._defect_configs and top_idx < len(self._defect_configs.classes):
                cls_cfg = self._defect_configs.classes[top_idx]
                name = cls_cfg.name
                display = cls_cfg.display_name
            else:
                name = f"class_{top_idx}"
                display = name.title()

            return [
                DefectPrediction(
                    defect_class=name,
                    display_name=display,
                    confidence=top_conf,
                    source_model="efficientnet_b4",
                )
            ]
        except Exception as exc:
            logger.error("efficientnet_predict_failed", extra={"error": str(exc)})
            return []
