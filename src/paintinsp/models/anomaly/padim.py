"""
PaDiM (Patch Distribution Modelling) anomaly detection.

Models normal patch distributions as multivariate Gaussians.
More memory-efficient than PatchCore for large datasets.
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from paintinsp.models.base import BaseModel, DefectPrediction

logger = logging.getLogger("paintinsp.models.padim")


class PaDiM(BaseModel):
    """PaDiM — parametric anomaly detection via patch Gaussian modelling."""

    def __init__(
        self,
        weights_path: str = "weights/padim.pt",
        backbone: str = "wide_resnet50_2",
        input_size: tuple[int, int] = (256, 256),
        score_threshold: float = 0.5,
        device: str = "cpu",
    ) -> None:
        super().__init__(model_type="anomaly", algorithm="padim")
        self._weights_path = Path(weights_path)
        self._backbone = backbone
        self._input_size = input_size
        self._threshold = score_threshold
        self._device = device
        self._means: np.ndarray | None = None
        self._inv_covs: list[np.ndarray] | None = None
        self._feature_extractor: Any = None

    def load(self, model_path: Path | str | None = None) -> None:
        path = Path(model_path or self._weights_path)
        self._build_feature_extractor()

        if path.exists():
            try:
                with open(str(path), "rb") as f:
                    state = pickle.load(f)
                self._means = state.get("means")
                self._inv_covs = state.get("inv_covs")
                self._threshold = state.get("threshold", self._threshold)
                logger.info("padim_loaded", extra={"path": str(path)})
            except Exception as exc:
                logger.warning("padim_load_failed", extra={"error": str(exc)})
        else:
            logger.warning("padim_weights_not_found", extra={"path": str(path)})

        self._loaded = True

    def fit(self, good_images: list[np.ndarray]) -> None:
        """Fit Gaussian distributions to normal image patches."""
        all_features: list[np.ndarray] = []
        for img in good_images:
            f = self._extract_features(img)
            all_features.append(f)

        stack = np.stack(all_features, axis=0)   # N × H × W × C
        N, H, W, C = stack.shape
        patches = stack.reshape(N, H * W, C)

        self._means = patches.mean(axis=0)        # (H*W) × C
        centered = patches - self._means[None]    # N × (H*W) × C
        self._inv_covs = []
        for p_idx in range(H * W):
            cov = np.cov(centered[:, p_idx, :].T) + 1e-4 * np.eye(C)
            self._inv_covs.append(np.linalg.inv(cov))

        logger.info("padim_fitted", extra={"patches": H * W})

    def predict(self, image: np.ndarray, **kwargs: Any) -> list[DefectPrediction]:
        if not self._loaded:
            raise RuntimeError("Model not loaded. Call load() first.")

        if self._means is None:
            return []

        features = self._extract_features(image)  # H × W × C
        H, W, C = features.shape
        flat = features.reshape(H * W, C)

        scores = np.zeros(H * W)
        for i, (f, mu, inv_cov) in enumerate(
            zip(flat, self._means, self._inv_covs or [])  # type: ignore[arg-type]
        ):
            diff = f - mu
            scores[i] = float(diff @ inv_cov @ diff)

        image_score = float(scores.max())
        if image_score < self._threshold:
            return []

        return [
            DefectPrediction(
                defect_class="anomaly",
                display_name="Unknown Anomaly (PaDiM)",
                confidence=min(1.0, image_score / (self._threshold * 2)),
                source_model="padim",
                anomaly_score=image_score,
            )
        ]

    def _build_feature_extractor(self) -> None:
        try:
            import torch
            import torchvision.models as tvm

            backbone = getattr(tvm, self._backbone, tvm.wide_resnet50_2)
            net = backbone(weights="DEFAULT")
            self._feature_extractor = torch.nn.Sequential(
                *list(net.children())[:-2]
            ).to(self._device)
            self._feature_extractor.eval()
        except ImportError:
            self._feature_extractor = None

    def _extract_features(self, image: np.ndarray) -> np.ndarray:
        try:
            import torch
            import torchvision.transforms.functional as TF
            from PIL import Image as PILImage

            pil = PILImage.fromarray(image[..., ::-1])
            pil = pil.resize(self._input_size)
            tensor = TF.to_tensor(pil).unsqueeze(0).to(self._device)

            with torch.no_grad():
                feat = self._feature_extractor(tensor)

            # B×C×H×W → H×W×C
            return feat[0].permute(1, 2, 0).cpu().numpy()
        except Exception:
            return np.zeros((8, 8, 64), dtype=np.float32)
