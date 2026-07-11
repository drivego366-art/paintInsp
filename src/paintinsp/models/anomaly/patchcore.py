"""
PatchCore anomaly detection model.

Trains on GOOD (defect-free) images and flags anything that deviates
from the learned normal distribution as an anomaly.
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from paintinsp.models.base import BaseModel, DefectPrediction

logger = logging.getLogger("paintinsp.models.patchcore")


class PatchCore(BaseModel):
    """
    PatchCore anomaly detection.

    Stores patch-level feature embeddings from normal images in a memory bank,
    then measures nearest-neighbour distance at inference time.
    """

    def __init__(
        self,
        weights_path: str = "weights/patchcore.pt",
        backbone: str = "wide_resnet50_2",
        input_size: tuple[int, int] = (256, 256),
        score_threshold: float = 0.5,
        device: str = "cpu",
    ) -> None:
        super().__init__(model_type="anomaly", algorithm="patchcore")
        self._weights_path = Path(weights_path)
        self._backbone = backbone
        self._input_size = input_size
        self._threshold = score_threshold
        self._device = device
        self._feature_extractor: Any = None
        self._memory_bank: np.ndarray | None = None

    # ── Lifecycle ────────────────────────────────────────────

    def load(self, model_path: Path | str | None = None) -> None:
        path = Path(model_path or self._weights_path)
        self._build_feature_extractor()

        if path.exists():
            try:
                with open(str(path), "rb") as f:
                    state = pickle.load(f)
                self._memory_bank = state.get("memory_bank")
                self._threshold = state.get("threshold", self._threshold)
                logger.info("patchcore_loaded", extra={"path": str(path)})
            except Exception as exc:
                logger.warning("patchcore_load_failed", extra={"error": str(exc)})
        else:
            logger.warning(
                "patchcore_weights_not_found",
                extra={"path": str(path), "detail": "Operating without memory bank — train first"}
            )

        self._loaded = True

    def save(self, path: Path | str | None = None) -> None:
        """Persist memory bank to disk."""
        out = Path(path or self._weights_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(str(out), "wb") as f:
            pickle.dump({
                "memory_bank": self._memory_bank,
                "threshold": self._threshold,
            }, f)
        logger.info("patchcore_saved", extra={"path": str(out)})

    # ── Training ─────────────────────────────────────────────

    def fit(self, good_images: list[np.ndarray]) -> None:
        """Build the memory bank from a list of defect-free images."""
        if self._feature_extractor is None:
            self._build_feature_extractor()

        all_patches: list[np.ndarray] = []
        for img in good_images:
            patches = self._extract_patches(img)
            all_patches.append(patches)

        self._memory_bank = np.concatenate(all_patches, axis=0)
        # Subsample to keep memory manageable (coreset)
        if len(self._memory_bank) > 10_000:
            idx = np.random.choice(len(self._memory_bank), 10_000, replace=False)
            self._memory_bank = self._memory_bank[idx]

        logger.info("patchcore_fitted", extra={"n_patches": len(self._memory_bank)})

    # ── Inference ─────────────────────────────────────────────

    def predict(self, image: np.ndarray, **kwargs: Any) -> list[DefectPrediction]:
        if not self._loaded:
            raise RuntimeError("Model not loaded. Call load() first.")

        if self._memory_bank is None or len(self._memory_bank) == 0:
            logger.warning("patchcore_no_memory_bank")
            return []

        patches = self._extract_patches(image)
        scores = self._compute_anomaly_scores(patches)
        image_score = float(np.max(scores))

        if image_score < self._threshold:
            return []

        normalized = min(1.0, image_score)
        return [
            DefectPrediction(
                defect_class="anomaly",
                display_name="Unknown Anomaly",
                confidence=normalized,
                source_model="patchcore",
                anomaly_score=image_score,
            )
        ]

    # ── Internals ─────────────────────────────────────────────

    def _build_feature_extractor(self) -> None:
        try:
            import torch
            import torchvision.models as tvm

            backbone = getattr(tvm, self._backbone, None)
            if backbone is None:
                backbone = tvm.wide_resnet50_2

            net = backbone(weights="DEFAULT")
            # Remove final classifier — use up to layer3
            self._feature_extractor = torch.nn.Sequential(
                *list(net.children())[:-2]
            ).to(self._device)
            self._feature_extractor.eval()
        except ImportError:
            logger.warning("torch_not_available", extra={"detail": "PatchCore disabled"})
            self._feature_extractor = None

    def _extract_patches(self, image: np.ndarray) -> np.ndarray:
        try:
            import torch
            import torchvision.transforms.functional as TF
            from PIL import Image as PILImage

            pil = PILImage.fromarray(image[..., ::-1])  # BGR → RGB
            pil = pil.resize(self._input_size)
            tensor = TF.to_tensor(pil).unsqueeze(0).to(self._device)

            with torch.no_grad():
                feat = self._feature_extractor(tensor)  # type: ignore[misc]

            # B×C×H×W → (H*W)×C
            b, c, h, w = feat.shape
            return feat[0].permute(1, 2, 0).reshape(-1, c).cpu().numpy()
        except Exception:
            return np.zeros((1, 512), dtype=np.float32)

    def _compute_anomaly_scores(self, test_patches: np.ndarray) -> np.ndarray:
        from sklearn.metrics.pairwise import euclidean_distances
        dists = euclidean_distances(test_patches, self._memory_bank)
        return dists.min(axis=1)
