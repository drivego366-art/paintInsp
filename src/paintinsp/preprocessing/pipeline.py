"""
Image preprocessing pipeline.

Provides composable operations applied to every frame before model inference.
Includes CLAHE, denoising, sharpening, bilateral filtering, and normalization.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from paintinsp.config.schema import PreprocessingConfig

logger = logging.getLogger("paintinsp.preprocessing")


@dataclass
class PreprocessingResult:
    image: np.ndarray
    original_size: tuple[int, int]        # (H, W)
    applied_ops: list[str]


# ── Individual operations ────────────────────────────────────

def apply_clahe(image: np.ndarray, clip_limit: float = 2.0, tile_grid: tuple = (8, 8)) -> np.ndarray:
    """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) in LAB space."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_ch = clahe.apply(l_ch)
    lab = cv2.merge([l_ch, a_ch, b_ch])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def apply_bilateral_filter(image: np.ndarray, d: int = 9, sigma_color: float = 75.0, sigma_space: float = 75.0) -> np.ndarray:
    """Bilateral filter — smooths while preserving edges."""
    return cv2.bilateralFilter(image, d, sigma_color, sigma_space)


def apply_denoise(image: np.ndarray, h: float = 10.0) -> np.ndarray:
    """Non-local means denoising (colour)."""
    return cv2.fastNlMeansDenoisingColored(image, None, h, h, 7, 21)


def apply_sharpen(image: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Unsharp masking sharpening."""
    blurred = cv2.GaussianBlur(image, (0, 0), 3)
    return cv2.addWeighted(image, 1.0 + strength, blurred, -strength, 0)


def apply_normalize(image: np.ndarray,
                    mean: tuple = (0.485, 0.456, 0.406),
                    std: tuple = (0.229, 0.224, 0.225)) -> np.ndarray:
    """ImageNet-style normalization (returns float32 RGB [0,1])."""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
    return rgb


def apply_resize(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize to (W, H) using bilinear interpolation."""
    return cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)


def apply_gamma_correction(image: np.ndarray, gamma: float = 1.2) -> np.ndarray:
    """Apply gamma correction to brighten/darken image."""
    inv_gamma = 1.0 / gamma
    table = np.array([(i / 255.0) ** inv_gamma * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(image, table)


def apply_hist_equalize(image: np.ndarray) -> np.ndarray:
    """Histogram equalization on the V channel of HSV."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv[:, :, 2] = cv2.equalizeHist(hsv[:, :, 2])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


# ── Pipeline ─────────────────────────────────────────────────

class PreprocessingPipeline:
    """
    Composable preprocessing pipeline for paint surface images.

    Operations are applied in fixed order:
      1. Optional resize
      2. CLAHE (contrast enhancement)
      3. Bilateral filter / denoising
      4. Sharpening
      5. Optional normalization
    """

    def __init__(
        self,
        resize_to: tuple[int, int] | None = None,
        clahe: bool = True,
        clahe_clip_limit: float = 2.0,
        clahe_tile_grid: tuple[int, int] = (8, 8),
        denoise: bool = False,
        sharpen: bool = False,
        bilateral_filter: bool = False,
        normalize: bool = False,
    ) -> None:
        self._resize_to = resize_to
        self._clahe = clahe
        self._clahe_clip_limit = clahe_clip_limit
        self._clahe_tile_grid = clahe_tile_grid
        self._denoise = denoise
        self._sharpen = sharpen
        self._bilateral = bilateral_filter
        self._normalize = normalize

    @classmethod
    def from_config(cls, cfg: PreprocessingConfig) -> "PreprocessingPipeline":
        resize = tuple(cfg.resize_to) if cfg.resize_to else None  # type: ignore[arg-type]
        return cls(
            resize_to=resize,
            clahe=cfg.clahe,
            clahe_clip_limit=cfg.clahe_clip_limit,
            clahe_tile_grid=tuple(cfg.clahe_tile_grid),  # type: ignore[arg-type]
            denoise=cfg.denoise,
            sharpen=cfg.sharpen,
            bilateral_filter=cfg.bilateral_filter,
            normalize=cfg.normalize,
        )

    def process(self, image: np.ndarray) -> PreprocessingResult:
        """Apply all enabled preprocessing ops and return the result."""
        h, w = image.shape[:2]
        ops: list[str] = []
        out = image.copy()

        if self._resize_to is not None:
            out = apply_resize(out, self._resize_to)
            ops.append(f"resize({self._resize_to})")

        if self._clahe:
            out = apply_clahe(out, self._clahe_clip_limit, self._clahe_tile_grid)
            ops.append("clahe")

        if self._bilateral:
            out = apply_bilateral_filter(out)
            ops.append("bilateral_filter")

        if self._denoise:
            out = apply_denoise(out)
            ops.append("denoise")

        if self._sharpen:
            out = apply_sharpen(out)
            ops.append("sharpen")

        if self._normalize:
            out = apply_normalize(out)
            ops.append("normalize")

        logger.debug("preprocessing_done", ops=ops)
        return PreprocessingResult(image=out, original_size=(h, w), applied_ops=ops)

    def __repr__(self) -> str:
        ops = []
        if self._resize_to:
            ops.append(f"resize={self._resize_to}")
        if self._clahe:
            ops.append("clahe")
        if self._bilateral:
            ops.append("bilateral")
        if self._denoise:
            ops.append("denoise")
        if self._sharpen:
            ops.append("sharpen")
        if self._normalize:
            ops.append("normalize")
        return f"PreprocessingPipeline([{', '.join(ops)}])"
