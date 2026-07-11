"""Image utility helpers."""
from __future__ import annotations

import base64
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def load_image(path: str | Path) -> np.ndarray:
    """Load an image file as a BGR numpy array."""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {path}")
    return img


def bytes_to_image(data: bytes) -> np.ndarray:
    """Decode raw bytes into a BGR numpy array."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Cannot decode image from bytes")
    return img


def image_to_bytes(image: np.ndarray, ext: str = ".jpg", quality: int = 92) -> bytes:
    """Encode a BGR numpy array to JPEG/PNG bytes."""
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext.lower() in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, image, params)
    if not ok:
        raise RuntimeError("Failed to encode image")
    return buf.tobytes()


def image_to_base64(image: np.ndarray, ext: str = ".jpg") -> str:
    """Encode a BGR numpy array as a base64 data-URI string."""
    raw = image_to_bytes(image, ext)
    mime = "image/jpeg" if ext.lower() in (".jpg", ".jpeg") else "image/png"
    return f"data:{mime};base64,{base64.b64encode(raw).decode()}"


def pil_to_cv2(pil_img: Image.Image) -> np.ndarray:
    """Convert PIL Image (RGB) to BGR numpy array."""
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def cv2_to_pil(cv_img: np.ndarray) -> Image.Image:
    """Convert BGR numpy array to PIL Image (RGB)."""
    return Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))


def collect_images(folder: str | Path, recursive: bool = True) -> list[Path]:
    """Return all image file paths in a folder."""
    folder = Path(folder)
    pattern = "**/*" if recursive else "*"
    return sorted(
        p for p in folder.glob(pattern)
        if p.suffix.lower() in _IMAGE_EXTENSIONS
    )


def save_image(image: np.ndarray, path: str | Path, quality: int = 95) -> None:
    """Save BGR numpy array to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else []
    cv2.imwrite(str(path), image, params)


def resize_image(image: np.ndarray, width: int | None = None, height: int | None = None) -> np.ndarray:
    """Resize image while preserving aspect ratio if only one dim given."""
    h, w = image.shape[:2]
    if width is None and height is None:
        return image
    if width is None:
        scale = height / h  # type: ignore[operator]
        width = int(w * scale)
    elif height is None:
        scale = width / w
        height = int(h * scale)
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)


def compute_iou(box1: tuple, box2: tuple) -> float:
    """Compute IoU between two xyxy bounding boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return inter / (a1 + a2 - inter + 1e-6)
