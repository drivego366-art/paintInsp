"""
paint-synth CLI — generate synthetic paint defect training data.

Usage:
    paint-synth --output data/synthetic --n-images 500
    paint-synth --output data/synthetic --n-images 1000 --format yolo
"""
from __future__ import annotations

import argparse
import random
import time
import math
import json
from pathlib import Path

import cv2
import numpy as np


DEFECT_TYPES = [
    "scratch", "orange_peel", "blister", "pinhole", "fish_eye",
    "dust_nib", "run", "sag", "crack", "chip", "peeling", "delamination",
    "dry_spray", "overspray", "uneven_spray", "uneven_gloss", "mottling",
    "cloudiness", "solvent_pop", "dirt", "contamination", "burn_through",
    "sink_mark", "paint_bubble", "wrinkle", "water_spot", "corrosion_under_paint",
]


def main() -> None:
    parser = argparse.ArgumentParser(prog="paint-synth",
                                     description="Generate synthetic paint defect images")
    parser.add_argument("--output", "-o", default="data/synthetic")
    parser.add_argument("--n-images", "-n", type=int, default=200)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--format", choices=["yolo", "coco", "voc"], default="yolo")
    parser.add_argument("--defects-per-image", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    out = Path(args.output)
    img_dir = out / "images"
    lbl_dir = out / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n  🎨 Generating {args.n_images} synthetic images → {out}")
    print(f"  Format: {args.format.upper()}  |  Defects/image: {args.defects_per_image}\n")

    t0 = time.time()
    for i in range(args.n_images):
        img, annotations = generate_image(
            width=args.width,
            height=args.height,
            n_defects=args.defects_per_image,
        )
        fname = f"synthetic_{i:06d}"
        cv2.imwrite(str(img_dir / f"{fname}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])

        if args.format == "yolo":
            write_yolo_label(annotations, lbl_dir / f"{fname}.txt", args.width, args.height)

        if (i + 1) % 50 == 0 or i + 1 == args.n_images:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            print(f"  [{i+1:>{len(str(args.n_images))}}/{args.n_images}] "
                  f"{rate:.1f} img/s  |  ETA {(args.n_images - i - 1) / max(rate, 1):.0f}s")

    # Write dataset YAML for YOLO training
    ds_yaml = out / "dataset.yaml"
    ds_yaml.write_text(
        f"path: {out.resolve()}\n"
        f"train: images\n"
        f"val: images\n"
        f"nc: {len(DEFECT_TYPES)}\n"
        f"names: {DEFECT_TYPES}\n",
        encoding="utf-8",
    )
    print(f"\n  ✓ Done! {args.n_images} images in {time.time()-t0:.1f}s")
    print(f"  Dataset YAML: {ds_yaml}")


def generate_image(width: int = 640, height: int = 640, n_defects: int = 3):
    """Generate a synthetic painted surface with random defects."""
    # Base layer — smooth painted surface
    base_h = random.randint(15, 45)
    base_s = random.randint(5, 30)
    base_v = random.randint(180, 240)
    img = np.full((height, width, 3), 0, dtype=np.uint8)
    img[:, :, 0] = base_h
    img[:, :, 1] = base_s
    img[:, :, 2] = base_v
    img = cv2.cvtColor(img, cv2.COLOR_HSV2BGR)

    # Add subtle surface texture
    noise = np.random.randint(-8, 9, (height, width, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (3, 3), 0.8)

    annotations: list[dict] = []
    n_actual = random.randint(1, max(1, n_defects))

    for _ in range(n_actual):
        cls_idx = random.randint(0, len(DEFECT_TYPES) - 1)
        cls_name = DEFECT_TYPES[cls_idx]
        bbox = draw_defect(img, cls_name, width, height)
        if bbox:
            annotations.append({"class_id": cls_idx, "class": cls_name, "bbox": bbox})

    return img, annotations


def draw_defect(img, defect_type: str, W: int, H: int):
    """Draw a synthetic defect on img, return (x, y, w, h) in pixels or None."""
    margin = int(min(W, H) * 0.05)
    cx = random.randint(margin, W - margin)
    cy = random.randint(margin, H - margin)

    if defect_type in ("scratch", "crack", "run"):
        length = random.randint(30, min(W, H) // 3)
        angle = random.uniform(-math.pi, math.pi)
        x2 = int(cx + length * math.cos(angle))
        y2 = int(cy + length * math.sin(angle))
        x2, y2 = max(0, min(W-1, x2)), max(0, min(H-1, y2))
        color = (random.randint(10, 40),) * 3
        thick = random.randint(1, 3)
        cv2.line(img, (cx, cy), (x2, y2), color, thick)
        x1, y1 = min(cx, x2), min(cy, y2)
        bw, bh = max(abs(x2 - cx), 5), max(abs(y2 - cy), 5)
        return (x1, y1, bw, bh)

    elif defect_type in ("blister", "fish_eye", "pinhole", "paint_bubble", "solvent_pop"):
        r = random.randint(4, 25)
        color = tuple(int(c * random.uniform(0.6, 1.4)) for c in
                      (img[cy, cx, 0].item(), img[cy, cx, 1].item(), img[cy, cx, 2].item()))
        color = tuple(max(0, min(255, c)) for c in color)
        cv2.circle(img, (cx, cy), r, color, -1)
        cv2.circle(img, (cx, cy), r, (color[0]//2, color[1]//2, color[2]//2), 1)
        return (max(0, cx - r), max(0, cy - r), 2*r, 2*r)

    elif defect_type in ("dust_nib", "dirt", "contamination"):
        r = random.randint(2, 8)
        dark = (random.randint(10, 60), random.randint(10, 50), random.randint(10, 50))
        cv2.circle(img, (cx, cy), r, dark, -1)
        return (max(0, cx-r), max(0, cy-r), 2*r, 2*r)

    elif defect_type in ("chip", "peeling", "delamination", "burn_through"):
        w = random.randint(15, 60)
        h = random.randint(15, 60)
        pts = np.array([[cx, cy-h//2], [cx+w, cy-h//4], [cx+w//2, cy+h//2], [cx-w//4, cy+h//4]])
        dark = (random.randint(5, 30), random.randint(5, 25), random.randint(5, 25))
        cv2.fillPoly(img, [pts], dark)
        return (cx - w//4, cy - h//2, w, h)

    else:
        # Generic rectangular patch for texture defects
        w = random.randint(20, 80)
        h = random.randint(20, 80)
        x1 = max(0, cx - w//2)
        y1 = max(0, cy - h//2)
        x2 = min(W, x1 + w)
        y2 = min(H, y1 + h)
        overlay = img[y1:y2, x1:x2].copy()
        tint = np.random.randint(-25, 26, overlay.shape, dtype=np.int16)
        img[y1:y2, x1:x2] = np.clip(overlay.astype(np.int16) + tint, 0, 255).astype(np.uint8)
        return (x1, y1, x2 - x1, y2 - y1)


def write_yolo_label(annotations: list[dict], path: Path, W: int, H: int) -> None:
    lines = []
    for ann in annotations:
        x, y, w, h = ann["bbox"]
        cx = (x + w / 2) / W
        cy = (y + h / 2) / H
        nw = w / W
        nh = h / H
        cx = max(0.0, min(1.0, cx))
        cy = max(0.0, min(1.0, cy))
        nw = max(0.001, min(1.0, nw))
        nh = max(0.001, min(1.0, nh))
        lines.append(f"{ann['class_id']} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
