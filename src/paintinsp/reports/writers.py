"""JSON and text report generators."""
from __future__ import annotations

import json
import textwrap
from datetime import datetime, timezone
from pathlib import Path

from paintinsp.models.base import InspectionResult


def write_json_report(result: InspectionResult, output_path: Path) -> Path:
    """Write a complete JSON inspection report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = result.to_dict()
    data["generated_at"] = datetime.now(tz=timezone.utc).isoformat()
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return output_path


def write_text_report(result: InspectionResult, output_path: Path) -> Path:
    """Write a human-readable text inspection report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = result.image_size
    lines = [
        "=" * 70,
        "  PAINT SURFACE INSPECTION REPORT",
        "=" * 70,
        f"  Decision      : {result.decision}",
        f"  Grade         : {result.grade}",
        f"  Severity      : {result.overall_severity:.2f} / 10.0",
        f"  Defects Found : {result.defect_count}",
        f"  Defect Area   : {result.total_defect_area_mm2:.1f} mm²",
        f"  Repair Cost   : Rs. {result.estimated_repair_cost:.2f}",
        f"  Image         : {result.image_path or 'N/A'}  ({w}×{h}px)",
        f"  Pre-process   : {result.preprocessing_time_ms:.1f} ms",
        f"  Inference     : {result.inference_time_ms:.1f} ms",
        f"  Total Time    : {result.total_time_ms:.1f} ms",
        f"  Generated     : {datetime.now(tz=timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "",
    ]

    if result.rule_violations:
        lines += ["─" * 70, "  RULE VIOLATIONS", "─" * 70]
        for v in result.rule_violations:
            lines.append(f"  ✗  {v}")
        lines.append("")

    if result.defects:
        lines += ["─" * 70, "  DETECTED DEFECTS", "─" * 70]
        for i, d in enumerate(result.defects, 1):
            bbox_str = (
                f"[{d.bbox[0]:.0f},{d.bbox[1]:.0f},{d.bbox[2]:.0f},{d.bbox[3]:.0f}]"
                if d.bbox else "N/A"
            )
            lines += [
                f"  [{i:02d}] {d.display_name}",
                f"       Confidence  : {d.confidence:.1%}",
                f"       Source      : {d.source_model}",
                f"       BBox        : {bbox_str}",
                f"       Area        : {d.area_mm2:.1f} mm²" if d.area_mm2 else "       Area        : N/A",
                f"       Length×Width: {d.length_mm:.1f}mm × {d.width_mm:.1f}mm" if d.length_mm else "",
                f"       Severity    : {d.severity_score:.2f}",
                f"       Repair Cost : Rs. {d.estimated_repair_cost:.2f}",
                "",
            ]

    lines += ["=" * 70, ""]
    with output_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return output_path


def write_csv_report(result: InspectionResult, output_path: Path) -> Path:
    """Write a CSV table of defects (one row per defect)."""
    import csv
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "class", "display_name", "confidence", "source_model",
        "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
        "area_mm2", "length_mm", "width_mm", "perimeter_mm",
        "circularity", "aspect_ratio", "distance_from_edge_mm",
        "severity_score", "estimated_repair_cost",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for d in result.defects:
            writer.writerow({
                "class": d.defect_class,
                "display_name": d.display_name,
                "confidence": round(d.confidence, 4),
                "source_model": d.source_model,
                "bbox_x1": d.bbox[0] if d.bbox else "",
                "bbox_y1": d.bbox[1] if d.bbox else "",
                "bbox_x2": d.bbox[2] if d.bbox else "",
                "bbox_y2": d.bbox[3] if d.bbox else "",
                "area_mm2": round(d.area_mm2, 2) if d.area_mm2 else "",
                "length_mm": round(d.length_mm, 2) if d.length_mm else "",
                "width_mm": round(d.width_mm, 2) if d.width_mm else "",
                "perimeter_mm": round(d.perimeter_mm, 2) if d.perimeter_mm else "",
                "circularity": round(d.circularity, 4) if d.circularity else "",
                "aspect_ratio": round(d.aspect_ratio, 4) if d.aspect_ratio else "",
                "distance_from_edge_mm": round(d.distance_from_edge_mm, 2) if d.distance_from_edge_mm else "",
                "severity_score": round(d.severity_score, 4),
                "estimated_repair_cost": round(d.estimated_repair_cost, 2),
            })
    return output_path
