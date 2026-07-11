"""
paint-inspect CLI — inspect a single image, folder, or video.

Usage:
    paint-inspect --image panel.jpg
    paint-inspect --image panel.jpg --output results/ --format json,txt
    paint-inspect --folder panels/ --output results/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="paint-inspect",
        description="AI-powered paint surface defect inspection",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", metavar="PATH", help="Single image to inspect")
    group.add_argument("--folder", metavar="PATH", help="Folder of images to inspect")
    group.add_argument("--video", metavar="PATH", help="Video file to inspect frame by frame")

    parser.add_argument("--output", "-o", metavar="DIR", default="results",
                        help="Output directory (default: results)")
    parser.add_argument("--format", "-f", metavar="FORMATS", default="json,txt",
                        help="Report formats: json,txt,csv (default: json,txt)")
    parser.add_argument("--config", metavar="PATH", default=None,
                        help="Path to config YAML (default: configs/default.yaml)")
    parser.add_argument("--rules", metavar="PATH", default="configs/rules.yaml",
                        help="Path to rules YAML")
    parser.add_argument("--panel-id", metavar="ID", default=None)
    parser.add_argument("--operator", metavar="NAME", default=None)
    parser.add_argument("--no-annotated", action="store_true",
                        help="Skip saving annotated image")
    parser.add_argument("--frame-skip", type=int, default=5,
                        help="Process every Nth video frame (default: 5)")
    parser.add_argument("--quiet", "-q", action="store_true")

    args = parser.parse_args()

    from paintinsp.config.loader import load_config
    from paintinsp.inference.engine import InspectionEngine
    from paintinsp.utils.logging import setup_logging

    config = load_config(args.config)
    setup_logging(level="WARNING" if args.quiet else "INFO", log_dir="logs")

    engine = InspectionEngine.from_config(config)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    formats = [f.strip() for f in args.format.split(",")]

    if args.image:
        _inspect_single(engine, args.image, output_dir, formats, args, config)
    elif args.folder:
        _inspect_folder(engine, args.folder, output_dir, formats, args, config)
    elif args.video:
        _inspect_video(engine, args.video, output_dir, formats, args, args.frame_skip)


def _inspect_single(engine, image_path, output_dir, formats, args, config):
    from paintinsp.utils.logging import get_logger
    from paintinsp.reports.writers import write_json_report, write_text_report, write_csv_report
    from paintinsp.utils.image_utils import save_image

    logger = get_logger("cli.inspect")
    stem = Path(image_path).stem

    print(f"  Inspecting: {image_path}")
    result = engine.inspect_file(image_path, panel_id=args.panel_id, operator=args.operator)

    # Print summary
    status_sym = "✓" if result.is_pass else "✗"
    print(f"  {status_sym}  {result.decision}  Grade {result.grade}  "
          f"| Defects: {result.defect_count}  "
          f"| Severity: {result.overall_severity:.2f}  "
          f"| Cost: Rs. {result.estimated_repair_cost:.2f}  "
          f"| {result.total_time_ms:.0f}ms")

    if result.rule_violations:
        for v in result.rule_violations:
            print(f"     ⚠ {v}")

    # Save reports
    if "json" in formats:
        p = write_json_report(result, output_dir / f"{stem}_report.json")
        print(f"     ↳ JSON: {p}")
    if "txt" in formats:
        p = write_text_report(result, output_dir / f"{stem}_report.txt")
        print(f"     ↳ TXT: {p}")
    if "csv" in formats:
        p = write_csv_report(result, output_dir / f"{stem}_report.csv")
        print(f"     ↳ CSV: {p}")

    if not args.no_annotated and result.annotated_image is not None:
        ap = output_dir / f"{stem}_annotated.jpg"
        save_image(result.annotated_image, ap)
        print(f"     ↳ Annotated: {ap}")

    sys.exit(0 if result.is_pass else 1)


def _inspect_folder(engine, folder_path, output_dir, formats, args, config):
    from paintinsp.reports.writers import write_json_report, write_text_report
    from paintinsp.utils.image_utils import save_image

    passed = failed = 0
    for result in engine.inspect_folder(folder_path):
        stem = Path(result.image_path or "unknown").stem
        if result.is_pass:
            passed += 1
            sym = "✓"
        else:
            failed += 1
            sym = "✗"
        print(f"  {sym} {stem:40s} | {result.decision} Grade {result.grade} | "
              f"defects={result.defect_count} sev={result.overall_severity:.2f}")

        if "json" in formats:
            write_json_report(result, output_dir / f"{stem}_report.json")
        if "txt" in formats:
            write_text_report(result, output_dir / f"{stem}_report.txt")
        if not args.no_annotated and result.annotated_image is not None:
            save_image(result.annotated_image, output_dir / f"{stem}_annotated.jpg")

    print(f"\n  Summary: {passed} PASS / {failed} FAIL / {passed + failed} total")
    sys.exit(0 if failed == 0 else 1)


def _inspect_video(engine, video_path, output_dir, formats, args, frame_skip):
    print(f"  Inspecting video: {video_path}  (every {frame_skip} frames)")
    from paintinsp.reports.writers import write_json_report
    for i, result in enumerate(engine.inspect_video(video_path, frame_skip=frame_skip)):
        sym = "✓" if result.is_pass else "✗"
        print(f"  {sym} Frame {i * frame_skip:05d} | {result.decision} "
              f"defects={result.defect_count}")
        if "json" in formats:
            write_json_report(result, output_dir / f"frame_{i:05d}_report.json")
