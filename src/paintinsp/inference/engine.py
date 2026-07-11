"""
Core Inference Engine.

Orchestrates the full 7-stage inspection pipeline:
  Preprocessing → Detection → Segmentation → Classification
  → Anomaly → Measurement → Decision → Annotation

Supports single image, batch, folder, video, and live camera modes.
"""
from __future__ import annotations

import time
import logging
from pathlib import Path
from typing import Any, Generator

import cv2
import numpy as np

from paintinsp.config.schema import AppConfig
from paintinsp.decision.engine import DecisionEngine
from paintinsp.measurement.analyzer import MeasurementAnalyzer
from paintinsp.models.base import BaseModel, DefectPrediction, InspectionResult
from paintinsp.preprocessing.pipeline import PreprocessingPipeline
from paintinsp.reports.image_annotator import ImageAnnotator
from paintinsp.utils.image_utils import collect_images, load_image, bytes_to_image
from paintinsp.utils.logging import TimingContext

logger = logging.getLogger("paintinsp.inference")


class InspectionEngine:
    """
    Production inference engine for paint surface inspection.

    Example::

        engine = InspectionEngine.from_config(config)
        result = engine.inspect_image(image)
        print(result.decision, result.defect_count)
    """

    def __init__(
        self,
        config: AppConfig,
        detector: BaseModel | None = None,
        segmentation_model: BaseModel | None = None,
        classifier: BaseModel | None = None,
        anomaly_model: BaseModel | None = None,
        decision_engine: DecisionEngine | None = None,
        measurement_analyzer: MeasurementAnalyzer | None = None,
        preprocessing_pipeline: PreprocessingPipeline | None = None,
    ) -> None:
        self._config = config
        self._detector = detector
        self._seg_model = segmentation_model
        self._classifier = classifier
        self._anomaly_model = anomaly_model

        self._decision_engine = decision_engine or DecisionEngine.from_yaml("configs/rules.yaml")
        self._measurement_analyzer = measurement_analyzer or MeasurementAnalyzer.from_config(
            config.defects, config.camera.calibration
        )
        self._preprocessing = preprocessing_pipeline or PreprocessingPipeline.from_config(
            config.preprocessing
        )
        self._annotator = ImageAnnotator(config.defects)

    @classmethod
    def from_config(cls, config: AppConfig) -> "InspectionEngine":
        """Build engine from config, loading all enabled models."""
        from paintinsp.models.factory import ModelFactory
        factory = ModelFactory(config)

        detector = seg_model = classifier = anomaly_model = None

        if config.models.enable_detection:
            try:
                detector = factory.create_detector(load=True)
                logger.info("detector_loaded")
            except Exception as exc:
                logger.warning(f"detector_load_failed: {exc}")

        if config.models.enable_segmentation:
            try:
                seg_model = factory.create_segmentation_model(load=True)
                logger.info("segmentation_model_loaded")
            except Exception as exc:
                logger.warning(f"seg_model_load_failed: {exc}")

        if config.models.enable_classification:
            try:
                classifier = factory.create_classifier(load=True)
                logger.info("classifier_loaded")
            except Exception as exc:
                logger.warning(f"classifier_load_failed: {exc}")

        if config.models.enable_anomaly:
            try:
                anomaly_model = factory.create_anomaly_model(load=True)
                logger.info("anomaly_model_loaded")
            except Exception as exc:
                logger.warning(f"anomaly_model_load_failed: {exc}")

        return cls(
            config=config,
            detector=detector,
            segmentation_model=seg_model,
            classifier=classifier,
            anomaly_model=anomaly_model,
        )

    # ── Core inspection ──────────────────────────────────────

    def inspect_image(
        self,
        image: np.ndarray,
        image_path: str | None = None,
        panel_id: str | None = None,
        operator: str | None = None,
    ) -> InspectionResult:
        """Inspect a single BGR image and return a complete InspectionResult."""
        t_total = time.perf_counter()
        h, w = image.shape[:2]
        result = InspectionResult(image_path=image_path, image_size=(h, w))

        # ── Stage 1: Preprocessing ───────────────────────────
        with TimingContext("preprocessing") as t_pre:
            prep = self._preprocessing.process(image)
            preprocessed = prep.image
        result.preprocessing_time_ms = t_pre.elapsed_ms

        # ── Stage 2: Multi-model inference ───────────────────
        all_predictions: list[DefectPrediction] = []

        with TimingContext("inference") as t_inf:
            # Detection
            if self._detector is not None and self._detector.is_loaded:
                try:
                    preds = self._detector.predict(preprocessed)
                    all_predictions.extend(preds)
                except Exception as exc:
                    logger.error(f"detection_failed: {exc}")

            # Segmentation (merges masks into detections)
            if self._seg_model is not None and self._seg_model.is_loaded:
                try:
                    seg_preds = self._seg_model.predict(preprocessed)
                    all_predictions = self._merge_seg(all_predictions, seg_preds)
                except Exception as exc:
                    logger.error(f"segmentation_failed: {exc}")

            # Anomaly (complementary — only if no detections)
            if self._anomaly_model is not None and self._anomaly_model.is_loaded:
                try:
                    an_preds = self._anomaly_model.predict(preprocessed)
                    if not all_predictions:
                        all_predictions.extend(an_preds)
                except Exception as exc:
                    logger.error(f"anomaly_failed: {exc}")

        result.inference_time_ms = t_inf.elapsed_ms

        # ── Stage 3: Measurement enrichment ──────────────────
        all_predictions = self._measurement_analyzer.analyze(
            image=image, predictions=all_predictions
        )

        # ── Stage 4: Decision ─────────────────────────────────
        dec = self._decision_engine.evaluate(all_predictions, image_size=(h, w))
        result.decision = dec.decision
        result.grade = dec.grade
        result.overall_severity = dec.overall_severity
        result.rule_violations = [v.description for v in dec.violations]

        # ── Stage 5: Aggregate stats ──────────────────────────
        result.defects = all_predictions
        result.total_defect_area_mm2 = sum(p.area_mm2 or 0.0 for p in all_predictions)
        result.estimated_repair_cost = sum(p.estimated_repair_cost for p in all_predictions)

        # Quality Score & AI Summary
        score = 100 - (len(all_predictions) * 8) - int(result.overall_severity * 10)
        result.quality_score = max(0, min(100, score))

        if not all_predictions:
            result.ai_summary = "Coating meets all industrial quality standards. Surface uniform with no visible defects."
        else:
            classes = list(set(p.defect_class.replace("_", " ") for p in all_predictions))
            if len(classes) == 1:
                result.ai_summary = f"Coating presents localized {classes[0]} anomalies. Surface requires targeted remediation to meet standards."
            else:
                result.ai_summary = f"Coating presents widespread {', '.join(classes[:-1])} and {classes[-1]} irregularities. Surface requires full remediation to meet standards."

        # ── Stage 6: Annotation ───────────────────────────────
        result.annotated_image = self._annotator.annotate(image, result)

        result.total_time_ms = (time.perf_counter() - t_total) * 1000

        logger.info(
            f"inspection_complete decision={result.decision} grade={result.grade} "
            f"defects={result.defect_count} severity={result.overall_severity:.2f} "
            f"total_ms={result.total_time_ms:.0f}"
        )
        return result

    def inspect_file(self, path: str | Path, **kwargs: Any) -> InspectionResult:
        """Load image file and inspect."""
        image = load_image(str(path))
        return self.inspect_image(image, image_path=str(path), **kwargs)

    def inspect_bytes(self, data: bytes, **kwargs: Any) -> InspectionResult:
        """Inspect from raw bytes (API upload)."""
        image = bytes_to_image(data)
        return self.inspect_image(image, **kwargs)

    def inspect_folder(
        self,
        folder: Path | str,
        recursive: bool = True,
        **kwargs: Any,
    ) -> Generator[InspectionResult, None, None]:
        """Generator that inspects all images in a folder."""
        paths = collect_images(folder, recursive=recursive)
        logger.info(f"folder_inspection_start folder={folder} n={len(paths)}")
        for p in paths:
            try:
                image = load_image(str(p))
                yield self.inspect_image(image, image_path=str(p), **kwargs)
            except Exception as exc:
                logger.error(f"folder_image_failed path={p} error={exc}")

    def inspect_video(
        self,
        video_path: str | Path,
        frame_skip: int = 1,
        **kwargs: Any,
    ) -> Generator[InspectionResult, None, None]:
        """Inspect a video file frame by frame."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        frame_idx = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % frame_skip == 0:
                    result = self.inspect_image(frame, **kwargs)
                    result.image_path = f"{video_path}#frame{frame_idx}"
                    yield result
                frame_idx += 1
        finally:
            cap.release()

    async def inspect_image_vlm(
        self,
        image: np.ndarray,
        api_key: str,
        image_path: str | None = None,
        panel_id: str | None = None,
        operator: str | None = None,
    ) -> InspectionResult:
        """Inspect using real Gemini 2.5 Flash VLM API."""
        import base64
        import httpx
        import json
        import cv2
        import time

        t_total = time.perf_counter()
        h, w = image.shape[:2]
        result = InspectionResult(image_path=image_path, image_size=(h, w))

        # Preprocessing
        with TimingContext("preprocessing") as t_pre:
            prep = self._preprocessing.process(image)
            preprocessed = prep.image
        result.preprocessing_time_ms = t_pre.elapsed_ms

        # Convert to JPEG bytes
        _, buf = cv2.imencode(".jpg", preprocessed, [cv2.IMWRITE_JPEG_QUALITY, 90])
        img_bytes = buf.tobytes()
        img_b64 = base64.b64encode(img_bytes).decode("utf-8")

        # Call Gemini API
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
        headers = {"Content-Type": "application/json"}
        
        prompt = """
        You are an advanced industrial paint quality inspector.
        Analyze this painted metal surface image for paint defects.
        Identify all paint defect locations, sizes, and severities.
        Available defect classes: scratch, orange_peel, blister, pinhole, fish_eye, dust_nib, run, sag, crack, chip, peeling, delamination, dry_spray, overspray, uneven_spray, uneven_gloss, mottling, cloudiness, solvent_pop, dirt, contamination, burn_through, wrinkling, water_spot, corrosion.
        
        Provide your results ONLY as a JSON object matching this schema:
        {
          "decision": "PASS" or "FAIL",
          "grade": "A", "B", "C", or "D",
          "overall_severity": float between 0.0 and 10.0,
          "quality_score": integer between 0 and 100,
          "ai_summary": "detailed summary of the coating quality and defects found",
          "defects": [
            {
              "defect_class": "name of defect class matching one of the lowercase classes list",
              "confidence": float between 0.0 and 1.0,
              "bbox_normalized": [ymin, xmin, ymax, xmax] as percentage values from 0.0 to 100.0 (e.g. 15.5),
              "severity_score": float between 0.0 and 5.0,
              "estimated_repair_cost": float representing estimated repair cost in Indian Rupees (INR),
              "description": "short description of the specific defect instance"
            }
          ]
        }
        Be extremely precise. Do not include markdown code block formatting (like ```json). Respond only with raw JSON.
        """

        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {
                            "inlineData": {
                                "mimeType": "image/jpeg",
                                "data": img_b64
                            }
                        }
                    ]
                }
            ],
            "generationConfig": {
                "responseMimeType": "application/json"
            }
        }

        t_inf_start = time.perf_counter()
        async with httpx.AsyncClient(timeout=45.0) as client:
            res = await client.post(url, headers=headers, json=payload)
            if res.status_code != 200:
                raise RuntimeError(f"Gemini API error {res.status_code}: {res.text}")
            
            data = res.json()
            text_content = data["candidates"][0]["content"]["parts"][0]["text"].strip()
            
            # Robust JSON cleaning and extraction
            import re
            
            # Remove Markdown code blocks
            if text_content.startswith("```"):
                lines = text_content.splitlines()
                if len(lines) > 2:
                    text_content = "\n".join(lines[1:-1])
            
            text_content = text_content.strip()
            
            # Clean trailing commas
            text_content = re.sub(r',\s*([\]}])', r'\1', text_content)
            
            # Extract main JSON object matching `{ ... }`
            start_idx = text_content.find("{")
            end_idx = text_content.rfind("}")
            if start_idx != -1 and end_idx != -1:
                text_content = text_content[start_idx:end_idx + 1]
                
            vlm_res = json.loads(text_content)
            
        result.inference_time_ms = (time.perf_counter() - t_inf_start) * 1000

        # Map predictions back to DefectPrediction objects
        all_predictions = []
        for d in vlm_res.get("defects", []):
            bbox_norm = d.get("bbox_normalized", [0.0, 0.0, 0.0, 0.0])
            ymin, xmin, ymax, xmax = bbox_norm
            x1 = (xmin / 100.0) * w
            y1 = (ymin / 100.0) * h
            x2 = (xmax / 100.0) * w
            y2 = (ymax / 100.0) * h
            
            cls_name = d.get("defect_class", "contamination")
            cfg = self._config.defects.by_name(cls_name) if self._config else None
            display_name = cfg.display_name if cfg else cls_name.replace("_", " ").title()

            pred = DefectPrediction(
                defect_class=cls_name,
                display_name=display_name,
                confidence=float(d.get("confidence", 0.90)),
                source_model="gemini_3_flash",
                bbox=(float(x1), float(y1), float(x2), float(y2)),
            )
            # physical measurement calculations
            pred.area_mm2 = (x2 - x1) * (y2 - y1) * (0.1 ** 2)
            pred.length_mm = max(x2 - x1, y2 - y1) * 0.1
            pred.width_mm = min(x2 - x1, y2 - y1) * 0.1
            pred.severity_score = float(d.get("severity_score", 3.0))
            pred.estimated_repair_cost = float(d.get("estimated_repair_cost", 10.0))
            all_predictions.append(pred)

        result.decision = vlm_res.get("decision", "PASS")
        result.grade = vlm_res.get("grade", "A")
        result.overall_severity = float(vlm_res.get("overall_severity", 0.0))
        result.quality_score = int(vlm_res.get("quality_score", 100))
        result.ai_summary = vlm_res.get("ai_summary", "")
        result.defects = all_predictions
        result.total_defect_area_mm2 = sum(p.area_mm2 or 0.0 for p in all_predictions)
        result.estimated_repair_cost = sum(p.estimated_repair_cost for p in all_predictions)

        # Annotation
        result.annotated_image = self._annotator.annotate(image, result)
        result.total_time_ms = (time.perf_counter() - t_total) * 1000

        return result

    # ── Helpers ──────────────────────────────────────────────

    def _merge_seg(
        self,
        det_preds: list[DefectPrediction],
        seg_preds: list[DefectPrediction],
    ) -> list[DefectPrediction]:
        """Attach segmentation masks to matching detections by IoU."""
        from paintinsp.utils.image_utils import compute_iou
        matched: set[int] = set()

        for det in det_preds:
            if det.bbox is None:
                continue
            best_iou, best_idx = 0.0, -1
            for i, seg in enumerate(seg_preds):
                if i in matched or seg.bbox is None:
                    continue
                if seg.defect_class != det.defect_class:
                    continue
                iou = compute_iou(det.bbox, seg.bbox)
                if iou > best_iou:
                    best_iou, best_idx = iou, i
            if best_iou > 0.3 and best_idx >= 0:
                det.mask = seg_preds[best_idx].mask
                matched.add(best_idx)

        for i, seg in enumerate(seg_preds):
            if i not in matched:
                det_preds.append(seg)

        return det_preds
