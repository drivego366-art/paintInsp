"""
Pass/Fail decision engine.

Reads rules from configs/rules.yaml and evaluates a set of DefectPredictions
to produce a decision (PASS/FAIL), grade (A/B/C/D), and list of violations.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from paintinsp.models.base import DefectPrediction

logger = logging.getLogger("paintinsp.decision")


@dataclass
class RuleViolation:
    rule: str
    description: str
    defect_class: str | None = None
    count: int | None = None


@dataclass
class DecisionResult:
    decision: str                                   # PASS | FAIL
    grade: str                                      # A | B | C | D
    overall_severity: float
    violations: list[RuleViolation] = field(default_factory=list)

    @property
    def is_pass(self) -> bool:
        return self.decision == "PASS"


class DecisionEngine:
    """Evaluates inspection predictions against configurable YAML rules."""

    def __init__(self, rules: dict[str, Any]) -> None:
        self._rules = rules

    @classmethod
    def from_yaml(cls, path: str | Path = "configs/rules.yaml") -> "DecisionEngine":
        p = Path(path)
        if not p.exists():
            logger.warning("rules_not_found", extra={"path": str(p), "detail": "Using defaults"})
            return cls({})
        with p.open("r", encoding="utf-8") as f:
            return cls(yaml.safe_load(f) or {})

    def evaluate(
        self,
        predictions: list[DefectPrediction],
        image_size: tuple[int, int] = (0, 0),
    ) -> DecisionResult:
        violations: list[RuleViolation] = []
        global_rules = self._rules.get("global", {})
        defect_rules = self._rules.get("defect_rules", {})
        grade_rules = self._rules.get("grades", {})

        total = len(predictions)
        overall_severity = max((p.severity_score for p in predictions), default=0.0)
        total_area = sum(p.area_mm2 or 0.0 for p in predictions)

        # ── 1. Auto-fail per defect type ─────────────────────
        for pred in predictions:
            drule = defect_rules.get(pred.defect_class, {})
            if drule.get("auto_fail_if_any", False):
                violations.append(RuleViolation(
                    rule="auto_fail",
                    description=f"{pred.display_name} — auto-fail: any instance causes rejection",
                    defect_class=pred.defect_class,
                ))

        # ── 2. Per-class count limits ─────────────────────────
        from collections import Counter
        counts = Counter(p.defect_class for p in predictions)
        for cls_name, count in counts.items():
            drule = defect_rules.get(cls_name, {})
            max_count = drule.get("max_count", None)
            if max_count is not None and count > max_count:
                violations.append(RuleViolation(
                    rule="max_count",
                    description=f"{cls_name}: {count} instances exceeds limit of {max_count}",
                    defect_class=cls_name,
                    count=count,
                ))

        # ── 3. Per-class length / area limits ─────────────────
        for pred in predictions:
            drule = defect_rules.get(pred.defect_class, {})
            max_len = drule.get("max_length_mm")
            max_area = drule.get("max_area_mm2")
            if max_len and pred.length_mm and pred.length_mm > max_len:
                violations.append(RuleViolation(
                    rule="max_length",
                    description=f"{pred.defect_class}: length {pred.length_mm:.1f}mm > {max_len}mm",
                    defect_class=pred.defect_class,
                ))
            if max_area and pred.area_mm2 and pred.area_mm2 > max_area:
                violations.append(RuleViolation(
                    rule="max_area",
                    description=f"{pred.defect_class}: area {pred.area_mm2:.1f}mm² > {max_area}mm²",
                    defect_class=pred.defect_class,
                ))

        # ── 4. Global limits ──────────────────────────────────
        max_total = global_rules.get("max_total_defects", 10)
        if total > max_total:
            violations.append(RuleViolation(
                rule="max_total_defects",
                description=f"Total defects {total} exceeds limit of {max_total}",
            ))

        max_area = global_rules.get("max_combined_area_mm2", 500.0)
        if total_area > max_area:
            violations.append(RuleViolation(
                rule="max_combined_area",
                description=f"Combined defect area {total_area:.0f}mm² exceeds {max_area}mm²",
            ))

        max_sev = global_rules.get("max_overall_severity", 7.0)
        if overall_severity > max_sev:
            violations.append(RuleViolation(
                rule="max_severity",
                description=f"Severity {overall_severity:.2f} exceeds threshold {max_sev}",
            ))

        # ── 5. Grade + decision ───────────────────────────────
        decision = "FAIL" if violations else "PASS"
        grade = self._assign_grade(total, overall_severity, grade_rules, bool(violations))

        return DecisionResult(
            decision=decision,
            grade=grade,
            overall_severity=overall_severity,
            violations=violations,
        )

    @staticmethod
    def _assign_grade(
        total: int,
        severity: float,
        grade_rules: dict,
        has_violations: bool,
    ) -> str:
        if has_violations:
            return "D"
        a = grade_rules.get("A", {})
        b = grade_rules.get("B", {})
        c = grade_rules.get("C", {})
        if total <= a.get("max_defects", 2) and severity <= a.get("max_severity", 3.0):
            return "A"
        if total <= b.get("max_defects", 5) and severity <= b.get("max_severity", 5.0):
            return "B"
        if total <= c.get("max_defects", 9) and severity <= c.get("max_severity", 7.0):
            return "C"
        return "D"
