"""
SQLAlchemy 2.0 async ORM models for inspection history.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean, Column, DateTime, Float, ForeignKey,
    Integer, JSON, String, Text,
)
from sqlalchemy.orm import DeclarativeBase, relationship


def _now() -> datetime:
    return datetime.now(tz=timezone.utc)


def _uuid() -> str:
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    pass


class InspectionRecord(Base):
    """One full panel inspection run."""
    __tablename__ = "inspections"

    id = Column(String(36), primary_key=True, default=_uuid)
    panel_id = Column(String(100), nullable=True, index=True)
    operator = Column(String(100), nullable=True)
    image_path = Column(Text, nullable=True)
    decision = Column(String(10), nullable=False, index=True)   # PASS | FAIL
    grade = Column(String(2), nullable=False)                    # A B C D
    overall_severity = Column(Float, nullable=False, default=0.0)
    total_defect_count = Column(Integer, nullable=False, default=0)
    total_defect_area_mm2 = Column(Float, nullable=False, default=0.0)
    estimated_repair_cost = Column(Float, nullable=False, default=0.0)
    inference_time_ms = Column(Float, nullable=False, default=0.0)
    preprocessing_time_ms = Column(Float, nullable=False, default=0.0)
    total_time_ms = Column(Float, nullable=False, default=0.0)
    image_width = Column(Integer, nullable=True)
    image_height = Column(Integer, nullable=True)
    created_at = Column(DateTime(timezone=True), default=_now, index=True)

    defects = relationship("DefectRecord", back_populates="inspection",
                           cascade="all, delete-orphan", lazy="selectin")
    violations = relationship("RuleViolationRecord", back_populates="inspection",
                              cascade="all, delete-orphan", lazy="selectin")


class DefectRecord(Base):
    """One detected defect within an inspection."""
    __tablename__ = "defects"

    id = Column(Integer, primary_key=True, autoincrement=True)
    inspection_id = Column(String(36), ForeignKey("inspections.id", ondelete="CASCADE"),
                           nullable=False, index=True)
    defect_class = Column(String(50), nullable=False, index=True)
    display_name = Column(String(100), nullable=False)
    confidence = Column(Float, nullable=False)
    source_model = Column(String(50), nullable=True)
    bbox_x1 = Column(Float, nullable=True)
    bbox_y1 = Column(Float, nullable=True)
    bbox_x2 = Column(Float, nullable=True)
    bbox_y2 = Column(Float, nullable=True)
    area_mm2 = Column(Float, nullable=True)
    length_mm = Column(Float, nullable=True)
    width_mm = Column(Float, nullable=True)
    perimeter_mm = Column(Float, nullable=True)
    circularity = Column(Float, nullable=True)
    aspect_ratio = Column(Float, nullable=True)
    distance_from_edge_mm = Column(Float, nullable=True)
    severity_score = Column(Float, nullable=False, default=0.0)
    estimated_repair_cost = Column(Float, nullable=False, default=0.0)

    inspection = relationship("InspectionRecord", back_populates="defects")


class RuleViolationRecord(Base):
    """A rule that was violated during an inspection."""
    __tablename__ = "rule_violations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    inspection_id = Column(String(36), ForeignKey("inspections.id", ondelete="CASCADE"),
                           nullable=False)
    rule_name = Column(String(100), nullable=False)
    description = Column(Text, nullable=False)

    inspection = relationship("InspectionRecord", back_populates="violations")
