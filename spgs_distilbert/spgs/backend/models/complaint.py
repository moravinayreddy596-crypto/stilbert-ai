"""
backend/models/complaint.py
-----------------------------
SQLAlchemy Complaint model — stores DistilBERT classification results
alongside core complaint data.
"""

import uuid
from datetime import datetime

from sqlalchemy import (
    Column, DateTime, Float, Integer,
    String, Text, JSON, Enum as SAEnum,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.ext.declarative import declarative_base

Base = declarative_base()

DEPARTMENT_ENUM = SAEnum(
    "roads_infrastructure", "water_sanitation", "electricity_power",
    "law_enforcement", "healthcare", "education", "environment_pollution",
    "public_transport", "housing_land", "corruption_misconduct",
    name="department_enum",
)

PRIORITY_ENUM = SAEnum("low", "medium", "high", "critical", name="priority_enum")

STATUS_ENUM = SAEnum(
    "pending", "assigned", "in_progress", "resolved",
    "escalated", "closed", name="status_enum",
)


class Complaint(Base):
    __tablename__ = "complaints"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    tracking_id = Column(String(16), unique=True, nullable=False, index=True)
    created_at  = Column(DateTime, default=datetime.utcnow)
    updated_at  = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Citizen input
    title       = Column(String(200), nullable=False)
    description = Column(Text, nullable=False)
    citizen_id  = Column(UUID(as_uuid=True), nullable=False)
    location    = Column(String(300))
    latitude    = Column(Float)
    longitude   = Column(Float)

    # ── DistilBERT classification ─────────────────────────────────────────────
    dept_label              = Column(DEPARTMENT_ENUM)
    dept_confidence         = Column(Float)          # 0–1
    priority_label          = Column(PRIORITY_ENUM)
    priority_confidence     = Column(Float)          # 0–1
    nlp_keywords            = Column(JSON)           # ["pothole","road","accident"]
    all_dept_scores         = Column(JSON)           # {dept: score, ...}
    nlp_processed_at        = Column(DateTime)

    # Routing
    assigned_officer_id     = Column(UUID(as_uuid=True))
    officer_role            = Column(String(50))
    sla_deadline            = Column(DateTime)
    status                  = Column(STATUS_ENUM, default="pending")

    # Resolution
    resolution_notes        = Column(Text)
    proof_urls              = Column(JSON)           # [url1, url2]
    resolved_at             = Column(DateTime)
    citizen_verified        = Column(Integer, default=0)  # 0=unverified,1=ok,2=rejected

    # Anti-corruption flags
    is_flagged              = Column(Integer, default=0)
    flag_reason             = Column(Text)
    blockchain_tx_hash      = Column(String(66))    # 0x…

    def __repr__(self):
        return f"<Complaint {self.tracking_id} | {self.dept_label} | {self.priority_label}>"
