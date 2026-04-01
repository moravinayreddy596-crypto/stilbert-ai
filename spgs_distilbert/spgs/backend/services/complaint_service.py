"""
backend/services/complaint_service.py
---------------------------------------
Business logic for creating, routing, and updating complaints.
Invokes the DistilBERT NLP agent on every new submission.
"""

from __future__ import annotations

import random
import string
from datetime import datetime, timedelta
from uuid import UUID

from sqlalchemy.orm import Session

from backend.agents.nlp_agent import get_nlp_agent
from backend.models.complaint import Complaint


def _tracking_id() -> str:
    return "SPGS" + "".join(random.choices(string.ascii_uppercase + string.digits, k=10))


async def create_complaint(
    db: Session,
    title: str,
    description: str,
    citizen_id: UUID,
    location: str | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
) -> Complaint:
    """
    1. Persist the raw complaint.
    2. Run DistilBERT classification.
    3. Update routing metadata and SLA deadline.
    4. Return enriched complaint record.
    """
    # ── Step 1: persist ───────────────────────────────────────────────────────
    complaint = Complaint(
        tracking_id=_tracking_id(),
        title=title,
        description=description,
        citizen_id=citizen_id,
        location=location,
        latitude=latitude,
        longitude=longitude,
    )
    db.add(complaint)
    db.flush()  # get ID without committing

    # ── Step 2: NLP classification ────────────────────────────────────────────
    agent = get_nlp_agent()
    nlp = await agent.analyse_async(f"{title}. {description}")

    # ── Step 3: enrich ────────────────────────────────────────────────────────
    complaint.dept_label          = nlp["department"]
    complaint.dept_confidence     = nlp["department_confidence"]
    complaint.priority_label      = nlp["priority"]
    complaint.priority_confidence = nlp["priority_confidence"]
    complaint.nlp_keywords        = nlp["keywords"]
    complaint.all_dept_scores     = nlp["all_department_scores"]
    complaint.officer_role        = nlp["officer_role"]
    complaint.nlp_processed_at    = datetime.utcnow()
    complaint.sla_deadline        = datetime.utcnow() + timedelta(hours=nlp["sla_hours"])

    db.commit()
    db.refresh(complaint)
    return complaint
