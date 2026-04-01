"""
Complaint API Routes — SPGS
Integrates DistilBERT NLP Agent for auto-classification
"""

from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, Field
from typing import Optional, List, Dict
from datetime import datetime
import uuid

router = APIRouter(prefix="/api/complaints", tags=["Complaints"])

# --- Request/Response Schemas ---

class ComplaintCreate(BaseModel):
    citizen_id: str
    title: str = Field(..., min_length=5, max_length=200)
    description: str = Field(..., min_length=20)
    location: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    attachments: Optional[List[str]] = []

class NLPResult(BaseModel):
    department: str
    priority: str
    department_confidence: float
    priority_confidence: float
    auto_escalate: bool
    suggested_deadline_days: int
    top_departments: List[Dict]

class ComplaintResponse(BaseModel):
    complaint_id: str
    status: str
    nlp_result: NLPResult
    created_at: str
    tracking_url: str

class ClassifyRequest(BaseModel):
    text: str

# --- Dependency: NLP Agent ---

def get_nlp_agent():
    from agents.nlp_agent import NLPAgent
    return NLPAgent()

# --- Routes ---

@router.post("/", response_model=ComplaintResponse, summary="Submit a new grievance")
async def submit_complaint(
    payload: ComplaintCreate,
    nlp_agent=Depends(get_nlp_agent),
):
    """
    Accepts a citizen complaint, runs it through DistilBERT for:
    - Department routing
    - Priority assignment
    - Auto-escalation flag
    - Deadline suggestion
    """
    complaint_id = f"SPGS-{uuid.uuid4().hex[:8].upper()}"

    geo_tags = {}
    if payload.latitude and payload.longitude:
        geo_tags["lat"] = payload.latitude
        geo_tags["lng"] = payload.longitude

    # DistilBERT Classification
    nlp_data = nlp_agent.process_complaint(
        complaint_text=f"{payload.title}. {payload.description}",
        geo_tags=geo_tags,
    )

    # TODO: Save to PostgreSQL via SQLAlchemy
    # TODO: Push to Celery queue for async processing
    # TODO: Record on blockchain (Hardhat)

    return ComplaintResponse(
        complaint_id=complaint_id,
        status="SUBMITTED",
        nlp_result=NLPResult(
            department=nlp_data["nlp_department"],
            priority=nlp_data["nlp_priority"],
            department_confidence=nlp_data["nlp_department_confidence"],
            priority_confidence=nlp_data["nlp_priority_confidence"],
            auto_escalate=nlp_data["auto_escalate"],
            suggested_deadline_days=nlp_data["suggested_deadline_days"],
            top_departments=nlp_data["nlp_top_departments"],
        ),
        created_at=datetime.utcnow().isoformat(),
        tracking_url=f"/track/{complaint_id}",
    )


@router.post("/classify", summary="Classify complaint text (demo endpoint)")
async def classify_text(
    req: ClassifyRequest,
    nlp_agent=Depends(get_nlp_agent),
):
    """
    Quick classify endpoint for testing the DistilBERT model.
    Returns department routing and priority without saving to DB.
    """
    result = nlp_agent.process_complaint(req.text)
    return {"input": req.text, "classification": result}


@router.get("/{complaint_id}", summary="Get complaint status")
async def get_complaint(complaint_id: str):
    # TODO: Fetch from DB
    return {"complaint_id": complaint_id, "status": "IN_PROGRESS", "message": "Fetched from DB (mock)"}
