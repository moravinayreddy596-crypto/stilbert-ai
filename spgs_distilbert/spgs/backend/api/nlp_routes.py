"""
backend/api/nlp_routes.py
--------------------------
FastAPI routes that expose the DistilBERT classification service.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional

from backend.agents.nlp_agent import get_nlp_agent

router = APIRouter(prefix="/api/nlp", tags=["NLP"])


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=2000,
                      example="The road near my house has potholes for 3 months.")
    complaint_id: Optional[str] = None


class ClassifyResponse(BaseModel):
    department: str
    department_confidence: float
    priority: str
    priority_confidence: float
    officer_role: str
    sla_hours: int
    keywords: List[str]
    all_department_scores: dict
    complaint_id: Optional[str] = None


class BatchClassifyRequest(BaseModel):
    complaints: List[ClassifyRequest]


@router.post("/classify", response_model=ClassifyResponse)
async def classify_complaint(req: ClassifyRequest):
    """
    Classify a single complaint text using DistilBERT.
    Returns department, priority, assigned officer role, and SLA deadline.
    """
    try:
        agent = get_nlp_agent()
        result = await agent.analyse_async(req.text)
        return ClassifyResponse(**result, complaint_id=req.complaint_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/classify/batch", response_model=List[ClassifyResponse])
async def classify_batch(req: BatchClassifyRequest):
    """Classify multiple complaints in one request."""
    agent = get_nlp_agent()
    results = []
    for c in req.complaints:
        r = await agent.analyse_async(c.text)
        results.append(ClassifyResponse(**r, complaint_id=c.complaint_id))
    return results


@router.get("/labels")
async def get_labels():
    """Return available department and priority labels."""
    from nlp.distilbert_classifier import DEPARTMENT_LABELS, PRIORITY_LABELS
    return {"departments": DEPARTMENT_LABELS, "priorities": PRIORITY_LABELS}


@router.get("/health")
async def nlp_health():
    """Ping the NLP service — forces model load if not yet done."""
    agent = get_nlp_agent()
    _ = agent.clf   # trigger load
    return {"status": "ok", "model": "distilbert-base-uncased (SPGS fine-tuned)"}
