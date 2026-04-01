"""
backend/main.py
----------------
SPGS FastAPI application entry point.
Integrates DistilBERT NLP routes along with all other service modules.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.nlp_routes import router as nlp_router

app = FastAPI(
    title="Smart Public Grievance System (SPGS)",
    description=(
        "AI-powered grievance management platform with DistilBERT classification, "
        "anti-corruption detection, and blockchain audit trails."
    ),
    version="2.0.0",
)

# ── CORS ───────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ────────────────────────────────────────────────────────────────────
app.include_router(nlp_router)
# app.include_router(complaint_router)   # Add your other routers here
# app.include_router(officer_router)
# app.include_router(blockchain_router)


@app.get("/")
def root():
    return {
        "service": "SPGS API",
        "version": "2.0.0",
        "nlp_model": "DistilBERT (distilbert-base-uncased, fine-tuned)",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {"status": "healthy"}
