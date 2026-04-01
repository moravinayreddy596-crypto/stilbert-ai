"""
backend/agents/nlp_agent.py
----------------------------
SPGS NLP Agent — wraps the DistilBERT classifier and exposes
higher-level methods used by the complaint-routing pipeline.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Dict

from nlp.distilbert_classifier import ClassificationResult, get_classifier

logger = logging.getLogger("spgs.nlp_agent")

# Department → responsible officer role mapping
DEPT_OFFICER_ROLE: Dict[str, str] = {
    "roads_infrastructure":  "PWD_OFFICER",
    "water_sanitation":      "WATER_BOARD_OFFICER",
    "electricity_power":     "ELECTRICITY_BOARD_OFFICER",
    "law_enforcement":       "POLICE_OFFICER",
    "healthcare":            "HEALTH_OFFICER",
    "education":             "EDUCATION_OFFICER",
    "environment_pollution": "POLLUTION_CONTROL_OFFICER",
    "public_transport":      "TRANSPORT_OFFICER",
    "housing_land":          "HOUSING_OFFICER",
    "corruption_misconduct": "VIGILANCE_OFFICER",
}

# SLA deadlines (hours) per priority
PRIORITY_SLA_HOURS: Dict[str, int] = {
    "low":      240,   # 10 days
    "medium":   120,   # 5 days
    "high":      48,   # 2 days
    "critical":  12,   # 12 hours
}


class NLPAgent:
    """
    Classifies incoming complaints using DistilBERT and returns
    routing metadata consumed by the escalation and routing agents.
    """

    def __init__(self):
        self._clf = None   # lazy-loaded on first call

    @property
    def clf(self):
        if self._clf is None:
            logger.info("Loading DistilBERT classifier …")
            self._clf = get_classifier()
        return self._clf

    # ── Core ──────────────────────────────────────────────────────────────────
    def analyse(self, complaint_text: str) -> dict:
        """
        Analyse a complaint and return routing metadata.

        Returns:
            {
              "department":             "water_sanitation",
              "department_confidence":  0.87,
              "priority":               "high",
              "priority_confidence":    0.91,
              "officer_role":           "WATER_BOARD_OFFICER",
              "sla_hours":              48,
              "keywords":               ["water", "supply", "days"],
              "all_department_scores":  {...}
            }
        """
        result: ClassificationResult = self.clf.predict(complaint_text)
        out = result.to_dict()
        out["officer_role"] = DEPT_OFFICER_ROLE.get(result.department, "GENERAL_OFFICER")
        out["sla_hours"] = PRIORITY_SLA_HOURS.get(result.priority, 120)
        return out

    async def analyse_async(self, complaint_text: str) -> dict:
        """Async wrapper — runs blocking inference in a thread pool."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.analyse, complaint_text)

    def batch_analyse(self, texts: list[str]) -> list[dict]:
        return [self.analyse(t) for t in texts]


# ── Singleton ─────────────────────────────────────────────────────────────────
_agent: NLPAgent | None = None


def get_nlp_agent() -> NLPAgent:
    global _agent
    if _agent is None:
        _agent = NLPAgent()
    return _agent
