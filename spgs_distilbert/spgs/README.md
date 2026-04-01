# 🏛️ AI-Powered Smart Public Grievance System (SPGS)

> Built by **Team MAX** — A Governance Intelligence Platform powered by AI, NLP, and Blockchain.

---

## 🚀 Overview

SPGS is an AI-driven centralized complaint management system inspired by CPGRAMS. It targets corruption reduction, faster resolution, and transparent accountability.

### Core Modules
| Module | Description |
|--------|-------------|
| 🧠 DistilBERT NLP Engine | Auto-classify, route, and prioritize complaints using fine-tuned DistilBERT |
| 🔍 Anti-Corruption Engine | Detect patterns of misconduct and flag bad actors |
| 🔗 Blockchain Audit | Immutable tamper-proof complaint logs |
| 📊 Public Dashboard | Live statistics, heatmaps, officer scorecards |
| 🤖 AI Agents | Autonomous agents for routing, escalation, verification |

---

## 🤖 DistilBERT Integration

### Architecture

```
Complaint Text
      │
      ▼
DistilBertTokenizerFast (max_length=256)
      │
      ▼
distilbert-base-uncased backbone  (66M params — 40% smaller than BERT-base)
      │
      ├──► Department Head (Linear → Softmax → 10 classes)
      │         roads_infrastructure │ water_sanitation │ electricity_power
      │         law_enforcement      │ healthcare        │ education
      │         environment_pollution│ public_transport  │ housing_land
      │         corruption_misconduct
      │
      └──► Priority Head  (Linear → Softmax → 4 classes)
                low │ medium │ high │ critical
```

### Key Files

| File | Purpose |
|------|---------|
| `nlp/distilbert_classifier.py` | Core DistilBERT model wrapper with dual classification heads |
| `backend/agents/nlp_agent.py` | Agent that integrates DistilBERT into the complaint pipeline |
| `backend/api/nlp_routes.py` | FastAPI `/api/nlp/*` endpoints |
| `scripts/train_distilbert.py` | Fine-tuning script with sample data |
| `scripts/test_inference.py` | Smoke-test pipeline without training |

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/nlp/classify` | Classify a single complaint |
| `POST` | `/api/nlp/classify/batch` | Classify multiple complaints |
| `GET`  | `/api/nlp/labels` | List all department / priority labels |
| `GET`  | `/api/nlp/health` | NLP service health check |

### Example Request

```bash
curl -X POST http://localhost:8000/api/nlp/classify \
  -H "Content-Type: application/json" \
  -d '{"text": "Water supply not available for 3 days in our colony."}'
```

```json
{
  "department": "water_sanitation",
  "department_confidence": 0.87,
  "priority": "critical",
  "priority_confidence": 0.91,
  "officer_role": "WATER_BOARD_OFFICER",
  "sla_hours": 12,
  "keywords": ["water", "supply", "colony", "days"],
  "all_department_scores": { "water_sanitation": 0.87, "roads_infrastructure": 0.04, ... }
}
```

### Fine-tuning

```bash
# Install dependencies
pip install -r backend/requirements.txt

# Fine-tune on sample complaints (edit scripts/train_distilbert.py to use your data)
python scripts/train_distilbert.py

# Smoke-test the inference pipeline
python scripts/test_inference.py
```

---

## 📁 Project Structure

```
spgs/
├── backend/
│   ├── agents/
│   │   └── nlp_agent.py          ← DistilBERT-powered NLP agent
│   ├── api/
│   │   └── nlp_routes.py         ← /api/nlp/* FastAPI routes
│   ├── models/
│   │   └── complaint.py          ← Complaint DB model (with NLP fields)
│   ├── services/
│   │   └── complaint_service.py  ← Auto-classifies on complaint creation
│   ├── main.py
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   └── src/
│       ├── components/
│       ├── pages/
│       └── hooks/
├── nlp/
│   └── distilbert_classifier.py  ← Core DistilBERT dual-head model
├── blockchain/
├── scripts/
│   ├── train_distilbert.py       ← Fine-tuning script
│   └── test_inference.py         ← Inference smoke-test
├── docs/
├── docker-compose.yml
└── .env.example
```

---

## ⚙️ Tech Stack

- **Backend:** Python 3.11, FastAPI, SQLAlchemy, Celery
- **NLP/AI:** 🤗 Hugging Face `transformers` — **DistilBERT** (distilbert-base-uncased)
- **Frontend:** React.js, TailwindCSS, Recharts
- **Blockchain:** Solidity, Hardhat, Ethers.js
- **Database:** PostgreSQL + Redis
- **DevOps:** Docker, Docker Compose

---

## 🛠️ Quick Start

```bash
cd spgs

# Start all services (includes DistilBERT model warm-up)
docker-compose up --build

# Backend  → http://localhost:8000
# Frontend → http://localhost:3000
# API Docs → http://localhost:8000/docs
```

---

## 👥 Team MAX
