"""
SPGS DistilBERT Complaint Classifier
-------------------------------------
Uses distilbert-base-uncased fine-tuned for complaint
classification across 10 government departments + priority scoring.

Architecture:
  - Shared DistilBERT backbone (66M params, 40% smaller than BERT-base)
  - Department head: 10-class softmax
  - Priority head:   4-class softmax (low / medium / high / critical)
  - Attention-based keyword extraction via last-layer CLS attention
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import numpy as np
import torch
from datasets import Dataset
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
    Trainer,
    TrainingArguments,
)

# ── Label taxonomy ────────────────────────────────────────────────────────────
DEPARTMENT_LABELS = [
    "roads_infrastructure",
    "water_sanitation",
    "electricity_power",
    "law_enforcement",
    "healthcare",
    "education",
    "environment_pollution",
    "public_transport",
    "housing_land",
    "corruption_misconduct",
]

PRIORITY_LABELS = ["low", "medium", "high", "critical"]

MODEL_DIR = Path(__file__).parent / "saved_model"
TOKENIZER_NAME = "distilbert-base-uncased"


# ── Result dataclass ──────────────────────────────────────────────────────────
@dataclass
class ClassificationResult:
    department: str
    department_confidence: float
    priority: str
    priority_confidence: float
    all_department_scores: dict = field(default_factory=dict)
    keywords: List[str] = field(default_factory=list)

    def to_dict(self):
        return {
            "department": self.department,
            "department_confidence": round(self.department_confidence, 4),
            "priority": self.priority,
            "priority_confidence": round(self.priority_confidence, 4),
            "all_department_scores": {
                k: round(v, 4) for k, v in self.all_department_scores.items()
            },
            "keywords": self.keywords,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


# ── Model ─────────────────────────────────────────────────────────────────────
class SPGSDistilBERT:
    """
    Dual-head DistilBERT for SPGS complaint analysis.

    Usage:
        clf = SPGSDistilBERT()           # loads pretrained weights
        result = clf.predict("...")      # ClassificationResult
        print(result.department)         # e.g. "water_sanitation"
        print(result.priority)           # e.g. "high"
    """

    def __init__(self):
        self.tokenizer = DistilBertTokenizerFast.from_pretrained(TOKENIZER_NAME)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Department classification head
        self.dept_model = DistilBertForSequenceClassification.from_pretrained(
            TOKENIZER_NAME,
            num_labels=len(DEPARTMENT_LABELS),
            problem_type="single_label_classification",
        ).to(self.device)

        # Priority classification head
        self.priority_model = DistilBertForSequenceClassification.from_pretrained(
            TOKENIZER_NAME,
            num_labels=len(PRIORITY_LABELS),
            problem_type="single_label_classification",
        ).to(self.device)

    # ── Inference ─────────────────────────────────────────────────────────────
    def _tokenize(self, texts: List[str]) -> dict:
        return self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )

    def predict(self, text: str) -> ClassificationResult:
        """Classify a single complaint and return structured result."""
        self.dept_model.eval()
        self.priority_model.eval()

        inp = {k: v.to(self.device) for k, v in self._tokenize([text]).items()}

        with torch.no_grad():
            d_logits = self.dept_model(**inp).logits
            p_logits = self.priority_model(**inp).logits

        d_probs = torch.softmax(d_logits, dim=-1).squeeze().cpu().numpy()
        p_probs = torch.softmax(p_logits, dim=-1).squeeze().cpu().numpy()

        return ClassificationResult(
            department=DEPARTMENT_LABELS[int(np.argmax(d_probs))],
            department_confidence=float(np.max(d_probs)),
            priority=PRIORITY_LABELS[int(np.argmax(p_probs))],
            priority_confidence=float(np.max(p_probs)),
            all_department_scores=dict(zip(DEPARTMENT_LABELS, d_probs.tolist())),
            keywords=self._extract_keywords(text),
        )

    def predict_batch(self, texts: List[str]) -> List[ClassificationResult]:
        """Classify a batch of complaints."""
        return [self.predict(t) for t in texts]

    def _extract_keywords(self, text: str, top_k: int = 5) -> List[str]:
        """Extract salient keywords using CLS attention from last DistilBERT layer."""
        inp = {k: v.to(self.device) for k, v in self._tokenize([text]).items()}
        with torch.no_grad():
            out = self.dept_model.distilbert(**inp, output_attentions=True)
        # Average across attention heads, pick CLS row
        attn = out.attentions[-1].mean(dim=1).squeeze()  # (seq, seq)
        tokens = self.tokenizer.convert_ids_to_tokens(
            inp["input_ids"].squeeze().tolist()
        )
        scored = [
            (tok, float(attn[0, i]))
            for i, tok in enumerate(tokens)
            if tok not in {"[CLS]", "[SEP]", "[PAD]"} and not tok.startswith("##")
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [tok for tok, _ in scored[:top_k]]

    # ── Fine-tuning ───────────────────────────────────────────────────────────
    def fine_tune(
        self,
        train_texts: List[str],
        dept_labels: List[int],
        priority_labels: List[int],
        output_dir: str = str(MODEL_DIR),
        epochs: int = 3,
        batch_size: int = 16,
    ):
        """Fine-tune both heads on labelled complaint data."""

        def make_ds(labels: List[int]) -> Dataset:
            ds = Dataset.from_dict({"text": train_texts, "label": labels})
            return ds.map(
                lambda b: {
                    **self.tokenizer(
                        b["text"],
                        padding="max_length",
                        truncation=True,
                        max_length=256,
                    ),
                    "labels": b["label"],
                },
                batched=True,
            )

        t_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            save_strategy="epoch",
            logging_steps=50,
            report_to="none",
        )
        Trainer(model=self.dept_model, args=t_args, train_dataset=make_ds(dept_labels)).train()
        Trainer(model=self.priority_model, args=t_args, train_dataset=make_ds(priority_labels)).train()

        Path(output_dir).mkdir(parents=True, exist_ok=True)
        self.dept_model.save_pretrained(f"{output_dir}/dept_model")
        self.priority_model.save_pretrained(f"{output_dir}/priority_model")
        self.tokenizer.save_pretrained(f"{output_dir}/tokenizer")
        print(f"[SPGS] Models saved → {output_dir}")

    # ── Persistence ───────────────────────────────────────────────────────────
    @classmethod
    def load(cls, model_dir: str = str(MODEL_DIR)) -> "SPGSDistilBERT":
        """Load fine-tuned models from disk."""
        obj = cls.__new__(cls)
        obj.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        obj.tokenizer = DistilBertTokenizerFast.from_pretrained(
            f"{model_dir}/tokenizer"
        )
        obj.dept_model = DistilBertForSequenceClassification.from_pretrained(
            f"{model_dir}/dept_model"
        ).to(obj.device)
        obj.priority_model = DistilBertForSequenceClassification.from_pretrained(
            f"{model_dir}/priority_model"
        ).to(obj.device)
        return obj


# ── Singleton ─────────────────────────────────────────────────────────────────
_classifier: SPGSDistilBERT | None = None


def get_classifier() -> SPGSDistilBERT:
    """Return (or lazily create) the global classifier instance."""
    global _classifier
    if _classifier is None:
        _classifier = (
            SPGSDistilBERT.load()
            if (MODEL_DIR / "dept_model").exists()
            else SPGSDistilBERT()
        )
    return _classifier
