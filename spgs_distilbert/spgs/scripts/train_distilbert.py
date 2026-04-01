"""
scripts/train_distilbert.py
----------------------------
One-shot script to fine-tune SPGS DistilBERT on sample complaint data.
Replace SAMPLE_DATA with your actual labelled dataset.

Run:
    pip install transformers datasets torch scikit-learn
    python scripts/train_distilbert.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from nlp.distilbert_classifier import DEPARTMENT_LABELS, PRIORITY_LABELS, SPGSDistilBERT

# ── Sample labelled complaints ─────────────────────────────────────────────────
SAMPLE_DATA = [
    # (text, dept_label_idx, priority_idx)
    ("The road in sector 5 has huge potholes causing accidents every day.",                  0, 2),  # roads, high
    ("Broken streetlight near children's school, very dangerous at night.",                  0, 2),
    ("Water supply not coming for 3 days in our colony.",                                    1, 3),  # water, critical
    ("Sewage overflow on the street creating health hazard.",                                 1, 3),
    ("Frequent power cuts lasting 8+ hours every day in summer.",                            2, 2),  # electricity, high
    ("Electricity meter showing wrong readings, overcharging us.",                           2, 1),
    ("Police not filing FIR despite multiple visits to station.",                            3, 3),  # law, critical
    ("Harassment by traffic police demanding bribe.",                                        3, 2),
    ("Government hospital has no doctors after 6pm.",                                        4, 3),  # healthcare, critical
    ("Medicine shortage in primary health center for 2 months.",                             4, 2),
    ("Teacher absent for past 3 weeks in government school.",                                5, 2),  # education, high
    ("Mid-day meal scheme not functioning in our village school.",                           5, 1),
    ("Illegal factory dumping waste into river causing pollution.",                          6, 3),  # environment, critical
    ("Burning of garbage near residential area causing smoke and health issues.",            6, 2),
    ("Bus service cancelled on rural route, students can't reach college.",                  7, 2),  # transport, high
    ("Auto-rickshaws overcharging passengers without meter.",                                7, 0),
    ("Illegal construction on public land by builder.",                                      8, 2),  # housing, high
    ("Eviction notice received without proper documentation.",                               8, 1),
    ("Government officer asking bribe for issuing caste certificate.",                       9, 3),  # corruption, critical
    ("PDS shop owner selling subsidized rice in black market.",                              9, 3),
    ("Street pothole repaired but broke again within a week, suspicious.",                   9, 1),
    ("Drinking water tastes bad and smells foul.",                                           1, 2),
    ("Transformer in our area burned, no replacement for 2 weeks.",                         2, 3),
    ("CCTV cameras in market area not working for 6 months.",                                3, 1),
    ("Ambulance service did not respond to emergency call.",                                  4, 3),
    ("School building in dilapidated condition, roof leaking.",                              5, 3),
    ("Chemical factory releasing black smoke into air.",                                     6, 3),
    ("Train timing changed without public notice causing inconvenience.",                    7, 0),
    ("Encroachment on footpath by vendors blocking pedestrian movement.",                    8, 1),
    ("Ration card not issued despite submitting all documents 6 months ago.",                9, 1),
]

texts         = [d[0] for d in SAMPLE_DATA]
dept_labels   = [d[1] for d in SAMPLE_DATA]
priority_labels = [d[2] for d in SAMPLE_DATA]


def main():
    print("[SPGS] Initialising DistilBERT dual-head model …")
    clf = SPGSDistilBERT()

    print("[SPGS] Running fine-tuning on sample complaints …")
    clf.fine_tune(
        train_texts=texts,
        dept_labels=dept_labels,
        priority_labels=priority_labels,
        epochs=2,        # increase for production
        batch_size=8,
    )

    # Quick sanity-check
    test_complaints = [
        "Road is full of potholes since 3 months.",
        "Electricity department demanding bribe for new connection.",
        "No water supply in our area for past week.",
    ]
    print("\n[SPGS] ── Inference Test ──")
    for complaint in test_complaints:
        result = clf.predict(complaint)
        print(f"\n  Text      : {complaint}")
        print(f"  Department: {result.department} ({result.department_confidence:.1%})")
        print(f"  Priority  : {result.priority} ({result.priority_confidence:.1%})")
        print(f"  Keywords  : {result.keywords}")


if __name__ == "__main__":
    main()
