"""
scripts/test_inference.py
--------------------------
Quick smoke-test for the DistilBERT pipeline (no fine-tuning needed).
Uses the base pretrained weights — predictions won't be accurate
until fine_tune() is run, but verifies the pipeline end-to-end.

Run:
    python scripts/test_inference.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from nlp.distilbert_classifier import SPGSDistilBERT

COMPLAINTS = [
    "The road near my house has large potholes causing accidents every day.",
    "Water supply has been disrupted for 5 days in our colony.",
    "Electricity cuts for 10 hours daily — transformer broken.",
    "Police refusing to file FIR, demanding bribe at station.",
    "Government hospital has no doctors available in the night shift.",
    "Teacher absent from school for 3 weeks — no replacement.",
    "Factory dumping chemical waste into the river illegally.",
    "Bus service cancelled on rural route without notice.",
    "Builder constructing illegally on public park land.",
    "Revenue officer demanding money for issuing birth certificate.",
]

def main():
    print("=" * 60)
    print("  SPGS DistilBERT Inference Test")
    print("=" * 60)
    clf = SPGSDistilBERT()

    for i, text in enumerate(COMPLAINTS, 1):
        r = clf.predict(text)
        print(f"\n[{i:02d}] {text[:65]}…")
        print(f"     Department : {r.department:<28} ({r.department_confidence:.0%})")
        print(f"     Priority   : {r.priority:<10}                   ({r.priority_confidence:.0%})")
        print(f"     Keywords   : {r.keywords}")

    print("\n" + "=" * 60)
    print("  Pipeline OK — fine-tune for accurate predictions.")
    print("=" * 60)

if __name__ == "__main__":
    main()
