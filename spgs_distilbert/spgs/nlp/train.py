"""
Fine-tune DistilBERT on SPGS Grievance Data
Run: python nlp/train.py
"""

import sys, os
sys.path.append(os.path.dirname(__file__))
from distilbert_classifier import train, DEPARTMENT_LABELS, PRIORITY_LABELS

# --- Sample Training Data (expand this for production) ---
SAMPLES = [
    # (text, dept_id, priority_id)
    ("The road in front of our colony has a massive pothole causing accidents.", 0, 2),
    ("Street lights are broken on the highway making it dangerous at night.", 0, 2),
    ("Bridge over river needs urgent repair, cracks visible.", 0, 3),
    ("Footpath is completely broken outside the school.", 0, 1),
    ("No water supply for 4 days. People are suffering.", 1, 3),
    ("Water is contaminated and smells bad in Ward 5.", 1, 3),
    ("Pipeline leakage causing water loss near the market.", 1, 2),
    ("Water bill shows incorrect readings for 3 months.", 1, 0),
    ("Power cuts lasting 10 hours every day in summer.", 2, 2),
    ("Transformer burnt down. No electricity for 2 days.", 2, 3),
    ("Electric poles are tilted dangerously after the storm.", 2, 3),
    ("Electricity meter reading is wrong in my bills.", 2, 0),
    ("Garbage not collected for 15 days. Area stinks.", 3, 2),
    ("Open drains overflowing causing disease risk.", 3, 3),
    ("Sewage water entering homes during rain.", 3, 3),
    ("Public toilet near bus stand is in terrible condition.", 3, 1),
    ("Hospital running out of medicines for poor patients.", 4, 3),
    ("Doctor absent from primary health centre for weeks.", 4, 2),
    ("Ambulance not responding to emergency calls.", 4, 3),
    ("Vaccination camp cancelled without notice.", 4, 1),
    ("Teachers absent regularly from government school.", 5, 1),
    ("Mid-day meal scheme stopped at our school.", 5, 2),
    ("School building roof is collapsing. Students at risk.", 5, 3),
    ("Scholarship money not released for 6 months.", 5, 1),
    ("Police not registering FIR for theft complaint.", 6, 2),
    ("Illegal mining happening openly. Police doing nothing.", 6, 3),
    ("Rowdies threatening local shopkeepers openly.", 6, 2),
    ("Drunk driving rampant on main road at night.", 6, 1),
    ("Land encroachment by builder with fake documents.", 7, 2),
    ("Property registration office demanding bribe.", 7, 2),
    ("Revenue official not processing mutation for months.", 7, 1),
    ("Patta certificate not issued despite paying fees.", 7, 0),
    ("Bus route cancelled leaving village disconnected.", 8, 2),
    ("Auto drivers overcharging tourists at railway station.", 8, 1),
    ("Road transport permit office very slow and corrupt.", 8, 1),
    ("No bus service after 8 PM in residential area.", 8, 1),
    ("Noise pollution from factory disturbing residents.", 9, 1),
    ("Illegal construction blocking road access.", 9, 2),
    ("Pending grievance from 2 years not resolved.", 9, 3),
    ("No response from department for 60 days.", 9, 2),
]

if __name__ == "__main__":
    texts = [s[0] for s in SAMPLES]
    dept_labels = [s[1] for s in SAMPLES]
    priority_labels = [s[2] for s in SAMPLES]

    print(f"Training on {len(texts)} samples...")
    print("Departments:", list(DEPARTMENT_LABELS.values()))
    print("Priorities:", list(PRIORITY_LABELS.values()))
    print()

    train(
        train_texts=texts,
        train_dept_labels=dept_labels,
        train_priority_labels=priority_labels,
        epochs=3,
        batch_size=8,
        lr=2e-5,
        save_path="models/distilbert_grievance.pt",
    )
