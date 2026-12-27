"""Guess the occupation group for job titles.

Usage: python predict.py <data folder> "Senior BI Analyst" "Data Engineer"
Only load a model file you made yourself with train.py.
"""
import sys
from pathlib import Path

import joblib

from common import clean

model = joblib.load(Path(sys.argv[1]) / "title_model.joblib")
for title in sys.argv[2:]:
    ranked = sorted(zip(model.predict_proba([clean(title)])[0], model.classes_), reverse=True)[:3]
    print(f"{title}: " + ", ".join(f"{name} {p:.0%}" for p, name in ranked))
