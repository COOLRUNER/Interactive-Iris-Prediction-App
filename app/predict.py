from pathlib import Path

import joblib
from sklearn.datasets import load_iris

MODEL_PATH = Path(__file__).resolve().parent.parent / "model.joblib"
SPECIES_NAMES = [name.capitalize() for name in load_iris().target_names]

model = joblib.load(MODEL_PATH)


def predict(features):
    sample = [features]
    label = model.predict(sample)[0]
    return SPECIES_NAMES[int(label)]
