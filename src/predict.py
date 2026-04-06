from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd


def load_model(model_path: Path):
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found: {model_path}")
    return joblib.load(model_path)


def load_feature_schema(schema_path: Path) -> dict:
    if not schema_path.exists():
        raise FileNotFoundError(f"Feature schema not found: {schema_path}")
    with schema_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def predict_single(model, input_payload: dict) -> dict:
    input_frame = pd.DataFrame([input_payload])
    prediction = model.predict(input_frame)[0]

    result = {"prediction": int(prediction) if str(prediction).isdigit() else prediction}
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_frame)[0].tolist()
        result["probabilities"] = probabilities
    return result
