from __future__ import annotations

import json

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    FEATURE_SCHEMA_PATH,
    METRICS_REPORT_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.data_loader import load_dataset, validate_columns
from src.evaluate import calculate_metrics, save_metrics_report
from src.preprocessing import build_preprocessor


def normalize_target(series):
    mapping = {
        "approved": 1,
        "rejected": 0,
        "yes": 1,
        "no": 0,
        "1": 1,
        "0": 0,
    }
    normalized = series.astype(str).str.strip().str.lower().map(mapping)
    if normalized.isna().any():
        return series
    return normalized


def export_feature_schema() -> None:
    schema = {
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": {
            "education": ["Graduate", "Not Graduate"],
            "self_employed": ["Yes", "No"],
        },
        "target_column": TARGET_COLUMN,
    }
    FEATURE_SCHEMA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with FEATURE_SCHEMA_PATH.open("w", encoding="utf-8") as file:
        json.dump(schema, file, indent=2)


def main() -> None:
    dataframe = load_dataset(RAW_DATA_PATH)
    validate_columns(dataframe)

    dataframe[TARGET_COLUMN] = normalize_target(dataframe[TARGET_COLUMN])

    X = dataframe[FEATURE_COLUMNS].copy()
    y = dataframe[TARGET_COLUMN].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    metrics = calculate_metrics(y_test, predictions)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    export_feature_schema()
    save_metrics_report(metrics, METRICS_REPORT_PATH)

    print("Training complete.")
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Metrics saved to: {METRICS_REPORT_PATH}")


if __name__ == "__main__":
    main()
