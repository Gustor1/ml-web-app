from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(slots=True)
class ModelBundle:
    pipeline: Pipeline
    model_name: str
    accuracy: float


def build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(max_iter=4000, solver="lbfgs"),
            ),
        ]
    )


def train_baseline_model(random_state: int = 42) -> ModelBundle:
    digits = load_digits()
    x_train, x_test, y_train, y_test = train_test_split(
        digits.data,
        digits.target,
        test_size=0.2,
        random_state=random_state,
        stratify=digits.target,
    )

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)
    accuracy = float(accuracy_score(y_test, pipeline.predict(x_test)))

    return ModelBundle(
        pipeline=pipeline,
        model_name="digits-logreg-baseline",
        accuracy=accuracy,
    )


def save_model(bundle: ModelBundle, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": bundle.pipeline,
            "model_name": bundle.model_name,
            "accuracy": bundle.accuracy,
        },
        path,
    )


def load_model(path: Path) -> ModelBundle:
    payload = joblib.load(path)
    return ModelBundle(
        pipeline=payload["pipeline"],
        model_name=payload["model_name"],
        accuracy=float(payload["accuracy"]),
    )


def load_or_train_model(path: Path) -> ModelBundle:
    if path.exists():
        return load_model(path)

    bundle = train_baseline_model()
    save_model(bundle, path)
    return bundle


def predict_proba(bundle: ModelBundle, features: np.ndarray) -> np.ndarray:
    return bundle.pipeline.predict_proba(features)
