"""Multi-label one-vs-rest LogisticRegression on HOG features.

Notebook-grade fallback for the production DenseNet-121 + Grad-CAM stack
(documented in docs/03_methodology.md).
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import PATHOLOGIES

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def build_classifier() -> Pipeline:
    """StandardScaler + calibrated OVR LogisticRegression."""
    base = LogisticRegression(
        max_iter=2000,
        C=1.0,
        class_weight="balanced",
        solver="liblinear",
    )
    calibrated = CalibratedClassifierCV(estimator=base, method="sigmoid", cv=3)
    pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler(with_mean=False)),
            ("ovr", OneVsRestClassifier(calibrated)),
        ]
    )
    return pipe


def train_classifier(X: np.ndarray, Y: np.ndarray) -> Pipeline:
    """Fit and return the OVR pipeline.

    Args:
        X: HOG feature matrix (N, D).
        Y: multi-label binary matrix (N, K) where K = len(PATHOLOGIES).
    """
    assert Y.shape[1] == len(PATHOLOGIES), "Y must have one column per pathology"
    clf = build_classifier()
    clf.fit(X, Y)
    return clf


def save(obj, name: str) -> Path:
    path = MODEL_DIR / name
    joblib.dump(obj, path)
    return path


def load(name: str):
    return joblib.load(MODEL_DIR / name)


def predict_proba(clf: Pipeline, X: np.ndarray) -> np.ndarray:
    """Per-pathology probability matrix (N, K)."""
    return clf.predict_proba(X)
