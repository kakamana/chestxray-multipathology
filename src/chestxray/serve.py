"""Inference + lightweight saliency for the chest-x-ray multi-pathology demo.

Saliency in the notebook fallback is a coarse 8x8 HOG-cell attribution
approximation; production model would use Grad-CAM on DenseNet-121.
"""
from __future__ import annotations

import base64
import io
from functools import lru_cache

import numpy as np
from PIL import Image

from . import PATHOLOGIES, models
from .features import hog_features


@lru_cache(maxsize=1)
def _load_clf():
    return models.load("chestxray_ovr.pkl")


def _coarse_saliency(img: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Approximate saliency by spreading per-cell HOG weights over the image grid.

    Args:
        img: (64, 64) uint8 image.
        weights: per-feature linear weights (D,). We pool by spatial cell.

    Returns:
        (64, 64) float saliency map normalised to [0, 1].
    """
    cell = 8
    h, w = img.shape
    nh, nw = h // cell, w // cell
    # Distribute |weights| across cells uniformly (best-effort attribution).
    cell_scores = np.zeros((nh, nw), dtype=np.float32)
    if weights.size:
        per_cell = max(1, weights.size // (nh * nw))
        for i in range(nh):
            for j in range(nw):
                start = (i * nw + j) * per_cell
                end = start + per_cell
                if start < weights.size:
                    cell_scores[i, j] = float(np.abs(weights[start:end]).mean())
    sal = np.kron(cell_scores, np.ones((cell, cell), dtype=np.float32))
    if sal.max() > 0:
        sal = sal / sal.max()
    return sal


def _saliency_to_b64(saliency: np.ndarray) -> str:
    """Convert saliency in [0,1] to a base64 PNG (grayscale heatmap)."""
    arr = np.clip(saliency * 255.0, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def classify_image(img_array: np.ndarray) -> dict:
    """Classify a 64x64 grayscale image and return per-pathology probabilities + saliency.

    Args:
        img_array: (H, W) or (H, W, 3) uint8/float array. Will be resized + greyscaled.

    Returns:
        dict with `pathologies` (str -> float) and `attention_map_b64` (str).
    """
    if img_array.ndim == 3:
        img_array = img_array.mean(axis=-1).astype(np.uint8)
    if img_array.shape != (64, 64):
        pil = Image.fromarray(img_array.astype(np.uint8)).resize((64, 64))
        img_array = np.asarray(pil, dtype=np.uint8)

    feats = hog_features(img_array).reshape(1, -1)
    clf = _load_clf()
    probs = clf.predict_proba(feats)[0]
    pathologies = {k: float(p) for k, p in zip(PATHOLOGIES, probs)}

    # Pull dominant per-pathology weights for the saliency approximation.
    # Use max-prob class direction as the explanation focus.
    try:
        ovr = clf.named_steps["ovr"]
        # CalibratedClassifierCV wraps the estimator; pull average underlying coefs.
        coefs = []
        for est in ovr.estimators_:
            inner = est.calibrated_classifiers_[0].estimator
            coefs.append(inner.coef_.ravel())
        coefs = np.vstack(coefs)
        top_k = int(np.argmax(probs))
        weights = coefs[top_k]
    except Exception:  # noqa: BLE001
        weights = np.zeros(feats.shape[1], dtype=np.float32)

    saliency = _coarse_saliency(img_array, weights)
    return {
        "pathologies": pathologies,
        "attention_map_b64": _saliency_to_b64(saliency),
    }
