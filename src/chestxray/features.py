"""HOG feature extraction + sklearn-friendly transformer.

Notebook fallback for the production DenseNet-121. HOG over 64x64 grayscale.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import hog
from sklearn.base import BaseEstimator, TransformerMixin

HOG_KW = dict(
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    block_norm="L2-Hys",
    feature_vector=True,
    transform_sqrt=True,
)


def hog_features(img: np.ndarray) -> np.ndarray:
    """Extract HOG features from a single 64x64 grayscale image array."""
    if img.ndim == 3:
        img = img.mean(axis=-1)
    return hog(img.astype(np.float32) / 255.0, **HOG_KW).astype(np.float32)


def load_image(path: str | Path) -> np.ndarray:
    """Load PNG to a 64x64 grayscale numpy array."""
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8)


def featurize_manifest(manifest: pd.DataFrame, root: Path) -> np.ndarray:
    """Apply HOG to every row in the manifest. Returns (N, D) float32."""
    rows = []
    for _, r in manifest.iterrows():
        img = load_image(root / r["image_path"])
        rows.append(hog_features(img))
    return np.vstack(rows)


class HOGTransformer(BaseEstimator, TransformerMixin):
    """Sklearn transformer wrapper around HOG so it composes in pipelines.

    Accepts an array of shape (N, 64, 64) of uint8/float32 image data.
    """

    def fit(self, X, y=None):  # noqa: D401, ANN001
        return self

    def transform(self, X):  # noqa: ANN001
        return np.vstack([hog_features(np.asarray(x)) for x in X])
