"""Synthetic chest-x-ray-style image generator.

Generates >= 10,000 64x64 grayscale PNGs using PIL primitives. Produces a manifest
CSV with 5 binary pathology labels (cardiomegaly, edema, consolidation, atelectasis,
pleural_effusion) plus per-pathology lesion bounding boxes for downstream
saliency-IoU evaluation.

NOT a clinical dataset. Procedural images only — no PHI, no medical validation.

Usage:
    python -m chestxray.data            # 10,000 images, seed=42
    python -m chestxray.data --n 12000  # custom size
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

from . import PATHOLOGIES

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW = DATA_DIR / "raw"
PROCESSED = DATA_DIR / "processed"
IMG_DIR = PROCESSED / "images"

IMG_SIZE = 64

# Per-pathology marginal prevalence (kept low so the multi-label problem stays interesting).
PREVALENCE = {
    "cardiomegaly": 0.22,
    "edema": 0.18,
    "consolidation": 0.20,
    "atelectasis": 0.20,
    "pleural_effusion": 0.18,
}

# Positive correlations injected pairwise: if A=1, bump P(B=1) by `boost`.
COOCCURRENCE_BOOST = [
    ("edema", "pleural_effusion", 0.15),
    ("consolidation", "atelectasis", 0.12),
]


def _draw_lung_field(img: Image.Image, rng: np.random.Generator) -> None:
    """Draw two darker lung lobes plus a brighter mediastinum band."""
    arr = np.asarray(img, dtype=np.float32).copy()
    cx, cy = IMG_SIZE // 2, IMG_SIZE // 2
    yy, xx = np.indices((IMG_SIZE, IMG_SIZE))

    # Two lobes
    for lobe_x in (cx - 14, cx + 14):
        d2 = ((xx - lobe_x) ** 2) / 110.0 + ((yy - cy) ** 2) / 220.0
        arr -= 70.0 * np.exp(-d2)

    # Mediastinum brighter band in centre
    mediastinum = np.exp(-((xx - cx) ** 2) / 12.0 - ((yy - cy) ** 2) / 600.0)
    arr += 35.0 * mediastinum

    # Per-image jitter
    arr += rng.normal(0, 6, arr.shape)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    img.paste(Image.fromarray(arr))


def _add_cardiomegaly(img: Image.Image, rng: np.random.Generator) -> tuple[int, int, int, int]:
    """Enlarged central ellipse simulating cardiomegaly."""
    draw = ImageDraw.Draw(img)
    cx, cy = IMG_SIZE // 2, IMG_SIZE // 2 + 4
    rx = rng.integers(14, 20)
    ry = rng.integers(10, 14)
    bbox = (cx - rx, cy - ry, cx + rx, cy + ry)
    draw.ellipse(bbox, fill=int(rng.integers(170, 210)))
    return bbox


def _add_edema(img: Image.Image, rng: np.random.Generator) -> tuple[int, int, int, int]:
    """Diffuse bilateral high-frequency speckle."""
    arr = np.asarray(img, dtype=np.float32).copy()
    speckle = rng.normal(0, 28, arr.shape)
    mask = np.zeros_like(arr)
    yy, xx = np.indices(arr.shape)
    cx = IMG_SIZE // 2
    mask[(np.abs(xx - cx) > 6) & (np.abs(xx - cx) < 28)] = 1.0
    arr += speckle * mask
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    img.paste(Image.fromarray(arr))
    return (4, 12, IMG_SIZE - 4, IMG_SIZE - 12)


def _add_consolidation(img: Image.Image, rng: np.random.Generator) -> tuple[int, int, int, int]:
    """Opaque oval blob in one lung field."""
    draw = ImageDraw.Draw(img)
    side = int(rng.integers(0, 2))
    cx = (IMG_SIZE // 2 - 14) if side == 0 else (IMG_SIZE // 2 + 14)
    cy = int(rng.integers(20, 44))
    rx, ry = int(rng.integers(5, 9)), int(rng.integers(4, 7))
    bbox = (cx - rx, cy - ry, cx + rx, cy + ry)
    draw.ellipse(bbox, fill=int(rng.integers(190, 230)))
    return bbox


def _add_atelectasis(img: Image.Image, rng: np.random.Generator) -> tuple[int, int, int, int]:
    """Narrow linear streaks."""
    draw = ImageDraw.Draw(img)
    side = int(rng.integers(0, 2))
    base_x = (IMG_SIZE // 2 - 14) if side == 0 else (IMG_SIZE // 2 + 14)
    streaks = int(rng.integers(2, 4))
    y_start = int(rng.integers(18, 36))
    for i in range(streaks):
        y = y_start + i * 3
        x0 = base_x - 6
        x1 = base_x + 6
        draw.line((x0, y, x1, y), fill=int(rng.integers(180, 220)), width=1)
    return (base_x - 7, y_start - 1, base_x + 7, y_start + streaks * 3 + 1)


def _add_pleural_effusion(img: Image.Image, rng: np.random.Generator) -> tuple[int, int, int, int]:
    """Bottom-of-field horizontal band."""
    draw = ImageDraw.Draw(img)
    band_h = int(rng.integers(5, 9))
    y0 = IMG_SIZE - band_h - 2
    bbox = (3, y0, IMG_SIZE - 3, y0 + band_h)
    draw.rectangle(bbox, fill=int(rng.integers(190, 230)))
    return bbox


PATHO_FN = {
    "cardiomegaly": _add_cardiomegaly,
    "edema": _add_edema,
    "consolidation": _add_consolidation,
    "atelectasis": _add_atelectasis,
    "pleural_effusion": _add_pleural_effusion,
}


def _sample_labels(rng: np.random.Generator) -> dict[str, int]:
    """Sample multi-label vector with controlled marginals + co-occurrence."""
    p = {k: PREVALENCE[k] for k in PATHOLOGIES}
    y: dict[str, int] = {}
    for k in PATHOLOGIES:
        y[k] = int(rng.random() < p[k])
    # Apply co-occurrence boosts after the marginal draw.
    for a, b, boost in COOCCURRENCE_BOOST:
        if y[a] == 1 and y[b] == 0 and rng.random() < boost:
            y[b] = 1
    return y


def _empty_box() -> tuple[int, int, int, int]:
    return (0, 0, 0, 0)


def _generate_one(
    patient_id: str,
    rng: np.random.Generator,
    out_root: Path,
) -> dict:
    """Generate one synthetic image + label record."""
    img = Image.new("L", (IMG_SIZE, IMG_SIZE), color=110)
    _draw_lung_field(img, rng)

    labels = _sample_labels(rng)
    boxes: dict[str, tuple[int, int, int, int]] = {}
    for k in PATHOLOGIES:
        if labels[k] == 1:
            boxes[k] = PATHO_FN[k](img, rng)
        else:
            boxes[k] = _empty_box()

    # Mild blur to smooth edges (more natural-looking).
    img = img.filter(ImageFilter.GaussianBlur(radius=0.6))

    # Write image.
    pdir = out_root / patient_id
    pdir.mkdir(parents=True, exist_ok=True)
    img_path = pdir / "img.png"
    img.save(img_path)

    # Store path relative to the project root so notebooks can open via ROOT / image_path.
    rec: dict = {"patient_id": patient_id, "image_path": str(img_path.relative_to(DATA_DIR.parent))}
    for k in PATHOLOGIES:
        rec[k] = labels[k]
    for k in PATHOLOGIES:
        rec[f"{k}_box"] = "{},{},{},{}".format(*boxes[k])
    return rec


def make_dataset(n: int = 10_000, seed: int = 42) -> pd.DataFrame:
    """Generate the full synthetic dataset and write the manifest CSV."""
    PROCESSED.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    records = []
    for i in range(n):
        pid = f"P{i:06d}"
        rec = _generate_one(pid, rng, IMG_DIR)
        records.append(rec)

    df = pd.DataFrame.from_records(records)
    manifest = PROCESSED / "manifest.csv"
    df.to_csv(manifest, index=False)
    return df


def _cli() -> None:
    p = argparse.ArgumentParser(description="Generate synthetic chest-x-ray-style dataset")
    p.add_argument("--n", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    df = make_dataset(n=args.n, seed=args.seed)
    print(f"wrote {len(df):,} images -> {IMG_DIR}")
    print(f"wrote manifest -> {PROCESSED / 'manifest.csv'}")
    print(df[list(PATHOLOGIES)].mean().round(3).to_string())


if __name__ == "__main__":
    _cli()
