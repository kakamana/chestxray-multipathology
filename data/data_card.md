# Data Card — #31 Chest X-Ray Multi-Pathology (synthetic)

## Dataset composition

| Layer | Source | Count | Purpose |
|-------|--------|-------|---------|
| Synthetic images | `src/chestxray/data.py::make_dataset` | >= 10,000 64x64 grayscale PNGs | Procedurally generated chest-x-ray-style images |
| Manifest CSV | same module | one row per image | Multi-label targets + lesion boxes |

## Labels
Multi-label binary targets:
- `cardiomegaly` (enlarged mediastinum ellipse)
- `edema` (diffuse speckle)
- `consolidation` (opaque blob)
- `atelectasis` (linear streaks)
- `pleural_effusion` (bottom horizontal band)

Plus per-pathology lesion bounding box `(x0, y0, x1, y1)` for saliency-IoU evaluation (recorded as 0,0,0,0 when negative).

## Manifest schema
```
patient_id, image_path,
cardiomegaly, edema, consolidation, atelectasis, pleural_effusion,
cardiomegaly_box, edema_box, consolidation_box, atelectasis_box, pleural_effusion_box
```

## Image storage
`data/processed/images/<patient_id>/img.png` — one 64x64 grayscale PNG per patient.

## Known biases
- Procedural — does **not** capture real anatomical variation, scanner artifacts, patient positioning, or rare pathologies.
- Co-occurrence is controlled by hand-tuned correlations, not learned from clinical data.

## PII
**None.** Patient IDs are synthetic strings of the form `P000001`.

## Splits
Train 70% / val 15% / test 15%, stratified per-label.

## Reproducing
```bash
python -m chestxray.data
```
Deterministic seed = 42 (configurable via `--seed`).

## Licensing
MIT (this repo). No clinical data is shipped or referenced.
