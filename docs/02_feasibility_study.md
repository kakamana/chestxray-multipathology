# Feasibility Study — Chest X-Ray Multi-Pathology (synthetic)

## 1. Data feasibility

### Primary: synthetic generator (this repo)
- **Source:** `src/chestxray/data.py::make_dataset` builds >= 10,000 64x64 grayscale PNGs using PIL primitives (radial gradient lung fields + procedural lesion patches per pathology).
- **Labels:** 5 binary pathologies — cardiomegaly, edema, consolidation, atelectasis, pleural_effusion. Prevalence and pairwise co-occurrence are controlled.
- **License:** MIT (this repo). No clinical data.

### Why not a clinical dataset
CheXpert, MIMIC-CXR, NIH ChestX-ray14 are all gated by data-use agreements and PHI controls. Demonstrating the engineering pattern on synthetic data lets this repo be fully reproducible and shareable without any DUA. The architecture is identical; only the pixels change.

## 2. Technical feasibility
- **Algorithmic shortlist (notebook):** HOG features + one-vs-rest LogisticRegression per pathology. Calibrated via Platt scaling.
- **Algorithmic shortlist (production):** DenseNet-121 backbone, 5-output sigmoid head, focal-loss option, Grad-CAM for saliency.
- **Compute:** notebook flow runs on a single CPU in < 5 minutes for 10k samples.
- **Serving:** FastAPI + sklearn pickle (~3 MB) + saliency function returning a base64 PNG overlay.

## 3. Economic feasibility
| Line item | Monthly cost |
|-----------|--------------|
| 1x small container | ~$8 |
| Storage | ~$1 |
| **Total** | **~$9 / mo** |

Economic value is intentionally not quantified — this repo does not claim clinical utility.

## 4. Operational feasibility
- **Retraining:** triggered manually for the synthetic generator (deterministic seed).
- **Monitoring:** per-label AUROC drift on the held-out split; saliency-IoU sanity check.
- **Human-in-the-loop:** every API response includes the non-clinical disclaimer; UI shows a persistent banner.

## 5. Ethical / legal feasibility
- **No PHI.** The dataset is fully procedural.
- **Non-clinical disclaimer** is the central non-negotiable — present in README, API, UI, model card.
- **No marketing of clinical utility.** All language is framed as engineering demonstration.

## 6. Recommendation
**Go.** Engineering demonstration on synthetic data is reproducible, ethically clean, and showcases the full multi-label CV + saliency stack without entering medical-device territory.
