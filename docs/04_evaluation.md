# Evaluation Plan — Chest X-Ray Multi-Pathology (synthetic)

## 1. Held-out test set
20% stratified split on the 5-label powerset (multi-label-stratification by `iterative-stratification` style fallback to per-label stratified sampling).

## 2. Primary scorecard (notebook fallback)
| Pathology | AUROC | AUPRC | F1 (thr=0.5) |
|-----------|-------|-------|--------------|
| cardiomegaly | – | – | – |
| edema | – | – | – |
| consolidation | – | – | – |
| atelectasis | – | – | – |
| pleural_effusion | – | – | – |
| **Macro** | – | – | – |

## 3. Calibration
- Reliability diagram + Brier score per pathology.
- Mean ECE across the 5 labels.

## 4. Multi-label aggregate
- Subset accuracy (exact-match): target >= 0.27 (notebook).
- Hamming loss.
- Micro vs macro AUROC delta — diagnoses prevalence imbalance.

## 5. Saliency evaluation
- For each TP, compute IoU between thresholded saliency map and synthetic ground-truth lesion box.
- Mean IoU per pathology and overall.
- Failure-mode panel: 5 high-IoU and 5 low-IoU examples in `notebooks/04_eval.ipynb`.

## 6. Robustness
- Add Gaussian noise (sigma in {5, 10, 20}) to test images and re-measure macro AUROC.
- Brightness shift +/- 30% and re-measure.

## 7. Deployment readiness checklist
- [ ] Macro AUROC >= 0.78 on synthetic holdout (notebook)
- [ ] Mean per-label F1 >= 0.55
- [ ] Saliency IoU >= 0.30 on TP set
- [ ] /classify returns probabilities + saliency + disclaimer
- [ ] UI shows persistent disclaimer banner
- [ ] Model card explicitly states synthetic-only training
