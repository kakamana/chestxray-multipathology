# Business Requirements — Chest X-Ray Multi-Pathology (synthetic)

> **Disclaimer.** This is a research demonstration on procedurally-generated synthetic images. It is not a medical device, has not been clinically validated, and must not be used to inform any patient care decision. The "business" framing below is illustrative — it sketches the kind of triage problem this engineering pattern would address *if* an analogous clinical pipeline were ever to be built using real, IRB-approved data.

## 1. Problem Statement
Chest radiographs contain multiple co-occurring findings (cardiomegaly, edema, consolidation, atelectasis, pleural effusion). Manual reads are time-consuming and prioritisation across worklists is hard. The illustrative target is a **multi-label triage tool** that, given a chest-x-ray-style image, returns per-pathology probabilities and a saliency map highlighting the regions driving each prediction.

This repo demonstrates the engineering pattern using **synthetic** images so the work is fully reproducible without any clinical data licensing.

## 2. Stakeholders (illustrative)
| Role | Interest | Success criterion |
|------|----------|-------------------|
| Triage radiologist | Worklist prioritisation | Top-decile recall on positive studies |
| Quality lead | Auditability | Per-prediction saliency map + disclaimer |
| ML governance | Model risk management | Documented synthetic-only training set |
| Software engineer | Integration | REST `POST /classify` with stable schema |

## 3. Engineering Objectives
1. Generate a synthetic dataset of **>= 10,000** 64x64 grayscale chest-x-ray-style images with controlled multi-label prevalence.
2. Train a multi-label classifier with **macro AUROC >= 0.78** on the synthetic test split (notebook fallback).
3. Ship per-pathology saliency that overlaps the synthetic ground-truth lesion patch with **IoU >= 0.30**.
4. Serve predictions over a REST endpoint with **p95 < 200 ms** on CPU.
5. Carry the non-clinical disclaimer through every artifact.

## 4. KPIs
| KPI | Definition | Target | Baseline |
|-----|-----------|--------|----------|
| Macro AUROC | unweighted mean per-label AUROC | >= 0.78 | 0.62 |
| Mean per-label F1 | mean of class-wise F1 at threshold 0.5 | >= 0.55 | 0.41 |
| Subset accuracy | exact-match across all 5 labels | >= 0.27 | 0.18 |
| Saliency IoU | overlap with synthetic lesion patch | >= 0.30 | n/a |
| p95 latency | single-image inference, CPU | < 200 ms | n/a |

## 5. Scope
**In scope:** synthetic 64x64 grayscale images; 5 binary pathology labels (cardiomegaly, edema, consolidation, atelectasis, pleural_effusion); HOG + sklearn one-vs-rest LR fallback for the notebook; FastAPI inference service; Next.js review UI.
**Out of scope:** any clinical dataset (CheXpert, MIMIC-CXR, NIH-14); DICOM ingestion; real PHI; clinical validation; segmentation masks beyond the synthetic ground-truth patches.

## 6. Constraints & Assumptions
- **No clinical data.** All training and evaluation use the procedural synthetic generator in `src/chestxray/data.py`.
- **No GPU required** for the notebook flow (HOG features + sklearn).
- **Disclaimer everywhere** — README, API responses, UI banner, model card.

## 7. Risks
| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Synthetic-real gap misread as clinical evidence | High | High | Disclaimer in every surface; model card explicit |
| Multi-label calibration drift | Medium | Medium | Per-label calibration plot in `notebooks/04_eval.ipynb` |
| Saliency hallucination on out-of-distribution input | Medium | Medium | Show saliency confidence; document failure modes |

## 8. Timeline
- Week 1 — Synthetic data generator + EDA notebook
- Week 2 — HOG features + OVR baseline + per-label evaluation
- Week 3 — API + UI + saliency overlay
- Week 4 — Model card + content
