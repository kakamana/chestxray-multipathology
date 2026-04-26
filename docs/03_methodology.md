# Methodology — Chest X-Ray Multi-Pathology (synthetic)

> **Production model = DenseNet-121 multi-label + Grad-CAM saliency.**
> **Notebook demo = HOG features + sklearn one-vs-rest LogisticRegression** as a Dataiku-compatible (CPU-only, no PyTorch) stand-in. The notebooks therefore train and evaluate the fallback; the production architecture is documented here.

---

## 1. Synthetic data generation

Each image $I \in \mathbb{R}^{64 \times 64}$ is built by:

1. A radial intensity gradient simulating a thoracic field with two darker "lung" lobes.
2. A central brighter ellipse simulating the mediastinum.
3. Per-pathology procedural patches:
   - **cardiomegaly** — enlarged central ellipse (scale > threshold).
   - **edema** — diffuse bilateral high-frequency speckle.
   - **consolidation** — opaque oval blob in one lung field.
   - **atelectasis** — narrow linear streaks.
   - **pleural_effusion** — bottom-of-field horizontal band.
4. Gaussian noise + per-image brightness/contrast jitter.

Labels $y \in \{0,1\}^5$ are emitted alongside each image. Pairwise co-occurrence is controlled by prevalence priors $\pi_k$ (default 0.18-0.30) plus a small positive correlation between (edema, pleural_effusion) and (consolidation, atelectasis) to keep multi-label evaluation interesting.

A ground-truth lesion bounding box is recorded per (image, pathology) pair so that saliency-IoU can be measured downstream.

## 2. Notebook model — HOG + sklearn OVR LR

Feature extraction:

$$ \phi(I) = \text{HOG}(I; \text{cells}=8\times 8, \text{block}=2\times 2, \text{orientations}=9) \in \mathbb{R}^{144} $$

Per-pathology classifier $f_k(\phi) = \sigma(w_k^\top \phi + b_k)$ trained as one-vs-rest L2-LR. Calibrated via `CalibratedClassifierCV(method="sigmoid")`.

**Loss** (per pathology):
$$ \mathcal{L}_k = -\frac{1}{N}\sum_{i=1}^{N} \left[ y_{ik} \log f_k(\phi_i) + (1-y_{ik}) \log(1 - f_k(\phi_i)) \right] + \lambda \|w_k\|_2^2 $$

## 3. Production model — DenseNet-121 + Grad-CAM (documented, not in notebook)

Architecture (production reference, not run in the notebook):

$$ \hat y = \sigma(W_h \cdot \text{GAP}(\text{DenseNet121}(I)) + b_h) \in [0,1]^5 $$

Per-label binary cross-entropy with optional positive-weighting:
$$ \mathcal{L} = -\frac{1}{N K}\sum_{i,k} \alpha_k \left[ y_{ik}\log \hat y_{ik} + (1 - y_{ik})\log(1 - \hat y_{ik}) \right] $$

Grad-CAM saliency for class $k$:
$$ M_k(x) = \mathrm{ReLU}\!\left(\sum_c \alpha_c^{(k)} A_c(x)\right), \quad \alpha_c^{(k)} = \frac{1}{Z}\sum_{x,y}\frac{\partial \hat y_k}{\partial A_c(x,y)} $$

The notebook fallback approximates saliency by computing per-pixel HOG-cell contribution to $f_k$ (a coarse 8x8 attribution map) so the UI overlay is still meaningful end-to-end.

## 4. Evaluation
- Per-label AUROC, AUPRC, F1 at threshold 0.5.
- Macro / micro AUROC.
- Subset accuracy (exact-match across all 5 labels).
- Reliability diagram per label (calibration sanity check).
- Saliency-IoU vs synthetic ground-truth lesion box.

## 5. References
- Huang et al., *Densely Connected Convolutional Networks*, CVPR 2017.
- Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017.
- Dalal & Triggs, *Histograms of Oriented Gradients for Human Detection*, CVPR 2005.
