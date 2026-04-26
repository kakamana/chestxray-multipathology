# Data Sources — #31 Chest X-Ray Multi-Pathology (synthetic)

## Primary
| # | Source | Type | License |
|---|--------|------|---------|
| 1 | `src/chestxray/data.py::make_dataset` (this repo) | Synthetic PIL generator | MIT |

## Reference (NOT used in this repo)
| Dataset | URL | Why not used here |
|---------|-----|-------------------|
| CheXpert | https://stanfordmlgroup.github.io/competitions/chexpert/ | Gated DUA; this repo stays synthetic |
| MIMIC-CXR | https://physionet.org/content/mimic-cxr/ | PhysioNet credentialed access required |
| NIH ChestX-ray14 | https://nihcc.app.box.com/v/ChestXray-NIHCC | Mentioned as the reference benchmark in `docs/03_methodology.md` for the production model |

## Reproducing
```bash
python -m chestxray.data --n 10000 --seed 42
```
Output:
- `data/processed/manifest.csv`
- `data/processed/images/<patient_id>/img.png`

## Attribution
Synthetic images only — no clinical attribution required.
