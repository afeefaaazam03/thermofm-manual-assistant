# CFRP U-Net, trained on this machine (not Colab)

Code from `colab/cfrp_train.ipynb`, turned into scripts. Run from this folder with the venv in `F:\Afeefa\ThermoFM\venv`.
Data and outputs live outside the repo (`THERMOFM_DATA`, default `F:/Afeefa/ThermoFM/data`; `THERMOFM_OUT`, default `F:/Afeefa/ThermoFM/outputs`).

| Script | What it does |
|---|---|
| `common.py` | Data loading, U-Net, training, `score()`, copied from the notebook |
| `train_cfrp.py ONE` / `ALL` | 4-fold test by angle blocks, then the final model on all 36 scans |
| `summarize_cfrp.py` | Table against Colab, rule finder on the same scans, `results/cfrp_*` |
| `rules.py` | Runs `heat_spots()` from `manual_qa/vision.py` and turns its boxes into a map for `score()` |
| `mendeley_prep.py` | Mendeley v4knrwgj9y raw frames to the same kind of processed layers |
| `mendeley_corners.py` | Places the published insert layout on each recording (rigid grid fit, with checks) |
| `mendeley_masks.py` | True-defect masks from that placement |
| `zero_shot.py` | Zero-shot score on the Mendeley plates: rules, one picture, ten layers |

**Zero-shot result on new plates: see [zero_shot_results.md](zero_shot_results.md).** In short: the one-picture model
finds more inserts than the rules on new CFRP plates but makes 3 times as many wrong boxes; the ten-layer model finds nothing.

## Results on Zenodo 5426793 (RTX 4090, 4.2 min one picture, about 6 min ten layers)

Each scan is scored by a model that never saw it. Every scan is the same panel, so this does not show it works on other parts.

| Method | 4 scans: found / wrong (Colab) | 36 scans: found / wrong / IoU | Colab, 36 scans |
|---|---|---|---|
| Spot finder (rules), uncropped | 31 of 48 / 15 (31 / 12, cropped) | 261 of 432 / 104 / 0.248 | not run |
| U-Net, one picture | 42 of 48 / 13 (42 / 13) | 377 of 432 / 166 / 0.485 | 379 / 158 / 0.48 |
| U-Net, ten layers | 46 of 48 / 0 (46 / 3) | 418 of 432 / 42 / 0.646 | 416 / 41 / 0.65 |

Models (trained on all 36 scans, 4.4 MB each): `models/cfrp_one_picture.pt`, `models/cfrp_ten_layers.pt`. Load with `common.load_model()`.
Figure: `results/cfrp_examples.png`. Full numbers: `results/cfrp_results.json`.
