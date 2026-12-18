# Zero-shot test on new plates (Mendeley v4knrwgj9y)

**Short answer:** trained on one CFRP panel, the U-Net does **not** carry over cleanly to new plates.
- **One-picture model:** on the new CFRP plates it found more inserts than the rule-based spot finder (52 vs 23 of 75), but made 3 times as many wrong boxes. On GFRP it was barely better than the rules and made 8 times as many wrong boxes.
- **Ten-layer model:** the best model on the training panel marked **nothing at all** on the new plates.

Neither model is ready to replace `heat_spots()` on parts it was not trained on.

Run on 18 Dec 2026, RTX 4090. Nothing was trained, tuned or fitted on these plates.

## What was tested

| | Training (Zenodo 5426793) | Test (Mendeley v4knrwgj9y, CC BY 4.0) |
|---|---|---|
| Plates | 1 CFRP panel, 12 defects | 3 CFRP + 3 GFRP plates (flat, curved, trapezoid), 25 Teflon inserts each, 3 to 15 mm, 0.2 to 1.8 mm deep |
| Heating | 10 s step heating (lamps) | 2 ms flash |
| Camera | 640 × 480, 50 Hz | 512 × 512, 145 Hz (front) / 120 Hz (back) |
| Data | 30 processed layers per scan, made by the authors | Raw frames: 2,000 CSV files of °C per recording |
| True defects | Masks from the authors | **No masks**: made here from the paper's layout drawing (see below) |

Models: `models/cfrp_one_picture.pt` and `models/cfrp_ten_layers.pt`, trained on all 36 Zenodo scans (see `README.md`).

## Results: front-side recordings (inserts 0.2 to 1.0 mm deep)

3 recordings per material, 25 inserts each.

| Method | Plates | Found | Wrong boxes | Wrong boxes per recording | IoU | Found by chance* |
|---|---|---|---|---|---|---|
| Spot finder (rules) | CFRP | 23 of 75 (31%) | 18 | 6 | 0.27 | 0.7 |
| U-Net, one picture | CFRP | **52 of 75 (69%)** | 61 | 20 | **0.37** | 3.2 |
| U-Net, ten layers | CFRP | 0 of 75 | 0 | 0 | 0.00 | 0 |
| Spot finder (rules) | GFRP | 16 of 75 (21%) | **8** | 3 | **0.17** | 0.0 |
| U-Net, one picture | GFRP | 19 of 75 (25%) | 65 | 22 | 0.15 | 1.3 |
| U-Net, ten layers | GFRP | 0 of 75 | 0 | 0 | 0.00 | 0 |

\* **Found by chance:** inserts "found" when the answer key is moved half a grid step (about 40 px) away from the real inserts, averaged over 6 shifts. It shows how much of "found" could come from marking many spots at random. It is small for every method.

**IoU** is the mean over recordings. For GFRP it uses 2 of the 3 recordings: on GFRP-007 the layout's turn, and so the insert sizes in the answer key, could not be fixed (see below). Found and wrong boxes use all 3, because insert centres don't depend on the turn.

**By depth** (front, found of inserts; the 0.4/0.6 mm and 0.8/1.0 mm columns are paired, see below):

| Depth | Rules, CFRP | One picture, CFRP | Rules, GFRP | One picture, GFRP |
|---|---|---|---|---|
| 0.2 mm | 15 of 15 | 15 of 15 | 11 of 15 | 11 of 15 |
| 0.4–0.6 mm | 7 of 30 | 19 of 30 | 3 of 30 | 6 of 30 |
| 0.8–1.0 mm | 1 of 30 | 18 of 30 | 2 of 30 | 2 of 30 |

**By size** (front, found of 15 per size):

| Size | 3 mm | 5 mm | 7 mm | 10 mm | 15 mm |
|---|---|---|---|---|---|
| Rules, CFRP | 3 | 4 | 3 | 7 | 6 |
| One picture, CFRP | 5 | 10 | 11 | 13 | 13 |
| Rules, GFRP | 2 | 2 | 7 | 3 | 2 |
| One picture, GFRP | 2 | 5 | 8 | 2 | 2 |

## Results: back-side recordings (inserts 1.0 to 1.8 mm deep): answer key uncertain

On the back side the inserts are hard to see, so the answer key could be placed on only 4 of 6 recordings. Even those 4 look doubtful by eye (`results/zero_shot_placement.png`). Treat these numbers as "almost nothing found", not as exact scores.

| Method | CFRP (1 recording, 25 inserts) | GFRP (3 recordings, 75 inserts) |
|---|---|---|
| Spot finder (rules) | 1 found, 8 wrong | 3 found, 18 wrong |
| U-Net, one picture | 2 found, 33 wrong | 5 found, 60 wrong |
| U-Net, ten layers | 0 found, 0 wrong | 0 found, 0 wrong |

Not scored: CFRP-006 back and CFRP-008 back, because the grid could not be placed.

## Compared with the training panel

| Method | Zenodo, 36 scans (unseen angles of the same panel) | New CFRP plates, front | New GFRP plates, front |
|---|---|---|---|
| U-Net, one picture | 87% found, 4.6 wrong per scan, IoU 0.49 | 69% found, 20 wrong per recording, IoU 0.37 | 25% found, 22 wrong per recording, IoU 0.15 |
| U-Net, ten layers | 97% found, 1.2 wrong per scan, IoU 0.65 | 0% found | 0% found |
| Spot finder (rules) | 60% found, 2.9 wrong per scan, IoU 0.25 | 31% found, 6 wrong per recording, IoU 0.27 | 21% found, 3 wrong per recording, IoU 0.17 |

Example figure: `results/zero_shot_examples.png`. Its columns are the input picture (cooling PC2), the true inserts, the rules, the one-picture U-Net and the ten-layer U-Net. Its rows are 4 front recordings: CFRP-006, CFRP-008, GFRP-006 and GFRP-008.

![examples](results/zero_shot_examples.png)

## How "found" was counted

This is the notebook's `score()`, unchanged:
- **Found:** a marked area of at least 12 pixels whose centre is within 11 pixels of an insert's centre. Each insert counts once.
- **Wrong box:** a marked area of at least 12 pixels that is near no insert.
- **Marked area:** for the U-Nets, pixels with probability > 0.5. For the rules, each spot from `heat_spots()` is drawn as a filled circle of its own radius (`rules.py`).
- **IoU:** pixel overlap of the marked area with the true inserts.

11 pixels is about 7 mm on these recordings (1.6 px/mm).

## What was changed to prepare the new plates, and why

The new recordings are a different kind of measurement: a flash instead of 10 s of lamp heating, a different camera and different frame rates. `mendeley_prep.py` makes the same kind of layers as the training data:
- **Cooling window:** cooling starts on the frame after the flash. It runs for 10 s, resampled to 500 frames (50 Hz) as in Zenodo.
- **Layer formulas:** standard textbook definitions:
  - PCT: each pixel's time curve is standardised, then principal components are taken over time.
  - Skewness and kurtosis are taken over time.
  - TSR: a 7th-degree polynomial fit of log(temperature rise) against log(time).
- **Missing heating phase:** a 2 ms flash has no heating phase. The ten-layer model's 3 heating layers (PC3, PC4, skewness) are replaced by the same cooling layers. The one-picture model and the rules only use cooling PC2, so they are not affected.
- **Scaling:** same as the notebook (0.5 and 99.5 percentiles to 0..1).
- **No tuning:** nothing was tuned on the test plates. The Zenodo authors' exact software settings are not published, so the layers are "the same kind", not identical.

## How the true inserts were marked (there are no masks in the dataset)

- **What the paper gives:** the layout as a drawing (Erazo-Aux et al. 2020, *Data in Brief* 32:106313, Fig. 2):
  - a 5 × 5 grid of square inserts, 50 mm apart;
  - sizes of 3, 5, 7, 10 and 15 mm;
  - one depth per column: 1.0, 0.6, 0.2, 0.4 and 0.8 mm from the front.
- **First plan, dropped:** place the drawing with the 4 plate corners. It failed:
  - the top edge is outside the picture in most recordings;
  - the plate holder at the bottom heats up with the plate;
  - on the clearest recording, corners alone would have put the grid up to a whole row off.
- **What was done (`mendeley_corners.py`):** the whole 25-insert layout is placed as **one rigid grid**. Four things are fitted per recording:
  - grid centre (x and y);
  - spacing;
  - which way the layout is turned.
- **What the fit uses:** the local contrast of the cooling kurtosis, skewness, PC3 and PC4 layers, inside the area covered by the hot plate right after the flash. Inserts nobody can see are placed by the grid, not by eye.
- **Checks:**
  - The grid had to stand out at least 4 robust standard deviations above the same grid laid anywhere else in the picture (z ≥ 4).
  - The turn had to beat the next-best turn by 10%.
  - All 6 front recordings pass, with z from 9 to 32. On the clearest one, the fit agrees with a hand measurement of the insert rows and columns to within about 1 px.
  - Overlays of all 12 recordings: `results/zero_shot_placement.png`.
- **Left/right:** the drawing's sizes are the same mirrored left to right, so a mirrored layout can't be told apart. That only swaps the 0.4/0.6 mm and 0.8/1.0 mm columns, which is why depth is reported in pairs.
- **Masks:** `results/mendeley_masks/` (one PNG per recording, 0 = sound, 1–25 = insert), with sizes and depths in `inserts.json`.

## What worked

- **One-picture U-Net on CFRP:** it found more than twice as many inserts as the rules (52 vs 23 of 75), including deeper ones the rules miss (0.8–1.0 mm: 18 vs 1 of 30). Its overlap with the true inserts was also better (IoU 0.37 vs 0.27).
- **Shallowest inserts:** both the rules and the one-picture U-Net found every 0.2 mm insert on CFRP (15 of 15).
- **The rules on GFRP:** few wrong boxes (8 on 3 recordings), and they are still the more trustworthy tool there.

## What failed

- **Ten-layer U-Net (the best on Zenodo):** it marked nothing on any new plate. Its highest probability anywhere was 0.0015 on CFRP-006 front, compared with 1.0 on a Zenodo scan with the same code. This is not a bug: the same code finds 12 of 12 defects on Zenodo. Likely reasons:
  - three of its ten inputs are stand-ins, since a flash has no heating phase;
  - in the "cooling TSR2" layer, defects show up with the opposite sign to training (−0.28 to −0.45 vs +0.25);
  - the layers' value ranges differ.

  A model that needs ten exactly-made layers breaks when the recording method changes. Flipping that layer's sign would have meant tuning on the test plates, so it was not done.
- **Wrong boxes from the one-picture U-Net:** about 20 per recording, compared with 4.6 per scan on Zenodo. Fewer than half its marks on CFRP, and under a quarter on GFRP, are on inserts.
- **GFRP:** inserts in glass fibre show far weaker contrast. All methods found mostly the 0.2 mm inserts only.
- **Back side (1.0–1.8 mm deep):** almost nothing is found by any method, and the answer key there is unreliable.

## Honest limits

- **Small test:** 6 plates from one lab and one camera; 6 front recordings carry the main result.
- **Answer key from a drawing:** the drawing is a sketch, and the grid was fitted to the picture.
  - Positions are checked against the visible inserts on the front side, to within a few pixels.
  - The 50 mm spacing is an assumption that the data support.
  - The key was made with no model output and no detector under test.
  - It uses 4 of the ten-layer model's input layers. That can only help that model, and it found nothing.
  - The one-picture model and the rules use cooling PC2, which the key does not use.
- **Leakage:** none possible between training and test. They are different plates from different labs (Spain vs Canada/Colombia), with no shared recordings. The chance check (key moved half a step) gives 0 to 3 "found" out of 75, so the found counts are not luck.
- **Weak input layer:** cooling PC2, fixed by the notebook, is weak on flash recordings. Other layers (PC3, kurtosis) show more inserts by eye, but switching would be tuning on the test plates.
- **Thresholds:** the 0.5 threshold and the 11 px / 12 px rules come from the notebook and were not tuned here.

## What would help next

- **Train on more than one panel and more than one kind of heating:** for example Mendeley jrsb4b9yy5 (1,034 CFRP images with masks) and Zenodo 22011210. Then test on a plate that was held out.
- **Prefer the one-picture model's design over ten fixed layers:** it survives a change in recording method; the ten-layer model does not.
- **Ask the dataset authors for the exact insert positions,** or mark the visible inserts by hand, to check the layout-based answer key.

## Reproduce

Run these from `training/` with the venv at `F:\Afeefa\ThermoFM\venv`. Data goes to `F:\Afeefa\ThermoFM\data\mendeley` (the 12 zips).

```
python mendeley_prep.py        # checks SHA-256, makes the layers (about 1 min per recording)
python mendeley_corners.py     # places the layout (about 2.5 min)
python mendeley_masks.py       # masks and overlays
python zero_shot.py            # scores, table, figure
```

Data: J. Erazo-Aux et al., "Thermal imagery from composite material academic samples", Mendeley Data v2, doi:10.17632/v4knrwgj9y.2, CC BY 4.0. Training data: O. D. Pedrayes and R. Usamentiaga, doi:10.5281/zenodo.5426793, CC BY 4.0.
