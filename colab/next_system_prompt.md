I'm a research assistant on the KU RIG-2026 "ThermoFM" project (Task 3.1). I need you to train a CFRP defect segmentation model on this machine and test it zero-shot on composite plates it has never seen. Please do the work, and keep me updated in short, plain language.

**Run everything on this machine and its own GPU. Do not use Google Colab or any other cloud service.** The notebook below is only the source of the code: turn it into Python scripts and run them here.

## Background
- Code: https://github.com/afeefaaazam03/thermofm-manual-assistant (public). Clone it.
- `colab/cfrp_train.ipynb` already trains a small U-Net on the open dataset Zenodo 5426793 (https://doi.org/10.5281/zenodo.5426793, CC BY 4.0, Pedrayes and Usamentiaga): one CFRP panel, 12 defects with masks, 36 step-heating scans at angles 0 to 350. It has two modes: "ONE" (one processed picture, the kind the app gets) and "ALL" (ten processed layers). Read the notebook for preprocessing, model, scoring and the 4-fold split by angle blocks.
- Results from Colab (`colab/results_2026-12-14.md`): the rule-based spot finder found 31 of 48 defects with 12 wrong boxes. The U-Net "ten layers" found 416 of 432 with 41 wrong (IoU 0.65), and "one picture" found 379 of 432 with 158 wrong (IoU 0.48). Every scan is the same panel, so it is not proven on other parts. The model file was not saved, so it must be trained again.
- The rule-based spot finder is `heat_spots()` in `manual_qa/vision.py`.

## What "zero-shot" means here
Train only on the Zenodo panel. Then test on new plates **without any training or fine-tuning on them**. This shows whether it works beyond one panel.

## Steps
1. **Check the machine first and tell me:** GPU model and memory, CUDA and driver, Python version, and free space on each disk. The disk is short on space: ask me where to put data before you download anything. Put the dataset, environment and outputs on that disk. Do not delete anything you did not create.
2. **Set up** a Python virtual environment on that disk, with PyTorch for this CUDA version and what the notebook needs.
3. **Train again here** with the notebook's code, as Python scripts (not Colab). Run long jobs in the background and write logs. Check you get numbers close to the Colab results. **Save the model files** (one-picture and ten-layer, trained on all 36 scans) plus `results.json` and an example figure.
4. **Get the zero-shot test data:** Mendeley "3 CFRP + 3 GFRP plates", https://data.mendeley.com/datasets/v4knrwgj9y/2. Check its licence, size and file format first and tell me. If the site shows a bot check, don't try to get around it: tell me, and I'll download it myself and put it where you say.
5. **Prepare the new plates the same way as the training data.** The ten-layer model needs the same processed layers as the notebook makes. If the new data is a different kind of recording (different camera, heating, frame rate or format), explain what you changed and why. Never fit anything to the test plates.
6. **Score zero-shot** on every new plate, CFRP and GFRP separately, with the notebook's score function (defects found, wrong boxes, IoU). Run the rule-based spot finder on the same pictures for comparison. If the new data has no defect masks, tell me and suggest how to mark them, and don't guess.
7. **Report:** a short Markdown file `training/zero_shot_results.md` (put the scripts in `training/` too) with a table (method × plate type: found, wrong, IoU), a figure of examples (picture, true defects, rules, U-Net), what worked, what failed, and honest limits. Keep numbers exact and say how "found" was counted.

## Rules
- Keep my personal details out of anything sent to outside services.
- Ask before big downloads (over 2 GB) or before using a disk I didn't name.
- Commits: author `afeefaaazam03 <afeefaaazam03@users.noreply.github.com>`, plain messages, **no "Co-Authored-By: Claude" or "Generated with Claude" lines**. Don't commit datasets or model files bigger than 50 MB; tell me where they are instead. Ask me before pushing.
- If a result looks too good, check for leakage (the same panel or plate in both training and testing) before reporting it.
