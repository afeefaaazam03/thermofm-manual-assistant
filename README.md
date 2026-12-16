# ThermoFM manual assistant (Task 3.1 prototype)

- `manual_qa/`: answers questions from aircraft inspection manuals with the page, highlights the quote, and checks pictures for damage. See `manual_qa/README.md`.
- `colab/cfrp_train.ipynb`: trains a CFRP defect model on Google Colab with the open dataset https://doi.org/10.5281/zenodo.5426793 (CC BY 4.0, Pedrayes and Usamentiaga).
- The manuals are FAA and NASA documents. `FAA-H-8083-31B_Airframe.pdf` (107 MB) is too large for GitHub. Download it from https://www.faa.gov/regulations_policies/handbooks_manuals/aviation/amt_airframe_handbook and put it in this folder.
- Test picture sources and licences: `manual_qa/test_images/CREDITS.md`.

## How it works (backend)

| Part | Method | Training |
|---|---|---|
| Manual Q&A | RAG: hybrid search (BM25 keywords + `nomic-embed-text` embeddings) over 1,706 manual passages, then **Qwen3 4B Instruct** writes the answer as exact quotes | None (zero-shot) |
| Quote check | Every quote must be found in the manual text, numbers must be in the quote, and the page comes from where the quote was found. Otherwise the answer is "Not found" | Rules |
| Highlight | PyMuPDF marks the quote yellow on a copy of the manual page | None |
| Heat map check | Classical image processing: colour map to heat values, multi-scale blob detection (scale-normalised Hessian), local contrast rules that reject edges and clamps | None (limits tuned on 6 pictures) |
| Photo check | **Qwen3-VL 4B Instruct** fills in a damage form | None (zero-shot, unreliable) |
| From damage to manual | The damage type found becomes a search, then the same Q&A step | None |

Everything runs locally on a laptop CPU with Ollama. No GPU, no data leaves the machine.

**Results so far:** 39 of 45 test questions answered correctly, 8 of 8 questions outside the manuals refused, about 40 s per answer. Heat map check: 421 of 592 defects found with 10 wrong boxes on two plates; 31 of 48 with 12 wrong boxes on a CFRP panel not used for tuning.

## Data we can use now

| Data | What | Licence |
|---|---|---|
| 7 manuals | FAA AC 20-107B, AC 43-214A, AC 43.13-1B, FAA-H-8083-31B; NASA CR-1999-208189, TM-2014-218560, TM-2020-220568 | US Government works |
| [Zenodo 5426793](https://doi.org/10.5281/zenodo.5426793) | One CFRP panel, 12 defects with masks, 36 step-heating scans | CC BY 4.0 |
| [Zenodo 22011210](https://doi.org/10.5281/zenodo.22011210) | `pca_guided_ae` code and two test plates with known defects | CC BY 4.0 |
| [Mendeley v4knrwgj9y](https://data.mendeley.com/datasets/v4knrwgj9y/2) | 3 CFRP + 3 GFRP plates (next test: different plates) | to check |
| [Mendeley jrsb4b9yy5](https://data.mendeley.com/datasets/jrsb4b9yy5) | 1,034 CFRP thermal images with masks | CC BY 4.0 |
| [Zenodo 24855512](https://doi.org/10.5281/zenodo.24855512) | CFRP panels after simulated lightning strike | CC BY 4.0 |

The lab's own CFRP and PLA recordings from the paper are not public yet.

## Questions to try

- What is Category 2 damage?
- When is the tap test not reliable?
- What can thermography detect?
- What is the main disadvantage of infrared thermography?
- What scarf ratio should I use for a scarf repair?
- What torque should I apply to the wheel nuts? (not in the manuals, so it should answer "Not found")

## Planned

1. **U-Net for CFRP defects** (in progress, `colab/cfrp_train.ipynb`): supervised training on Zenodo 5426793; it replaces the heat map rules only if it finds more defects with fewer wrong boxes.
2. **Test on other plates** (Mendeley 3 CFRP + 3 GFRP) to check it works beyond one panel.
3. **The lab's own recordings**, when available.
4. **ISO and ASTM thermography standards** added to the manuals.
5. **Expert check** of the test questions and answers.
