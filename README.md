# ThermoFM manual assistant (KU RIG-2026, Task 3.1 prototype)

- `manual_qa/`: answers questions from aircraft inspection manuals with the page, highlights the quote, and checks pictures for damage. See `manual_qa/README.md`.
- `colab/cfrp_train.ipynb`: trains a CFRP defect model on Google Colab with the open dataset https://doi.org/10.5281/zenodo.5426793 (CC BY 4.0, Pedrayes and Usamentiaga).
- The manuals are FAA and NASA documents. `FAA-H-8083-31B_Airframe.pdf` (107 MB) is too large for GitHub. Download it from https://www.faa.gov/regulations_policies/handbooks_manuals/aviation/amt_airframe_handbook and put it in this folder.
- Test picture sources and licences: `manual_qa/test_images/CREDITS.md`.
