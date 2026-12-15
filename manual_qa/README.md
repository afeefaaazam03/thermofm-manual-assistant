# Manual assistant

Ask questions or check a picture. Answers quote the manuals with the page. Everything runs on this PC.

- **Start:** open Ollama, then double-click `start.bat`. Keep its window open. The page is http://127.0.0.1:5055
- **Add a manual:** put the PDF in the folder above, add a line to `MANUALS` in `build_index.py`, run `python build_index.py` (about 10 minutes), then restart.
- **Test it:** `python evaluate.py` runs `questions.json` and writes `results.json`.

Needs Python with `requirements.txt`, `pdftotext` (comes with Git for Windows), and the Ollama models
`qwen3:4b-instruct`, `nomic-embed-text` and `qwen3-vl:4b-instruct`.

| File | Job |
|---|---|
| `build_index.py` | Cuts manuals into passages with section and page |
| `rag.py` | Finds passages, answers, and checks every quote against the manual |
| `highlight.py` | Marks the quoted text in yellow on a temporary copy of the manual page |
| `vision.py` | Finds damage in a picture and turns it into a manual search |
| `app.py`, `page.html` | The web page |

## Heat map check

Choose "Heat map", then add the picture. Each spot is compared with the area right around it. No AI model is used for this step.

| Test | Defects boxed | Wrong boxes |
|---|---|---|
| Two plates, 48 pictures | 421 of 592 | 10 |
| CFRP laminate, 4 pictures (not used for tuning) | 31 of 48 | 12 |

- Plates: 6 of the 48 pictures were used for tuning. The defects were marked by eye, and many are too faint to see in every picture.
- CFRP laminate: the defects were marked by the dataset's authors (https://doi.org/10.5281/zenodo.5426793). 9 of the 12 wrong boxes are real hot or cold marks that are not defects.
- One picture alone often misses faint defects, so check several pictures of the same part.
- Colour bars, text and objects that are not aircraft parts are also marked as spots.
