"""Build the static GitHub Pages demo in RIG_plan/demo from saved results. Usage: python manual_qa/build_demo.py <RIG_plan folder>. Needs demo/data/guide_raw.json (the /guide answers for hot spot, cold spot, and both)."""
import hashlib, inspect, json, shutil, sys
from pathlib import Path
import numpy as np, pymupdf
from matplotlib import colormaps

ROOT = Path(sys.argv[1]); QA = ROOT / "manual_qa"; OUT = ROOT / "demo"
sys.path.insert(0, str(QA))
import vision
from highlight import mark

docs = json.load(open(QA / "index/chunks.json", encoding="utf-8"))["docs"]
(OUT / "pages").mkdir(parents=True, exist_ok=True)
made = {}


def extract(p, quote):
    """A small PDF with only the cited pages, the quote marked yellow. Returns its path, or None."""
    d = docs[p["doc"]]
    key = (p["doc"], p["page"], p["page_end"], quote)
    if key in made:
        return made[key]
    src = ROOT / d["file"]
    if not src.exists():
        made[key] = None
        return None
    data, share = (mark(src, quote, p["page"], p["page_end"]) if quote else (None, 0))
    doc = pymupdf.open(stream=data, filetype="pdf") if data else pymupdf.open(src)
    small = pymupdf.open()
    small.insert_pdf(doc, from_page=p["page"] - 1, to_page=p["page_end"] - 1, annots=True)
    name = "pages/" + hashlib.sha1(repr(key).encode()).hexdigest()[:12] + ".pdf"
    small.save(OUT / name, garbage=4, deflate=True)
    made[key] = name
    return name


def slim(a):
    pts = [{k: p[k] for k in ("quote", "text", "doc", "section", "title", "page", "page_end", "label", "label_end")} | {"pdf": extract(p, p["quote"])} for p in a.get("points", [])]
    src = [{k: s[k] for k in ("doc", "section", "title", "page", "page_end", "label", "label_end")} | {"pdf": extract(s, "")} for s in a.get("sources", [])[:3]] if not a.get("found") else []
    return {"found": a.get("found", False), "points": pts, "sources": src}


answers = [{"question": r["question"]} | slim(r) for r in json.load(open(QA / "results.json", encoding="utf-8"))]
guide = {k: slim(v) for k, v in json.load(open(OUT / "data/guide_raw.json", encoding="utf-8")).items()}
json.dump({"docs": {n: d["title"] for n, d in docs.items()}, "answers": answers, "guide": guide},
          open(OUT / "data/answers.json", "w", encoding="utf-8"), ensure_ascii=False)

# The heat-map check, to run in the browser with Pyodide. Same code as vision.py; colour scales stored as numbers.
scales = {n: (colormaps[n](np.linspace(0, 1, 128))[:, :3] * 255).round(2).tolist() for n in ("jet", "inferno", "plasma", "hot", "turbo", "viridis")}
consts = "\n".join(f"{k} = {getattr(vision, k)!r}" for k in ("EDGE", "NOISE", "NOISE_CAP", "MIN_STRENGTH", "MIN_STEP", "RING", "RING_PART", "GAP", "STRONG", "HALO", "MAX_SIDE", "PLACES"))
src = "\n\n".join(inspect.getsource(f) for f in (vision.prepare, vision.heat_values, vision.heat_spots))
src = src.replace('colormaps[name](np.linspace(0, 1, 128))[:, :3].astype(np.float32) * 255', 'np.array(SCALES[name], dtype=np.float32)')
assert "colormaps" not in src
(OUT / "heat.py").write_text('"""Heat-map spot finder from manual_qa/vision.py, run in the browser. No AI model."""\nimport io\nimport numpy as np\nfrom PIL import Image, ImageOps\nfrom scipy import ndimage\n\n'
                             + consts + "\nSCALES = " + json.dumps(scales) + "\n\n\n" + src, encoding="utf-8")

# example heat maps and what the desktop app finds on them, to check the browser gives the same
ex = OUT / "examples"; ex.mkdir(exist_ok=True)
check = {}
for f in ["real_thermal_plate_A.png", "real_thermal_plate_A_view2.png", "real_thermal_plate_B.png", "cfrp/thermal_cfrp_panel_view1.png",
          "cfrp/thermal_cfrp_panel_view2.png", "cfrp/thermal_cfrp_lightning_40kV.png", "simulated_thermal_hotspot.png", "simulated_thermal_clean.png"]:
    shutil.copy(QA / "test_images" / f, ex / Path(f).name)
    check[Path(f).name] = vision.look((QA / "test_images" / f).read_bytes(), True)["findings"]
json.dump(check, open(OUT / "data/expected_spots.json", "w"), indent=0)
print(len(answers), "answers,", sum(1 for v in made.values() if v), "page files,", round(sum(p.stat().st_size for p in (OUT / "pages").glob("*.pdf")) / 1e6, 1), "MB;",
      sum(1 for v in made.values() if v is None), "missing")
