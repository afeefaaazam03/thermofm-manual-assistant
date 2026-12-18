"""Zero-shot test on the Mendeley plates: the two U-Nets trained only on Zenodo 5426793, and the rule finder
heat_spots(), on the same pictures. Nothing is trained, tuned or fitted on these plates.

    python zero_shot.py    # after mendeley_prep.py and mendeley_masks.py

Scoring: the notebook's score() (found = a marked area of at least 12 pixels centred within 11 pixels of an insert's
centre; wrong box = a marked area near no insert; IoU = pixel overlap of prob > 0.5 with the mask).
Also reports which inserts were found, by depth and size, with the same rule.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage
from PIL import Image
from common import DATA_ROOT, OUT, load_model, run, score, total
from rules import rules_map

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(DATA_ROOT, "mendeley")
PC2 = 3                                            # cooling PC2 in the ten layers, the one-picture model's input


def found_ids(prob, lab):
    """Same rule as score(), but says which inserts (label numbers) were found."""
    ids = [i for i in range(1, lab.max() + 1) if (lab == i).any()]
    real = {i: ndimage.center_of_mass(lab == i) for i in ids}
    got, m = ndimage.label(prob > 0.5, np.ones((3, 3)))
    out = set()
    for j in range(1, m + 1):
        if (got == j).sum() < 12:
            continue
        y, x = ndimage.center_of_mass(got == j)
        near = [i for i in ids if np.hypot(real[i][0] - y, real[i][1] - x) < 11]
        if near:
            out.add(min(near, key=lambda i: np.hypot(real[i][0] - y, real[i][1] - x)))
    return out


nets = {"ONE": load_model(os.path.join(OUT, "cfrp_one_picture.pt"))[0], "ALL": load_model(os.path.join(OUT, "cfrp_ten_layers.pt"))[0]}
inserts = json.load(open(os.path.join(SRC, "masks", "inserts.json")))
placement = json.load(open(os.path.join(HERE, "mendeley_corners.json")))
# depth groups: the layout's left-right mirror cannot be told apart (same sizes), so mirrored columns are paired
GROUP = {2: "centre column", 1: "inner pair", 3: "inner pair", 0: "outer pair", 4: "outer pair"}
DEPTHS = {("front", "centre column"): "0.2 mm", ("front", "inner pair"): "0.4-0.6 mm", ("front", "outer pair"): "0.8-1.0 mm",
          ("back", "centre column"): "1.8 mm", ("back", "inner pair"): "1.4-1.6 mm", ("back", "outer pair"): "1.0-1.2 mm"}
rows, maps, detail = [], {}, []
for name in sorted(inserts):
    d = np.load(os.path.join(SRC, "layers", name + ".npz"))
    lab = np.array(Image.open(os.path.join(SRC, "masks", name + ".png")))
    truth = lab > 0
    X = d["X"].astype("float32")
    m = {"RULES": rules_map(X[PC2])[0], "ONE": run(nets["ONE"], X[[PC2]]), "ALL": run(nets["ALL"], X)}
    kind, face = name[:4], ("back" if "Back" in name else "front")
    sure = placement[name]["turn_sure"]
    for method, prob in m.items():
        maps[name, method] = prob
        sc = score(prob, truth)
        rows.append({"plate": name, "kind": kind, "face": face, "method": method, "turn_sure": sure,
                     "marks": int(sc["found"] + sc["wrong"])} | sc)
        got = found_ids(prob, lab)
        for i, ins in enumerate(inserts[name]):
            detail.append({"plate": name, "kind": kind, "face": face, "method": method, "size_mm": ins["size_mm"],
                           "depth": DEPTHS[face, GROUP[ins["col"]]], "found": (i + 1) in got, "in_picture": ins["area_px"] > 0})
    print(name, {r["method"]: (r["found"], r["defects"], r["wrong"], round(r["overlap"], 3)) for r in rows[-3:]}, flush=True)

NAMES = {"RULES": "Spot finder (rules)", "ONE": "U-Net, one picture", "ALL": "U-Net, ten layers"}
def tot(rs):
    """Found and wrong over all rows; IoU only over recordings where the layout's turn (so the insert sizes) is sure."""
    t = {k: sum(r[k] for r in rs) for k in ("found", "defects", "wrong", "marks")}
    ious = [r["overlap"] for r in rs if r["turn_sure"]]
    return t | {"overlap": round(float(np.mean(ious)), 3) if ious else None, "recordings": len(rs), "iou_recordings": len(ious)}


summary = {}
for kind in ("CFRP", "GFRP"):
    for face in ("front", "back"):
        for method in NAMES:
            rs = [r for r in rows if r["kind"] == kind and r["method"] == method and r["face"] == face]
            if rs:
                summary[f"{kind} {face} {method}"] = tot(rs)
by_depth, by_size = {}, {}
for kind in ("CFRP", "GFRP"):
    for method in NAMES:
        for dep in ("0.2 mm", "0.4-0.6 mm", "0.8-1.0 mm"):
            xs = [x for x in detail if x["kind"] == kind and x["method"] == method and x["depth"] == dep]
            by_depth[f"{kind} {method} {dep}"] = [sum(x["found"] for x in xs), len(xs)]
        for s in (3, 5, 7, 10, 15):
            xs = [x for x in detail if x["kind"] == kind and x["method"] == method and x["size_mm"] == s and x["face"] == "front"]
            by_size[f"{kind} {method} {s}"] = [sum(x["found"] for x in xs), len(xs)]
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump({"summary": summary, "by_depth": by_depth, "by_size": by_size, "rows": rows, "inserts": detail,
           "data": "doi:10.17632/v4knrwgj9y.2 (CC BY 4.0), models trained only on doi:10.5281/zenodo.5426793"},
          open(os.path.join(HERE, "results", "zero_shot_results.json"), "w"), indent=1)

lines = ["| Method | Plates | Recordings | Found | Wrong boxes | IoU (mean) |", "|---|---|---|---|---|---|"]
for face in ("front", "back"):
    for kind in ("CFRP", "GFRP"):
        for method, label in NAMES.items():
            t = summary.get(f"{kind} {face} {method}")
            if t:
                iou = "n/a" if t["overlap"] is None else f"{t['overlap']} ({t['iou_recordings']} rec.)"
                lines.append(f"| {label} | {kind}, {face} | {t['recordings']} | {t['found']} of {t['defects']} | {t['wrong']} | {iou} |")
open(os.path.join(HERE, "results", "zero_shot_table.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
print("by depth:", json.dumps(by_depth))

pick = [n for n in ("CFRP-006_facq-145Hz_s-Front_Img-2000", "CFRP-008_facq-145Hz_s-Front_Img-2000",
                    "GFRP-006_facq-145Hz_s-Front_Img-2000", "GFRP-008_facq-145Hz_s-Front_Img-2000") if n in inserts]
fig, ax = plt.subplots(len(pick), 5, figsize=(19, 3.9 * len(pick)), squeeze=False)
for r, name in enumerate(pick):
    d = np.load(os.path.join(SRC, "layers", name + ".npz"))
    lab = np.array(Image.open(os.path.join(SRC, "masks", name + ".png")))
    short = name.split("_")[0] + " " + ("back" if "Back" in name else "front")
    for c, (title, im) in enumerate([("picture (cool PC2)", d["X"][PC2]), ("true inserts (layout)", lab > 0),
                                     ("rules", maps[name, "RULES"]), ("U-Net, one picture", maps[name, "ONE"]),
                                     ("U-Net, ten layers", maps[name, "ALL"])]):
        ax[r, c].imshow(np.asarray(im, "float32"), cmap="gray", vmin=0, vmax=1)
        ax[r, c].set_title(f"{title}, {short}"); ax[r, c].axis("off")
plt.tight_layout(); plt.savefig(os.path.join(HERE, "results", "zero_shot_examples.png"), dpi=75)
print("Saved results/zero_shot_results.json, zero_shot_table.md, zero_shot_examples.png")
