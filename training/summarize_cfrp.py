"""After train_cfrp.py ONE and ALL: results table, rule-based baseline on the same scans, results.json, examples.png.

Same summary as notebook cell 12 and figure as cell 13, plus the rule finder run here on the uncropped
cooling-PC2 picture of every scan (the Colab number 31/12 was on cropped pictures, made earlier).
"""
import json, os, shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import OUT, SHOW, load_zenodo, score, total
from rules import rules_map

HERE = os.path.dirname(os.path.abspath(__file__))
X, Y, ANGLE = load_zenodo()
rows = json.load(open(os.path.join(OUT, "rows_ONE.json"))) + json.load(open(os.path.join(OUT, "rows_ALL.json")))
maps = {m: np.load(os.path.join(OUT, f"maps_{m}.npz")) for m in ("ONE", "ALL")}

rule_maps = {}
for i in range(len(X)):
    rule_maps[i], _ = rules_map(X[i][SHOW].astype("float32"))
    rows.append({"mode": "RULES", "angle": int(ANGLE[i])} | score(rule_maps[i], Y[i]))

summary = {}
for mode, name in (("RULES", "Spot finder (rules), uncropped"), ("ONE", "U-Net, one picture"), ("ALL", "U-Net, ten layers")):
    mine = [r for r in rows if r["mode"] == mode]
    summary[name] = {"all 36 scans": total(mine), "4 scans used before": total([r for r in mine if r["angle"] in (0, 90, 180, 270)])}
colab = {"U-Net, one picture": {"4": (42, 13), "36": (379, 158, 0.48)}, "U-Net, ten layers": {"4": (46, 3), "36": (416, 41, 0.65)},
         "Spot finder (rules), uncropped": {"4": (31, 12), "36": None}}

lines = ["| Method | 4 scans: found / wrong (Colab) | 36 scans: found / wrong / IoU | Colab, 36 scans |", "|---|---|---|---|"]
for name, s in summary.items():
    a, b, c = s["4 scans used before"], s["all 36 scans"], colab[name]
    c36 = f"{c['36'][0]} / {c['36'][1]} / {c['36'][2]}" if c["36"] else "not run"
    lines.append(f"| {name} | {a['found']} of {a['defects']} / {a['wrong']} ({c['4'][0]} / {c['4'][1]}) | "
                 f"{b['found']} of {b['defects']} / {b['wrong']} / {b['overlap']} | {c36} |")
table = "\n".join(lines)
print(table)

json.dump({"summary": summary, "colab_2026-12-14": colab, "rows": rows, "data": "doi:10.5281/zenodo.5426793",
           "note": "one laminate, so not a test on new parts; the Colab rule number was on cropped pictures"},
          open(os.path.join(OUT, "results.json"), "w"), indent=1)

pick = [int(np.where(ANGLE == a)[0][0]) for a in (0, 90, 180, 270)]
fig, ax = plt.subplots(4, 5, figsize=(19, 12))
for r, i in enumerate(pick):
    a = str(int(ANGLE[i]))
    for c, (title, im) in enumerate([("picture (cool PC2)", X[i][SHOW]), ("true defects", Y[i]), ("rules", rule_maps[i]),
                                     ("U-Net, one picture", maps["ONE"][a]), ("U-Net, ten layers", maps["ALL"][a])]):
        ax[r, c].imshow(im.astype("float32"), cmap="gray", vmin=0, vmax=1)
        ax[r, c].set_title(f"{title}, {a} deg"); ax[r, c].axis("off")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "examples.png"), dpi=80)

os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
for f in ("results.json", "examples.png"):
    shutil.copy(os.path.join(OUT, f), os.path.join(HERE, "results", "cfrp_" + f))
open(os.path.join(HERE, "results", "cfrp_table.md"), "w").write(table + "\n")
print("Saved results.json, examples.png and the table to", os.path.join(HERE, "results"))
