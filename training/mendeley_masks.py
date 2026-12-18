"""True-defect masks for the Mendeley plates, drawn from the published layout (Erazo-Aux et al. 2020, Data in Brief
32:106313, Fig. 2), placed on each recording by mendeley_corners.py. No model output is used.

    python mendeley_masks.py           # reads mendeley_corners.json, writes DATA/mendeley/masks/*.png + overlays

Layout, as drawn in Fig. 2 (front face, seen from the front):
- 300 x 300 mm plate, 25 square Teflon inserts in 5 columns x 5 rows.
- Column depths from the front face, left to right: 1.0, 0.6, 0.2, 0.4, 0.8 mm (from the back: 2 mm minus these).
- Sizes in mm (rows top to bottom); curved and trapezoidal plates give the same sizes as equivalent diameters
  (3.4, 5.6, 7.9, 11.3, 16.9 mm = squares of 3, 5, 7, 10, 15 mm).
- Centres: Fig. 2 is a sketch (the squares are drawn about 1.6 times too big), so it does not give exact positions.
  We use an even 50 mm grid (centres at 50, 100, 150, 200, 250 mm). The recordings confirm it: on the six front
  recordings the inserts sit 76 to 85 px apart, evenly, across and down.
- All three shapes are drawn as flat: the trapezoid's 30 degree sides do not look narrower in the recordings, and
  the curved plate's radius is not given (seen_width keeps the trapezoid correction, switched off).

Corners: mendeley_corners.json gives, for each recording, the image points of the layout's own corners in the order
"layout top-left, top-right, bottom-right, bottom-left" (wherever they land in the picture, so a back-face or turned
recording is handled by the order of the points), plus how they were found and whether the placement is sure.
"""
import json, os
import numpy as np, cv2
from PIL import Image
from common import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(DATA_ROOT, "mendeley")
SIZES = [[3, 15, 3, 15, 3], [5, 10, 5, 10, 5], [7, 7, 7, 7, 7], [10, 5, 10, 5, 10], [15, 3, 15, 3, 15]]
DEPTH_FRONT = [1.0, 0.6, 0.2, 0.4, 0.8]
GRID = [50, 100, 150, 200, 250]
PLATE = 300.0


def seen_width(x_mm, plate_id, flat=True):
    """Position along the width as seen from the front, in 0..1 of the seen plate width. The recordings show an even
    grid on all three plate shapes (see mendeley_corners.py), so the trapezoid correction is off by default."""
    if flat or plate_id != "008":
        return x_mm / PLATE
    c = np.cos(np.radians(30))
    def f(x):
        return np.where(x < 100, x * c, np.where(x <= 200, 100 * c + (x - 100), 100 * c + 100 + (x - 200) * c))
    return f(np.asarray(x_mm, float)) / f(PLATE)


def inserts(plate_id, back):
    out = []
    for r in range(5):
        for k in range(5):
            s = SIZES[r][k]
            d = DEPTH_FRONT[k] if not back else round(2.0 - DEPTH_FRONT[k], 1)
            out.append({"row": r, "col": k, "size_mm": s, "depth_mm": d, "x": GRID[k], "y": GRID[r]})
    return out


def make_mask(corners, shape, plate_id, back):
    """Returns label image (0 = sound, i+1 = insert i) and the insert list."""
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), np.float32(corners))
    lab = np.zeros(shape, np.uint8)
    ins = inserts(plate_id, back)
    for i, d in enumerate(ins):
        xs = [d["x"] - d["size_mm"] / 2, d["x"] + d["size_mm"] / 2]
        ys = [(d["y"] - d["size_mm"] / 2) / PLATE, (d["y"] + d["size_mm"] / 2) / PLATE]
        u = [float(seen_width(x, plate_id)) for x in xs]
        sq = np.float32([[u[0], ys[0]], [u[1], ys[0]], [u[1], ys[1]], [u[0], ys[1]]])[None]
        poly = cv2.perspectiveTransform(sq, H)[0]
        cv2.fillPoly(lab, [np.round(poly * 8).astype(np.int32)], i + 1, shift=3)
        c = cv2.perspectiveTransform(np.float32([[[float(seen_width(d["x"], plate_id)), d["y"] / PLATE]]]), H)[0, 0]
        d["centre_px"] = [round(float(c[0]), 1), round(float(c[1]), 1)]
        d["area_px"] = int((lab == i + 1).sum())
    return lab, ins


if __name__ == "__main__":
    corners = json.load(open(os.path.join(HERE, "mendeley_corners.json")))
    os.makedirs(os.path.join(SRC, "masks"), exist_ok=True)
    table = {}
    for name, c in corners.items():
        if name.startswith("_") or not c["placed"]:
            continue
        d = np.load(os.path.join(SRC, "layers", name + ".npz"))
        shape = d["pc2"].shape
        plate_id = name.split("_")[0].split("-")[1]
        lab, ins = make_mask(c["corners"], shape, plate_id, "Back" in name)
        Image.fromarray(lab).save(os.path.join(SRC, "masks", name + ".png"))
        table[name] = ins
        rgb = np.repeat((d["pc2"][..., None] * 255).astype(np.uint8), 3, 2).copy()
        edge = cv2.morphologyEx((lab > 0).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        rgb[edge] = (255, 40, 40)
        cv2.polylines(rgb, [np.int32(c["corners"])], True, (40, 200, 255), 1)
        cv2.circle(rgb, tuple(int(v) for v in c["corners"][0]), 5, (255, 220, 0), -1)        # layout top-left
        Image.fromarray(rgb).save(os.path.join(SRC, "masks", name + "_overlay.png"))
        print(name, "inserts with at least 1 pixel:", sum(i["area_px"] > 0 for i in ins))
    json.dump(table, open(os.path.join(SRC, "masks", "inserts.json"), "w"), indent=1)
