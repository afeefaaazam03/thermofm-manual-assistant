"""Place the published insert layout (Erazo-Aux et al. 2020, Fig. 2) on each Mendeley recording and write
mendeley_corners.json for mendeley_masks.py. No model output and no detector being compared is used.

    python mendeley_corners.py

What was tried first, and why it was dropped: placing the layout from the four plate corners. The top edge is
outside the picture in most recordings, the plate holder at the bottom heats up with the plate, and the trapezoid's
sloped sides do not look narrower as the drawing predicts. So corner positions could not be measured well enough
(the clearest recording showed the layout would land up to a full row, 50 mm, off).

What is done instead: the 25 inserts sit on an even 5 x 5 grid, 50 mm apart (checked on the six front recordings:
rows and columns are 76 to 85 px apart, evenly). The whole drawn layout is placed as one rigid grid. Four things
are fitted per recording: the grid centre (x, y), the spacing (70 to 95 px per 50 mm, same across and down), and
which way the layout is turned (4 ways; a left-right mirror gives the same squares, since the sizes are symmetric,
so it only swaps the 0.4/0.6 and 0.8/1.0 mm columns, which are therefore reported as pairs). The fit keeps the
placement whose 25 squares, each counted equally, cover the most "something is there" signal: local contrast of
the cooling kurtosis, skewness, PC3 and PC4 layers. Inserts nobody can see are placed by the grid, not by eye.

Plate outline: the grid may only sit where the plate it belongs to (3 grid steps on each side of its centre) covers
the hot area seen right after the flash, give or take 20 mm. Without this, the fit can slide one row onto the hot
plate holder.

Placed or not: the position counts only if the fitted grid stands at least 4 robust standard deviations above the
same grid laid anywhere else in the picture (z >= 4). The turn counts only if it also beats the best other turn at the
same place by 10 % of its height above the median of all placements. Recordings whose position fails are not scored;
recordings whose turn fails get found / wrong boxes but no IoU (the insert centres do not depend on the turn, the
sizes do). These limits were set after a first version (plate corners) and a second (no plate outline) put the grid
visibly in the wrong place; they were fixed before the z values below were seen.
"""
import json, os
import numpy as np
from scipy import ndimage
from common import DATA_ROOT
from mendeley_masks import SIZES

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(DATA_ROOT, "mendeley")
MARGIN = 0.10                                       # turn: beat the best other turn at the same place by 10 %
Z_MIN = 4.0                                         # position: fit at least 4 robust SDs above the grid laid elsewhere
TOL_MM = 20                                        # plate edge vs hot-area edge (holder glare, blurred edges)


def evidence(d):
    ev = 0
    for k in ("raw_cKurt", "raw_cSkew", "raw_cPC3", "raw_cPC4"):
        x = d[k].astype(np.float64)
        r = x - ndimage.median_filter(x, 41)
        ev = ev + np.minimum(np.abs(r) / (np.median(np.abs(r)) * 1.48 + 1e-12), 8)
    ev = ev - ndimage.uniform_filter(ev, 31)        # only what stands out from its own surroundings: an evenly
    ev[:, :12] = 0; ev[:, -12:] = 0                 # rough area (the holder) scores about zero; side edges ignored
    ev[:8] = 0; ev[-8:] = 0
    return ev


def hot_area(first):
    """Rows and columns covered by the plate right after the flash: the largest hot area of the first cooling frame."""
    img = ndimage.median_filter(first.astype(np.float64), 5)
    lo, hi = np.percentile(img, 2), np.percentile(img, 60)
    hot = ndimage.binary_opening(img > (lo + hi) / 2, np.ones((5, 5)))
    lab, n = ndimage.label(hot)
    hot = lab == (np.argmax(ndimage.sum(hot, lab, range(1, n + 1))) + 1)
    rows = np.where(hot.mean(1) > 0.5)[0]
    cols = np.where(hot.mean(0) > 0.5)[0]
    return rows[0], rows[-1], cols[0], cols[-1]


def allowed(pitch, shape, area, tol, curved):
    """Box of grid centres for which the plate (3 grid steps on each side of the centre, as the inserts sit 50 mm
    inside a 300 mm plate) covers the hot area, give or take tol pixels. For the flat and trapezoid plates, a hot-area
    edge inside the picture must also be the plate edge (give or take tol). The curved plate's sides tilt away from
    the flash and camera, so its hot area is narrower than the plate: there it only has to be covered."""
    h, w = shape
    top, bottom, left, right = area
    half = 3 * pitch
    lo_y, hi_y = bottom - half - tol, top + half + tol
    lo_x, hi_x = right - half - tol, left + half + tol
    if not curved:
        if top > 2:
            lo_y = max(lo_y, top + half - tol)
        if bottom < h - 3:
            hi_y = min(hi_y, bottom - half + tol)
        if left > 2:
            lo_x = max(lo_x, left + half - tol)
        if right < w - 3:
            hi_x = min(hi_x, right - half + tol)
    return (lo_y, hi_y), (lo_x, hi_x)


def squares(k):
    """Layout squares (row, col, size) after turning the layout k quarter turns clockwise, in grid units."""
    out = []
    for r in range(5):
        for c in range(5):
            rr, cc = r, c
            for _ in range(k):
                rr, cc = cc, 4 - rr
            out.append((rr - 2, cc - 2, SIZES[r][c]))
    return out


def template(k, pitch, shape):
    """Each square weighs 1 in total, so every insert counts the same."""
    t = np.zeros(shape)
    cy, cx = shape[0] // 2, shape[1] // 2
    for gy, gx, s in squares(k):
        half = max(s / 50 * pitch / 2, 1.0)
        y0, y1 = int(round(cy + gy * pitch - half)), int(round(cy + gy * pitch + half)) + 1
        x0, x1 = int(round(cx + gx * pitch - half)), int(round(cx + gx * pitch + half)) + 1
        t[y0:y1, x0:x1] = 1.0 / ((y1 - y0) * (x1 - x0))
    return t / 25


def corners(k, pitch, cx, cy):
    """Picture points of the layout's own corners TL, TR, BR, BL (plate is 6 grid steps wide)."""
    pts = []
    for gy, gx in ((-3, -3), (-3, 3), (3, 3), (3, -3)):
        for _ in range(k):
            gy, gx = gx, -gy
        pts.append([cx + gx * pitch, cy + gy * pitch])
    return pts


if __name__ == "__main__":
    out = {"_how": __doc__, "_margin_rule": MARGIN}
    for f in json.load(open(os.path.join(HERE, "mendeley_files.json"))):
        name = f["filename"][:-4]
        d = np.load(os.path.join(SRC, "layers", name + ".npz"))
        ev = evidence(d)
        h, w = ev.shape
        area = hot_area(d["first"])
        E = np.fft.rfft2(ev, s=(2 * h, 2 * w))
        cand = []                                                            # (score, k, pitch, cx, cy)
        maps = {}
        yy, xx = np.mgrid[0:h, 0:w]
        for k in range(4):
            for pitch in np.arange(70, 95.5, 1.0):
                t = template(k, pitch, (2 * h, 2 * w))
                t = np.roll(t, (-h, -w), (0, 1))                             # centre of template at (0, 0)
                corr = np.fft.irfft2(E * np.conj(np.fft.rfft2(t)), s=(2 * h, 2 * w))[:h, :w]
                maps[k, float(pitch)] = corr.copy()
                (y0, y1), (x0, x1) = allowed(pitch, (h, w), area, TOL_MM / 50 * pitch, "-007_" in name)
                m = 2.15 * pitch                                             # whole grid inside the picture
                ok = (yy >= max(y0, m)) & (yy <= min(y1, h - 1 - m)) & (xx >= max(x0, m)) & (xx <= min(x1, w - 1 - m))
                sub = np.where(ok, corr, -np.inf)
                for _ in range(6):                                           # a few local peaks per setting
                    if not np.isfinite(sub.max()):
                        break
                    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
                    cand.append((float(sub[iy, ix]), k, float(pitch), float(ix), float(iy)))
                    sub[max(0, iy - 20):iy + 21, max(0, ix - 20):ix + 21] = -np.inf
        cand.sort(key=lambda c: -c[0])
        s, k, pitch, cx, cy = cand[0]
        median = float(np.median([c[0] for c in cand]))
        # Two separate questions. Where is the grid? (rivals: any turn, at least half a step away). Which way is the
        # layout turned? (rivals: another turn at the same place). The 25 insert centres do not depend on the turn,
        # so "found" and "wrong boxes" need only the first; the overlap (IoU) also needs the insert sizes, so the second.
        # Is the grid seen at all? The same grid laid anywhere else in the picture (whole grid inside, at least half
        # a step from the fit) gives the chance level; z = how far the fit stands above it, in robust standard deviations.
        corr = maps[k, pitch]
        m = int(np.ceil(2.15 * pitch))
        away = np.hypot(yy - cy, xx - cx) >= pitch / 2
        null = corr[m:h - m, m:w - m][away[m:h - m, m:w - m]]
        z = (s - np.median(null)) / (1.4826 * np.median(np.abs(null - np.median(null))) + 1e-12)
        same_place = [c[0] for c in cand if c[1] != k and np.hypot(c[3] - cx, c[4] - cy) < pitch / 2]
        turn_margin = (s - max(same_place)) / max(s - median, 1e-12) if same_place else 1.0
        pos_margin = z
        placed, turned = bool(z >= Z_MIN), bool(z >= Z_MIN and turn_margin >= MARGIN)
        out[name] = {"hot_area_rows_cols": [int(v) for v in area], "placed": placed, "turn_sure": turned,
                     "corners": [[round(v, 1) for v in p] for p in corners(k, pitch, cx, cy)],
                     "turn": k, "pitch_px": pitch, "centre": [cx, cy], "fit": round(s, 4), "median": round(median, 4),
                     "position_z": round(float(z), 2), "turn_margin": round(float(turn_margin), 3)}
        print(f"{name:38} {'PLACED' if placed else 'not placed':10} {'turn sure' if turned else 'turn unsure':11} turn {k}"
              f" pitch {pitch:4.0f} centre ({cx:5.1f},{cy:5.1f})  z {z:5.1f}  turn {turn_margin:5.2f}", flush=True)
    json.dump(out, open(os.path.join(HERE, "mendeley_corners.json"), "w"), indent=1)
