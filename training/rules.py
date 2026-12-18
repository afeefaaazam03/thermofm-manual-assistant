"""Run the app's rule-based spot finder, heat_spots() in manual_qa/vision.py, and turn its boxes into a map that
the notebook's score() can read.

The picture goes through the same steps as in the app: 8-bit grey picture -> prepare() (JPEG, longest side 768)
-> heat_spots(). Each spot comes back as a square box of +-1.2 spot radii around its centre. It is drawn back at
full size as a filled ellipse of one spot radius, so "found" uses the spot centre and the overlap uses the spot size.
"""
import io, os, sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "manual_qa"))
from vision import prepare, heat_spots  # noqa: E402


def rules_map(img):
    """img: (H, W) array in 0..1 -> (map of 0/1 at the same size, list of spots)."""
    h, w = img.shape
    buf = io.BytesIO()
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(buf, "PNG")
    spots = heat_spots(prepare(buf.getvalue()))
    out = np.zeros((h, w), np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    for s in spots:
        x1, y1, x2, y2 = (v / 1000 for v in s["box"])
        cx, cy = (x1 + x2) / 2 * w, (y1 + y2) / 2 * h
        rx, ry = max((x2 - x1) / 2.4 * w, 1), max((y2 - y1) / 2.4 * h, 1)
        out[((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1] = 1
    return out, spots
