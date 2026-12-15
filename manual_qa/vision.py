"""Step 4: look at a picture, list the visible signs of damage, and turn them into a manual search.

Usage: python vision.py picture.jpg [heat]      ("heat" = it is a heat map)
"""
import base64, io, json, re, sys
import numpy as np
from PIL import Image, ImageOps
from matplotlib import colormaps
from scipy import ndimage
from rag import Manual, post, show

VLM = "qwen3-vl:4b-instruct"
MAX_SIDE = 768

# Heat map detector. Tuned on 6 pictures of two real test plates.
EDGE, NOISE, NOISE_CAP, MIN_STRENGTH, MIN_STEP, RING = 6.5, 5, 0.06, 0.006, 0.015, 0.6
RING_PART, GAP, STRONG, HALO = 97, 0.5, 0.07, 2.5

# What the model may report -> the words used to search the manuals.
SIGNS = {
    "hot spot": "delamination or disbond below the surface, seen with infrared thermography",
    "cold spot": "moisture or water ingress, or a disbond, found by infrared thermography",
    "delamination": "delamination, the separation of the layers of material in a laminate",
    "crack": "crack",
    "dent": "dent from impact damage",
    "hole or puncture": "severe impact damage from a foreign object",
    "burn or lightning mark": "lightning strike or overheating damage",
    "scratch or gouge": "scratches or gouges",
    "blister or bubble": "blisters, voids or air bubbles",
    "surface wrinkle": "surface wrinkles",
    "corrosion": "corrosion",
    "crushed or torn structure": "large obvious damage from a foreign object, such as a birdstrike",
}
PLACES = [f"{v} {h}".replace("middle centre", "centre") for v in ("upper", "middle", "lower") for h in ("left", "centre", "right")]

PROMPT = """You are an aircraft damage inspector. Look at the picture and fill in the form, in order. Report only what is visible.
- subject: the main object, in under 12 words.
- surface: describe the main object's surface and edges in 1 or 2 sentences. Mention any hole, opening with rough edges, split or fanned-out layers, crack, dent, stain, burn, or bright or dark spot. If the surface looks whole and even, say so.
- image_type: "thermal image" only for a false-colour heat map. An ordinary picture of an object, in colour or black and white, is a "photograph".
- is_part: true for an aircraft, an aircraft part, a panel, tube, plate or material test sample, or a plain heat map with nothing recognisable in it. False for buildings, rooms, food, cookware, people alone, and everyday objects.
- findings: damage you described under surface, at most 3, most obvious first. Empty if the surface looks whole. Do not guess: people, tools, shadows, markings, rivets, panel lines and designed openings are not damage. A smooth, slow colour change across a heat map is not damage.
  - sign: use "delamination" when layers or plies are split apart, fanned out or peeling. Use "surface wrinkle" only for ripples in an unbroken surface.
  - evidence: what you see, in under 15 words, without sizes, temperatures or causes.
  - box: the damaged area as [x1, y1, x2, y2] from 0 to 1000.
  - certainty: "clear" or "possible"."""

SCHEMA = {"type": "object", "required": ["subject", "surface", "image_type", "is_part", "findings"], "properties": {
    "subject": {"type": "string"}, "surface": {"type": "string"},
    "image_type": {"enum": ["photograph", "thermal image", "ultrasonic scan", "x-ray", "microscope image", "drawing or text"]},
    "is_part": {"type": "boolean"},
    "findings": {"type": "array", "maxItems": 3, "items": {
        "type": "object", "required": ["evidence", "sign", "place", "box", "certainty"], "properties": {
            "evidence": {"type": "string"}, "sign": {"enum": list(SIGNS)}, "place": {"enum": PLACES},
            "box": {"type": "array", "minItems": 4, "maxItems": 4, "items": {"type": "integer"}},
            "certainty": {"enum": ["clear", "possible"]}}}}}}


def prepare(data):
    """Any picture, including 16-bit or float thermal TIFFs, to a small RGB JPEG."""
    im = Image.open(io.BytesIO(data))
    im = ImageOps.exif_transpose(im)
    if im.mode.startswith(("I", "F")):
        a = np.asarray(im, dtype=np.float32)
        lo, hi = np.nanpercentile(a, (0.5, 99.5))
        im = Image.fromarray((np.nan_to_num(np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)) * 255).astype(np.uint8))
    im = im.convert("RGB")
    im.thumbnail((MAX_SIDE, MAX_SIDE))
    out = io.BytesIO()
    im.save(out, "JPEG", quality=90)
    return out.getvalue()


def heat_values(rgb):
    """Turn a false-colour heat map back into one value per pixel, by matching it to common colour scales."""
    a = rgb.astype(np.float32)
    if np.abs(a - a.mean(2, keepdims=True)).mean() < 4:
        return a.mean(2) / 255
    small = a[::6, ::6].reshape(-1, 3)
    best = None
    for name in ("jet", "inferno", "plasma", "hot", "turbo", "viridis"):
        scale = colormaps[name](np.linspace(0, 1, 128))[:, :3].astype(np.float32) * 255
        err = np.median(np.sqrt(((small[:, None] - scale[None]) ** 2).sum(2)).min(1))
        if best is None or err < best[0]:
            best = err, scale
    if best[0] > 30:                               # unknown colour scale: use brightness
        return a.mean(2) / 255
    d = np.stack([((a - c) ** 2).sum(2) for c in best[1]])
    return d.argmin(0) / 127.0


def heat_spots(jpeg, limit=25):
    """Find compact spots in a heat map that are hotter or colder than the area right around them.

    Long straight edges (clamps, frames, the edge of the plate) are rejected by their shape."""
    v = heat_values(np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))).astype(np.float32)
    h, w = v.shape
    v = ndimage.gaussian_filter(ndimage.median_filter(v, 3), 1)
    found = []
    for r in np.geomspace(0.008, 0.13, 12) * w:    # radius of the spot
        s = r / 1.414
        yy = ndimage.gaussian_filter(v, s, (2, 0)) * s * s
        xx = ndimage.gaussian_filter(v, s, (0, 2)) * s * s
        xy = ndimage.gaussian_filter(v, s, (1, 1)) * s * s
        lap = -(xx + yy)                           # positive: hotter than its surroundings
        det = xx * yy - xy * xy
        round_ = det > 0
        round_ &= (xx + yy) ** 2 < EDGE * np.maximum(det, 1e-12)
        peak = np.abs(lap) == ndimage.maximum_filter(np.abs(lap), size=int(2 * r) | 1)
        noise = np.median(np.abs(lap - np.median(lap))) * 1.48
        for y, x in zip(*np.nonzero(peak & round_ & (np.abs(lap) > max(MIN_STRENGTH, min(NOISE * noise, NOISE_CAP))))):
            if min(x, w - x, y, h - y) < 1.5 * r:
                continue
            # Two ways to accept a spot. Either the ring around it is even, or the spot is strong and stands
            # out from nearly everything around it, which still works when a clamp is close by. On an edge or
            # a frame neither holds: the ring is uneven and part of it looks the same as the middle.
            Y, X = np.ogrid[-y:h - y, -x:w - x]
            dist = np.hypot(X, Y)
            ring = v[(dist > 1.7 * r) & (dist < 2.3 * r)]
            middle = v[dist < 0.6 * r].mean()
            step = middle - np.median(ring)
            gap = middle - np.percentile(ring, RING_PART) if step > 0 else np.percentile(ring, 100 - RING_PART) - middle
            even = abs(lap[y, x]) > NOISE * noise and np.percentile(ring, 90) - np.percentile(ring, 10) < RING * abs(step)
            strong = abs(step) > STRONG and gap > GAP * abs(step)
            if abs(step) < MIN_STEP or not (even or strong):
                continue
            found.append((abs(lap[y, x]), abs(step), x, y, r, step > 0, even))
    spots = []
    for f in sorted(found, key=lambda f: -f[0]):
        # a spot that only passed as "strong" must also be clear of the rim of a spot already found
        near = 1.1 if f[6] else HALO
        if all(np.hypot(f[2] - g[2], f[3] - g[3]) > near * max(f[4], g[4]) for g in spots):
            spots.append(f)
    out = []
    for _, step, x, y, r, hot, _ in sorted(spots, key=lambda f: -f[1])[:limit]:
        x1, y1, x2, y2 = x - 1.2 * r, y - 1.2 * r, x + 1.2 * r, y + 1.2 * r
        out.append({"sign": "hot spot" if hot else "cold spot", "certainty": "clear" if step > 0.08 else "possible",
                    "place": PLACES[min(int(y / h * 3), 2) * 3 + min(int(x / w * 3), 2)],
                    "evidence": f"{'Hotter' if hot else 'Colder'} than the area right around it, about {2 * r / w * 100:.0f}% of the picture width",
                    "box": [max(0, round(x1 / w * 1000)), max(0, round(y1 / h * 1000)), min(1000, round(x2 / w * 1000)), min(1000, round(y2 / h * 1000))]})
    return out


def measure(jpeg):
    return {"image_type": "thermal image", "subject": "", "is_part": True, "measured": True, "findings": heat_spots(jpeg)}


def look(data, heat_map=False):
    jpeg = prepare(data)
    if heat_map:                                   # the person said so: no need to ask the model
        return measure(jpeg)
    r = post("/api/chat", {
        "model": VLM, "stream": False, "format": SCHEMA, "keep_alive": "5m",
        "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 600},
        "messages": [{"role": "user", "content": PROMPT, "images": [base64.b64encode(jpeg).decode()]}]})
    out = json.loads(r["message"]["content"])
    if out["image_type"] == "thermal image":
        # A heat map seldom shows what the object is, so measure it and let the person judge.
        return measure(jpeg)
    sound = re.compile(r"\bno (visible |obvious |apparent )*(damage|defects?)")
    seen = []
    for f in out["findings"] if out["is_part"] else []:
        # a guess that the model's own description contradicts, or that is about a person
        if sound.search(out["surface"].lower()) or sound.search(f["evidence"].lower()) or re.search(r"\b(man|person|people|inspector|worker)\b", f["evidence"].lower()):
            continue
        x1, y1, x2, y2 = (min(max(v, 0), 1000) for v in f["box"])
        f["box"] = [x1, y1, x2, y2] if x2 > x1 and y2 > y1 else None
        if re.search(r"\b(hole|puncture)\b", f["evidence"].lower()):
            f["sign"] = "hole or puncture"         # the label must match the description
        f["certainty"] = "possible"               # this small model is often wrong on ordinary photos
        if f["sign"] not in [s["sign"] for s in seen]:
            seen.append(f)
    return out | {"measured": False, "findings": seen}


def guide(manual, signs):
    """Manual guidance for the signs: what the damage is, how to find its extent, how to repair it."""
    damage = "; ".join(SIGNS[s] for s in dict.fromkeys(signs))
    # words for searching; the sentence below is what the language model sees
    searches = [f"detect {damage}", f"inspection method to find the size and extent of {damage}", f"repair of {damage}"]
    lists = [manual.search(q, 4) for q in searches]
    hits = []
    for rank in zip(*lists):
        hits += [c for c in rank if c not in hits]
    q = (f"An inspector suspects this: {damage}. Which statements in the passages would help them? Useful statements say "
         "how this is detected or confirmed, how to find its full extent, or how it is assessed or repaired. "
         "The passages do not need to cover all of these: set found to true if any passage helps.")
    return manual.answer(q, hits[:5])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    seen = look(open(sys.argv[1], "rb").read(), "heat" in sys.argv[2:])
    print(f"{seen['image_type']}: {seen['subject']}")
    for f in seen["findings"]:
        print(f"  {f['certainty']} {f['sign']}, {f['place']}: {f['evidence']}")
    if seen["findings"]:
        show(guide(Manual(), [f["sign"] for f in seen["findings"]]))
    else:
        print("No damage seen." if seen["is_part"] else "This does not look like an aircraft or composite part.")
