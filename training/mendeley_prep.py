"""Turn the raw Mendeley v4knrwgj9y recordings (pulsed thermography, CSV frames) into the same processed layers the
U-Net was trained on (Zenodo 5426793, step heating, layers made by the dataset authors).

    python mendeley_prep.py            # checks every zip against Mendeley's SHA-256, then processes all 12

What is the same as the training data, and what had to change (nothing here looks at defect positions):
- Zenodo: 1000 frames at 50 Hz, 10 s heating + 10 s cooling, each phase reduced to 15 layers (PCT 1-4, PPT, kurtosis,
  skewness, TSR coefficients 7..0). Mendeley: one 2 ms flash, then about 16 s of cooling at 145 Hz (front) or 120 Hz (back).
- Cooling phase: starts on the frame after the brightest frame (the flash), 10 s long like Zenodo, resampled to 500
  frames (50 Hz, as in Zenodo). Layers computed with the textbook definitions:
    PCT: each pixel's time curve is standardised (mean 0, std 1), then principal components over time (Rajic 2002);
         component k's picture is the projection of the data on the k-th time pattern. The sign of a component is
         arbitrary; in Zenodo it flips from scan to scan too, so the model was trained on both signs.
    skewness, kurtosis: of each pixel's time curve.
    TSR: 7th-degree polynomial fit of log10(T - T_before_flash) against log10(t), t in s after the flash (Shepard).
- Heating phase: a 2 ms flash has no heating phase to measure (under one frame). The ten-layer model uses three
  heating layers (PC3, PC4, skewness). Here they are replaced by the same cooling layers. This is the biggest
  difference from training; the one-picture model (cooling PC2 only) is not affected.
- Same scaling as the notebook: each layer clipped to its 0.5 and 99.5 percentiles and scaled to 0..1.
Exact settings of the Zenodo authors' software (time origin, normalisation) are not published, so the layers can
only be "the same kind", not bit-identical.
Output: DATA/mendeley/layers/<name>.npz with X (10, H, W) float16, pc2 (H, W), mean_before (H, W), info.
"""
import glob, hashlib, io, json, os, re, sys, zipfile
import numpy as np, torch
from common import DATA_ROOT, scale

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(DATA_ROOT, "mendeley")
OUTDIR = os.path.join(SRC, "layers")
SECONDS, RATE = 10.0, 50.0                         # Zenodo: 10 s per phase, 500 frames
# notebook layers -> what is computed here
MODEL_LAYERS = ["cPC3", "cPC4", "cSkew",           # stand-ins for heating PC3, PC4, skewness
                "cPC2", "cPC3", "cPC4", "cKurt", "cSkew", "cTSR2", "cTSR1"]
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while part := f.read(1 << 24):
            h.update(part)
    return h.hexdigest()


def read_csv(raw):
    """One frame. Version 2 added a header, so skip any line that is not numbers."""
    text = raw.decode("utf-8", errors="replace")
    lines = text.strip().splitlines()
    try:                                          # fast path: 512 lines of comma-separated temperatures in deg C
        a = np.array(text.replace("\r", "").replace("\n", ",").strip(",").split(","), np.float32)
        return a.reshape(len(lines), -1)
    except ValueError:
        pass
    sep = ";" if text.count(";") > text.count(",") else ","
    rows = []
    for line in text.splitlines():
        parts = [p for p in line.strip().strip(sep).split(sep)]
        try:
            rows.append([float(p) for p in parts])
        except ValueError:
            continue
    width = max(set(map(len, rows)), key=[len(r) for r in rows].count)
    return np.array([r for r in rows if len(r) == width], np.float32)


def read_sequence(zpath):
    z = zipfile.ZipFile(zpath)
    names = [n for n in z.namelist() if n.lower().endswith(".csv")]
    names.sort(key=lambda n: int(re.findall(r"(\d+)", os.path.basename(n))[-1]))
    return np.stack([read_csv(z.read(n)) for n in names]), names


def layers(frames, fps):
    mean = frames.reshape(len(frames), -1).mean(1)
    peak = int(np.argmax(mean))
    before = frames[max(0, peak - int(0.5 * fps)) : max(1, peak - 2)].mean(0)    # half a second before the flash
    start = peak + 1
    n = int(round(SECONDS * fps))
    seq = frames[start : start + n]
    t_src = (np.arange(len(seq)) + 1) / fps
    t = np.arange(1, int(SECONDS * RATE) + 1) / RATE
    t = t[t <= t_src[-1]]
    h, w = seq.shape[1:]
    D = torch.from_numpy(seq.reshape(len(seq), -1)).to(DEV, torch.float64)
    # resample in time to 50 Hz (linear)
    pos = np.interp(t, t_src, np.arange(len(seq)))
    i0 = np.floor(pos).astype(int); i1 = np.minimum(i0 + 1, len(seq) - 1); a = torch.tensor(pos - i0, device=DEV)[:, None]
    D = D[i0] * (1 - a) + D[i1] * a                                            # (T, P)
    out = {}
    Z = (D - D.mean(0)) / (D.std(0) + 1e-9)                                    # PCT
    vals, vecs = torch.linalg.eigh(Z @ Z.T)
    for k in range(4):
        out[f"cPC{k + 1}"] = (vecs[:, -1 - k] @ Z).reshape(h, w)
    c = D - D.mean(0)
    m2, m3, m4 = (c ** 2).mean(0), (c ** 3).mean(0), (c ** 4).mean(0)
    out["cSkew"] = (m3 / m2 ** 1.5).reshape(h, w)
    out["cKurt"] = (m4 / m2 ** 2 - 3).reshape(h, w)
    rise = (D - torch.from_numpy(before.reshape(-1)).to(DEV, torch.float64)).clamp_min(1e-3)
    lt = torch.log10(torch.tensor(t, device=DEV, dtype=torch.float64))
    V = torch.stack([lt ** p for p in range(7, -1, -1)], 1)                    # columns: c7 .. c0
    coef = torch.linalg.lstsq(V, torch.log10(rise)).solution                   # (8, P)
    for p in range(8):
        out[f"cTSR{p}"] = coef[7 - p].reshape(h, w)
    out = {k: v.float().cpu().numpy() for k, v in out.items()}
    info = {"fps": fps, "frames": int(len(frames)), "flash_frame": peak, "cooling_frames_used": int(len(seq)),
            "resampled_frames": int(len(t)), "seconds": float(t[-1])}
    return out, before, frames[start], info


if __name__ == "__main__":
    files = json.load(open(os.path.join(HERE, "mendeley_files.json")))
    os.makedirs(OUTDIR, exist_ok=True)
    only = [a for a in sys.argv[1:] if not a.startswith("--")]   # optional: names to do, e.g. CFRP-006
    for f in files:
        if only and not any(o in f["filename"] for o in only):
            continue
        path = os.path.join(SRC, f["filename"])
        name = f["filename"][:-4]
        out_path = os.path.join(OUTDIR, name + ".npz")
        if os.path.exists(out_path) and "--again" not in sys.argv:
            print("done before:", name); continue
        if not os.path.exists(path):
            print("MISSING:", f["filename"]); continue
        if os.path.getsize(path) != f["size"] or sha256(path) != f["sha256"]:
            print("DAMAGED (size or SHA-256 differs):", f["filename"]); continue
        frames, names = read_sequence(path)
        fps = float(re.search(r"facq-(\d+)Hz", name)[1])
        lay, before, first, info = layers(frames, fps)
        X = np.stack([scale(lay[k]) for k in MODEL_LAYERS]).astype("float16")
        np.savez_compressed(out_path, X=X, pc2=scale(lay["cPC2"]).astype("float32"), before=before, first=first,
                            **{"raw_" + k: v for k, v in lay.items()}, info=json.dumps(info | {"csv_files": len(names), "shape": list(frames.shape)}))
        print(name, frames.shape, info, flush=True)
