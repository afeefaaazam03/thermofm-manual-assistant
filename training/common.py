"""Shared code, copied from colab/cfrp_train.ipynb (cells 6, 8, 10, 12) so the local run matches the Colab run.

Changes from the notebook, none of which touch the method:
- paths come from the environment variable THERMOFM_DATA (default F:/Afeefa/ThermoFM/data) instead of /content
- the 36 scans are cached in one .npz file after the first read, so each run does not reread 1.4 GB of TIFFs
- the functions take the data (X, Y) as arguments instead of reading globals
"""
import glob, os, random, re
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from scipy import ndimage

DATA_ROOT = os.environ.get("THERMOFM_DATA", "F:/Afeefa/ThermoFM/data")
ZENODO = os.path.join(DATA_ROOT, "zenodo", "cfrp")
CACHE = os.path.join(DATA_ROOT, "zenodo", "cfrp_10layers.npz")
OUT = os.environ.get("THERMOFM_OUT", "F:/Afeefa/ThermoFM/outputs")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Each scan has 30 processed layers. These show the defects best.
USE = {"heating PC3": 2, "heating PC4": 3, "heating skewness": 6, "cooling PC2": 16, "cooling PC3": 17, "cooling PC4": 18,
       "cooling kurtosis": 20, "cooling skewness": 21, "cooling TSR2": 27, "cooling TSR1": 28}
LAYERS = list(USE.values())
SHOW = LAYERS.index(16)                           # cooling PC2, the clearest one, is used for scoring
STEPS, BATCH, CROP = 1500, 8, 256
THRESHOLD, SMALLEST, NEAR = 0.5, 12, 11           # fixed in the notebook before training


def scale(x):
    a, b = np.percentile(x, [0.5, 99.5])
    return np.clip((x - a) / (b - a + 1e-12), 0, 1)


def load_zenodo():
    """X: (36, 10, H, W) float16 in 0..1, Y: (36, H, W) bool masks, ANGLE: (36,) degrees."""
    if os.path.exists(CACHE):
        d = np.load(CACHE)
        return d["X"], d["Y"], d["ANGLE"]
    import tifffile
    files = sorted(glob.glob(ZENODO + "/**/*.tiff", recursive=True))
    X, Y, ANGLE = [], [], []
    for f in files:
        t = np.nan_to_num(tifffile.imread(f))
        t = t if t.shape[-1] == 30 else t.transpose(1, 2, 0)
        name = os.path.splitext(os.path.basename(f))[0]
        mask = glob.glob(ZENODO + f"/**/masks/{name}.png", recursive=True)[0]
        X.append(np.stack([scale(t[..., i]) for i in LAYERS]).astype("float16"))
        Y.append(np.array(Image.open(mask)) > 0)
        ANGLE.append(int(re.search(r"_(\d+)G", name)[1]))
    X, Y, ANGLE = np.stack(X), np.stack(Y), np.array(ANGLE)
    assert len(X) == 36, len(X)
    np.savez(CACHE, X=X, Y=Y, ANGLE=ANGLE)
    return X, Y, ANGLE


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True),
                         nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True))


class UNet(nn.Module):
    def __init__(self, inputs, w=24):
        super().__init__()
        self.down = nn.ModuleList([block(inputs, w), block(w, 2 * w), block(2 * w, 4 * w), block(4 * w, 8 * w)])
        self.up = nn.ModuleList([block(12 * w, 4 * w), block(6 * w, 2 * w), block(3 * w, w)])
        self.out = nn.Conv2d(w, 1, 1)

    def forward(self, x):
        kept = []
        for i, d in enumerate(self.down):
            x = d(F.max_pool2d(x, 2) if i else x)
            kept.append(x)
        for u, k in zip(self.up, kept[-2::-1]):
            x = u(torch.cat([F.interpolate(x, size=k.shape[2:], mode="bilinear", align_corners=False), k], 1))
        return self.out(x)


def batch(X, Y, ids, mode):
    """Random crops, turned, flipped, resized, and changed in brightness so the model cannot rely on one look."""
    xs, ys = [], []
    for _ in range(BATCH):
        i = random.choice(ids)
        x = torch.from_numpy((X[i] if mode == "ALL" else X[i][[random.randrange(len(LAYERS))]]).astype("float32"))
        if mode == "ONE":
            if random.random() < 0.5:
                x = 1 - x                         # defects can be lighter or darker
        xy = torch.cat([x, torch.from_numpy(Y[i].astype("float32"))[None]]).to(DEVICE)
        size = int(CROP * random.uniform(0.6, 1.5))
        size = min(size, *xy.shape[1:])
        spots = np.argwhere(Y[i])
        if random.random() < 0.7:                 # most crops contain a defect
            cy, cx = spots[random.randrange(len(spots))]
            y0, x0 = cy - random.randrange(size), cx - random.randrange(size)
        else:
            y0, x0 = random.randrange(xy.shape[1]), random.randrange(xy.shape[2])
        y0, x0 = int(np.clip(y0, 0, xy.shape[1] - size)), int(np.clip(x0, 0, xy.shape[2] - size))
        xy = F.interpolate(xy[None, :, y0:y0 + size, x0:x0 + size], size=(CROP, CROP), mode="bilinear", align_corners=False)[0]
        xy = torch.rot90(xy, random.randrange(4), (1, 2))
        if random.random() < 0.5:
            xy = xy.flip(2)
        img = (xy[:-1].clamp(0, 1) ** random.uniform(0.6, 1.6)) * random.uniform(0.7, 1.1) + random.uniform(-0.1, 0.1)
        xs.append(img + torch.randn_like(img) * random.uniform(0, 0.05))
        ys.append((xy[-1:] > 0.5).float())
    return torch.stack(xs), torch.stack(ys)


def train(X, Y, ids, mode, seed=0, log=print):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    net = UNet(len(LAYERS) if mode == "ALL" else 1).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=STEPS)
    net.train()
    for step in range(STEPS):
        x, y = batch(X, Y, ids, mode)
        p = net(x)
        s = torch.sigmoid(p)
        dice = 1 - (2 * (s * y).sum() + 1) / (s.sum() + y.sum() + 1)
        loss = F.binary_cross_entropy_with_logits(p, y, pos_weight=torch.tensor(5.0, device=DEVICE)) + dice
        opt.zero_grad(); loss.backward(); opt.step(); plan.step()
        if step % 500 == 0 or step == STEPS - 1:
            log(f"   step {step}: loss {loss.item():.3f}")
    return net.eval()


@torch.no_grad()
def run(net, x):
    """x: (channels, H, W) array in 0..1 -> probability map (H, W)."""
    return torch.sigmoid(net(torch.from_numpy(np.asarray(x, dtype="float32"))[None].to(DEVICE)))[0, 0].float().cpu().numpy()


def predict(net, X, i, mode):
    return run(net, X[i] if mode == "ALL" else X[i][[SHOW]])


def score(prob, truth):
    """A defect is found when a marked area of at least 12 pixels is centred within 11 pixels of the defect's centre.
    A marked area that is near no defect is a wrong box. Overlap is pixel IoU of (prob > 0.5) with the mask."""
    lab, n = ndimage.label(truth, np.ones((3, 3)))
    real = ndimage.center_of_mass(truth, lab, range(1, n + 1))
    got, m = ndimage.label(prob > 0.5, np.ones((3, 3)))
    size = ndimage.sum(prob > 0.5, got, range(1, m + 1)) if m else []
    marks = [c for c, s in zip(ndimage.center_of_mass(prob > 0.5, got, range(1, m + 1)), size) if s >= 12] if m else []
    found, wrong = set(), 0
    for y, x in marks:
        near = [j for j, (a, b) in enumerate(real) if np.hypot(a - y, b - x) < 11]
        if near:
            found.add(min(near, key=lambda j: np.hypot(real[j][0] - y, real[j][1] - x)))
        else:
            wrong += 1
    p = prob > 0.5
    return {"found": len(found), "defects": n, "wrong": wrong, "overlap": float((p & truth).sum() / max((p | truth).sum(), 1))}


def total(rs):
    return {k: sum(r[k] for r in rs) for k in ("found", "defects", "wrong")} | {"overlap": round(float(np.mean([r["overlap"] for r in rs])), 3)}


def load_model(path):
    from torch.torch_version import TorchVersion   # older saves stored torch.__version__ as this str subclass
    with torch.serialization.safe_globals([TorchVersion]):
        d = torch.load(path, map_location=DEVICE, weights_only=True)
    net = UNet(d["inputs"], d["width"]).to(DEVICE)
    net.load_state_dict(d["model"])
    return net.eval(), d
