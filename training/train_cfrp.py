"""Train the U-Net on Zenodo 5426793 like colab/cfrp_train.ipynb (cells 10 and 15), on this machine's GPU.

    python train_cfrp.py ONE      # one processed picture (the kind the app gets)
    python train_cfrp.py ALL      # ten processed layers

1. 4-fold test split by angle blocks (0-80, 90-170, 180-260, 270-350): every scan is scored by a model that never saw it.
2. Final model trained on all 36 scans, saved for the zero-shot test.
Writes to OUT (default F:/Afeefa/ThermoFM/outputs): rows_<mode>.json, maps_<mode>.npz, cfrp_<name>.pt, train_<mode>.log
"""
import json, os, sys, time
import numpy as np, torch
from common import OUT, LAYERS, SHOW, THRESHOLD, SMALLEST, load_zenodo, train, predict, score

mode = sys.argv[1].upper()
assert mode in ("ONE", "ALL")
NAME = {"ONE": "one_picture", "ALL": "ten_layers"}[mode]
os.makedirs(OUT, exist_ok=True)
logf = open(os.path.join(OUT, f"train_{mode}.log"), "w", encoding="utf-8")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    logf.write(s + "\n"); logf.flush()


X, Y, ANGLE = load_zenodo()
log(f"{len(X)} scans, {X.shape[2:]} pixels, angles {ANGLE.min()} to {ANGLE.max()}, GPU {torch.cuda.get_device_name(0)}")
rows, maps = [], {}
start = time.time()
for fold in range(4):
    test = [i for i in range(len(X)) if ANGLE[i] // 90 == fold]
    log(f"{mode}: testing on angles {90 * fold} to {90 * fold + 80}")
    net = train(X, Y, [i for i in range(len(X)) if i not in test], mode, seed=fold, log=log)
    for i in test:
        maps[i] = predict(net, X, i, mode)
        rows.append({"mode": mode, "angle": int(ANGLE[i])} | score(maps[i], Y[i]))
log(f"4-fold test finished in {(time.time() - start) / 60:.1f} minutes")
json.dump(rows, open(os.path.join(OUT, f"rows_{mode}.json"), "w"), indent=1)
np.savez_compressed(os.path.join(OUT, f"maps_{mode}.npz"), **{str(int(ANGLE[i])): m.astype("float16") for i, m in maps.items()})

start = time.time()
log(f"{mode}: final model on all 36 scans")
final = train(X, Y, list(range(len(X))), mode, seed=0, log=log)
path = os.path.join(OUT, f"cfrp_{NAME}.pt")
torch.save({"model": final.cpu().state_dict(), "inputs": len(LAYERS) if mode == "ALL" else 1, "width": 24,
            "threshold": THRESHOLD, "smallest": SMALLEST, "layers": LAYERS, "show": SHOW,
            "data": "doi:10.5281/zenodo.5426793", "torch": str(torch.__version__)}, path)
log(f"Saved {path} ({os.path.getsize(path) / 1e6:.1f} MB) in {(time.time() - start) / 60:.1f} minutes")
