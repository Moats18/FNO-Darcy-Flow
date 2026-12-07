"""
Summarize the training-set-size sweep from results/logs/*.json.

    python summarize.py   -> results/summary.json
"""
import glob
import json
import os

import numpy as np

from train import ROOT


def load_results():
    R = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "logs", "*.json"))):
        r = json.load(open(f))
        # data-efficiency sweep only: s = 61, fixed padding, 12 modes, seed 0
        if r.get("train_res", 61) != 61 or r.get("physical_pad") or r.get("modes", 12) != 12 or r["seed"] != 0:
            continue
        R.setdefault(r["model"], {}).setdefault(r["ntrain"], []).append(r)
    return R


def energy_fraction(k=12):
    """Fraction of the solution's Fourier energy in modes with max(|k_x|, |k_y|) <= k."""
    d = np.load(os.path.join(ROOT, "data", "darcy_test_s241.npz"))
    u = d["u"] - d["u"].mean(axis=(1, 2), keepdims=True)
    E = np.fft.fftshift((np.abs(np.fft.fft2(u)) ** 2).mean(0))
    s = E.shape[0]
    kx = np.fft.fftshift(np.fft.fftfreq(s, 1 / s))
    KX, KY = np.meshgrid(kx, kx, indexing="ij")
    kmax = np.maximum(np.abs(KX), np.abs(KY)).astype(int)
    radial = np.array([E[kmax == j].sum() for j in range(s // 2)])
    return float(np.cumsum(radial)[k] / radial.sum())


def summary(R, frac12):
    rows = []
    for n in sorted(R["fno"]):
        row = dict(N=n)
        for m in ("fno", "cnn"):
            r = R[m][n][0]
            row.update({f"{m}_train": r["train_err"], f"{m}_test": r["test_err_s61"],
                        f"{m}_test_std": r["test_err_s61_std"], f"{m}_s121": r["test_err_s121"],
                        f"{m}_s241": r["test_err_s241"], f"{m}_min": r["train_time_s"] / 60,
                        f"{m}_epochs": r["steps"] * r["batch"] / n})
        rows.append(row)
    slope = {}
    for m in ("fno", "cnn"):                 # power-law fit  err ~ C N^(-beta)
        Ns = sorted(R[m])
        te = [np.mean([r["test_err_s61"] for r in R[m][n]]) for n in Ns]
        slope[m] = -np.polyfit(np.log(Ns), np.log(te), 1)[0]
    return dict(rows=rows, slope=slope, energy_12_modes=frac12,
                params={m: R[m][min(R[m])][0]["params"] for m in ("fno", "cnn")},
                infer_ms={m: {s: R[m][min(R[m])][0][f"infer_ms_per_sample_s{s}"] for s in (61, 121, 241)}
                          for m in ("fno", "cnn")})


if __name__ == "__main__":
    R = load_results()
    have = set(R.get("fno", {})) & set(R.get("cnn", {}))
    R = {m: {n: R[m][n] for n in sorted(have)} for m in ("fno", "cnn")}
    out = summary(R, energy_fraction())
    json.dump(out, open(os.path.join(ROOT, "results", "summary.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))
