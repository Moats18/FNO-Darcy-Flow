"""
Resolution study, question 1: a model trained at ONE resolution is evaluated,
with the same weights, at s = 31, 61, 121 and 241 (zero-shot up- and
down-sampling). Every test set is the same 500 permeability fields (100 at
s = 241) sampled on nested grids, so only the resolution changes.

For the FNO each checkpoint is evaluated twice:
  * pad = fixed     : 9 extra pixels at every s (as trained in the main sweep);
  * pad = physical  : the padded FFT period is kept at 7/6 of the domain, which
                      is the same as 9 pixels at s = 61 (see FNO2d.physical_pad).

    python resolution_study.py                        # all checkpoints
    python resolution_study.py fno_N1000_seed0 ...    # selected checkpoints
Writes results/resolution_study.json.
"""
import json
import os
import sys

import numpy as np
import torch

from models import build
from train import ROOT, Normalizer, evaluate, fits, load

RES = (31, 61, 121, 241)


def test_set(s):
    return load("test", s)


def load_ckpt(tag):
    ck = torch.load(os.path.join(ROOT, "results", "checkpoints", f"{tag}.pt"), weights_only=False)
    args = ck["args"]
    kw = {}
    if args["model"] == "fno" and args.get("physical_pad"):
        kw["physical_pad"] = True
    if args["model"] == "fno" and args.get("modes"):
        kw["modes"] = args["modes"]
    model = build(args["model"], **kw)
    model.load_state_dict(ck["state_dict"])
    norm = Normalizer.__new__(Normalizer)
    for k, v in ck["norm"].items():
        setattr(norm, k, v)
    return model, norm, args


def main():
    torch.set_num_threads(8)
    ckdir = os.path.join(ROOT, "results", "checkpoints")
    tags = sys.argv[1:] or sorted(f[:-3] for f in os.listdir(ckdir) if f.endswith(".pt"))
    out_path = os.path.join(ROOT, "results", "resolution_study.json")
    out = json.load(open(out_path)) if os.path.exists(out_path) else {}
    data = {s: test_set(s) for s in RES}
    for tag in tags:
        model, norm, args = load_ckpt(tag)
        modes = ["fixed", "physical"] if args["model"] == "fno" else ["n/a"]
        for mode in modes:
            if args["model"] == "fno":
                model.physical_pad = (mode == "physical")
            row = dict(model=args["model"], ntrain=args["ntrain"], train_res=args.get("train_res", 61), pad=mode,
                       modes=args.get("modes") or 12)
            for s in RES:
                if not fits(model, s):
                    row[f"s{s}"] = row[f"s{s}_std"] = float("nan")
                    continue
                a, u = data[s]
                e = evaluate(model, norm, a, u, bs=50 if s < 241 else 10)
                row[f"s{s}"], row[f"s{s}_std"] = e.mean().item(), e.std().item()
            out[f"{tag}|{mode}"] = row
            print(f"{tag:28s} pad={mode:8s} " + "  ".join(f"s{s}={row[f's{s}']:.4f}" for s in RES), flush=True)
    json.dump(out, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main()
