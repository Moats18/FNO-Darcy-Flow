"""
Train FNO or CNN on the Darcy flow dataset with N training samples.

Protocol (identical for both models):
  * loss        : relative L2 error  ||u_pred - u||_2 / ||u||_2  (per sample, batch mean)
  * optimizer   : Adam, lr 1e-3, weight decay 1e-4, batch size 20
  * budget      : fixed number of gradient steps (default 4000) for every N
  * schedule    : step decay, lr halved every steps/5 (mirrors the paper's
                  500 epochs with halving every 100 epochs)
  * normalizer  : global (scalar) Gaussian normalization of a and u, fit on the
                  training set -> the model is resolution-agnostic, enabling the
                  zero-shot super-resolution evaluation.

Example:
    python train.py --model fno --ntrain 1000 --steps 4000 --threads 4
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from models import build, count_params

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def load(split, s):
    """Nested grids: s = 31 is every 2nd node of the s = 61 files."""
    src, k = (61, 2) if s == 31 else (s, 1)
    d = np.load(os.path.join(ROOT, "data", f"darcy_{split}_s{src}.npz"))
    a, u = d["a"][:, ::k, ::k], d["u"][:, ::k, ::k]
    return (torch.from_numpy(np.ascontiguousarray(a)).float(),
            torch.from_numpy(np.ascontiguousarray(u)).float())


def with_grid(a):
    """(b, s, s) -> (b, s, s, 3) with channels (a, x, y)."""
    b, s, _ = a.shape
    g = torch.linspace(0, 1, s, device=a.device)
    gx, gy = torch.meshgrid(g, g, indexing="ij")
    grid = torch.stack([gx, gy], -1).expand(b, s, s, 2)
    return torch.cat([a.unsqueeze(-1), grid], -1)


def rel_l2(pred, true):
    """Per-sample relative L2 error, shape (b,)."""
    num = torch.linalg.vector_norm((pred - true).flatten(1), dim=1)
    den = torch.linalg.vector_norm(true.flatten(1), dim=1)
    return num / den


class Normalizer:
    def __init__(self, a, u):
        self.am, self.as_ = a.mean().item(), a.std().item()
        self.um, self.us = u.mean().item(), u.std().item()

    def x(self, a):
        return with_grid((a - self.am) / self.as_)

    def decode(self, y):
        return y * self.us + self.um

    def state(self):
        return dict(am=self.am, as_=self.as_, um=self.um, us=self.us)


def fits(model, s):
    """Can an FNO with k_max modes run on an s x s grid? Needs k_max <= padded size / 2 + 1
    in the last dimension and 2 k_max <= padded size in the first (two corner blocks)."""
    if not hasattr(model, "spectral"):
        return True
    n = s + model.pad_for(s)
    m = model.spectral[0].modes1
    return m <= n // 2 + 1 and 2 * m <= n


@torch.no_grad()
def evaluate(model, norm, a, u, bs=50):
    model.eval()
    dev = next(model.parameters()).device
    errs = []
    for i in range(0, len(a), bs):
        ab, ub = a[i:i + bs].to(dev), u[i:i + bs].to(dev)
        errs.append(rel_l2(norm.decode(model(norm.x(ab))), ub).cpu())
    model.train()
    return torch.cat(errs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["fno", "cnn"], required=True)
    p.add_argument("--ntrain", type=int, required=True)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--eval_every", type=int, default=200)
    p.add_argument("--ntest", type=int, default=500)
    p.add_argument("--train_res", type=int, default=61, choices=[31, 61, 121, 241])
    p.add_argument("--device", default="cpu", help="cpu or cuda")
    p.add_argument("--modes", type=int, default=None,
                   help="FNO: Fourier modes kept per dimension (default 12); adds _m<modes> to the tag")
    p.add_argument("--physical_pad", action="store_true",
                   help="FNO: pad to a fixed physical FFT period (identical to 9 px at s=61)")
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    tag = f"{args.model}_N{args.ntrain}_seed{args.seed}"
    if args.train_res != 61:
        tag += f"_res{args.train_res}"
    if args.physical_pad:
        tag += "_ppad"
    if args.modes is not None:
        tag += f"_m{args.modes}"
    os.makedirs(os.path.join(ROOT, "results", "logs"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "results", "checkpoints"), exist_ok=True)

    a_tr, u_tr = load("train", args.train_res)
    a_tr, u_tr = a_tr[: args.ntrain], u_tr[: args.ntrain]   # nested subsets: first N samples
    a_te, u_te = load("test", args.train_res)
    a_te, u_te = a_te[: args.ntest], u_te[: args.ntest]
    norm = Normalizer(a_tr, u_tr)

    dev = torch.device(args.device)
    kw = {"physical_pad": True} if args.physical_pad else {}
    if args.modes is not None:
        kw["modes"] = args.modes
    model = build(args.model, **kw).to(dev)
    nparams = count_params(model)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=args.steps // 5, gamma=0.5)
    print(f"[{tag}] params={nparams:,}  epochs~{args.steps * args.batch / args.ntrain:.0f}", flush=True)

    x_tr, u_tr_dev = norm.x(a_tr.to(dev)), u_tr.to(dev)
    history = []
    step, t0, run_loss, run_n = 0, time.time(), 0.0, 0
    g = torch.Generator().manual_seed(args.seed)
    while step < args.steps:
        perm = torch.randperm(args.ntrain, generator=g)
        for i in range(0, args.ntrain - args.batch + 1 if args.ntrain >= args.batch else 1, args.batch):
            idx = perm[i:i + args.batch]
            pred = norm.decode(model(x_tr[idx.to(dev)]))
            loss = rel_l2(pred, u_tr_dev[idx.to(dev)]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            run_loss += loss.item(); run_n += 1
            if step % args.eval_every == 0 or step == args.steps:
                te = evaluate(model, norm, a_te, u_te).mean().item()
                history.append(dict(step=step, epoch=step * args.batch / args.ntrain,
                                    train=run_loss / run_n, test=te, time=time.time() - t0))
                print(f"[{tag}] step {step:5d}  train {run_loss / run_n:.4f}  test {te:.4f}  "
                      f"({time.time() - t0:.0f}s)", flush=True)
                run_loss, run_n = 0.0, 0
            if step >= args.steps:
                break
    train_time = time.time() - t0

    # save first, so a failed evaluation never loses the trained weights
    torch.save(dict(state_dict={k: v.cpu() for k, v in model.state_dict().items()},
                    norm=norm.state(), args=vars(args)),
               os.path.join(ROOT, "results", "checkpoints", f"{tag}.pt"))

    # ---------------- final evaluation ----------------
    res = dict(model=args.model, ntrain=args.ntrain, seed=args.seed, params=nparams,
               train_res=args.train_res, physical_pad=args.physical_pad, modes=args.modes or 12,
               steps=args.steps, batch=args.batch, train_time_s=train_time, history=history)
    res["train_err"] = evaluate(model, norm, a_tr, u_tr).mean().item()
    for s in (31, 61, 121, 241):
        if not fits(model, s):        # grid too coarse to hold k_max modes
            res[f"test_err_s{s}"] = res[f"test_err_s{s}_std"] = float("nan")
            res[f"infer_ms_per_sample_s{s}"] = float("nan")
            continue
        a_s, u_s = load("test", s)
        if s != 241:
            a_s, u_s = a_s[: args.ntest], u_s[: args.ntest]
        t = time.time()
        e = evaluate(model, norm, a_s, u_s, bs=50 if s < 241 else 10)
        res[f"test_err_s{s}"] = e.mean().item()
        res[f"test_err_s{s}_std"] = e.std().item()
        res[f"infer_ms_per_sample_s{s}"] = 1000 * (time.time() - t) / len(a_s)
        if s == args.train_res:
            res[f"test_err_s{s}_all"] = e.tolist()
    print(f"[{tag}] FINAL train {res['train_err']:.4f}  test31 {res['test_err_s31']:.4f}  "
          f"test61 {res['test_err_s61']:.4f}  test121 {res['test_err_s121']:.4f}  "
          f"test241 {res['test_err_s241']:.4f}  "
          f"time {train_time / 60:.1f} min", flush=True)

    with open(os.path.join(ROOT, "results", "logs", f"{tag}.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
