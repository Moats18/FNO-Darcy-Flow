"""
Darcy flow data generation following Li et al. (2021), "Fourier Neural Operator
for Parametric Partial Differential Equations", Section 5.2.

PDE (2D steady Darcy flow on the unit square, zero Dirichlet BCs):
    -div( a(x) grad u(x) ) = f(x),   x in (0,1)^2
                      u(x) = 0,      x on the boundary
with f = 1.

Input distribution (discontinuous permeability):
    a ~ mu = psi_# N(0, (-Laplacian + 9 I)^(-2))
i.e. draw a Gaussian random field g with covariance (-Delta + tau^2 I)^(-alpha),
tau = 3, alpha = 2 (Neumann BCs on the Laplacian -> cosine basis), then threshold:
    psi(g) = 12 if g >= 0 else 3.

The solution u is computed with a second-order 5-point finite-difference scheme
on an (s x s) node grid (s = 241 by default) and subsampled to coarser grids
(s = 61 for training, s = 121 for the zero-shot super-resolution test).

Usage:
    python data_gen.py --n_train 2000 --n_test 500 --out ../data
"""
import argparse
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")  # one BLAS thread per worker process (avoid oversubscription)
import os
import time
from multiprocessing import Pool

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.fft import idctn

TAU, ALPHA = 3.0, 2.0
A_POS, A_NEG = 12.0, 3.0


def sample_grf(s, rng, alpha=ALPHA, tau=TAU):
    """Sample g ~ N(0, (-Delta + tau^2 I)^(-alpha)) on an s x s grid of [0,1]^2.

    Karhunen-Loeve expansion in the Neumann eigenbasis cos(pi k1 x) cos(pi k2 y)
    of the Laplacian, eigenvalues pi^2 (k1^2 + k2^2). Mirrors the MATLAB GRF
    routine used by the original authors (orthonormal inverse DCT).
    """
    xi = rng.standard_normal((s, s))
    k1, k2 = np.meshgrid(np.arange(s), np.arange(s), indexing="ij")
    coef = tau ** (alpha - 1) * (np.pi**2 * (k1**2 + k2**2) + tau**2) ** (-alpha / 2)
    L = s * coef * xi
    L[0, 0] = 0.0  # zero-mean field
    return idctn(L, type=2, norm="ortho")


def threshold(g):
    """Pushforward psi: piecewise-constant permeability with values 12 / 3."""
    return np.where(g >= 0, A_POS, A_NEG)


def solve_darcy(a, f=1.0):
    """Solve -div(a grad u) = f on [0,1]^2 with u = 0 on the boundary.

    a: (s, s) nodal coefficient. Face coefficients are arithmetic averages of the
    two adjacent nodes, giving a symmetric positive-definite 5-point stencil.
    Returns u on the full (s, s) node grid (boundary values are zero).
    """
    s = a.shape[0]
    h = 1.0 / (s - 1)
    m = s - 2  # interior nodes per direction
    # face coefficients for interior nodes (i,j), i,j in 1..s-2
    aE = 0.5 * (a[1:-1, 1:-1] + a[2:, 1:-1])   # (i+1/2, j)
    aW = 0.5 * (a[1:-1, 1:-1] + a[:-2, 1:-1])  # (i-1/2, j)
    aN = 0.5 * (a[1:-1, 1:-1] + a[1:-1, 2:])   # (i, j+1/2)
    aS = 0.5 * (a[1:-1, 1:-1] + a[1:-1, :-2])  # (i, j-1/2)

    idx = np.arange(m * m).reshape(m, m)
    diag = (aE + aW + aN + aS).ravel()
    rows, cols, vals = [idx.ravel()], [idx.ravel()], [diag]
    # off-diagonals (neighbours on the boundary are dropped since u = 0 there)
    rows.append(idx[:-1, :].ravel()); cols.append(idx[1:, :].ravel()); vals.append(-aE[:-1, :].ravel())
    rows.append(idx[1:, :].ravel());  cols.append(idx[:-1, :].ravel()); vals.append(-aW[1:, :].ravel())
    rows.append(idx[:, :-1].ravel()); cols.append(idx[:, 1:].ravel()); vals.append(-aN[:, :-1].ravel())
    rows.append(idx[:, 1:].ravel());  cols.append(idx[:, :-1].ravel()); vals.append(-aS[:, 1:].ravel())
    A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(m * m, m * m)) / h**2
    b = np.full(m * m, f)
    u_int = spla.spsolve(A, b, permc_spec="MMD_AT_PLUS_A")
    u = np.zeros((s, s))
    u[1:-1, 1:-1] = u_int.reshape(m, m)
    return u


def _one_sample(args):
    seed, s = args
    rng = np.random.default_rng(seed)
    a = threshold(sample_grf(s, rng))
    u = solve_darcy(a)
    return a.astype(np.float32), u.astype(np.float32)


def generate(n, s, seed0, workers):
    jobs = [(seed0 + i, s) for i in range(n)]
    with Pool(workers) as pool:
        out = pool.map(_one_sample, jobs, chunksize=8)
    a = np.stack([o[0] for o in out])
    u = np.stack([o[1] for o in out])
    return a, u


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_train", type=int, default=2000)
    p.add_argument("--n_test", type=int, default=500)
    p.add_argument("--s", type=int, default=241, help="fine solver grid (nodes)")
    p.add_argument("--out", type=str, default=os.path.join(os.path.dirname(__file__), "..", "data"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--train_res", type=int, nargs="*", default=None,
                   help="only regenerate the first n_train TRAINING samples (same seeds) and save "
                        "them at these resolutions, e.g. --n_train 1000 --train_res 121; "
                        "existing files are not touched")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    s = args.s
    assert (s - 1) % 4 == 0, "s-1 must be divisible by 4 to subsample to 121 and 61"

    if args.train_res:
        t0 = time.time()
        a_tr, u_tr = generate(args.n_train, s, seed0=0, workers=args.workers)
        print(f"train: {a_tr.shape} in {time.time()-t0:.1f}s", flush=True)
        ref = np.load(os.path.join(args.out, "darcy_train_s61.npz"))   # same seeds -> same samples
        assert np.array_equal(ref["a"][: args.n_train], a_tr[:, ::4, ::4]), "samples differ from darcy_train_s61"
        for r in args.train_res:
            k = (s - 1) // (r - 1)
            path = os.path.join(args.out, f"darcy_train_s{r}.npz")
            assert not os.path.exists(path), f"{path} exists"
            np.savez_compressed(path, a=a_tr[:, ::k, ::k], u=u_tr[:, ::k, ::k])
            print("saved", path)
        return

    t0 = time.time()
    a_tr, u_tr = generate(args.n_train, s, seed0=0, workers=args.workers)
    print(f"train: {a_tr.shape} in {time.time()-t0:.1f}s", flush=True)
    t0 = time.time()
    a_te, u_te = generate(args.n_test, s, seed0=10_000_000, workers=args.workers)
    print(f"test : {a_te.shape} in {time.time()-t0:.1f}s", flush=True)

    # Subsample the fine solutions: 241 -> 61 (every 4th node), 241 -> 121 (every 2nd)
    np.savez_compressed(os.path.join(args.out, "darcy_train_s61.npz"), a=a_tr[:, ::4, ::4], u=u_tr[:, ::4, ::4])
    np.savez_compressed(os.path.join(args.out, "darcy_test_s61.npz"), a=a_te[:, ::4, ::4], u=u_te[:, ::4, ::4])
    np.savez_compressed(os.path.join(args.out, "darcy_test_s121.npz"), a=a_te[:, ::2, ::2], u=u_te[:, ::2, ::2])
    np.savez_compressed(os.path.join(args.out, "darcy_test_s241.npz"), a=a_te[:100], u=u_te[:100])
    print("saved to", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
