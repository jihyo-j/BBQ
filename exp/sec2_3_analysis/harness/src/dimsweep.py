"""MRL dimension sweep on one corpus and one encoder.

Qwen3-Embedding-8B is trained with Matryoshka loss and its documented way to
produce a d-dimensional vector is to truncate the 4096-d output to the first d
coordinates and renormalise, so the whole ladder comes from vectors we already
have -- no re-encoding.  The ladder is powers of two, measured against per-d
ground truth.

At every d the ground truth is that d's OWN full-precision top-10, so the
quantization loss is not mixed with the truncation loss.  The truncation loss
is reported separately as the overlap with the 1024-d top-10.

Also reports  f = ||x||_1 / (sqrt(d) ||x||_2),  the cosine between a vector and
its own sign code.  For isotropic x this tends to sqrt(2/pi) = 0.798 and does
NOT vanish with d: taking signs throws away a constant fraction of the
direction however large d gets.
"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import CONFIGS, OUT, NQ_MAX, K
import quantizers as QZ
import measure as MS

DIMS = [32, 64, 128, 256, 512, 1024, 2048, 4096]   # powers of two (MRL)
ARMS = ["sym_bq", "adc_bq", "pq"]   # OPQ omitted: ~30 min of the ladder, and PQ
                                   # already gives a same-byte learned reference


TRANSFORM_SEED = 20261116


def prep(X0, Q0, d):
    X = np.ascontiguousarray(X0[:, :d])
    Q = np.ascontiguousarray(Q0[:, :d])
    X /= np.linalg.norm(X, axis=1, keepdims=True).clip(1e-30)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True).clip(1e-30)
    return X, Q


def haar(d, seed=TRANSFORM_SEED):
    """A Haar-distributed random orthogonal matrix (QR of a Gaussian matrix with the sign of R's diagonal fixed)."""
    g = np.random.default_rng(seed + d).standard_normal((d, d))
    q, r = np.linalg.qr(g)
    return (q * np.sign(np.diag(r))).astype(np.float32)


def transform(X, Q, d, kind):
    """Sec 3.2 controls. haar: rotate base and queries by one Haar orthogonal matrix (exact rankings unchanged).
    whiten: ZCA-whiten with the base covariance (mean removed), then renormalise rows; exact scores are those of
    the whitened vectors."""
    if kind == "haar":
        R = haar(d)
        return np.ascontiguousarray(X @ R), np.ascontiguousarray(Q @ R)
    if kind == "whiten":
        mu = X.mean(0, dtype=np.float64)
        sub = X[:: max(1, X.shape[0] // 200_000)].astype(np.float64) - mu
        lam, U = np.linalg.eigh(sub.T @ sub / sub.shape[0])
        W = (U / np.sqrt(np.maximum(lam, lam.max() * 1e-12))) @ U.T
        X = ((X - mu.astype(np.float32)) @ W.astype(np.float32)).astype(np.float32)
        Q = ((Q - mu.astype(np.float32)) @ W.astype(np.float32)).astype(np.float32)
        X /= np.linalg.norm(X, axis=1, keepdims=True).clip(1e-30)
        Q /= np.linalg.norm(Q, axis=1, keepdims=True).clip(1e-30)
        return np.ascontiguousarray(X), np.ascontiguousarray(Q)
    return X, Q


def run(key="msmarco_qw8", nq=1000, kind="none", arms=None):
    global ARMS
    ARMS = arms or ARMS
    c = CONFIGS[key]
    X0 = c["base"]().astype(np.float32)
    Q0 = c["query"]().astype(np.float32)[:nq]
    N = X0.shape[0]
    nq = Q0.shape[0]
    D = X0.shape[1]
    dims = [d for d in DIMS if d < D] + [D]          # powers of two up to the full width (3072 for te3-large)
    res = {"key": key, "N": int(N), "nq": int(nq), "dims": dims, "transform": kind, "rows": []}
    gt_full = None
    for d in dims:
        t0 = time.time()
        X, Q = transform(*prep(X0, Q0, d), d, kind)
        ex = MS.exact_side(X, Q, nq, N, d)
        gt = ex["gt_id"][:, :K]
        if d == dims[-1]:
            gt_full = gt.copy()
        # f = <x, sign(x)>/(sqrt(d)||x||): the sign code's own cosine
        sub = X[:200_000]
        f = float(np.mean(np.abs(sub).sum(1) / (np.sqrt(d) * np.linalg.norm(sub, axis=1))))
        row = dict(d=d, beta=float(ex["beta"].mean()), z10=float(ex["z10"].mean()),
                   f_sign_cos=f, arms={})
        for arm in ARMS:
            Qt, Xh, nb, _ = QZ.build(arm, X, Q)
            mx32 = ex["mx"].astype(np.float32)
            mh = MS.colmean(Xh); mh32 = mh.astype(np.float32)
            qd, qtd = Q.astype(np.float64), Qt.astype(np.float64)
            var_a = MS.qform(qtd, MS.grams_c(Xh, mh32, Xh, mh32), qtd) / N
            cov = MS.qform(qd, MS.grams_c(X, mx32, Xh, mh32), qtd) / N
            kap = np.clip(cov / (ex["sd_t"] * np.sqrt(var_a)), -1, 1)
            Rk = MS.arm_ranks(Qt, Xh, ex["gt_id"], nq, N)
            del Qt, Xh
            Rs = Rk.max(1)
            row["arms"][arm] = dict(
                bytes=float(nb), kappa=float(kap.mean()),
                c_Q=float((np.sqrt(np.maximum(1 - kap ** 2, 0)) / kap).mean()),
                Rstar_p95=float(np.quantile(Rs, .95)), Rstar_med=float(np.median(Rs)),
                candrec30=float((Rk <= 30).mean()), candrec80=float((Rk <= 80).mean()))
        row["gt"] = gt
        res["rows"].append(row)
        a = row["arms"]["adc_bq"]
        print(f"d={d:5d} beta={row['beta']:.3f} z10={row['z10']:.2f} f={f:.4f} | "
              f"ADC-BQ kappa={a['kappa']:.4f} c_Q={a['c_Q']:.3f} p95R*={a['Rstar_p95']:.0f} "
              f"CR@30={a['candrec30']:.4f}  [{time.time()-t0:.0f}s]", flush=True)
        del X, Q
    # truncation loss, measured against the full-width neighbours
    for row in res["rows"]:
        ov = np.mean([len(set(a.tolist()) & set(b.tolist())) / K
                      for a, b in zip(row.pop("gt"), gt_full)])
        row["overlap_with_1024"] = float(ov)
    suffix = "" if kind == "none" else f"_{kind}"
    json.dump(res, open(f"{OUT}/dimsweep_{key}{suffix}.json", "w"), indent=1)
    print("\nd      beta   f      c_Q(ADC)  p95R*  CR@30   overlap with 1024-d top-10")
    for r in res["rows"]:
        a = r["arms"]["adc_bq"]
        print(f"{r['d']:5d} {r['beta']:6.3f} {r['f_sign_cos']:.4f} {a['c_Q']:9.3f} "
              f"{a['Rstar_p95']:6.0f} {a['candrec30']:7.4f} {r['overlap_with_1024']:10.3f}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("key", nargs="?", default="msmarco_qw8")
    ap.add_argument("nq", nargs="?", type=int, default=1000)
    ap.add_argument("--transform", choices=["none", "haar", "whiten"], default="none")
    ap.add_argument("--arms", nargs="+", default=None, help=f"quantizer arms (default {ARMS})")
    a = ap.parse_args()
    run(a.key, a.nq, a.transform, a.arms)
