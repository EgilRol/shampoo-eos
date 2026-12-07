"""Checks of the closed-form linear-regression formulas (seconds; the launcher runs it first, on the job's device).

Run from the repo root: <python> linreg/check.py   (JAX_PLATFORMS=cpu works too)
1. The boxed L_B(W), R_B(W) (batch_stats) match Monte Carlo averages of G_B G_B^T, G_B^T G_B over sampled
   batches (Gaussian inputs, Gaussian label noise; numpy sampling), within 5 standard errors entrywise.
2. noise + sampling + mean (components) equals the boxed L_B, R_B to roundoff; each component is PSD.
3. At W = 0 the statistics are L_*, R_*, and lambda_max(P_* H) from the sharpness code equals kappa_* of the
   tex, so lr = eta_crit gives lr * sharpness = 2.
The per-step checks of the EMA sums and of the online diagnostics are in run.py (status.json).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import blas_threads  # noqa: F401  (before numpy/jax)

import numpy as np

from problem import COMPONENTS, Problem, inv_sqrt


def report(name, ok, detail):
    print(f"{'ok  ' if ok else 'FAIL'} {name:60s} {detail}")
    return bool(ok)


def main():
    ok = True
    for B in (1, 3):
        m = Problem(n=4, cond0=5, cond1=3, sigma2=0.7, init_loss=2.0, seed=3).build()
        S0, S1, W = m.host["S0"], m.host["S1"], m.host["W0"]
        rng = np.random.default_rng(1)
        n_batches, chunk = 400_000, 50_000
        accL, accR, accL2, accR2 = (np.zeros((4, 4)) for _ in range(4))
        for _ in range(n_batches // chunk):
            x0 = rng.multivariate_normal(np.zeros(4), S0, size=(chunk, B))
            x1 = rng.multivariate_normal(np.zeros(4), S1, size=(chunk, B))
            eps = rng.normal(0, np.sqrt(m.p.sigma2), size=(chunk, B))
            res = np.einsum("cbi,ij,cbj->cb", x1, W, x0) + eps
            GB = np.einsum("cb,cbi,cbj->cij", res, x1, x0) / B
            L, R = GB @ GB.transpose(0, 2, 1), GB.transpose(0, 2, 1) @ GB
            accL += L.sum(0); accR += R.sum(0); accL2 += (L ** 2).sum(0); accR2 += (R ** 2).sum(0)
        Lb, Rb = (np.asarray(x) for x in m.batch_stats(m.W0, float(B)))
        for side, acc, acc2, ref in (("L", accL, accL2, Lb), ("R", accR, accR2, Rb)):
            mean = acc / n_batches
            se = np.sqrt((acc2 / n_batches - mean ** 2) / n_batches)
            z = np.max(np.abs(mean - ref) / se)
            ok &= report(f"Monte Carlo {side}_B, B={B}", z < 5, f"max |z| = {z:.2f} over 16 entries")

    m = Problem().build()
    rng = np.random.default_rng(0)
    for B in (1, 4, 32, 256):
        for scale in (1e-3, 1.0, 30.0):
            W = scale * rng.standard_normal((m.p.n, m.p.n))
            _, Lc, Rc = m.components(W, float(B))
            Lb, Rb = m.batch_stats(W, float(B))
            for side, comps, ref in (("L", np.asarray(Lc), np.asarray(Lb)), ("R", np.asarray(Rc), np.asarray(Rb))):
                err = np.linalg.norm(comps.sum(0) - ref) / np.linalg.norm(ref)
                top = np.linalg.eigvalsh(ref)[-1]
                mins = {c: np.linalg.eigvalsh(comps[i])[0] / top for i, c in enumerate(COMPONENTS)}
                ok &= report(f"components sum = boxed {side}_B, B={B}, |W| scale {scale:g}", err < 1e-12, f"rel err {err:.1e}")
                ok &= report(f"components PSD, {side}, B={B}, scale {scale:g}", min(mins.values()) > -1e-12,
                             "min eig / lambda_max(total): " + ", ".join(f"{c} {v:.1e}" for c, v in mins.items()))

        Z = np.zeros((m.p.n, m.p.n))
        Lb, Rb = m.batch_stats(Z, float(B))
        Ls = m.p.sigma2 * m.tr0 / B * m.host["S1"]
        Li, _, okL = inv_sqrt(Lb)
        Ri, _, okR = inv_sqrt(Rb)
        kappa = float(m.side_sharpness(Li, "L") * m.side_sharpness(Ri, "R"))
        ok &= report(f"L_B(0) = L_*, B={B}", np.allclose(np.asarray(Lb), Ls, rtol=1e-14, atol=0) and bool(okL & okR), "")
        ok &= report(f"sharpness at W=0 = kappa_*, B={B}", abs(kappa / m.kappa_star(B) - 1) < 1e-12,
                     f"{kappa:.6g} vs {m.kappa_star(B):.6g}; eta_crit = {m.eta_crit(B):.6g}")
    print("all checks passed" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
