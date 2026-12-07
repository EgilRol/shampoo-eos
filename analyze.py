"""Offline curvature for a finished (or running) run, from its checkpoints: the second, optional stage.

  analyze.py --run-dir <run> --steps 1000 1010 1020 [--k 10 --m 120 --tag dense_window]
For each requested step t, the latest checkpoint at or before t (or w_0) is loaded and training is
replayed deterministically to w_t (replay.Replay; full batch, no randomness), so any step can be
analyzed, not only multiples of ckpt_every. At w_t the step's statistics are formed exactly as in training (the factors that
produce w_t's update) and the top-k eigenpairs of H_t and S_t = P_t^{1/2} H_t P_t^{1/2} are computed
with the same Curvature code as the online measurement. Steps are processed in order, each warm-started
from the previous one. Results: <run>/offline/<tag>/curvature.jsonl and eigvecs/<step>.npz.
Replay reproduces the stored iterate bit for bit on the same platform; the checkpoint and online
eigenvalues are compared when the step was also measured online (column online_S_eigs).
"""
import blas_threads  # noqa: F401  (before numpy/jax)
import jax

jax.config.update("jax_enable_x64", True)

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from jax import random as jr
from jax.flatten_util import ravel_pytree

from curvature import Curvature
from opt import GD
from replay import Replay


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, nargs="+", required=True)
    ap.add_argument("--k", type=int)
    ap.add_argument("--m", type=int)
    ap.add_argument("--tol", type=float)
    ap.add_argument("--cold", action="store_true", help="random start vectors instead of warm starts")
    ap.add_argument("--tag", default="offline")
    args = ap.parse_args()

    rp = Replay(args.run_dir)
    opt, cfg = rp.opt, rp.cfg
    eig = replace(rp.eig, **{k: v for k, v in dict(k=args.k, m=args.m, tol=args.tol).items() if v is not None},
                  warm_start=not args.cold)
    online = {}
    if (args.run_dir / "curvature.jsonl").exists():
        online = {r["step"]: r for r in map(json.loads, (args.run_dir / "curvature.jsonl").read_text().splitlines())}
    out = args.run_dir / "offline" / args.tag
    (out / "eigvecs").mkdir(parents=True, exist_ok=True)
    curv = Curvature(rp.model, opt, rp.X, rp.Y, cfg["microbatch"], rp.params0, eig)
    measure_S = not (isinstance(opt, GD) and not opt.mup)
    warm = dict(H=None, S=None)
    for t in sorted(args.steps):
        params, _, _, factors, _ = rp.at(t)  # factors that produce w_t's update; state not advanced
        flat, _ = ravel_pytree(params)
        row = dict(step=t, lr=opt.lr, replayed_from=rp.last_base, eig=dict(k=eig.k, m=eig.m, tol=eig.tol, warm=eig.warm_start))
        vecs = {}
        for which in ("H", "S") if measure_S else ("H",):
            vals, U, diag, ritz = curv.measure(which, flat, factors, jr.fold_in(jr.key(cfg["seed"] + 1), t), warm[which])
            warm[which] = U
            row |= {f"{which}_eigs": vals.tolist(), f"{which}_solver": diag}
            vecs |= {f"{which}_vecs": U, f"{which}_vals": vals, f"{which}_ritz": ritz}
        S = row["S_eigs"] if measure_S else row["H_eigs"]
        row["lr_lambda_S"] = opt.lr * S[0]
        if t in online:
            row["online_S_eigs"] = online[t]["S_eigs"]
        np.savez(out / "eigvecs" / f"{t}.npz", step=t, **vecs)
        with open(out / "curvature.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"step {t} (from ckpt {rp.last_base}) lr*lam_S {row['lr_lambda_S']:.5f}"
              + (f" online {opt.lr * online[t]['S_eigs'][0]:.5f}" if t in online else ""), flush=True)


if __name__ == "__main__":
    main()
