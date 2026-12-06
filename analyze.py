"""Offline curvature for a finished (or running) run, from its checkpoints: the second, optional stage.

  analyze.py --run-dir <run> --steps 1000 1010 1020 [--k 10 --m 120 --tag dense_window]
For each requested step t, the latest checkpoint at or before t is loaded and training is replayed
deterministically to w_t (full batch, no randomness), so any step can be analyzed, not only multiples
of ckpt_every. At w_t the step's statistics are formed exactly as in training (the factors that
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
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml
from jax import numpy as jnp
from jax import random as jr
from jax.flatten_util import ravel_pytree

from curvature import Curvature, EigConfig
from data import Cifar4
from model import MLP, loss_and_grad
from opt import GD, Shampoo


def build(cfg):
    o = dict(cfg["opt"])
    cls = {"GD": GD, "Shampoo": Shampoo}[o.pop("class")]
    opt = cls(**o)
    d = dict(cfg["data"]); d.pop("class"); d["classes"] = tuple(d["classes"])
    m = dict(cfg["model"]); m.pop("class")
    e = dict(cfg["eig"]); e.pop("class")
    return opt, Cifar4(**d), MLP(**m), EigConfig(**e)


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

    cfg = yaml.safe_load((args.run_dir / "config.yaml").read_text())
    opt, data, model, eig = build(cfg)
    eig = replace(eig, **{k: v for k, v in dict(k=args.k, m=args.m, tol=args.tol).items() if v is not None},
                  warm_start=not args.cold)
    train, _, _ = data.load()
    X, Y = jnp.asarray(train.x), jnp.asarray(train.onehot)
    mb = cfg["microbatch"]
    params0 = model.init(jr.key(cfg["seed"]))
    _, g0, _ = loss_and_grad(model, params0, X, Y, mb)
    template = dict(params=params0, opt=opt.init(params0, g0), warm=dict(H=jnp.zeros((cfg["eig"]["k"], 1)),
                    S=jnp.zeros((cfg["eig"]["k"], 1))), timers=jnp.zeros(2), step=jnp.array(0, jnp.int64))

    @jax.jit
    def step_fn(params, opt_state):
        _, g, _ = loss_and_grad(model, params, X, Y, mb)
        dirs, new_state, factors = opt.precondition(g, opt_state)
        update = [-opt.lr * d for d in dirs]
        return [p + u for p, u in zip(params, update)], new_state._replace(prev_update=update), factors

    ckpts = sorted(int(p.stem) for p in (args.run_dir / "ckpts").glob("*.npz") if p.stem.isdigit())
    online = {}
    if (args.run_dir / "curvature.jsonl").exists():
        online = {r["step"]: r for r in map(json.loads, (args.run_dir / "curvature.jsonl").read_text().splitlines())}
    out = args.run_dir / "offline" / args.tag
    (out / "eigvecs").mkdir(parents=True, exist_ok=True)
    curv = Curvature(model, opt, X, Y, mb, params0, eig)
    measure_S = not (isinstance(opt, GD) and not opt.mup)
    warm = dict(H=None, S=None)
    cur_step, params, opt_state = None, None, None
    for t in sorted(args.steps):
        base = max([s for s in ckpts if s <= t], default=None)
        if base is None:
            raise ValueError(f"no checkpoint at or before step {t}")
        if cur_step is None or not (base <= cur_step <= t):
            with np.load(args.run_dir / "ckpts" / f"{base}.npz") as f:
                leaves = [jnp.asarray(f[jax.tree_util.keystr(k)]) for k, _ in
                          jax.tree_util.tree_leaves_with_path(template) if not jax.tree_util.keystr(k).startswith("['warm']")]
            sub = {k: v for k, v in template.items() if k != "warm"}
            state = jax.tree.unflatten(jax.tree.structure(sub), leaves)
            cur_step, params, opt_state = base, state["params"], state["opt"]
        while cur_step < t:
            params, opt_state, _ = step_fn(params, opt_state)
            cur_step += 1
        _, _, factors = step_fn(params, opt_state)  # factors that produce w_t's update; state not advanced
        flat, _ = ravel_pytree(params)
        row = dict(step=t, lr=opt.lr, replayed_from=base, eig=dict(k=eig.k, m=eig.m, tol=eig.tol, warm=eig.warm_start))
        vecs = {}
        for which in ("H", "S") if measure_S else ("H",):
            started = time.perf_counter()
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
        print(f"step {t} (from ckpt {base}) lr*lam_S {row['lr_lambda_S']:.5f}"
              + (f" online {opt.lr * online[t]['S_eigs'][0]:.5f}" if t in online else ""), flush=True)


if __name__ == "__main__":
    main()
