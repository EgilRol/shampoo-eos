"""Step-0 sharpness for a training configuration, used to set learning-rate grids.

  calibrate.py [train.py arguments]      (opt.lr is required by the CLI but unused; pass --opt.lr 1)
Prints one JSON line (the last line of stdout): lam_H0 = lambda_max(H_0) and, for Shampoo,
lam_S0 = lambda_max(S_0) with S_0 = P_0^{1/2} H_0 P_0^{1/2} at w_0, where P_0 is the preconditioner of
the first update (for the frozen variant: the frozen P, rebuilt from the source run by replay). Cold
Lanczos (k=2), same solver as training. lam_S0 is the same for every EMA beta, since L_0 = A_0.
Learning rates are then lr = target / lam_S0 (or target / lam_H0 for GD).
"""
import blas_threads  # noqa: F401  (before numpy/jax)
import jax

jax.config.update("jax_enable_x64", True)

import json
import time
from dataclasses import replace
from pathlib import Path

import tyro
import yaml
from jax import numpy as jnp
from jax import random as jr
from jax.flatten_util import ravel_pytree

from curvature import Curvature
from model import loss_and_grad
from opt import GD, describe
from replay import initial_state, is_frozen
from train import TrainConfig, config_to_dict


def main(cfg: TrainConfig):
    started = time.perf_counter()
    if is_frozen(cfg.opt):
        cfg = replace(cfg, opt=replace(cfg.opt, frozen_from=str(Path(cfg.opt.frozen_from).resolve())))
    opt, model = cfg.opt, cfg.model
    if model.d_out != len(cfg.data.classes):
        raise ValueError("model.d_out must equal the number of classes")
    cfg_dict = yaml.safe_load(yaml.safe_dump(config_to_dict(cfg)))
    dtype = jnp.dtype(cfg.dtype)
    train, _, _ = cfg.data.load()
    X, Y = jnp.asarray(train.x, dtype), jnp.asarray(train.onehot, dtype)
    params0 = model.init(jr.key(cfg.seed), dtype)
    _, g0, _ = loss_and_grad(model, params0, X, Y, cfg.microbatch)
    state, frozen_info = initial_state(opt, model, params0, g0, cfg_dict)
    _, _, factors = opt.precondition(g0, state)
    curv = Curvature(model, opt, X, Y, cfg.microbatch, params0, replace(cfg.eig, k=2))
    flat, _ = ravel_pytree(params0)
    out = dict(optimizer=describe(opt), n_train=len(train.x), n_params=model.n_params, seed=cfg.seed)
    for which in ("H",) if isinstance(opt, GD) else ("H", "S"):
        vals, _, diag, _ = curv.measure(which, flat, factors, jr.fold_in(jr.key(cfg.seed), ord(which)))
        out |= {f"lam_{which}0": float(vals[0]), f"{which}_converged": bool(diag["converged"]),
                f"{which}_rel_residual": float(max(diag["rel_residual"]))}
    if frozen_info:
        out["frozen"] = {k: frozen_info[k] for k in ("source_run_id", "source_step", "factors_sha256")}
    out["seconds"] = time.perf_counter() - started
    out["devices"] = [str(d) for d in jax.devices()]
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main(tyro.cli(TrainConfig))
