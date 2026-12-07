"""Deterministic replay of a run from its checkpoints, and the initial state of a run.

Replay(run_dir).at(t) returns the iterate w_t, the optimizer state before update t, and the state and
factors after forming update t's statistics (the P_t that produced w_{t+1}; the state is not advanced).
It loads the latest checkpoint at or before t (or starts from w_0) and replays full-batch training,
which has no randomness. Replay is bit-exact on the platform the run trained on; on another platform
it agrees to roundoff, which edge-of-stability dynamics amplify over many replayed updates.

initial_state builds a fresh run's step-0 state. For the frozen Shampoo variant it takes L_t, R_t and
the ridges from the source run (frozen_factors), so the frozen P equals the source's P_t exactly.
"""
import hashlib
import json
from pathlib import Path

import jax
import numpy as np
import yaml
from jax import numpy as jnp
from jax import random as jr

from curvature import EigConfig
from data import Cifar4
from model import MLP, loss_and_grad
from opt import GD, Shampoo, describe


def build(cfg):
    """(opt, data, model, eig) from a run's config.yaml dictionary."""
    o = dict(cfg["opt"])
    cls = {"GD": GD, "Shampoo": Shampoo}[o.pop("class")]
    opt = cls(**o)
    d = dict(cfg["data"]); d.pop("class"); d["classes"] = tuple(d["classes"])
    m = dict(cfg["model"]); m.pop("class")
    e = dict(cfg["eig"]); e.pop("class")
    return opt, Cifar4(**d), MLP(**m), EigConfig(**e)


def is_frozen(opt):
    return isinstance(opt, Shampoo) and opt.variant == "frozen"


def frozen_placeholder(params):
    """Shape-only stand-in for frozen factors (checkpoint templates)."""
    n = len(params)
    return dict(L=[jnp.zeros((W.shape[0],) * 2, W.dtype) for W in params],
                R=[jnp.zeros((W.shape[1],) * 2, W.dtype) for W in params],
                ridge_L=jnp.zeros(n, params[0].dtype), ridge_R=jnp.zeros(n, params[0].dtype),
                ridge_fallback=jnp.zeros(n, bool))


def frozen_factors(opt, cfg):
    """L_t, R_t (symmetrized, including G_t) and ridges of the source run at step opt.frozen_step.

    The source must be a Shampoo run with the same data, model and dtype as cfg. Returns
    (factors dict for Shampoo.init, provenance dict for run_info.json)."""
    if not (Path(opt.frozen_from) / "config.yaml").exists():
        raise FileNotFoundError(f"frozen source {opt.frozen_from} is not a run directory (no config.yaml)")
    src = Replay(opt.frozen_from)
    for key in ("data", "model", "dtype", "microbatch"):
        if src.cfg[key] != cfg[key]:
            raise ValueError(f"frozen source {opt.frozen_from} has a different {key}: {src.cfg[key]} vs {cfg[key]}")
    if not isinstance(src.opt, Shampoo):
        raise ValueError(f"frozen source {opt.frozen_from} is not a Shampoo run")
    t = opt.frozen_step
    if t < 0 or (t > 0 and t > max(src.ckpts, default=0)):
        raise ValueError(f"frozen_step {t} is outside the source run's checkpointed range 0..{max(src.ckpts, default=0)}")
    params_t, _, new_state, factors, loss_t = src.at(t)
    frozen = dict(L=new_state.L, R=new_state.R, ridge_L=new_state.ridge_L, ridge_R=new_state.ridge_R,
                  ridge_fallback=new_state.ridge_fallback)
    logs = jax.device_get(src.opt.factor_logs(factors))
    sha = hashlib.sha256(b"".join(np.asarray(M).tobytes() for M in [*frozen["L"], *frozen["R"]])).hexdigest()
    info = dict(source_run=str(Path(opt.frozen_from).resolve()), source_run_id=src.cfg.get("run_id"),
                source_optimizer=describe(src.opt), source_lr=src.opt.lr, source_seed=src.cfg["seed"],
                source_step=t, source_loss_at_step=float(loss_t), replayed_from_ckpt=src.last_base,
                source_git_commit=src.info.get("provenance", {}).get("git_commit"),
                source_devices=src.info.get("provenance", {}).get("devices"),
                factors_sha256=sha, P_opnorm_layers=np.asarray(logs["P_opnorm"]).tolist(),
                P_min_layers=np.asarray(logs["P_min"]).tolist(),
                L_trace_layers=np.asarray(logs["L_trace"]).tolist())
    return frozen, info


def initial_state(opt, model, params0, g0, cfg, frozen=None):
    """Optimizer state at step 0. frozen: factors for the frozen variant (computed if None)."""
    if not is_frozen(opt):
        return opt.init(params0, g0), None
    info = None
    if frozen is None:
        frozen, info = frozen_factors(opt, cfg)
    return opt.init(params0, g0, frozen=frozen), info


class Replay:
    def __init__(self, run_dir):
        self.dir = Path(run_dir)
        self.cfg = yaml.safe_load((self.dir / "config.yaml").read_text())
        info_path = self.dir / "run_info.json"
        self.info = json.loads(info_path.read_text()) if info_path.exists() else {}
        self.opt, self.data, self.model, self.eig = build(self.cfg)
        dtype = jnp.dtype(self.cfg["dtype"])
        train, _, _ = self.data.load()
        self.X, self.Y = jnp.asarray(train.x, dtype), jnp.asarray(train.onehot, dtype)
        mb, model, opt = self.cfg["microbatch"], self.model, self.opt
        self.params0 = model.init(jr.key(self.cfg["seed"]), dtype)
        _, self.g0, _ = loss_and_grad(model, self.params0, self.X, self.Y, mb)
        holder = frozen_placeholder(self.params0) if is_frozen(opt) else None
        self._opt_template = initial_state(opt, model, self.params0, self.g0, self.cfg, holder)[0]
        self.ckpts = sorted(int(p.stem) for p in (self.dir / "ckpts").glob("*.npz") if p.stem.isdigit())
        self.cur, self.last_base = None, None

        @jax.jit
        def step_fn(params, opt_state):
            loss, g, _ = loss_and_grad(model, params, self.X, self.Y, mb)
            dirs, new_state, factors = opt.precondition(g, opt_state)
            update = [-opt.lr * d for d in dirs]
            return [p + u for p, u in zip(params, update)], new_state._replace(prev_update=update), factors, loss
        self.step_fn = step_fn

    def _load(self, base):
        if base == 0:
            return self.params0, initial_state(self.opt, self.model, self.params0, self.g0, self.cfg)[0]
        template = dict(params=self.params0, opt=self._opt_template)
        with np.load(self.dir / "ckpts" / f"{base}.npz") as f:
            leaves = [jnp.asarray(f[jax.tree_util.keystr(k)]) for k, _ in jax.tree_util.tree_leaves_with_path(template)]
        state = jax.tree.unflatten(jax.tree.structure(template), leaves)
        return state["params"], state["opt"]

    def at(self, t):
        """(w_t, opt state before update t, state after forming update t, factors of P_t, loss at w_t)."""
        base = max([s for s in self.ckpts if s <= t], default=0)
        if self.cur is None or not (base <= self.cur[0] <= t):
            self.cur = (base, *self._load(base))
            self.last_base = base
        step, params, opt_state = self.cur
        while step < t:
            params, opt_state, _, _ = self.step_fn(params, opt_state)
            step += 1
        self.cur = (step, params, opt_state)
        _, new_state, factors, loss = self.step_fn(params, opt_state)
        return params, opt_state, new_state, factors, loss
