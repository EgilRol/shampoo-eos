"""Full-batch training of the CIFAR-4 tanh MLP with GD or exponent-1/2 Shampoo, measuring curvature online.

Per update t (row `step` = t in metrics.jsonl, all quantities at the iterate w_t):
  loss, gradient/update/parameter norms (global and per layer), cosine between consecutive updates
  (NaN when either is zero or at the first step), first-order predicted loss change <G, w_{t+1}-w_t>,
  activation RMS per layer, factor traces and extremal eigenvalues, ||P_t||_op per layer and globally,
  and wall-clock time of the update and, separately, of the diagnostics.
Every eig_every updates (curvature.jsonl, eigvecs/<step>.npz): top-k eigenpairs of H_t and of
  S_t = P_t^{1/2} H_t P_t^{1/2} at w_t, using the factors that produce w_t's update; lr * lambda_max(S_t);
  solver diagnostics; train and held-out loss/accuracy. For GD with P_t = I, S_t = H_t is solved once.
After the last update, if steps is a multiple of eig_every, a terminal measurement at w_steps is taken
  without updating (the factors it uses are those step `steps` would use); a resumed run recomputes it.
Checkpoints (ckpts/<step>.npz, written atomically) hold the iterate w_step, the full optimizer state
  (factors, fixed ridges, counters, previous update), the eigensolver warm-start vectors and cumulative
  timers. Training is deterministic and holds no evolving RNG state: initialization uses `seed`, data
  selection `data.selection_seed`, and eigensolver start vectors fold the step into `seed`.
Resume with --load-checkpoint <run>/ckpts/<step>.npz; `steps` may grow (e.g. 1000 -> 3000), any other
  config change is refused. Rows at or after the resumed step are dropped and regenerated.
Frozen Shampoo (--opt.variant frozen --opt.frozen-from <source run> --opt.frozen-step t): a fresh run
  replays the source to step t and uses its L_t, R_t and ridges as a fixed preconditioner from w_0 on;
  the source and the factors' hash are recorded in run_info.json (numerics.frozen).
Divergence (non-finite or > max_loss training loss) and numerical failure (non-finite update) end the
  run with status.json recording the step and reason; exit code 0, so outcomes are never silently lost.
"""
import blas_threads  # noqa: F401  (before numpy/jax)
import jax

jax.config.update("jax_enable_x64", True)

import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, is_dataclass, replace
from pathlib import Path
from typing import Annotated, Union

import numpy as np
import tyro
import yaml
from jax import numpy as jnp
from jax import random as jr
from jax.flatten_util import ravel_pytree
from tyro.conf import subcommand

from curvature import Curvature, EigConfig
from data import Cifar4
from model import MLP, evaluate, loss_and_grad
from opt import EXPONENT, GD, Shampoo, describe
from replay import frozen_placeholder, initial_state, is_frozen

REPO = Path(__file__).resolve().parent
Optimizer = Union[Annotated[GD, subcommand("gd")], Annotated[Shampoo, subcommand("shampoo")]]
# May differ between a run and its resumption; everything else must match config.yaml.
EXECUTION_KEYS = {"steps", "load_checkpoint", "output_root", "wandb_project", "wandb_entity"}


@dataclass
class TrainConfig:
    opt: Optimizer
    output_root: str = "/n/netscratch/kempner_sham_lab/Everyone/erolstad/shampoo_eos/runs"
    run_id: str | None = None  # default: <optimizer>-lr<lr>-seed<seed>
    steps: int = 1000
    seed: int = 0  # initialization (identical across optimizers) and eigensolver start vectors
    data: Cifar4 = Cifar4()
    model: MLP = MLP()
    dtype: str = "float64"
    microbatch: int = 0  # physical microbatch for gradients/HVPs; 0 = all n at once (exact either way)
    eig_every: int = 50  # curvature, eigenvectors and accuracies
    ckpt_every: int = 50
    eig: EigConfig = EigConfig()
    raw_hessian: bool = True  # for Shampoo, also measure H_t (S_t is always measured)
    max_loss: float = 1e3  # divergence threshold on the training loss
    load_checkpoint: str | None = None
    wandb_project: str | None = None  # mirror per-step scalars to W&B when set
    wandb_entity: str | None = None


def config_to_dict(obj):
    """As in cbs-long-runs util.config_to_dict: nested dataclasses with their class names."""
    if is_dataclass(obj):
        return {"class": type(obj).__name__, **{f: config_to_dict(getattr(obj, f)) for f in obj.__dataclass_fields__}}
    if isinstance(obj, (list, tuple)):
        return [config_to_dict(v) for v in obj]
    return obj


def provenance():
    def git(*args):
        try:
            r = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, timeout=30)
            return r.stdout.strip() if r.returncode == 0 else None
        except Exception:
            return None
    env = {k: os.environ.get(v) for k, v in dict(
        slurm_job_id="SLURM_JOB_ID", slurm_array_job_id="SLURM_ARRAY_JOB_ID",
        slurm_array_task_id="SLURM_ARRAY_TASK_ID", slurm_submit_dir="SLURM_SUBMIT_DIR",
        slurm_partition="SLURM_JOB_PARTITION", slurm_cpus="SLURM_CPUS_PER_TASK").items()}
    return dict(git_commit=git("rev-parse", "HEAD"), git_dirty=bool(git("status", "--porcelain")),
                hostname=platform.node(), python=sys.version.split()[0], jax=jax.__version__,
                numpy=np.__version__, devices=[str(d) for d in jax.devices()], x64=jax.config.jax_enable_x64,
                xla_flags=os.environ.get("XLA_FLAGS"), argv=sys.argv, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                                         time.gmtime()), **env)


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def to_host(tree):
    """Device arrays -> JSON-ready floats/lists."""
    def conv(x):
        x = np.asarray(x)
        return x.item() if x.ndim == 0 else x.tolist()
    return jax.tree.map(conv, jax.device_get(tree))


def save_checkpoint(path, tree):
    flat = {jax.tree_util.keystr(k): np.asarray(v) for k, v in jax.tree_util.tree_leaves_with_path(tree)}
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **flat)
    tmp.replace(path)


def load_checkpoint(path, template):
    with np.load(path) as f:
        leaves = [jnp.asarray(f[jax.tree_util.keystr(k)]) for k, _ in jax.tree_util.tree_leaves_with_path(template)]
    return jax.tree.unflatten(jax.tree.structure(template), leaves)


def truncate_jsonl(path, start):
    if path.exists():
        rows = [line for line in path.read_text().splitlines() if line and json.loads(line)["step"] < start]
        path.write_text("".join(r + "\n" for r in rows))


def main(cfg: TrainConfig):
    if is_frozen(cfg.opt):
        cfg = replace(cfg, opt=replace(cfg.opt, frozen_from=str(Path(cfg.opt.frozen_from).resolve())))
    opt, model = cfg.opt, cfg.model
    if model.d_in != 3 * cfg.data.resize ** 2 or model.d_out != len(cfg.data.classes):
        raise ValueError("model input/output sizes must match the data")
    if min(cfg.steps, cfg.eig_every, cfg.ckpt_every) <= 0:
        raise ValueError("steps, eig_every and ckpt_every must be positive")
    if cfg.run_id:
        run_id = cfg.run_id
    elif is_frozen(opt):
        run_id = f"shampoo-frozen-from-{Path(opt.frozen_from).name}-t{opt.frozen_step}-lr{opt.lr:g}-seed{cfg.seed}"
    else:
        run_id = f"{describe(opt)}-lr{opt.lr:g}-seed{cfg.seed}"
    run_dir = Path(cfg.output_root) / run_id
    ckpt_dir, vec_dir = run_dir / "ckpts", run_dir / "eigvecs"
    load_path = Path(cfg.load_checkpoint) if cfg.load_checkpoint else None
    if load_path is not None and load_path.parent.resolve() != ckpt_dir.resolve():
        raise ValueError(f"Checkpoint {load_path} is not in this run's directory {ckpt_dir}")

    # --- config.yaml: written once; a resume must match it except for execution keys ---
    cfg_dict = yaml.safe_load(yaml.safe_dump(config_to_dict(cfg) | {"run_id": run_id}))
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "config.yaml"
    existing = sorted(int(p.stem) for p in ckpt_dir.glob("*.npz") if p.stem.isdigit()) if ckpt_dir.exists() else []
    if config_path.exists():
        if load_path is None and existing:
            raise ValueError(f"Run {run_id!r} has checkpoints through step {existing[-1]}; "
                             "pass --load-checkpoint to resume it")
        saved = yaml.safe_load(config_path.read_text())
        diff = {k: (saved.get(k), cfg_dict.get(k)) for k in set(saved) | set(cfg_dict)
                if k not in EXECUTION_KEYS and saved.get(k) != cfg_dict.get(k)}
        if diff:
            raise ValueError(f"Refusing to resume with a different configuration: {diff}")
    elif load_path is not None:
        raise ValueError(f"No config.yaml in {run_dir}")
    config_path.write_text(yaml.safe_dump(cfg_dict))
    status_path = run_dir / "status.json"
    if load_path is not None and status_path.exists():
        status = json.loads(status_path.read_text())
        if status["status"] in ("diverged", "numerical_failure"):
            print(f"{run_id} ended as {status['status']} at step {status['step']}; not resuming")
            return

    # --- data ---
    dtype = jnp.dtype(cfg.dtype)
    train, test, data_info = cfg.data.load()
    sel_path = run_dir / "data_selection.npz"
    if not sel_path.exists():
        np.savez(sel_path, train_index=train.index, test_index=test.index, train_labels=train.y,
                 test_labels=test.y, channel_mean=data_info["channel_mean"], channel_std=data_info["channel_std"])
    X, Y = jnp.asarray(train.x, dtype), jnp.asarray(train.onehot, dtype)
    Xt, Yt, yt, y = jnp.asarray(test.x, dtype), jnp.asarray(test.onehot, dtype), jnp.asarray(test.y), jnp.asarray(train.y)
    print(f"run={run_id} n_train={len(train.x)} n_test={len(test.x)} params={model.n_params} "
          f"devices={jax.devices()}", flush=True)

    # --- state ---
    grad_fn = jax.jit(lambda p, x, t: loss_and_grad(model, p, x, t, cfg.microbatch))
    params0 = model.init(jr.key(cfg.seed), dtype)
    flat0, _ = ravel_pytree(params0)
    q, k = flat0.size, cfg.eig.k
    no_vecs = jnp.full((k, q), jnp.nan, dtype)
    measure_S = not (isinstance(opt, GD) and not opt.mup)  # GD with P_t = I: S_t = H_t
    measure_H = cfg.raw_hessian or not measure_S

    frozen_info = None

    def fresh_state(frozen=None):
        nonlocal frozen_info
        _, g0, _ = grad_fn(params0, X, Y)
        opt_state, info = initial_state(opt, model, params0, g0, cfg_dict, frozen)
        frozen_info = info or frozen_info
        return dict(params=params0, opt=opt_state, warm=dict(H=no_vecs, S=no_vecs),
                    timers=jnp.zeros(2, jnp.float64), step=jnp.array(0, jnp.int64))

    if load_path is None:
        state = fresh_state()
        for p in (run_dir / "metrics.jsonl", run_dir / "curvature.jsonl"):
            p.unlink(missing_ok=True)
    else:
        holder = frozen_placeholder(params0) if is_frozen(opt) else None
        state = load_checkpoint(load_path, jax.eval_shape(lambda: fresh_state(holder)))
        print(f"Loaded checkpoint {load_path} (step {int(state['step'])})", flush=True)
    start = int(state["step"])
    truncate_jsonl(run_dir / "metrics.jsonl", start)
    truncate_jsonl(run_dir / "curvature.jsonl", start)
    vec_dir.mkdir(exist_ok=True)
    for p in vec_dir.glob("*.npz"):
        if not p.stem.isdigit() or int(p.stem) >= start:
            p.unlink()
    ckpt_dir.mkdir(exist_ok=True)

    opt_state = state["opt"]
    numerics = dict(exponent=EXPONENT, lr=opt.lr, optimizer=describe(opt), dtype=cfg.dtype)
    if isinstance(opt, Shampoo):
        numerics |= dict(variant=opt.variant, beta=opt.beta if opt.variant == "ema" else None,
                         ridge_rel=opt.ridge_rel, ridge_L=to_host(opt_state.ridge_L),
                         ridge_R=to_host(opt_state.ridge_R), ridge_fallback=to_host(opt_state.ridge_fallback),
                         ridge_floor=opt.ridge_floor, eig_clamp="negative factor eigenvalues clamped to 0")
        if is_frozen(opt):
            numerics |= dict(ridge_rel=None, ridge_source="frozen source run", frozen=frozen_info)
    else:
        numerics |= dict(lr_multipliers=opt.multipliers(params0))
    info = dict(run_id=run_id, config=cfg_dict, numerics=numerics, data=data_info, n_params=model.n_params,
                layer_shapes=[list(s.shape) for s in model.specs], measure_S=measure_S, measure_H=measure_H,
                provenance=provenance())
    if load_path is None:
        write_json(run_dir / "run_info.json", info)
    with open(run_dir / "sessions.jsonl", "a") as f:
        f.write(json.dumps(dict(start_step=start, target_steps=cfg.steps, **info["provenance"])) + "\n")
    print(json.dumps(numerics), flush=True)

    # --- jitted step, logs, eval ---
    lr = opt.lr

    def step_fn(params, opt_state, x, t):
        loss, g, act = loss_and_grad(model, params, x, t, cfg.microbatch)
        dirs, new_state, factors = opt.precondition(g, opt_state)
        update = [-lr * d for d in dirs]
        new_params = [p + u for p, u in zip(params, update)]
        out = dict(loss=loss, grads=g, update=update, prev_update=opt_state.prev_update, factors=factors, act=act)
        return new_params, new_state._replace(prev_update=update), out

    def log_fn(params, out, first):
        norms = lambda tree: jnp.stack([jnp.linalg.norm(a) for a in tree])
        g, u, pu = norms(out["grads"]), norms(out["update"]), norms(out["prev_update"])
        dot = sum(jnp.vdot(a, b) for a, b in zip(out["update"], out["prev_update"]))
        gn, un, pun = jnp.linalg.norm(g), jnp.linalg.norm(u), jnp.linalg.norm(pu)
        cos = jnp.where(first | (un == 0) | (pun == 0), jnp.nan, dot / jnp.where(un * pun == 0, 1.0, un * pun))
        f = opt.factor_logs(out["factors"])
        return dict(loss=out["loss"], grad_norm=gn, grad_norm_layers=g, update_norm=un, update_norm_layers=u,
                    param_norm=jnp.linalg.norm(norms(params)), param_norm_layers=norms(params), update_cos=cos,
                    dL_pred=sum(jnp.vdot(a, b) for a, b in zip(out["grads"], out["update"])),
                    act_rms_layers=jnp.stack(out["act"]), P_opnorm=jnp.max(f["P_opnorm"]), **{
                        f"{k}_layers": v for k, v in f.items()})

    eval_fn = jax.jit(lambda p, x, t, lab: evaluate(model, p, x, t, lab, cfg.microbatch))
    params = state["params"]
    compile_started = time.perf_counter()
    step_c = jax.jit(step_fn).lower(params, opt_state, X, Y).compile()
    out_shape = jax.eval_shape(step_fn, params, opt_state, X, Y)[2]
    log_c = jax.jit(log_fn).lower(params, out_shape, jnp.array(True)).compile()
    curv = Curvature(model, opt, X, Y, cfg.microbatch, params0, cfg.eig)
    compile_seconds = time.perf_counter() - compile_started

    # --- W&B mirror (optional) ---
    wandb_run = None
    if cfg.wandb_project:
        import wandb
        wandb_run = wandb.init(project=cfg.wandb_project, entity=cfg.wandb_entity, id=run_id, name=run_id,
                               resume="allow", config=cfg_dict | dict(numerics=numerics),
                               dir=str(run_dir))

    rows, curv_rows = [], []
    train_s, diag_s = (float(x) for x in np.asarray(state["timers"]))
    warm = {w: np.asarray(v) for w, v in state["warm"].items()}
    last_flush = time.perf_counter()

    def flush():
        nonlocal last_flush
        for name, buf in (("metrics.jsonl", rows), ("curvature.jsonl", curv_rows)):
            if buf:
                with open(run_dir / name, "a") as f:
                    f.writelines(json.dumps(r, allow_nan=True) + "\n" for r in buf)
                if wandb_run is not None:
                    for r in buf:
                        wandb_run.log({f"{name.split('.')[0]}/{k}": v for k, v in r.items()
                                       if isinstance(v, (int, float))}, step=r["step"])
                buf.clear()
        last_flush = time.perf_counter()

    def measure(step, p, factors):
        """Curvature and accuracies at iterate p with frozen factors; one curvature row and eigvec file."""
        nonlocal warm
        started = time.perf_counter()
        tr_loss, tr_acc = eval_fn(p, X, Y, y)
        te_loss, te_acc = eval_fn(p, Xt, Yt, yt)
        eval_seconds = time.perf_counter() - started
        flat, _ = ravel_pytree(p)
        key = jr.fold_in(jr.key(cfg.seed), step)
        row = dict(step=step, lr=lr, train_loss=float(tr_loss), train_acc=float(tr_acc),
                   test_loss=float(te_loss), test_acc=float(te_acc), eval_seconds=eval_seconds)
        vecs = {}
        for which, do in (("H", measure_H), ("S", measure_S)):
            if not do:
                continue
            vals, U, diag, ritz = curv.measure(which, flat, factors, jr.fold_in(key, ord(which)), warm[which])
            row |= {f"{which}_eigs": vals.tolist(), f"{which}_solver": diag}
            vecs |= {f"{which}_vecs": U, f"{which}_vals": vals, f"{which}_ritz": ritz}
            warm[which] = U if diag["finite"] else warm[which]
        if not measure_S:  # GD with P_t = I
            row |= dict(S_eigs=row["H_eigs"], S_equals_H=True)
            vecs |= dict(S_vals=vecs["H_vals"])
            warm["S"] = warm["H"]
        row["lr_lambda_S"] = lr * row["S_eigs"][0]
        if measure_H:
            row["lr_lambda_H"] = lr * row["H_eigs"][0]
        np.savez(vec_dir / f"{step}.npz", step=step, lr=lr, **vecs)
        row["curvature_seconds"] = time.perf_counter() - started - eval_seconds
        curv_rows.append(row)
        print(f"step {step} loss {row['train_loss']:.6g} lr*lam_S {row['lr_lambda_S']:.4f}"
              + (f" lam_H {row['H_eigs'][0]:.5g}" if measure_H else "")
              + f" test_acc {row['test_acc']:.4f} ({row['curvature_seconds']:.1f}s)", flush=True)
        return time.perf_counter() - started

    def end(status, step, reason=None):
        flush()
        write_json(status_path, dict(status=status, step=step, reason=reason, train_seconds=train_s,
                                     diag_seconds=diag_s, compile_seconds=compile_seconds,
                                     utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
        if wandb_run is not None:
            wandb_run.summary.update(dict(status=status, final_step=step))
            wandb_run.finish()
        print(f"{status} at step {step}" + (f": {reason}" if reason else ""), flush=True)

    write_json(status_path, dict(status="running", step=start))
    print(f"Running steps {start}..{cfg.steps} (compile {compile_seconds:.1f}s)", flush=True)
    for t in range(start, cfg.steps):
        t0 = time.perf_counter()
        new_params, new_opt, out = jax.block_until_ready(step_c(params, opt_state, X, Y))
        t1 = time.perf_counter()
        row = dict(step=t, **to_host(log_c(params, out, jnp.array(t == 0))))
        t2 = time.perf_counter()
        train_s += t1 - t0
        diag_s += t2 - t1
        row |= dict(step_seconds=t1 - t0, log_seconds=t2 - t1)
        rows.append(row)
        if not np.isfinite(row["loss"]) or row["loss"] > cfg.max_loss:
            return end("diverged", t, f"training loss {row['loss']} at w_{t}")
        if not (np.isfinite(row["update_norm"]) and np.isfinite(row["P_opnorm"])):
            return end("numerical_failure", t, f"non-finite update or preconditioner at step {t}")
        if t % cfg.eig_every == 0:
            diag_s += measure(t, params, out["factors"])
        params, opt_state = new_params, new_opt
        if (t + 1) % cfg.ckpt_every == 0 or t + 1 == cfg.steps:
            t3 = time.perf_counter()
            flush()
            save_checkpoint(ckpt_dir / f"{t + 1}.npz", dict(
                params=params, opt=opt_state, warm={w: jnp.asarray(v) for w, v in warm.items()},
                timers=jnp.array([train_s, diag_s]), step=jnp.array(t + 1, jnp.int64)))
            diag_s += time.perf_counter() - t3
        elif time.perf_counter() - last_flush > 60:
            flush()

    # terminal measurement at w_steps (not checkpointed; a resumed run regenerates it)
    if cfg.steps % cfg.eig_every == 0:
        t0 = time.perf_counter()
        _, _, out = step_c(params, opt_state, X, Y)
        row = dict(step=cfg.steps, terminal=True, **to_host(log_c(params, out, jnp.array(False))))
        rows.append(row)
        if np.isfinite(row["loss"]) and np.isfinite(row["update_norm"]):
            measure(cfg.steps, params, out["factors"])
        diag_s += time.perf_counter() - t0
    end("completed", cfg.steps)


if __name__ == "__main__":
    main(tyro.cli(TrainConfig))
