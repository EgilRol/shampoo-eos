"""Statistic-component ablation of population-gradient Shampoo on the linear-regression model, whole grid on GPU.

The grid is batches x lr_ratios (cells). Batch sizes are given directly (--batches) or, by default, relative to
N^2 (--batch-ratios, B = round(ratio * N^2)): at W_0 the mean/sampling trace ratio is ~ B/N^2 and the
sampling/noise ratio ~ 2 R(W_0)/sigma2 for any N, so fixed B/N^2 keeps the same regimes when N changes.
In every cell four optimizer variants run from the same W_0:
  full          L_t = EMA(noise) + EMA(sampling) + EMA(mean), R_t likewise
  no-noise      the label-noise component removed from both L_t and R_t
  no-sampling   the finite-batch sampling component removed from both sides
  no-mean       the infinite-batch component removed from both sides
Every variant uses the population gradient Gbar = S1 W S0 and the update
  W_{t+1} = W_t - lr L_t^{-1/2} Gbar(W_t) R_t^{-1/2}   (exponent 1/2 on both sides, no ridge),
with each component C in {noise, sampling, mean} accumulated separately as
  C^L_0 = C^L(W_0),  C^L_t = beta C^L_{t-1} + (1 - beta) C^L(W_t)   (statistics initialized from W_0).
lr = lr_ratio * eta_crit(B), eta_crit = 2 / kappa_* from the tex (noise-only equilibrium threshold, problem.py).
Alternatively --lrs gives absolute learning rates used for every B (e.g. to follow B -> infinity at fixed lr, where
eta_crit ~ 1/B -> 0); cells are then named B<B>-lr<lr>-seed<seed> and lr_ratio = lr / eta_crit(B) is recorded.

Execution: one jitted program, lax.scan over the steps and vmap over runs (cell x variant), float64 on one GPU
(the launcher sets JAX_PLATFORMS=cuda and deterministic XLA GPU ops). A variant's statistic is the masked sum
(k_noise C_noise + k_sampling C_sampling) + k_mean C_mean with k in {0, 1}, which equals the plain sum of the
kept components exactly. Two passes: the full variant of every cell with online diagnostics, and the 3
ablations of every cell. A run that stops keeps its state frozen; its later steps compute on W_0 as a
placeholder and are discarded.
Progress/ETA: each pass runs as consecutive chunks of the same compiled scan (chunk length = the largest divisor
of steps <= steps / progress_lines, the step offset passed as data, so nothing recompiles). Chunk k+1 is queued
on the GPU before the host waits for chunk k, so the device never idles while the log prints
"step s/steps, elapsed, ETA" (the ETA uses the rate after the first chunk, which includes compilation).

Per update t (row `step` = t, all at the iterate W_t with the statistics that produce update t), in
metrics_<variant>.jsonl: excess loss R(W_t); the update's one-step change R(W_{t+1}) - R(W_t); exact
preconditioned sharpness lambda_max(P_t H) = lambda_max(L_t^{-1/2} S1) lambda_max(R_t^{-1/2} S0) (frozen-P
operator, P_t = R_t^{-1/2} (x) L_t^{-1/2}, H = S0 (x) S1) and lr times it; norms and consecutive-update
cosine; extremal eigenvalues of the statistics the variant uses; the trace of every EMA component on both
sides (all three are tracked in every variant, including the removed one) and its fraction of the sum of
the three; and the relative Frobenius error of (sum of component EMAs) against an EMA of the boxed L_B, R_B
coded independently (sum_err_*), plus the same for the instantaneous statistics (inst_sum_err_*).

Online hypothetical updates (full variant only, hyp_<component>_*): at each t, the update the ablation
removing <component> would take from the same W_t with the full run's component EMAs,
  D_a = -lr (L_t - C^L_{a,t})^{-1/2} Gbar(W_t) (R_t - C^R_{a,t})^{-1/2},
compared with the full update D: ||D_a||, ||D_a|| / ||D||, cosine and angle (degrees) between D_a and D,
and the actual one-step change R(W_t + D_a) - R(W_t). The diagnostics cannot change the full trajectory: JAX
arrays are immutable and the diagnostics' outputs are per-step metrics only, never part of the scan carry
(W, statistics, previous update), so the full run always advances with D. Checked per cell (status.json
"checks"): at t = 0 each D_a equals the corresponding ablated run's first update to 1e-12 relative (they come
from different compiled programs, so bitwise equality is not required); component sums match the boxed
statistics to 1e-10 relative.

Outputs in <output_root>/B<B>-r<lr_ratio>-seed<seed>/ per cell: config.yaml, run_info.json (problem numerics,
eta_crit, kappa_*, lr, provenance), problem.npz (S0, S1, W_0), metrics_<variant>.jsonl, status.json
(per-variant completed / diverged / converged / numerical_failure with step and reason, and the checks).
A variant diverges when R(W_t) is non-finite or exceeds max_loss_ratio * R(W_0); it stops as converged when
R(W_t) < converged_loss_ratio * R(W_0) (default 1e-250: an underflow guard just above the point where W
becomes exactly 0 in float64 and the noise-free statistics singular; not a convergence criterion); it fails
numerically when a statistic it inverts is not positive definite. Rerunning overwrites the cells.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import blas_threads  # noqa: F401  (before numpy/jax)
import jax

jax.config.update("jax_enable_x64", True)

import json
import os
import platform
import subprocess
import time
from dataclasses import dataclass, is_dataclass

import numpy as np
import tyro
import yaml
from jax import numpy as jnp

from problem import COMPONENTS, Problem, inv_sqrt

REPO = Path(__file__).resolve().parents[1]
VARIANTS = {"full": None, "no-noise": "noise", "no-sampling": "sampling", "no-mean": "mean"}
KEEP = {v: tuple(0.0 if c == removed else 1.0 for c in COMPONENTS) for v, removed in VARIANTS.items()}
STATUS = ("completed", "diverged", "converged", "numerical_failure")
HYP_TOL = 1e-12
SUM_TOL = 1e-10


@dataclass
class SweepConfig:
    batches: tuple[int, ...] = ()  # B in the expected statistics (the update always uses the population gradient); empty: batch_ratios
    batch_ratios: tuple[float, ...] = (0.0625, 0.5, 4.0)  # B / N^2 when batches is empty (start sampling-, balanced-, mean-dominated)
    lr_ratios: tuple[float, ...] = (0.25, 0.5, 0.9, 1.1, 2.0, 4.0)  # lr / eta_crit(B)
    lrs: tuple[float, ...] = ()  # absolute learning rates for every B; overrides lr_ratios when given
    beta: float = 0.99  # EMA parameter
    steps: int = 3000
    problem: Problem = Problem()
    max_loss_ratio: float = 1e6  # divergence: R(W_t) > max_loss_ratio * R(W_0)
    # Underflow guard, stop as converged: R(W_t) < converged_loss_ratio * R(W_0). Keep it tiny: above-threshold runs
    # pass through R ~ 1e-34 R(W_0) before the unstable mode regrows into the edge-of-stability oscillation.
    converged_loss_ratio: float = 1e-250
    progress_lines: int = 10  # progress/ETA lines per pass (chunks of the scan)
    output_root: str = "/n/netscratch/kempner_sham_lab/Everyone/erolstad/shampoo_eos/linreg_ablation/base"


def config_to_dict(obj):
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
    env = {k: os.environ.get(v) for k, v in dict(slurm_job_id="SLURM_JOB_ID", slurm_submit_dir="SLURM_SUBMIT_DIR",
                                                 slurm_partition="SLURM_JOB_PARTITION").items()}
    return dict(git_commit=git("rev-parse", "HEAD"), git_dirty=bool(git("status", "--porcelain")),
                hostname=platform.node(), python=sys.version.split()[0], numpy=np.__version__, jax=jax.__version__,
                devices=[str(d) for d in jax.devices()], x64=jax.config.jax_enable_x64,
                xla_flags=os.environ.get("XLA_FLAGS"), argv=sys.argv,
                utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **env)


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def make_simulate(model, cfg, diagnostics, chunk):
    """(init carry of one run, jit(vmap(run_chunk))) with run_chunk(carry, t0, lr, B, keep) -> (carry, per-step
    outputs of steps t0 .. t0 + chunk - 1). keep: (3,) 0/1 weights of the components in COMPONENTS order."""
    beta, W0 = cfg.beta, model.W0
    loss0 = model.excess(W0)
    ones = jnp.ones(3)
    abl_keep = [jnp.array(KEEP[f"no-{a}"]) for a in COMPONENTS]

    def masked_sum(stack, keep):
        return (keep[0] * stack[0] + keep[1] * stack[1]) + keep[2] * stack[2]

    def cos(a, b):
        na, nb = jnp.linalg.norm(a), jnp.linalg.norm(b)
        good = (na > 0) & (nb > 0)
        return jnp.where(good, jnp.sum(a * b) / jnp.where(good, na * nb, 1.0), jnp.nan)

    def rel_err(a, b):
        return jnp.linalg.norm(a - b) / jnp.maximum(jnp.linalg.norm(b), 1e-300)

    def run_chunk(carry, t0, lr, B, keep):
        def step(carry, t):
            W, eL, eR, bLe, bRe, prev, alive, code, stop, upd0, hyp0 = carry
            Wc = jnp.where(alive, W, W0)  # placeholder after a stop; those steps are discarded
            loss = model.excess(Wc)
            div = ~jnp.isfinite(loss) | (loss > cfg.max_loss_ratio * loss0)
            conv = loss < cfg.converged_loss_ratio * loss0
            G, Lc, Rc = model.components(Wc, B)
            bL, bR = model.batch_stats(Wc, B)
            first = t == 0
            eL_n = jnp.where(first, Lc, beta * eL + (1 - beta) * Lc)
            eR_n = jnp.where(first, Rc, beta * eR + (1 - beta) * Rc)
            bLe_n = jnp.where(first, bL, beta * bLe + (1 - beta) * bL)
            bRe_n = jnp.where(first, bR, beta * bRe + (1 - beta) * bR)
            Li, wL, okL = inv_sqrt(masked_sum(eL_n, keep))
            Ri, wR, okR = inv_sqrt(masked_sum(eR_n, keep))
            update = -lr * (Li @ G @ Ri)
            pd = okL & okR
            ok = alive & ~div & ~conv & pd
            new_code = jnp.where(~alive, code, jnp.where(div, 1, jnp.where(conv, 2, jnp.where(pd, 0, 3)))).astype(code.dtype)
            new_stop = jnp.where(alive & ~ok, t, stop).astype(stop.dtype)

            sL, sR = model.side_sharpness(Li, "L"), model.side_sharpness(Ri, "R")
            m = dict(loss=loss, dloss=model.excess(Wc + update) - loss, sharp=sL * sR, lr_sharp=lr * sL * sR,
                     sharp_L=sL, sharp_R=sR, grad_norm=jnp.linalg.norm(G), update_norm=jnp.linalg.norm(update),
                     W_norm=jnp.linalg.norm(Wc), update_cos=jnp.where(first, jnp.nan, cos(update, prev)),
                     L_eig_min=wL[0], L_eig_max=wL[-1], R_eig_min=wR[0], R_eig_max=wR[-1])
            for side, e in (("L", eL_n), ("R", eR_n)):
                tr = jnp.trace(e, axis1=1, axis2=2)
                for i, c in enumerate(COMPONENTS):
                    m[f"tr_{side}_{c}"] = tr[i]
                for i, c in enumerate(COMPONENTS):
                    m[f"frac_{side}_{c}"] = tr[i] / tr.sum()
            m |= dict(sum_err_L=rel_err(masked_sum(eL_n, ones), bLe_n), sum_err_R=rel_err(masked_sum(eR_n, ones), bRe_n),
                      inst_sum_err_L=rel_err(masked_sum(Lc, ones), bL), inst_sum_err_R=rel_err(masked_sum(Rc, ones), bR))
            upd0_n = jnp.where(first, update, upd0)
            hyp0_n = hyp0
            if diagnostics:  # reads the state only; nothing below enters the carry
                un, hyp_D = jnp.linalg.norm(update), []
                for a, ka in zip(COMPONENTS, abl_keep):
                    La, _, okLa = inv_sqrt(masked_sum(eL_n, ka))
                    Ra, _, okRa = inv_sqrt(masked_sum(eR_n, ka))
                    D = -lr * (La @ G @ Ra)
                    okA = okLa & okRa
                    nan = lambda x: jnp.where(okA, x, jnp.nan)
                    n, cs = jnp.linalg.norm(D), cos(D, update)
                    m |= {f"hyp_{a}_norm": nan(n), f"hyp_{a}_ratio": nan(jnp.where(un > 0, n / jnp.where(un > 0, un, 1.0), jnp.nan)),
                          f"hyp_{a}_cos": nan(cs), f"hyp_{a}_angle": nan(jnp.degrees(jnp.arccos(jnp.clip(cs, -1, 1)))),
                          f"hyp_{a}_dloss": nan(model.excess(Wc + D) - loss)}
                    hyp_D.append(nan(D))
                hyp0_n = jnp.where(first, jnp.stack(hyp_D), hyp0)
            sel = lambda new, old: jnp.where(ok, new, old)
            carry = (sel(Wc + update, W), sel(eL_n, eL), sel(eR_n, eR), sel(bLe_n, bLe), sel(bRe_n, bRe),
                     sel(update, prev), ok, new_code, new_stop, upd0_n, hyp0_n)
            return carry, dict(m=m)

        # Only scalars per step; matrices only at t = 0 (the update and the hypothetical D_a), kept in the carry.
        return jax.lax.scan(step, carry, t0 + jnp.arange(chunk, dtype=jnp.int64))

    n = W0.shape[0]
    z3, z = jnp.zeros((3, n, n)), jnp.zeros((n, n))
    init = (W0, z3, z3, z, z, z, jnp.array(True), jnp.array(0, jnp.int32), jnp.array(cfg.steps, jnp.int64),
            z, jnp.full((3, n, n), jnp.nan))
    return init, jax.jit(jax.vmap(run_chunk, in_axes=(0, None, 0, 0, 0)))


def fmt_s(sec):
    sec = int(round(sec))
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m{sec % 60:02d}s" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


def run_pass(sim, label, steps, chunk, lr, B, keep):
    """Run one pass in chunks with a progress/ETA line per chunk; returns (final, outs) on the host and seconds.
    Chunk k+1 is dispatched before waiting on chunk k (JAX async dispatch), so the GPU always has queued work."""
    init, chunk_fn = sim
    R = lr.shape[0]
    carry = jax.tree.map(lambda x: jnp.broadcast_to(x, (R,) + x.shape), init)
    n_chunks, started, t_first = steps // chunk, time.perf_counter(), None
    pending, host = [], []

    def collect(k):
        nonlocal t_first
        host.append(jax.device_get(pending[k]))  # waits for chunk k only
        pending[k] = None
        now, done = time.perf_counter() - started, (k + 1) * chunk
        if k == 0:
            t_first, eta = now, " (incl. compile)"
        else:
            eta = f", ETA {fmt_s((now - t_first) / (done - chunk) * (steps - done))}"
        print(f"  {label}: step {done}/{steps}, {fmt_s(now)} elapsed{eta}", flush=True)

    for k in range(n_chunks):
        carry, outs = chunk_fn(carry, jnp.asarray(k * chunk, jnp.int64), lr, B, keep)
        pending.append(outs)
        if k:
            collect(k - 1)
    collect(n_chunks - 1)
    final = jax.device_get(dict(code=carry[7], stop=carry[8], upd0=carry[9], hyp0=carry[10]))
    outs = jax.tree.map(lambda *xs: np.concatenate(xs, axis=1), *host)
    return final, outs, time.perf_counter() - started


def rel_err_np(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def run_status(final, outs, i):
    code, stop = int(final["code"][i]), int(final["stop"][i])
    st = dict(status=STATUS[code], step=stop, reason=None)
    if code in (1, 2):
        st["reason"] = f"excess loss {outs['m']['loss'][i, stop]:.6g} at W_{stop}"
    elif code == 3:
        st["reason"] = (f"statistic not positive definite at step {stop}: min eig L {outs['m']['L_eig_min'][i, stop]:.3e}, "
                        f"R {outs['m']['R_eig_min'][i, stop]:.3e}")
    return st


def write_metrics(path, outs, i, n_valid):
    keys = list(outs["m"])
    cols = [outs["m"][k][i, :n_valid].tolist() for k in keys]
    with open(path, "w") as f:
        for t in range(n_valid):
            f.write(json.dumps(dict(step=t, **{k: col[t] for k, col in zip(keys, cols)}), allow_nan=True) + "\n")


def main(cfg: SweepConfig):
    if ((cfg.batches and min(cfg.batches) < 1) or (not cfg.batches and min(cfg.batch_ratios) <= 0) or cfg.steps < 1 or not (0 <= cfg.beta < 1) or min(cfg.lr_ratios) <= 0
            or len(set(cfg.batches)) != len(cfg.batches) or len(set(cfg.lr_ratios)) != len(cfg.lr_ratios)
            or (cfg.lrs and (min(cfg.lrs) <= 0 or len(set(cfg.lrs)) != len(cfg.lrs)))):
        raise ValueError(f"invalid config {cfg}")
    model = cfg.problem.build()
    n = cfg.problem.n
    batches = cfg.batches or tuple(max(1, round(q * n * n)) for q in cfg.batch_ratios)
    if len(set(batches)) != len(batches):
        raise ValueError(f"duplicate batch sizes {batches}")
    absolute = bool(cfg.lrs)
    if absolute:
        cells = [(B, lr / model.eta_crit(B)) for B in batches for lr in cfg.lrs]
        lrs = np.array([lr for _ in batches for lr in cfg.lrs])
    else:
        cells = [(B, r) for B in batches for r in cfg.lr_ratios]
        lrs = np.array([r * model.eta_crit(B) for B, r in cells])
    Bs = np.array([float(B) for B, _ in cells])
    C = len(cells)
    print(f"N={n} batches={batches} (B/N^2 = {[round(B / n / n, 4) for B in batches]}) {'lrs=' + str(cfg.lrs) if absolute else 'lr_ratios=' + str(cfg.lr_ratios)} "
          f"cells={C} steps={cfg.steps} beta={cfg.beta} devices={jax.devices()}", flush=True)

    target = max(1, cfg.steps // max(1, cfg.progress_lines))
    chunk = max(d for d in range(1, target + 1) if cfg.steps % d == 0)
    if chunk < target / 4:  # steps has no divisor near the target (e.g. prime): one chunk, progress only at the end
        chunk = cfg.steps
    abl = [f"no-{a}" for a in COMPONENTS]
    keep_full = jnp.tile(jnp.array(KEEP["full"]), (C, 1))
    keep_abl = jnp.array([KEEP[v] for _ in cells for v in abl])
    print(f"pass 1/2: full variant + online diagnostics, {C} runs; pass 2/2: ablations, {3 * C} runs; "
          f"chunks of {chunk} steps", flush=True)
    fin_d, out_d, sec_d = run_pass(make_simulate(model, cfg, True, chunk), "pass 1/2", cfg.steps, chunk,
                                   jnp.asarray(lrs), jnp.asarray(Bs), keep_full)
    print(f"pass 1/2 done in {fmt_s(sec_d)}", flush=True)
    fin_a, out_a, sec_a = run_pass(make_simulate(model, cfg, False, chunk), "pass 2/2", cfg.steps, chunk,
                                   jnp.asarray(np.repeat(lrs, 3)), jnp.asarray(np.repeat(Bs, 3)), keep_abl)
    print(f"pass 2/2 done in {fmt_s(sec_a)}; writing outputs", flush=True)

    prov = provenance()
    root = Path(cfg.output_root)
    n_failed = 0
    for ci, (B, r) in enumerate(cells):
        run_id = f"B{B}-lr{lrs[ci]:g}-seed{cfg.problem.seed}" if absolute else f"B{B}-r{r:g}-seed{cfg.problem.seed}"
        run_dir = root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        for p in run_dir.glob("metrics_*.jsonl"):
            p.unlink()
        cfg_dict = yaml.safe_load(yaml.safe_dump(config_to_dict(cfg) | dict(run_id=run_id, batch=B, batch_over_N2=B / n / n,
                                                                             lr_ratio=float(r), lr=float(lrs[ci]),
                                                                             lr_mode="absolute" if absolute else "ratio")))
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg_dict))
        np.savez(run_dir / "problem.npz", **model.host)
        lr = float(lrs[ci])
        numerics = dict(lr=lr, eta_crit=model.eta_crit(B), kappa_star=model.kappa_star(B), lr_kappa_star=lr * model.kappa_star(B),
                        loss0=float(model.excess(model.W0)), eig0=model.eig0.tolist(), eig1=model.eig1.tolist(),
                        tr0=model.tr0, tr1=model.tr1, exponent=0.5, gradient="population", statistics="expected batch",
                        accumulation="ema", components=list(COMPONENTS), variants=VARIANTS)
        write_json(run_dir / "run_info.json", dict(run_id=run_id, config=cfg_dict, numerics=numerics, provenance=prov))

        # (final, outs, index) of each variant in this cell
        src = {"full": (fin_d, out_d, ci)} | {v: (fin_a, out_a, 3 * ci + k) for k, v in enumerate(abl)}
        statuses, max_sum_err = {}, 0.0
        for v, (fin, outs, i) in src.items():
            st = run_status(fin, outs, i)
            n_valid = st["step"]
            write_metrics(run_dir / f"metrics_{v}.jsonl", outs, i, n_valid)
            if n_valid:
                max_sum_err = max([max_sum_err] + [float(np.max(outs["m"][k][i, :n_valid]))
                                                   for k in ("sum_err_L", "sum_err_R", "inst_sum_err_L", "inst_sum_err_R")])
            statuses[v] = st | dict(final_loss=float(outs["m"]["loss"][i, n_valid - 1]) if n_valid else None,
                                    final_lr_sharp=float(outs["m"]["lr_sharp"][i, n_valid - 1]) if n_valid else None)

        hyp0 = {a: (rel_err_np(fin_d["hyp0"][ci, k], fin_a["upd0"][3 * ci + k])
                    if statuses["full"]["step"] > 0 and statuses[f"no-{a}"]["step"] > 0 else None)
                for k, a in enumerate(COMPONENTS)}
        checks = dict(max_component_sum_rel_err=max_sum_err, hyp_step0_vs_ablated_run_rel_err=hyp0,
                      hyp_step0_tol=HYP_TOL, component_sum_tol=SUM_TOL)
        checks["passed"] = bool(max_sum_err < SUM_TOL
                                and all(e is not None and e < HYP_TOL for e in hyp0.values()))
        n_failed += not checks["passed"]
        write_json(run_dir / "status.json", dict(status="completed" if checks["passed"] else "checks_failed",
                                                 variants=statuses, checks=checks,
                                                 seconds=dict(full_diag=sec_d, ablations=sec_a),
                                                 utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
        print(f"{run_id}: lr={lr:.4g} ({r:g} eta_crit) checks {'passed' if checks['passed'] else 'FAILED'}", flush=True)
        for v, st in statuses.items():
            print(f"  {v:12s} {st['status']} at step {st['step']}  final loss {st['final_loss']}  "
                  f"lr*sharp {st['final_lr_sharp']}", flush=True)
        if not checks["passed"]:
            print(f"  checks: {json.dumps(checks)}", flush=True)
    print(f"{C - n_failed}/{C} cells passed their checks; outputs in {root}", flush=True)
    if n_failed:
        sys.exit(f"{n_failed} cells failed their checks")


if __name__ == "__main__":
    main(tyro.cli(SweepConfig))
