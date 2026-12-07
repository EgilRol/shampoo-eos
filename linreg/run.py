"""Statistic-component ablation of population-gradient Shampoo on the linear-regression model (one grid cell).

One cell = one (batch size B, learning rate). It runs four optimizer variants from the same W_0:
  full          L_t = EMA(noise) + EMA(sampling) + EMA(mean), R_t likewise
  no-noise      the label-noise component removed from both L_t and R_t
  no-sampling   the finite-batch sampling component removed from both sides
  no-mean       the infinite-batch component removed from both sides
Every variant uses the population gradient Gbar = S1 W S0 and the update
  W_{t+1} = W_t - lr L_t^{-1/2} Gbar(W_t) R_t^{-1/2}   (exponent 1/2 on both sides, no ridge),
with each component C in {noise, sampling, mean} accumulated separately as
  C^L_0 = C^L(W_0),  C^L_t = beta C^L_{t-1} + (1 - beta) C^L(W_t)   (statistics initialized from W_0).
The learning rate is lr_ratio * eta_crit(B), eta_crit from the tex (noise-only equilibrium threshold).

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
and the actual one-step change R(W_t + D_a) - R(W_t). The full trajectory always advances with D; the
diagnostics only read the state. Checked every cell: the full variant is run a second time without
diagnostics and must agree bit for bit; at t = 0 each D_a must equal the corresponding ablated run's first
update (same W_0 and history).

Outputs in <output_root>/<run_id>/ (default run id B<B>-r<lr_ratio>-seed<seed>): config.yaml, run_info.json
(problem numerics, eta_crit, kappa_*, lr, provenance), problem.npz (S0, S1, W_0), metrics_<variant>.jsonl,
status.json (per-variant completed / diverged / numerical_failure with step and reason, and the checks).
A variant diverges when R(W_t) is non-finite or exceeds max_loss_ratio * R(W_0); it stops as converged when
R(W_t) < converged_loss_ratio * R(W_0) (default 1e-250: an underflow guard just above the point where W
becomes exactly 0 in float64 and the noise-free statistics singular; not a convergence criterion); it fails numerically when a statistic it inverts
is not positive definite. Rerunning a cell overwrites it.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import blas_threads  # noqa: F401  (before numpy)

import json
import os
import platform
import subprocess
import time
from dataclasses import dataclass, is_dataclass

import numpy as np
import tyro
import yaml

from problem import COMPONENTS, Problem, inv_sqrt

REPO = Path(__file__).resolve().parents[1]
VARIANTS = {"full": None, "no-noise": "noise", "no-sampling": "sampling", "no-mean": "mean"}


@dataclass
class AblationConfig:
    batch: int = 32  # B in the expected statistics (the parameter update always uses the population gradient)
    lr_ratio: float = 0.5  # lr / eta_crit(B)
    beta: float = 0.99  # EMA parameter
    steps: int = 2000
    problem: Problem = Problem()
    max_loss_ratio: float = 1e6  # divergence: R(W_t) > max_loss_ratio * R(W_0)
    # Underflow guard, stop as converged: R(W_t) < converged_loss_ratio * R(W_0). Keep it tiny: above-threshold runs
    # pass through R ~ 1e-34 R(W_0) before the unstable mode regrows into the edge-of-stability oscillation.
    converged_loss_ratio: float = 1e-250
    output_root: str = "/n/netscratch/kempner_sham_lab/Everyone/erolstad/shampoo_eos/linreg_ablation/grid"
    run_id: str | None = None


def config_to_dict(obj):
    if is_dataclass(obj):
        return {"class": type(obj).__name__, **{f: config_to_dict(getattr(obj, f)) for f in obj.__dataclass_fields__}}
    return obj


def provenance():
    def git(*args):
        try:
            r = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, timeout=30)
            return r.stdout.strip() if r.returncode == 0 else None
        except Exception:
            return None
    env = {k: os.environ.get(v) for k, v in dict(slurm_job_id="SLURM_JOB_ID", slurm_array_job_id="SLURM_ARRAY_JOB_ID",
                                                 slurm_array_task_id="SLURM_ARRAY_TASK_ID",
                                                 slurm_submit_dir="SLURM_SUBMIT_DIR").items()}
    return dict(git_commit=git("rev-parse", "HEAD"), git_dirty=bool(git("status", "--porcelain")),
                hostname=platform.node(), python=sys.version.split()[0], numpy=np.__version__, argv=sys.argv,
                utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **env)


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def rel_err(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.sum(a * b) / (na * nb)) if na > 0 and nb > 0 else float("nan")


def stat_sum(ema, removed):
    """Statistic used by a variant: kept components summed in the fixed COMPONENTS order (so the hypothetical
    update for an ablation and that ablation's own run add identical terms in identical order)."""
    out = None
    for c in COMPONENTS:
        if c != removed:
            out = ema[c].copy() if out is None else out + ema[c]
    return out


def hypothetical(model, W, G, emaL, emaR, lr, full_update):
    """Updates each ablation would take from W with the given component histories. Reads only."""
    row, updates = {}, {}
    full_norm = np.linalg.norm(full_update)
    loss = model.excess(W)
    for a in COMPONENTS:
        Li, _ = inv_sqrt(stat_sum(emaL, a))
        Ri, _ = inv_sqrt(stat_sum(emaR, a))
        if Li is None or Ri is None:
            row |= {f"hyp_{a}_{k}": float("nan") for k in ("norm", "ratio", "cos", "angle", "dloss")}
            continue
        D = -lr * (Li @ G @ Ri)
        n, cs = float(np.linalg.norm(D)), cosine(D, full_update)
        row |= {f"hyp_{a}_norm": n, f"hyp_{a}_ratio": n / full_norm if full_norm > 0 else float("nan"),
                f"hyp_{a}_cos": cs, f"hyp_{a}_angle": float(np.degrees(np.arccos(np.clip(cs, -1, 1)))),
                f"hyp_{a}_dloss": model.excess(W + D) - loss}
        updates[a] = D
    return row, updates


def run_variant(model, cfg, lr, removed, diagnostics):
    """Train one variant. Returns (rows, status dict, W trajectory (steps+1, N, N), first: dict with the update
    at t = 0 and, with diagnostics, the hypothetical updates at t = 0)."""
    B, beta = cfg.batch, cfg.beta
    W = model.W0.copy()
    loss0 = model.excess(W)
    traj, rows = [W.copy()], []
    emaL = emaR = dirL = dirR = None
    prev, first = None, {}
    status = dict(status="completed", step=cfg.steps, reason=None)
    for t in range(cfg.steps):
        loss = model.excess(W)
        if not np.isfinite(loss) or loss > cfg.max_loss_ratio * loss0:
            status = dict(status="diverged", step=t, reason=f"excess loss {loss:.6g} at W_{t}")
            break
        if loss < cfg.converged_loss_ratio * loss0:
            status = dict(status="converged", step=t, reason=f"excess loss {loss:.6g} at W_{t}")
            break
        G, Lc, Rc = model.components(W, B)
        dL, dR = model.batch_stats(W, B)
        if t == 0:
            emaL, emaR, dirL, dirR = {c: Lc[c].copy() for c in COMPONENTS}, {c: Rc[c].copy() for c in COMPONENTS}, dL, dR
        else:
            emaL = {c: beta * emaL[c] + (1 - beta) * Lc[c] for c in COMPONENTS}
            emaR = {c: beta * emaR[c] + (1 - beta) * Rc[c] for c in COMPONENTS}
            dirL, dirR = beta * dirL + (1 - beta) * dL, beta * dirR + (1 - beta) * dR
        Lu, Ru = stat_sum(emaL, removed), stat_sum(emaR, removed)
        Li, wL = inv_sqrt(Lu)
        Ri, wR = inv_sqrt(Ru)
        if Li is None or Ri is None:
            status = dict(status="numerical_failure", step=t,
                          reason=f"statistic not positive definite at step {t}: min eig L {wL[0]:.3e}, R {wR[0]:.3e}")
            break
        update = -lr * (Li @ G @ Ri)
        sL, sR = model.side_sharpness(Li, "L"), model.side_sharpness(Ri, "R")
        unorm = float(np.linalg.norm(update))
        row = dict(step=t, loss=loss, dloss=model.excess(W + update) - loss, sharp=sL * sR, lr_sharp=lr * sL * sR,
                   sharp_L=sL, sharp_R=sR, grad_norm=float(np.linalg.norm(G)), update_norm=unorm,
                   W_norm=float(np.linalg.norm(W)), update_cos=cosine(update, prev) if prev is not None else float("nan"),
                   L_eig_min=float(wL[0]), L_eig_max=float(wL[-1]), R_eig_min=float(wR[0]), R_eig_max=float(wR[-1]))
        for side, ema in (("L", emaL), ("R", emaR)):
            tr = {c: float(np.trace(ema[c])) for c in COMPONENTS}
            total = sum(tr.values())
            row |= {f"tr_{side}_{c}": tr[c] for c in COMPONENTS} | {f"frac_{side}_{c}": tr[c] / total for c in COMPONENTS}
        row |= dict(sum_err_L=rel_err(stat_sum(emaL, None), dirL), sum_err_R=rel_err(stat_sum(emaR, None), dirR),
                    inst_sum_err_L=rel_err(stat_sum(Lc, None), dL), inst_sum_err_R=rel_err(stat_sum(Rc, None), dR))
        if diagnostics:
            hyp, upd = hypothetical(model, W, G, emaL, emaR, lr, update)
            row |= hyp
            if t == 0:
                first["hyp"] = upd
        rows.append(row)
        if t == 0:
            first["update"] = update
        prev = update
        W = W + update
        traj.append(W.copy())
    return rows, status, np.array(traj), first


def main(cfg: AblationConfig):
    if cfg.batch < 1 or cfg.steps < 1 or not (0 <= cfg.beta < 1) or cfg.lr_ratio <= 0:
        raise ValueError(f"invalid config {cfg}")
    model = cfg.problem.build()
    eta_crit = model.eta_crit(cfg.batch)
    lr = cfg.lr_ratio * eta_crit
    run_id = cfg.run_id or f"B{cfg.batch}-r{cfg.lr_ratio:g}-seed{cfg.problem.seed}"
    run_dir = Path(cfg.output_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    for p in run_dir.glob("metrics_*.jsonl"):
        p.unlink()
    cfg_dict = yaml.safe_load(yaml.safe_dump(config_to_dict(cfg) | {"run_id": run_id}))
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg_dict))
    np.savez(run_dir / "problem.npz", S0=model.S0, S1=model.S1, W0=model.W0, eig0=model.eig0, eig1=model.eig1)
    numerics = dict(lr=lr, eta_crit=eta_crit, kappa_star=model.kappa_star(cfg.batch), lr_kappa_star=lr * model.kappa_star(cfg.batch),
                    loss0=model.excess(model.W0), eig0=model.eig0.tolist(), eig1=model.eig1.tolist(),
                    tr0=model.tr0, tr1=model.tr1, exponent=0.5, gradient="population", statistics="expected batch",
                    accumulation="ema", components=list(COMPONENTS), variants=VARIANTS)
    write_json(run_dir / "run_info.json", dict(run_id=run_id, config=cfg_dict, numerics=numerics, provenance=provenance()))
    write_json(run_dir / "status.json", dict(status="running"))
    print(f"run={run_id} B={cfg.batch} lr={lr:.6g} (= {cfg.lr_ratio:g} eta_crit, eta_crit={eta_crit:.6g}) "
          f"steps={cfg.steps} beta={cfg.beta}", flush=True)

    statuses, firsts, max_sum_err, trajs = {}, {}, 0.0, {}
    for name, removed in VARIANTS.items():
        started = time.perf_counter()
        rows, status, traj, first = run_variant(model, cfg, lr, removed, diagnostics=(removed is None))
        with open(run_dir / f"metrics_{name}.jsonl", "w") as f:
            f.writelines(json.dumps(r, allow_nan=True) + "\n" for r in rows)
        max_sum_err = max([max_sum_err] + [r[k] for r in rows for k in ("sum_err_L", "sum_err_R", "inst_sum_err_L", "inst_sum_err_R")])
        statuses[name] = status | dict(seconds=time.perf_counter() - started,
                                       final_loss=rows[-1]["loss"] if rows else None)
        trajs[name] = traj
        if removed is None:
            firsts["hyp"] = first.get("hyp", {})
        elif "update" in first:
            firsts[removed] = first["update"]
        print(f"  {name:12s} {status['status']} at step {status['step']}  final loss "
              f"{statuses[name]['final_loss']:.4g}  lr*sharp {rows[-1]['lr_sharp'] if rows else float('nan'):.4g}  "
              f"({statuses[name]['seconds']:.1f}s)", flush=True)

    # Checks: the diagnostics leave the full trajectory untouched; D_a at t=0 equals the ablated run's first update.
    rows_nodiag, status_nodiag, traj_nodiag, _ = run_variant(model, cfg, lr, None, diagnostics=False)
    rows_diag = [json.loads(l) for l in (run_dir / "metrics_full.jsonl").read_text().splitlines()]
    strip = lambda r: {k: v for k, v in r.items() if not k.startswith("hyp_")}
    same_rows = json.dumps([strip(r) for r in rows_diag], allow_nan=True) == json.dumps(rows_nodiag, allow_nan=True)
    checks = dict(
        diagnostics_trajectory_bitwise_equal=bool(trajs["full"].shape == traj_nodiag.shape and np.array_equal(trajs["full"], traj_nodiag)),
        diagnostics_metrics_equal=same_rows,
        diagnostics_status_equal=status_nodiag == {k: statuses["full"][k] for k in ("status", "step", "reason")},
        max_component_sum_rel_err=max_sum_err,
        hyp_step0_vs_ablated_run_rel_err={a: rel_err(firsts["hyp"][a], firsts[a]) if a in firsts and a in firsts["hyp"] else None
                                          for a in COMPONENTS})
    checks["passed"] = bool(checks["diagnostics_trajectory_bitwise_equal"] and same_rows and checks["diagnostics_status_equal"]
                            and max_sum_err < 1e-10
                            and all(v is not None and v == 0.0 for v in checks["hyp_step0_vs_ablated_run_rel_err"].values()))
    write_json(run_dir / "status.json", dict(status="completed" if checks["passed"] else "checks_failed",
                                             variants=statuses, checks=checks,
                                             utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    print(f"  checks: {json.dumps(checks)}", flush=True)
    if not checks["passed"]:
        sys.exit(f"{run_id}: checks failed")


if __name__ == "__main__":
    main(tyro.cli(AblationConfig))
