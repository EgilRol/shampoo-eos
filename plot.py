"""Figures for Shampoo edge-of-stability runs. Writes PNGs into the repo's gitignored figures/<name>/.

  plot.py --root <runs dir> --name <figure folder> [--runs <run_id> ...]
sweep.png: one column per optimizer, learning rates as lines (light -> dark = small -> large):
  training loss, preconditioned sharpness lr * lambda_max(S_t) against the frozen-preconditioner reference 2, and
  raw sharpness lr * lambda_max(H_t) (reference 2 for GD, where S_t = H_t). A cross marks a run that diverged.
<run_id>.png: per-run detail (losses, accuracies, top-k lr*lambda(S) and lambda(H), norms, update
  cosine, per-layer ||P_t||_op, solver residuals).
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e", "#0b2f61"]  # sequential blue, light -> dark
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
METHOD_ORDER = ["gd", "shampoo-instantaneous", "shampoo-accumulated", "shampoo-ema0.9", "shampoo-ema0.95", "shampoo-ema0.99"]
plt.rcParams.update({"axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                     "legend.frameon": False, "lines.linewidth": 1.5})


def read_jsonl(path):
    return pd.DataFrame([json.loads(l) for l in path.read_text().splitlines() if l]) if path.exists() else pd.DataFrame()


def load(run_dir):
    info = json.loads((run_dir / "run_info.json").read_text())
    status = json.loads((run_dir / "status.json").read_text()) if (run_dir / "status.json").exists() else {}
    method = info["numerics"]["optimizer"]
    if info["numerics"].get("frozen"):  # one column per frozen source and step
        fr = info["numerics"]["frozen"]
        method = f"frozen P from\n{fr['source_run_id']} t={fr['source_step']}"
    return dict(dir=run_dir, id=run_dir.name, info=info, status=status, lr=info["numerics"]["lr"],
                method=method, m=read_jsonl(run_dir / "metrics.jsonl"),
                c=read_jsonl(run_dir / "curvature.jsonl"))


def ref_line(ax, y, label):
    ax.axhline(y, color=TEXT2, lw=1, ls="--", zorder=1)
    ax.annotate(label, (0, y), xycoords=("axes fraction", "data"), xytext=(3, 3), textcoords="offset points",
                ha="left", va="bottom", color=TEXT2, fontsize=8)


def method_title(method):
    if method == "gd":
        return "Gradient descent"
    if method.startswith("shampoo-ema"):
        return rf"Shampoo, $\beta={method.removeprefix('shampoo-ema')}$"
    return method


def sweep_figure(runs, out):
    methods = [m for m in METHOD_ORDER if any(r["method"] == m for r in runs)]
    methods += sorted({r["method"] for r in runs} - set(methods))
    rows = [("Training loss", lambda r: (r["m"].step, r["m"].loss)),
            ("preconditioned sharpness", lambda r: (r["c"].step, r["c"].lr_lambda_S)),
            ("raw sharpness", lambda r: (r["c"].step, r["lr"] * r["c"].H_eigs.str[0]) if "H_eigs" in r["c"] else None)]
    fig, axes = plt.subplots(len(rows), len(methods), figsize=(3.4 * len(methods), 2.5 * len(rows)),
                             sharex=True, squeeze=False, constrained_layout=True)
    for j, method in enumerate(methods):
        group = sorted((r for r in runs if r["method"] == method), key=lambda r: r["lr"])
        colors = BLUES[-len(group):] if len(group) <= len(BLUES) else plt.cm.Blues(np.linspace(0.35, 1, len(group)))
        axes[0, j].set_title(method_title(method), color=TEXT, fontsize=10, pad=34)
        for i, (label, get) in enumerate(rows):
            ax = axes[i, j]
            for r, col in zip(group, colors):
                if r["m"].empty or (get(r) is None):
                    continue
                x, yv = get(r)
                ax.plot(x, yv, color=col, label=rf"$\eta$={r['lr']:g}")
                if r["status"].get("status") in ("diverged", "numerical_failure"):
                    ax.plot(x.iloc[-1], yv.iloc[-1], "x", color=col, ms=8, mew=2)
            ax.set_yscale("log")
            if i == 1:
                ref_line(ax, 2.0, "2")
            if i == 2 and method.startswith("gd"):  # lr * lambda_max(H) = 2: GD stability threshold
                ax.axhline(2.0, color=TEXT2, lw=1, ls=":")
            if j == 0:
                ax.set_ylabel(label)
            if i == len(rows) - 1:
                ax.set_xlabel("update t")
        axes[0, j].legend(fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2,
                          handlelength=1.2, columnspacing=0.8, borderaxespad=0.2)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def run_figure(r, out):
    m, c = r["m"], r["c"]
    fig, axes = plt.subplots(3, 3, figsize=(12, 8.5), constrained_layout=True)
    ax = axes[0, 0]
    ax.plot(m.step, m.loss, color=SERIES[0], label="train")
    if not c.empty:
        ax.plot(c.step, c.test_loss, "o-", ms=3, color=SERIES[1], label="held-out")
    ax.set_yscale("log"); ax.set_title("Loss"); ax.legend()
    ax = axes[0, 1]
    if not c.empty:
        ax.plot(c.step, c.train_acc, "o-", ms=3, color=SERIES[0], label="train")
        ax.plot(c.step, c.test_acc, "o-", ms=3, color=SERIES[1], label="held-out")
    ax.set_title("Accuracy"); ax.legend()
    for ax, key, title, scale in ((axes[0, 2], "S_eigs", r"$\eta\,\lambda_i(S_t)$, top-k", r["lr"]),
                                  (axes[1, 0], "H_eigs", r"raw $\lambda_i(H_t)$, top-k", 1.0)):
        if key in c:
            E = np.array(c[key].tolist()) * scale
            for i in range(E.shape[1])[::-1]:
                ax.plot(c.step, E[:, i], "o-", ms=3 if i == 0 else 2, lw=1.8 if i == 0 else 0.8,
                        color=BLUES[min(len(BLUES) - 1, len(BLUES) - 1 - i)], label=f"i={i + 1}")
            if key == "S_eigs":
                ref_line(ax, 2.0, "2")
            elif r["method"].startswith("gd"):
                ref_line(ax, 2 / r["lr"], r"$2/\eta$")
            ax.set_yscale("log"); ax.legend(fontsize=7, ncol=2)
        ax.set_title(title)
    ax = axes[1, 1]
    ax.plot(m.step, m.grad_norm, color=SERIES[0], label=r"$\|\nabla L\|$")
    ax.plot(m.step, m.update_norm, color=SERIES[1], label=r"$\|w_{t+1}-w_t\|$")
    ax.plot(m.step, m.param_norm, color=SERIES[2], label=r"$\|w_t\|$")
    ax.set_yscale("log"); ax.set_title("Norms"); ax.legend(fontsize=8)
    ax = axes[1, 2]
    ax.plot(m.step, m.update_cos, color=SERIES[0], lw=0.8)
    ax.axhline(0, color=TEXT2, lw=1); ax.set_ylim(-1.05, 1.05); ax.set_title("cos(consecutive updates)")
    ax = axes[2, 0]
    P = np.array(m.P_opnorm_layers.tolist())
    for i in range(P.shape[1]):
        ax.plot(m.step, P[:, i], color=SERIES[i % len(SERIES)], lw=1, label=f"layer {i + 1}")
    ax.set_yscale("log"); ax.set_title(r"$\|P_t\|_{op}$ per layer"); ax.legend(fontsize=7, ncol=2)
    ax = axes[2, 1]
    if "L_trace_layers" in m:  # tr(G G^T) = tr(G^T G), so tr L_t = tr R_t for every variant
        T = np.array(m["L_trace_layers"].tolist())
        for i in range(T.shape[1]):
            ax.plot(m.step, T[:, i], color=SERIES[i % len(SERIES)], lw=1, label=f"layer {i + 1}")
        ax.set_yscale("log"); ax.set_title(r"tr $L_t$ = tr $R_t$ per layer"); ax.legend(fontsize=7, ncol=2)
    ax = axes[2, 2]
    for j, key in enumerate(("S_solver", "H_solver")):
        if key in c:
            res = [max(d["rel_residual"]) for d in c[key]]
            ax.plot(c.step, res, "o-", ms=3, color=SERIES[j], label=key[0])
    ax.set_yscale("log"); ax.set_title("max relative residual, top-k"); ax.legend()
    for ax in axes.flat:
        ax.set_xlabel("update t")
    st = r["status"]
    fig.suptitle(f"{r['id']}   status: {st.get('status', '?')} at step {st.get('step', '?')}", color=TEXT)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--name", required=True, help="figure folder under figures/")
    ap.add_argument("--runs", nargs="*", help="run ids (default: every run under --root)")
    ap.add_argument("--no-detail", action="store_true", help="skip per-run figures")
    args = ap.parse_args()
    dirs = [args.root / r for r in args.runs] if args.runs else sorted(
        p for p in args.root.iterdir() if (p / "run_info.json").exists())
    runs = [load(d) for d in dirs]
    out = REPO / "figures" / args.name
    out.mkdir(parents=True, exist_ok=True)
    sweep_figure(runs, out / "sweep.png")
    if not args.no_detail:
        for r in runs:
            if not r["m"].empty:
                run_figure(r, out / f"{r['id']}.png")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
