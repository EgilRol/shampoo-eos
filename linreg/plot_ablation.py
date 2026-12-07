"""Figures for the linear-regression statistic-component ablation (linreg/run.py). PNGs and summary.csv go into
the repo's gitignored figures/<name>/ (cbs rule: figures live in the repo).

  plot_ablation.py --root <sweep output dir> --name <figure folder>
trajectories_B<B>.png  excess loss and lr * lambda_max(P_t H) of the four variants, one column per lr / eta_crit
shares_B<B>.png        EMA component shares tr(C_t) / tr(sum of the three) for each variant (rows); filled = left
                       statistic, dashed boundaries = right statistic; the removed component is still tracked
hypothetical_B<B>.png  online comparison during the full run: ||D_a|| / ||D||, angle(D_a, D), and the one-step
                       loss ratio R(W_t + D) / R(W_t) for every ablation a and for the full D (< 1: loss decreases)
summary_<window>.png   medians over a window of each run's own length (early = first 10% of its updates, late =
                       last 20%; runs stop early only at the underflow guard) against lr / eta_crit, one column per batch size
summary.csv            the window medians per cell, variant and window; checks.csv the per-cell checks
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401
import numpy as np
import pandas as pd
import yaml

from plot import GRID, SERIES, TEXT, TEXT2, ref_line  # repo style (sets rcParams)

REPO = Path(__file__).resolve().parents[1]
VARIANTS = ["full", "no-noise", "no-sampling", "no-mean"]
COMPS = ["noise", "sampling", "mean"]
VCOLOR = {"full": TEXT, "no-noise": SERIES[0], "no-sampling": SERIES[1], "no-mean": SERIES[2]}
ACOLOR = {"noise": SERIES[0], "sampling": SERIES[1], "mean": SERIES[2]}  # ablation a = variant no-<a>
SHARE_COLOR = {"noise": "#9cc3ef", "sampling": "#f7b48f", "mean": "#7fdcc9"}
WINDOWS = {"early": (0.0, 0.1), "late": (0.8, 1.0)}
LOSS_FLOOR = 1e-30  # axis floor only


def load_cell(d):
    info = json.loads((d / "run_info.json").read_text())
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    status = json.loads((d / "status.json").read_text())
    m = {v: pd.read_json(d / f"metrics_{v}.jsonl", lines=True) for v in VARIANTS if (d / f"metrics_{v}.jsonl").exists()}
    return dict(id=d.name, B=cfg["batch"], r=cfg["lr_ratio"], steps=cfg["steps"], lr=info["numerics"]["lr"],
                info=info, status=status, m=m)


def failed(c, v):
    return c["status"].get("variants", {}).get(v, {}).get("status") in ("diverged", "numerical_failure")


def converged(c, v):
    return c["status"].get("variants", {}).get(v, {}).get("status") == "converged"


def mark_end(ax, x, y, col):
    ax.plot(x.iloc[-1], y.iloc[-1], "x", color=col, ms=8, mew=2, zorder=5)


def grid(cells, nrows, row_h=2.3):
    rs = sorted({c["r"] for c in cells})
    fig, axes = plt.subplots(nrows, len(rs), figsize=(2.9 * len(rs), row_h * nrows), sharex=True, squeeze=False,
                             constrained_layout=True)
    return fig, axes, rs


def title_cols(axes, rs, cells):
    for j, r in enumerate(rs):
        c = next(c for c in cells if c["r"] == r)
        axes[0, j].set_title(rf"$\eta = {r:g}\,\eta_{{crit}}$ ({c['lr']:.3g})", color=TEXT, fontsize=9.5)


def variant_legend(fig, keys, colors, labels=None):
    handles = [plt.Line2D([], [], color=colors[k], lw=2) for k in keys]
    fig.legend(handles, labels or keys, loc="outside lower center", ncol=len(keys), fontsize=9)


def trajectories(cells, B, out):
    fig, axes, rs = grid(cells, 2)
    for j, r in enumerate(rs):
        c = next(c for c in cells if c["r"] == r)
        for v in VARIANTS:
            df = c["m"].get(v)
            if df is None or df.empty:
                continue
            for i, (y, lw) in enumerate(((df.loss.clip(lower=LOSS_FLOOR), 1.0), (df.lr_sharp, 0.8))):
                axes[i, j].plot(df.step, y, color=VCOLOR[v], lw=lw, alpha=0.9)
                if failed(c, v):
                    mark_end(axes[i, j], df.step, y, VCOLOR[v])
                elif converged(c, v):
                    axes[i, j].plot(df.step.iloc[-1], y.iloc[-1], "o", color=VCOLOR[v], ms=4, zorder=5)
        axes[0, j].set_yscale("log"); axes[1, j].set_yscale("log")
        axes[0, j].set_ylim(bottom=LOSS_FLOOR / 3)
        ref_line(axes[1, j], 2.0, "2")
        axes[1, j].set_xlabel("update t")
    axes[0, 0].set_ylabel(f"excess loss (axis floored at {LOSS_FLOOR:g})")
    axes[1, 0].set_ylabel(r"$\eta\,\lambda_{\max}(P_tH)$")
    title_cols(axes, rs, cells)
    variant_legend(fig, VARIANTS, VCOLOR)
    fig.suptitle(f"B = {B}: complete training trajectories of the four variants (same $W_0$; "
                 r"dot = stopped at the underflow guard $R<10^{-250}R(W_0)$; x = failed)", color=TEXT)
    fig.savefig(out, dpi=140); plt.close(fig)


def shares(cells, B, out):
    fig, axes, rs = grid(cells, len(VARIANTS), row_h=1.9)
    for j, r in enumerate(rs):
        c = next(c for c in cells if c["r"] == r)
        for i, v in enumerate(VARIANTS):
            ax, df = axes[i, j], c["m"].get(v)
            if df is None or df.empty:
                continue
            ax.stackplot(df.step, *[df[f"frac_L_{k}"] for k in COMPS], colors=[SHARE_COLOR[k] for k in COMPS], lw=0)
            cum = np.zeros(len(df))
            for k in COMPS[:-1]:
                cum = cum + df[f"frac_R_{k}"].to_numpy()
                ax.plot(df.step, cum, color=TEXT2, lw=0.7, ls="--")
            ax.set_ylim(0, 1); ax.set_xlim(df.step.min(), c["steps"])
            if failed(c, v):
                ax.axvline(df.step.iloc[-1], color=TEXT, lw=1.5)
            if j == 0:
                ax.set_ylabel(f"{v}\nshare of trace", fontsize=9)
        axes[-1, j].set_xlabel("update t")
    title_cols(axes, rs, cells)
    handles = [plt.Rectangle((0, 0), 1, 1, color=SHARE_COLOR[k]) for k in COMPS] + [plt.Line2D([], [], color=TEXT2, ls="--")]
    fig.legend(handles, [f"{k} (left)" for k in COMPS] + ["right-statistic boundaries"], loc="outside lower center", ncol=4, fontsize=9)
    fig.suptitle(f"B = {B}: EMA component shares of the statistics each variant tracks (removed component included)", color=TEXT)
    fig.savefig(out, dpi=140); plt.close(fig)


def hypothetical(cells, B, out):
    fig, axes, rs = grid(cells, 3)
    for j, r in enumerate(rs):
        c = next(c for c in cells if c["r"] == r)
        df = c["m"].get("full")
        if df is None or df.empty:
            continue
        for a in COMPS:
            axes[0, j].plot(df.step, df[f"hyp_{a}_ratio"], color=ACOLOR[a], lw=0.8)
            axes[1, j].plot(df.step, df[f"hyp_{a}_angle"], color=ACOLOR[a], lw=0.8)
            axes[2, j].plot(df.step, 1 + df[f"hyp_{a}_dloss"] / df.loss, color=ACOLOR[a], lw=0.8)
        axes[2, j].plot(df.step, 1 + df.dloss / df.loss, color=TEXT, lw=0.8)
        axes[0, j].set_yscale("log"); ref_line(axes[0, j], 1.0, "1")
        axes[1, j].set_ylim(0, 180); axes[1, j].set_yticks([0, 45, 90, 135, 180])
        axes[2, j].set_yscale("log"); ref_line(axes[2, j], 1.0, "1")
        axes[2, j].set_xlabel("update t")
    axes[0, 0].set_ylabel(r"$\|D_a\| / \|D\|$")
    axes[1, 0].set_ylabel(r"angle$(D_a, D)$ [deg]")
    axes[2, 0].set_ylabel(r"$R(W_t+D)\,/\,R(W_t)$")
    title_cols(axes, rs, cells)
    variant_legend(fig, ["full"] + COMPS, {"full": TEXT, **ACOLOR},
                   ["full update D (loss row)"] + [f"remove {a} (hypothetical $D_a$)" for a in COMPS])
    fig.suptitle(f"B = {B}: hypothetical ablated updates from the full run's $W_t$ and component histories", color=TEXT)
    fig.savefig(out, dpi=140); plt.close(fig)


def window_medians(cells):
    recs = []
    for c in cells:
        for w, (lo, hi) in WINDOWS.items():
            for v, df in c["m"].items():
                n = len(df)
                x = df.iloc[int(lo * n):max(int(hi * n), int(lo * n) + 1)]
                st = c["status"]["variants"][v]
                rec = dict(cell=c["id"], B=c["B"], lr_ratio=c["r"], lr=c["lr"], window=w, variant=v,
                           status=st["status"], end_step=st["step"], rows=len(x))
                if len(x):
                    rec |= dict(loss=x.loss.median(), lr_sharp=x.lr_sharp.median(),
                                **{f"frac_{s}_{k}": x[f"frac_{s}_{k}"].median() for s in "LR" for k in COMPS})
                    if v == "full":
                        for a in COMPS:
                            rec |= {f"hyp_{a}_{q}": x[f"hyp_{a}_{q}"].median() for q in ("ratio", "angle")}
                            rec[f"hyp_{a}_loss_ratio"] = (1 + x[f"hyp_{a}_dloss"] / x.loss).median()
                            rec[f"hyp_{a}_beats_full"] = float((x[f"hyp_{a}_dloss"] < x.dloss).mean())
                        rec["loss_ratio"] = (1 + x.dloss / x.loss).median()
                recs.append(rec)
    return pd.DataFrame(recs)


def summary(S, window, out):
    S = S[S.window == window]
    Bs = sorted(S.B.unique())
    rows = [("loss", "excess loss", "log"), ("lr_sharp", r"$\eta\,\lambda_{\max}(P_tH)$", "log"),
            ("shares", "full run: share of tr $L_t$", None), ("ratio", r"full run: $\|D_a\|/\|D\|$", "log"),
            ("angle", r"full run: angle$(D_a,D)$ [deg]", None), ("loss_ratio", "full run: one-step loss\nratio $R(W_t+D)/R(W_t)$", "log")]
    fig, axes = plt.subplots(len(rows), len(Bs), figsize=(3.6 * len(Bs), 2.2 * len(rows)), sharex=True, squeeze=False,
                             constrained_layout=True)
    for j, B in enumerate(Bs):
        sb = S[S.B == B].sort_values("lr_ratio")
        full = sb[sb.variant == "full"]
        for i, (key, label, scale) in enumerate(rows):
            ax = axes[i, j]
            if key in ("loss", "lr_sharp"):
                for v in VARIANTS:
                    x = sb[sb.variant == v]
                    y = x[key].clip(lower=LOSS_FLOOR) if key == "loss" else x[key]
                    ax.plot(x.lr_ratio, y, "o-", ms=3.5, color=VCOLOR[v], label=v)
                    bad = x.status.isin(["diverged", "numerical_failure"])
                    ax.plot(x.lr_ratio[bad], y[bad], "x", color=VCOLOR[v], ms=9, mew=2)
                if key == "lr_sharp":
                    ref_line(ax, 2.0, "2")
            elif key == "shares":
                for k in COMPS:
                    ax.plot(full.lr_ratio, full[f"frac_L_{k}"], "o-", ms=3.5, color=ACOLOR[k], label=k)
                ax.set_ylim(-0.03, 1.03)
            else:
                for a in COMPS:
                    col = f"hyp_{a}_{key}"
                    ax.plot(full.lr_ratio, full[col], "o-", ms=3.5, color=ACOLOR[a], label=f"remove {a}")
                if key == "loss_ratio":
                    ax.plot(full.lr_ratio, full.loss_ratio, "o-", ms=3.5, color=TEXT, label="full D")
                if key in ("ratio", "loss_ratio"):
                    ref_line(ax, 1.0, "1")
                if key == "angle":
                    ax.set_ylim(bottom=0)
            if scale:
                ax.set_yscale(scale)
            ax.set_xscale("log")
            ax.axvline(1.0, color=TEXT2, lw=1, ls=":")
            if j == 0:
                ax.set_ylabel(label)
        axes[0, j].set_title(f"B = {B}", color=TEXT)
        axes[-1, j].set_xlabel(r"$\eta/\eta_{crit}(B)$")
        axes[-1, j].set_xticks(sorted(sb.lr_ratio.unique()), [f"{r:g}" for r in sorted(sb.lr_ratio.unique())])
        axes[-1, j].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    for i in (0, 2, 5):
        axes[i, -1].legend(fontsize=7.5, loc="best")
    lo, hi = WINDOWS[window]
    fig.suptitle(f"Medians over the {window} window ({lo:.0%}-{hi:.0%} of each run's updates; runs stop at the underflow "
                 r"guard $R<10^{-250}R(W_0)$); dotted: $\eta_{crit}$", color=TEXT)
    fig.savefig(out, dpi=140); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--name", required=True, help="figure folder under figures/")
    args = ap.parse_args()
    cells = [load_cell(d) for d in sorted(args.root.iterdir()) if (d / "status.json").exists()
             and json.loads((d / "status.json").read_text()).get("status") == "completed"]
    if not cells:
        sys.exit(f"no completed cells under {args.root}")
    out = REPO / "figures" / args.name
    out.mkdir(parents=True, exist_ok=True)
    for B in sorted({c["B"] for c in cells}):
        cb = [c for c in cells if c["B"] == B]
        trajectories(cb, B, out / f"trajectories_B{B}.png")
        shares(cb, B, out / f"shares_B{B}.png")
        hypothetical(cb, B, out / f"hypothetical_B{B}.png")
    S = window_medians(cells)
    S.to_csv(out / "summary.csv", index=False)
    for w in WINDOWS:
        summary(S, w, out / f"summary_{w}.png")
    checks = pd.DataFrame([dict(cell=c["id"], **{k: (json.dumps(v) if isinstance(v, dict) else v)
                                                 for k, v in c["status"]["checks"].items()}) for c in cells])
    checks.to_csv(out / "checks.csv", index=False)
    print(f"{len(cells)} cells; checks passed in {int(checks.passed.sum())}/{len(checks)}; "
          f"max component-sum rel err {checks.max_component_sum_rel_err.max():.2e}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
