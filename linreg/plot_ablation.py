"""Figures for the linear-regression statistic-component ablation (linreg/run.py). PNGs and CSVs go into the repo's
gitignored figures/<name>/ (cbs rule: figures live in the repo); old PNG/CSV files there are replaced.

  plot_ablation.py --root <sweep output dir> --name <figure folder> [--cols <values> ...]

Every "over training" figure has the same layout: rows = batch size B, columns = lr / eta_crit(B) (or the absolute lr
for a sweep run with --lrs). --cols restricts those figures to some columns (the summaries always use every cell).
  1_loss.png              excess loss of the four variants
  2_sharpness.png         lr * lambda_max(P_t H) of the four variants (linear axis, clipped at 4), reference 2
  3_shares.png            full optimizer: share of each EMA component in tr L_t over the first 2000 updates (tr R_t
                          has identical shares: every component's trace is the same expectation of ||G||_F^2)
  4_hyp_norm_ratio.png    online, during the full run: ||D_a|| / ||D|| for each ablation a
  5_hyp_angle.png         angle between D_a and the full update D
  6_hyp_loss_ratio.png    one-step loss ratio R(W_t + D_a) / R(W_t) (and the full D); < 1 means the step lowers the loss
Summaries against lr / eta_crit (one column per B, medians over a window of each run's own updates):
  7_summary_training.png              late window: excess loss, lr * sharpness, full-run component shares
  8_summary_hypothetical_late.png     late window (last 20%): norm ratio, angle, loss ratio of D_a
  9_summary_hypothetical_early.png    early window (first 10%), same panels
  10_final_loss_full.png              full optimizer: excess loss at its last update against lr / eta_crit, one line
                                      per B; bar = min-max over the last 10% of updates; values < 1e-30 drawn as 0.
                                      For an absolute-lr sweep: against B, one colour per lr, full (solid) and
                                      no-noise (dashed), dotted line where lr = eta_crit(B)
  11_loss_sharpness_B256.png          write-up figure: full optimizer at B = 256, lr = 0.9 and 1.1 eta_crit, excess loss
                                      (top) and lr * sharpness (bottom) over the first 2500 updates
Details: shares_variants_B<B>.png (shares tracked by every variant, rows = variant); summary.csv; checks.csv.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.ticker import LogLocator, NullFormatter

from plot import BLUES, SERIES, TEXT, TEXT2  # repo style (sets rcParams)

plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 10})
REPO = Path(__file__).resolve().parents[1]
VARIANTS = ["full", "no-noise", "no-sampling", "no-mean"]
COMPS = ["noise", "sampling", "mean"]
VCOLOR = {"full": TEXT, "no-noise": SERIES[0], "no-sampling": SERIES[1], "no-mean": SERIES[2]}
ACOLOR = {"noise": SERIES[0], "sampling": SERIES[1], "mean": SERIES[2]}  # ablation a <-> variant no-<a>
SHARE_COLOR = {"noise": "#9cc3ef", "sampling": "#f7b48f", "mean": "#7fdcc9"}
SHARE_FILL = {"noise": "#5b9de6", "sampling": "#f6955e", "mean": "#3cc9a9"}  # 3_shares.png (write-up figure)
SHARES_XMAX = 2000  # 3_shares.png shows the first 2000 updates (the shares have settled by then)
WINDOWS = {"early": (0.0, 0.1), "late": (0.8, 1.0)}
LOSS_FLOOR = 1e-12  # display floor for the loss: below it a run has effectively converged
RATIO_CLIP = (0.3, 1e3)  # norm-ratio axis; removing noise sends the ratio -> infinity as W -> 0 (marked off scale)
LOSS_RATIO_CLIP = (1e-2, 1e4)  # one-step loss-ratio axis, same reason


# ------------------------------------------------------------------ data
def load_cell(d):
    info = json.loads((d / "run_info.json").read_text())
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    status = json.loads((d / "status.json").read_text())
    m = {v: pd.read_json(d / f"metrics_{v}.jsonl", lines=True) for v in VARIANTS if (d / f"metrics_{v}.jsonl").exists()}
    absolute = cfg.get("lr_mode") == "absolute"
    lr = info["numerics"]["lr"]
    return dict(id=d.name, B=cfg["batch"], r=cfg["lr_ratio"], lr=lr, absolute=absolute, col=lr if absolute else cfg["lr_ratio"],
                eta_crit=info["numerics"]["eta_crit"], status=status, m=m)


def fmt_B(B):
    k = int(B).bit_length() - 1
    return rf"$2^{{{k}}}$" if B >= 100_000 and B == 1 << k else f"{B}"


def loss_top(cells, variants=VARIANTS):
    """Upper axis limit for losses: 30, or 3x the largest logged loss (e.g. B -> infinity runs exceed R(W_0))."""
    m = max((float(df.loss.max()) for c in cells for v, df in c["m"].items() if v in variants and len(df)), default=10.0)
    return max(30.0, 3 * m)


def col_title(c):
    return rf"$\eta = {c['lr']:g}$" if c["absolute"] else rf"$\eta = {c['r']:g}\,\eta_{{\mathrm{{crit}}}}$"


def vstatus(c, v):
    return c["status"].get("variants", {}).get(v, {}).get("status")


def window_medians(cells):
    recs = []
    for c in cells:
        for w, (lo, hi) in WINDOWS.items():
            for v, df in c["m"].items():
                n = len(df)
                x = df.iloc[int(lo * n):max(int(hi * n), int(lo * n) + 1)]
                rec = dict(cell=c["id"], B=c["B"], lr_ratio=c["r"], lr=c["lr"], col=c["col"], absolute=c["absolute"],
                           window=w, variant=v,
                           status=vstatus(c, v), rows=len(x))
                if len(x):
                    rec |= dict(loss=x.loss.median(), lr_sharp=x.lr_sharp.median(),
                                **{f"frac_{k}": x[f"frac_L_{k}"].median() for k in COMPS})
                    if v == "full":
                        for a in COMPS:
                            rec |= {f"hyp_{a}_{q}": x[f"hyp_{a}_{q}"].median() for q in ("ratio", "angle")}
                            rec[f"hyp_{a}_loss_ratio"] = (1 + x[f"hyp_{a}_dloss"] / x.loss).median()
                        rec["loss_ratio"] = (1 + x.dloss / x.loss).median()
                recs.append(rec)
    return pd.DataFrame(recs)


# ------------------------------------------------------------------ helpers
def decade_ticks(ax):
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=12))
    ax.yaxis.set_minor_formatter(NullFormatter())


def ref(ax, y, label=None):
    ax.axhline(y, color=TEXT2, lw=1, ls="--", zorder=1)
    if label:
        ax.annotate(label, (0, y), xycoords=("axes fraction", "data"), xytext=(3, 3), textcoords="offset points",
                    ha="left", va="bottom", color=TEXT2, fontsize=9)


def legend(fig, keys, colors, labels=None, ncol=None):
    handles = [plt.Line2D([], [], color=colors[k], lw=2.5) for k in keys]
    fig.legend(handles, labels or keys, loc="outside lower center", ncol=ncol or len(keys), frameon=False)


def training_grid(cells, title, draw, ylabel, fname, out, yscale=None, ylim=None, refline=None, legend_args=None):
    """Rows = B, columns = lr / eta_crit (or absolute lr); draw(ax, cell) plots one panel."""
    Bs, rs = sorted({c["B"] for c in cells}), sorted({c["col"] for c in cells})
    fig, axes = plt.subplots(len(Bs), len(rs), figsize=(2.75 * len(rs), 2.3 * len(Bs) + 0.9), sharex=True,
                             sharey=True, squeeze=False, layout="constrained")
    for i, B in enumerate(Bs):
        for j, r in enumerate(rs):
            ax = axes[i, j]
            c = next((c for c in cells if c["B"] == B and c["col"] == r), None)
            if c is not None:
                draw(ax, c)
            if yscale:
                ax.set_yscale(yscale)
                decade_ticks(ax)
            if ylim:
                ax.set_ylim(*ylim)
            if refline is not None:
                ref(ax, *refline)
            ax.set_xlim(0, None)
            if i == 0:
                ax.set_title(col_title(next(c for c in cells if c["col"] == r)), color=TEXT)
            if j == 0:
                ax.set_ylabel(f"B = {fmt_B(B)}\n{ylabel}")
            if i == len(Bs) - 1:
                ax.set_xlabel("update t")
    fig.suptitle(title, color=TEXT, fontsize=11)
    if legend_args:
        legend(fig, *legend_args)
    fig.savefig(out / fname, dpi=130)
    plt.close(fig)


def line(ax, df, y, color, lw=1.1, z=2):
    ax.plot(df.step, y, color=color, lw=lw, zorder=z)


def end_marker(ax, c, v, df, y):
    st = vstatus(c, v)
    if st in ("diverged", "numerical_failure"):
        ax.plot(df.step.iloc[-1], y.iloc[-1], "x", color=VCOLOR[v], ms=8, mew=2, zorder=5)


# ------------------------------------------------------------------ over-training figures
DRAW_ORDER = ["no-noise", "no-mean", "no-sampling", "full"]  # full last, on top


def fig_loss(cells, out):
    def draw(ax, c):
        for v in DRAW_ORDER:
            df = c["m"].get(v)
            if df is not None and len(df):
                line(ax, df, df.loss, VCOLOR[v], lw=1.8 if v == "full" else 1.1, z=3 if v == "full" else 2)
                end_marker(ax, c, v, df, df.loss)
    training_grid(cells, "Excess population loss $R(W_t)$ (same $W_0$ in every panel; axis floor $10^{-12}$ = converged)",
                  draw, "excess loss", "1_loss.png", out, yscale="log", ylim=(LOSS_FLOOR, loss_top(cells)),
                  legend_args=(VARIANTS, VCOLOR))


def fig_sharpness(cells, out):
    def draw(ax, c):
        for v in DRAW_ORDER:
            df = c["m"].get(v)
            if df is not None and len(df):
                line(ax, df, df.lr_sharp, VCOLOR[v], lw=1.8 if v == "full" else 1.1, z=3 if v == "full" else 2)
    training_grid(cells, r"Preconditioned sharpness $\eta\,\lambda_{\max}(P_tH)$ of each variant's own preconditioner "
                         "(axis clipped at 4)", draw, r"$\eta\,\lambda_{\max}(P_tH)$", "2_sharpness.png", out,
                  ylim=(0, 4), refline=(2.0, "2"), legend_args=(VARIANTS, VCOLOR))


def fig_shares(cells, out, xmax=SHARES_XMAX):
    """Full optimizer: stacked shares of the EMA components in tr L_t (identical for tr R_t), first xmax updates."""
    Bs, rs = sorted({c["B"] for c in cells}), sorted({c["col"] for c in cells})
    fig, axes = plt.subplots(len(Bs), len(rs), figsize=(2.3 * len(rs) + 0.6, 1.85 * len(Bs) + 1.0), sharex=True,
                             sharey=True, squeeze=False, layout="constrained")
    for i, B in enumerate(Bs):
        for j, r in enumerate(rs):
            ax = axes[i, j]
            ax.grid(False)
            ax.spines[["left", "bottom"]].set_visible(False)
            c = next((c for c in cells if c["B"] == B and c["col"] == r), None)
            if c is not None:
                df = c["m"]["full"]
                df = df[df.step <= xmax]
                if df.step.iloc[-1] < xmax:  # stopped at the loss underflow guard (W ~ 0): hold the last shares
                    df = pd.concat([df, df.iloc[[-1]].assign(step=xmax)])
                ax.stackplot(df.step, *[df[f"frac_L_{k}"] for k in COMPS], colors=[SHARE_FILL[k] for k in COMPS],
                             edgecolor="white", lw=0.4)
            ax.set_xlim(0, xmax)
            ax.set_ylim(0, 1)
            ax.set_xticks([0, xmax // 2, xmax])
            ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
            ax.tick_params(length=0, pad=3)
            if i == 0:
                ax.set_title(col_title(next(c for c in cells if c["col"] == r)), color=TEXT)
            if j == 0:
                ax.set_ylabel(f"B = {fmt_B(B)}", color=TEXT)
            if i == len(Bs) - 1:
                ax.set_xlabel("step", color=TEXT)
    fig.suptitle(r"Share of each component in $\mathrm{tr}(L_t)$", color=TEXT, fontsize=12)
    handles = [plt.Rectangle((0, 0), 1, 1, color=SHARE_FILL[k]) for k in COMPS]
    fig.legend(handles, COMPS, loc="outside lower center", ncol=len(COMPS), frameon=False, handlelength=1.2)
    fig.savefig(out / "3_shares.png", dpi=200)
    plt.close(fig)


def fig_hyp(cells, out, key, fname, title, ylabel, **kw):
    def draw(ax, c):
        df = c["m"]["full"]
        for a in COMPS:
            y = 1 + df[f"hyp_{a}_dloss"] / df.loss if key == "loss_ratio" else df[f"hyp_{a}_{key}"]
            line(ax, df, y, ACOLOR[a])
        if key == "loss_ratio":
            line(ax, df, 1 + df.dloss / df.loss, TEXT, lw=1.4, z=3)
    keys, colors = COMPS, dict(ACOLOR)
    labels = [f"remove {a}" for a in COMPS]
    if key == "loss_ratio":
        keys, colors, labels = ["full"] + COMPS, {"full": TEXT, **ACOLOR}, ["full update D"] + labels
    training_grid(cells, title, draw, ylabel, fname, out, legend_args=(keys, colors, labels), **kw)


# ------------------------------------------------------------------ summaries
def summary_axes(S, nrows, title, row_h=2.5):
    Bs, rs = sorted(S.B.unique()), sorted(S.col.unique())
    absolute = bool(S.absolute.iloc[0])
    fig, axes = plt.subplots(nrows, len(Bs), figsize=(max(3.0, 0.45 * len(rs)) * len(Bs), row_h * nrows + 0.9),
                             sharex=True, squeeze=False,
                             layout="constrained")
    pos = {r: k for k, r in enumerate(rs)}  # evenly spaced categories, so 0.9 and 1.1 do not collide
    split = None if absolute else next((k - 0.5 for k, r in enumerate(rs) if r > 1 and k > 0 and rs[k - 1] < 1), None)
    for j, B in enumerate(Bs):
        axes[0, j].set_title(f"B = {fmt_B(B)}", color=TEXT)
        for ax in axes[:, j]:
            if split is not None:
                ax.axvline(split, color=TEXT2, lw=1, ls=":")
        axes[-1, j].set_xticks(range(len(rs)), [f"{r:g}" for r in rs], rotation=45 if len(rs) > 7 else 0)
        axes[-1, j].set_xlabel(r"$\eta$" if absolute else r"$\eta/\eta_{crit}(B)$")
    if split is not None:
        axes[0, -1].annotate(r"$\eta_{crit}$", (split, 1), xycoords=("data", "axes fraction"), xytext=(3, -12),
                             textcoords="offset points", color=TEXT2, fontsize=9)
    fig.suptitle(title, color=TEXT, fontsize=11)
    return fig, axes, Bs, pos


def fig_summary_training(S, out):
    S = S[S.window == "late"]
    fig, axes, Bs, pos = summary_axes(S, 3, "Late window (last 20% of each run's updates), medians")
    for j, B in enumerate(Bs):
        sb = S[S.B == B].sort_values("col")
        for v in DRAW_ORDER:
            x = sb[sb.variant == v]
            xs = x.col.map(pos)
            y = x.loss.clip(lower=LOSS_FLOOR)
            low = x.loss < LOSS_FLOOR
            axes[0, j].plot(xs, y, "-", color=VCOLOR[v], lw=1.8 if v == "full" else 1.2)
            axes[0, j].plot(xs[~low], y[~low], "o", color=VCOLOR[v], ms=4.5)
            axes[0, j].plot(xs[low], y[low], "v", color=VCOLOR[v], ms=6)
            axes[1, j].plot(xs, x.lr_sharp, "o-", color=VCOLOR[v], ms=4.5, lw=1.8 if v == "full" else 1.2)
        full = sb[sb.variant == "full"]
        for k in COMPS:
            axes[2, j].plot(full.col.map(pos), full[f"frac_{k}"], "o-", color=ACOLOR[k], ms=4.5)
        axes[0, j].set_yscale("log"); decade_ticks(axes[0, j])
        axes[0, j].set_ylim(LOSS_FLOOR / 3, max(30.0, 3 * float(S[S.window == "late"].loss.max())))
        axes[1, j].set_ylim(0, 2.6); ref(axes[1, j], 2.0, "2")
        axes[2, j].set_ylim(-0.03, 1.03)
    axes[0, 0].set_ylabel("excess loss\n" + r"($\blacktriangledown$: below $10^{-12}$)")
    axes[1, 0].set_ylabel(r"$\eta\,\lambda_{\max}(P_tH)$")
    axes[2, 0].set_ylabel("full run: share of tr $L_t$")
    axes[0, -1].legend([plt.Line2D([], [], color=VCOLOR[v], lw=2.5) for v in VARIANTS], VARIANTS, loc="lower right",
                       frameon=False)
    axes[2, -1].legend([plt.Line2D([], [], color=ACOLOR[k], lw=2.5) for k in COMPS], COMPS, loc="center left",
                       frameon=False)
    fig.savefig(out / "7_summary_training.png", dpi=130)
    plt.close(fig)


def fig_summary_hyp(S, window, out, fname):
    S = S[(S.window == window) & (S.variant == "full")]
    lo, hi = WINDOWS[window]
    fig, axes, Bs, pos = summary_axes(S, 3, f"Hypothetical ablated updates during the full run, {window} window "
                                            f"({lo:.0%}-{hi:.0%} of updates), medians")
    for j, B in enumerate(Bs):
        x = S[S.B == B].sort_values("col")
        xs = x.col.map(pos)
        def clipped(ax, y, color, lims, lw=1.2):
            yc = y.clip(*lims)
            off = y > lims[1]
            ax.plot(xs, yc, "-", color=color, lw=lw)
            ax.plot(xs[~off], yc[~off], "o", color=color, ms=4.5)
            ax.plot(xs[off], yc[off], "^", color=color, ms=7)
        for a in COMPS:
            clipped(axes[0, j], x[f"hyp_{a}_ratio"], ACOLOR[a], RATIO_CLIP)
            axes[1, j].plot(xs, x[f"hyp_{a}_angle"], "o-", color=ACOLOR[a], ms=4.5)
            clipped(axes[2, j], x[f"hyp_{a}_loss_ratio"], ACOLOR[a], LOSS_RATIO_CLIP)
        clipped(axes[2, j], x.loss_ratio, TEXT, LOSS_RATIO_CLIP, lw=1.6)
        for i, lims in ((0, RATIO_CLIP), (2, LOSS_RATIO_CLIP)):
            axes[i, j].set_yscale("log"); decade_ticks(axes[i, j]); ref(axes[i, j], 1.0, "1")
            axes[i, j].set_ylim(lims[0], lims[1] * 2.5)
        axes[1, j].set_ylim(0, None)
    axes[0, 0].set_ylabel(r"$\|D_a\|/\|D\|$" + "\n" + r"($\blacktriangle$: above $10^3$)")
    axes[1, 0].set_ylabel(r"angle$(D_a, D)$ [deg]")
    axes[2, 0].set_ylabel(r"$R(W_t+D)/R(W_t)$" + "\n" + r"($\blacktriangle$: above $10^4$)")
    keys = ["full"] + COMPS
    colors = {"full": TEXT, **ACOLOR}
    legend(fig, keys, colors, ["full update D (bottom row)"] + [f"remove {a}" for a in COMPS])
    fig.savefig(out / fname, dpi=130)
    plt.close(fig)


def fig_loss_sharpness(cells, out, B=256, cols=(0.9, 1.1), xmax=2500):
    """Write-up figure: full optimizer below / above eta_crit at one batch size; loss row over sharpness row."""
    cs = [next((c for c in cells if c["B"] == B and np.isclose(c["col"], r) and "full" in c["m"]), None) for r in cols]
    if any(c is None for c in cs):
        return
    fig, axes = plt.subplots(2, len(cs), figsize=(3.6 * len(cs) + 0.6, 5.2), sharex=True, sharey="row",
                             squeeze=False, layout="constrained")
    for j, c in enumerate(cs):
        df = c["m"]["full"]
        df = df[df.step <= xmax]
        top, bot = axes[0, j], axes[1, j]
        top.plot(df.step, df.loss, color=SERIES[0], lw=1.6)
        top.set_title(f"B = {fmt_B(B)},  " + col_title(c), color=TEXT)
        bot.plot(df.step, df.lr_sharp, color=SERIES[0], lw=1.6)
        bot.set_ylim(0, 2.5)
        ref(bot, 2.0, "2")
        bot.set_xlabel("step", color=TEXT)
        bot.set_xlim(0, xmax)
        if df.step.iloc[-1] < xmax:  # stopped at the loss underflow guard (R < 1e-250)
            x_out = df.step[df.loss < 1e-80].iloc[0]
            top.annotate(f"keeps decaying; run stopped at\n$R<10^{{-250}}$ (step {df.step.iloc[-1]})", (x_out, 1e-80),
                         xytext=(10, 14), textcoords="offset points", ha="left", va="bottom", color=TEXT2, fontsize=9)
    top = axes[0, 0]  # shared y: set the log axis once, after plotting
    top.set_yscale("log")
    top.set_ylim(1e-80, 1e2)
    top.set_yticks([10.0 ** k for k in range(-80, 1, 20)], [rf"$10^{{{k}}}$" for k in range(-80, 1, 20)])
    top.set_yticks([10.0 ** k for k in range(-70, 1, 20)], minor=True)
    top.tick_params(axis="y", which="minor", labelleft=False)
    axes[0, 0].set_ylabel(r"excess loss $R(W_t)$", color=TEXT)
    axes[1, 0].set_ylabel(r"$\eta\,\lambda_{\max}(P_tH)$", color=TEXT)
    fig.savefig(out / f"11_loss_sharpness_B{B}.png", dpi=200)
    plt.close(fig)


def fig_final_loss(cells, out):
    """Excess loss at the final update of the full optimizer against lr / eta_crit; values below 1e-30 are drawn as 0
    (a separate level at the bottom of the log axis). Hollow marker: not settled, i.e. the median loss over the last 5%
    of updates differs by more than 2x from the 5% before (e.g. still regrowing just above eta_crit)."""
    floor, zero_at = 1e-30, 1e-33
    Bs = sorted({c["B"] for c in cells})
    shades = [BLUES[k] for k in np.linspace(0, len(BLUES) - 1, len(Bs)).round().astype(int)]
    colors = dict(zip(Bs, shades))
    rs = sorted({c["r"] for c in cells})
    to_axis = lambda v: np.where(np.asarray(v) < floor, zero_at, v)
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    for B in Bs:
        recs = []
        for c in sorted((c for c in cells if c["B"] == B), key=lambda c: c["r"]):
            df = c["m"]["full"]
            tail = df.loss.iloc[-max(1, len(df) // 10):]
            k = max(1, len(df) // 20)
            a, b = df.loss.iloc[-2 * k:-k].median(), df.loss.iloc[-k:].median()
            # settled: loss changes < 2x between the windows, or it has decayed below the 0 level and keeps decaying
            settled = (a > 0 and 0.5 <= b / a <= 2) or (b < floor and b <= a)
            recs.append((c["r"], df.loss.iloc[-1], tail.min(), tail.max(), settled))
        r, last, lo, hi, settled = map(np.array, zip(*recs))
        ax.plot(r, to_axis(last), "-", color=colors[B], lw=1.8, label=f"B = {B}")
        ax.plot(r[settled], to_axis(last[settled]), "o", color=colors[B], ms=6.5)
        ax.plot(r[~settled], to_axis(last[~settled]), "o", mfc="white", mec=colors[B], mew=2.5, ms=7.5, zorder=4)
        ax.vlines(r, to_axis(lo), to_axis(hi), color=colors[B], lw=5, alpha=0.3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ticks = rs if len(rs) <= 7 else [x for x in (0.1, 0.25, 0.5, 1, 2, 4, 8) if rs[0] <= x <= rs[-1]]
    ax.set_xticks(ticks, [f"{x:g}" for x in ticks]); ax.xaxis.set_minor_formatter(NullFormatter())
    yt = [zero_at] + [10.0 ** e for e in range(-30, 1, 5)]
    ax.set_yticks(yt, ["0"] + [rf"$10^{{{e}}}$" if e else "1" for e in range(-30, 1, 5)])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylim(zero_at / 5, 10)
    ax.axhspan(zero_at * 3, floor / 3, color="white", zorder=0)  # visual gap between "0" and 1e-30
    ax.axhline(np.sqrt(zero_at * floor), color=TEXT2, lw=0.8, ls=(0, (2, 2)))
    ax.axvline(1.0, color=TEXT2, lw=1, ls=":")
    ax.annotate(r"$\eta_{crit}$", (1.0, 0.97), xycoords=("data", "axes fraction"), xytext=(-4, 0), ha="right",
                va="top", textcoords="offset points", color=TEXT2, fontsize=9)
    ax.set_xlabel(r"$\eta/\eta_{crit}(B)$")
    ax.set_ylabel(r"excess loss at the last update ($< 10^{-30}$ shown as 0)")
    ax.set_title("Full optimizer: final excess loss (bar: min-max over the last 10% of updates;\n"
                 "hollow: not settled, median loss still changing > 2x between the last two 5% windows)",
                 color=TEXT, fontsize=10.5)
    ax.legend(loc="center right", frameon=False)
    fig.savefig(out / "10_final_loss_full.png", dpi=130)
    plt.close(fig)


def fig_final_loss_vs_B(cells, out):
    """Absolute-lr sweep: final excess loss against B at fixed lr, full (solid) and no-noise (dashed); dotted line where
    lr = eta_crit(B). Values below 1e-30 are drawn as 0."""
    floor, zero_at = 1e-30, 1e-33
    lrs = sorted({c["lr"] for c in cells})
    shades = [BLUES[k] for k in np.linspace(0, len(BLUES) - 1, len(lrs)).round().astype(int)]
    colors = dict(zip(lrs, shades))
    to_axis = lambda v: np.where(np.asarray(v) < floor, zero_at, v)
    eta_B = cells[0]["eta_crit"] * cells[0]["B"]  # eta_crit(B) = eta_B / B
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    for lr in lrs:
        cl = sorted((c for c in cells if c["lr"] == lr), key=lambda c: c["B"])
        for v, ls, mfc in (("full", "-", None), ("no-noise", "--", "white")):
            pts = [(c["B"], c["m"][v].loss.iloc[-1]) for c in cl if v in c["m"] and len(c["m"][v])]
            if pts:
                B, last = map(np.array, zip(*pts))
                ax.plot(B, to_axis(last), ls, marker="o", color=colors[lr], mfc=mfc or colors[lr], lw=1.8, ms=6)
        ax.axvline(eta_B / lr, color=colors[lr], lw=1, ls=":")
    ax.set_xscale("log"); ax.set_yscale("log")
    top = int(np.ceil(np.log10(loss_top(cells, ("full", "no-noise")))))
    es = list(range(-30, top + 1, 5))
    ax.set_yticks([zero_at] + [10.0 ** e for e in es], ["0"] + [rf"$10^{{{e}}}$" if e else "1" for e in es])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylim(zero_at / 5, 10.0 ** top)
    Bs = sorted({c["B"] for c in cells})
    ax.set_xticks(Bs, [fmt_B(B) for B in Bs]); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.axhline(np.sqrt(zero_at * floor), color=TEXT2, lw=0.8, ls=(0, (2, 2)))
    ax.set_xlabel("batch size B")
    ax.set_ylabel(r"excess loss at the last update ($< 10^{-30}$ shown as 0)")
    ax.set_title(r"Fixed $\eta$, growing B: full (solid) vs no-noise (dashed); dotted: B where $\eta = \eta_{crit}(B)$",
                 color=TEXT, fontsize=10.5)
    handles = [plt.Line2D([], [], color=colors[lr], lw=2.5) for lr in lrs]
    handles += [plt.Line2D([], [], color=TEXT2, ls="-", lw=1.8), plt.Line2D([], [], color=TEXT2, ls="--", lw=1.8)]
    ax.legend(handles, [rf"$\eta$ = {lr:g}" for lr in lrs] + ["full", "no-noise"], loc="center right", frameon=False)
    fig.savefig(out / "10_final_loss_full.png", dpi=130)
    plt.close(fig)


def fig_shares_variants(cells, B, out):
    cb = [c for c in cells if c["B"] == B]
    rs = sorted({c["col"] for c in cb})
    fig, axes = plt.subplots(len(VARIANTS), len(rs), figsize=(2.75 * len(rs), 1.9 * len(VARIANTS) + 0.9), sharex=True,
                             sharey=True, squeeze=False, layout="constrained")
    for j, r in enumerate(rs):
        c = next(c for c in cb if c["col"] == r)
        axes[0, j].set_title(col_title(c), color=TEXT)
        for i, v in enumerate(VARIANTS):
            df = c["m"].get(v)
            if df is None or df.empty:
                continue
            axes[i, j].stackplot(df.step, *[df[f"frac_L_{k}"] for k in COMPS], colors=[SHARE_COLOR[k] for k in COMPS], lw=0)
            axes[i, j].set_ylim(0, 1); axes[i, j].set_xlim(0, None)
            if j == 0:
                axes[i, j].set_ylabel(f"{v}\nshare")
        axes[-1, j].set_xlabel("update t")
    fig.suptitle(f"B = {fmt_B(B)}: component shares of tr $L_t$ tracked by each variant (the removed component is still tracked)",
                 color=TEXT, fontsize=11)
    legend(fig, COMPS, SHARE_COLOR)
    fig.savefig(out / f"shares_variants_B{B}.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--name", required=True, help="figure folder under figures/")
    ap.add_argument("--cols", type=float, nargs="*", help="columns (lr / eta_crit, or lr) of the over-training figures")
    args = ap.parse_args()
    cells = [load_cell(d) for d in sorted(args.root.iterdir()) if (d / "status.json").exists()
             and json.loads((d / "status.json").read_text()).get("status") == "completed"]
    if not cells:
        sys.exit(f"no completed cells under {args.root}")
    out = REPO / "figures" / args.name
    out.mkdir(parents=True, exist_ok=True)
    for p in list(out.glob("*.png")) + list(out.glob("*.csv")):
        p.unlink()
    all_cells = cells
    if args.cols:
        cells = [c for c in cells if any(np.isclose(c["col"], x) for x in args.cols)]
        if not cells:
            sys.exit(f"no cells with columns {args.cols}")
    fig_loss(cells, out)
    fig_sharpness(cells, out)
    fig_shares(cells, out)
    fig_hyp(cells, out, "ratio", "4_hyp_norm_ratio.png",
            r"Online, during the full run: norm ratio $\|D_a\|/\|D\|$ of the update each ablation would take "
            r"(axis clipped at $10^3$; removing noise diverges as $W\to0$)",
            r"$\|D_a\|/\|D\|$", yscale="log", ylim=RATIO_CLIP, refline=(1.0, "1"))
    fig_hyp(cells, out, "angle", "5_hyp_angle.png", r"Online, during the full run: angle between $D_a$ and the full update $D$",
            "angle [deg]", ylim=(0, 90))
    fig_hyp(cells, out, "loss_ratio", "6_hyp_loss_ratio.png",
            r"Online, during the full run: one-step loss ratio $R(W_t+D)/R(W_t)$ (< 1: the step lowers the loss; "
            r"axis clipped at $10^4$)", "loss ratio", yscale="log", ylim=LOSS_RATIO_CLIP, refline=(1.0, "1"))
    for B in sorted({c["B"] for c in cells}):
        fig_shares_variants(cells, B, out)
    cells = all_cells
    S = window_medians(cells)
    S.to_csv(out / "summary.csv", index=False)
    fig_summary_training(S, out)
    fig_summary_hyp(S, "late", out, "8_summary_hypothetical_late.png")
    fig_summary_hyp(S, "early", out, "9_summary_hypothetical_early.png")
    (fig_final_loss_vs_B if cells[0]["absolute"] else fig_final_loss)(cells, out)
    if not cells[0]["absolute"]:
        fig_loss_sharpness(cells, out)
    checks = pd.DataFrame([dict(cell=c["id"], **{k: (json.dumps(v) if isinstance(v, dict) else v)
                                                 for k, v in c["status"]["checks"].items()}) for c in cells])
    checks.to_csv(out / "checks.csv", index=False)
    print(f"{len(cells)} cells; checks passed in {int(checks.passed.sum())}/{len(checks)}; "
          f"max component-sum rel err {checks.max_component_sum_rel_err.max():.2e}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
