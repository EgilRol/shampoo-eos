# Shampoo (exponent 1/2) at the edge of stability: full-batch CIFAR-4

Does Shampoo with exponent $1/2$ on each side keep its updates near a stability boundary, and how does
that depend on the history used to build its preconditioner (instantaneous, accumulated, EMA)?
Standard Shampoo uses $1/4$; this experiment deliberately uses $1/2$ to match the current theory.

## Layout and conventions (modelled on cbs-long-runs)

| File | Role |
|---|---|
| `train.py` | entry point (tyro dataclass config, `opt:gd` / `opt:shampoo` subcommands, as cbs `pretrain.py`) |
| `opt.py` | GD and Shampoo (instantaneous / accumulated / EMA), fixed ridges, $P_t^a$ actions |
| `curvature.py` | full-batch HVPs, $S_t=P_t^{1/2}H_tP_t^{1/2}$, warm-started Lanczos with full reorthogonalization |
| `model.py`, `data.py` | tanh MLP (bias = last column of each $W$), CIFAR-4 8x8 subset |
| `analyze.py` | optional offline curvature stage: checkpoint + deterministic replay to any step |
| `plot.py` | figures into gitignored `figures/<name>/` (cbs rule: figures live in the repo) |
| `sweep.sh` | Slurm array launcher (cbs layout: submit-dir `REPO_ROOT`, `logs/<date>_<job>/task_<n>.log`, `DRY_RUN`, auto-resume) |
| `tests/check_curvature.py` | dense float64 checks of every operator (cbs-style `check_*.py`, no pytest in the venv) |
| `blas_threads.py` | imported first (like cbs `xla_flags`): single-threaded BLAS, see below |

No `AGENTS.md` exists in any of these repositories; the conventions come from cbs-long-runs' `CLAUDE.md`
and code (`pretrain.py`, `opt.py`, `util.py`, `sweep_latest.sh`, `analysis/warmup_48b/run_curvature.sh`,
`analysis/spectrum/`). transformer_base has no Shampoo and no stored-eigenvector code in its current tree
(offline power iteration / Hutchinson in `analysis/sharpness/`); its Lanczos lineage lives on in cbs-long-runs
`analysis/spectrum/run_basis.py`, whose full-reorthogonalization Lanczos `curvature.py` follows.

Run directory `<OUTPUT_ROOT>/<run_id>/` (default root `/n/netscratch/kempner_sham_lab/Everyone/erolstad/shampoo_eos/runs`):
`config.yaml` (resolved config; a resume must match it except `steps`/paths/W&B, as in cbs), `run_info.json`
(numerics incl. actual ridges, data indices/constants/hashes, git commit + dirty flag, host, Slurm IDs, versions),
`sessions.jsonl` (one line per start/resume), `data_selection.npz`, `metrics.jsonl` (every update),
`curvature.jsonl` + `eigvecs/<step>.npz` (every `eig_every`), `ckpts/<step>.npz`, `status.json`
(`running` / `completed` / `diverged` / `numerical_failure`, with step and reason). Local files are the
source of truth; `--wandb-project` (launcher: `WANDB_PROJECT=...`) mirrors scalars to W&B.

## Decisions

- **Setup** exactly as specified: CIFAR-10 classes 0-3, 250 per class drawn with `default_rng(0)`, 8x8 by
  exact 4x4 average pooling of the official binary release (MD5 verified), per-channel mean/std of the selected
  training subset (recorded), held-out = all 4,000 test images of those classes. MLP 192 → 5×64 tanh → 4,
  $N(0,1/\text{fan-in})$ weights, zero biases, 29,252 parameters. $\mathcal L=\frac1{2n}\sum_i\|f_w(x_i)-e_{y_i}\|^2$
  (checked against an explicit sum; not divided by the 4 outputs). Microbatching (`--microbatch`) accumulates sums
  and divides by $n$ once.
- **Optimizer** per the spec, $W_{t+1}=W_t-\eta(L_t+\delta_LI)^{-1/2}G_t(R_t+\delta_RI)^{-1/2}$, statistics updated with
  $G_t$ first, EMA initialized at $A_0$ without bias correction, eigendecomposition every step, no grafting.
  Ridges $\delta_L=10^{-4}\operatorname{tr}A_0/m$, $\delta_R=10^{-4}\operatorname{tr}D_0/d$, fixed, stored in state and `run_info.json`.
  Numerical fallbacks (both logged): negative factor eigenvalues from roundoff are clamped to 0 before adding
  the ridge (count per layer per step); a zero-trace layer would get `ridge_floor` and a `ridge_fallback` flag.
- **muP.** cbs-long-runs' muP is per-layer learning-rate multipliers (`Param`/`model.lrs`). For exponent-1/2
  Shampoo the update is homogeneous of degree $-1$ in the gradient, so under muP's spectral scaling
  ($\|G_\ell\|\sim\sqrt{\text{fan-in}/\text{fan-out}}$) it already has the muP size $\sqrt{\text{fan-out}/\text{fan-in}}$:
  the multipliers are width-independent constants, taken as 1, so $P_t$ is exactly the specified operator.
  GD keeps $P_t=I$ as specified; `--opt.mup` gives GD's spectral-muP multipliers fan-out/fan-in, and then
  $P_t=\operatorname{diag}(c_\ell)$ automatically in every measurement. The sweep does not use it.
- **Curvature.** $H_t$ is the Hessian over the flat vector of all parameters (cross-layer blocks included),
  by forward-over-reverse products on the full training set. $S_t$ applies
  $P_t^{1/2}[E]=(L_t+\delta_L)^{-1/4}E(R_t+\delta_R)^{-1/4}$ with the factors that produce $w_t$'s update,
  held constant, ridge included, $\eta$ excluded. Reported: top-5 algebraic eigenpairs of $H_t$ and $S_t$,
  $\eta\lambda_{\max}(S_t)$, residuals, restarts, matvecs, overlap with the previous top eigenvector, and
  wall time. For GD with $P_t=I$, $S_t=H_t$ is solved once. Eigenvectors are those of the symmetric $S_t$
  (and $H_t$), unit norm in the flat parameter order; the right eigenvectors of $P_tH_t$ are $P_t^{1/2}u$
  (computable from the checkpoint). Solver: Lanczos, $m=60$, full reorthogonalization, explicit
  residuals, tolerance $10^{-6}$ relative, up to 4 restarts, warm start from the previous eigenvectors (Central
  Flows' idea). Unconverged results are kept and flagged. EOS used cold-started ARPACK on a 5,000-example
  subset; we use the exact training objective.
- **Precision/platform:** float64 on one H100 per run (`kempner_h100`, `kempner_sham_lab`, as in
  cbs-long-runs). H100 FP64 is full rate and float64 never uses TF32, which removes the TF32 HVP errors
  documented in cbs-long-runs (6–8%). `JAX_PLATFORMS=cuda` (no CPU fallback) and
  `--xla_gpu_deterministic_ops=true`, so resume and offline replay are bit-exact on GPU. A GPU run and a CPU
  run of the same config agree only to roundoff, which the edge-of-stability dynamics amplify: replay a GPU
  run's checkpoints on a GPU. The pilots below ran on CPU (the login node has no GPU and no GPU jobs were
  launched); the GPU path is not yet exercised, so start with the short check under *Reproducing*.
  `blas_threads.py` pins OpenBLAS to one thread for the CPU path: on a loaded node its thread pool made each
  65×65 `eigh` take ~1 s instead of 0.3 ms (one update took 6 s, now ~25 ms).
- **Checkpoints** are atomic `.npz` (params, full optimizer state with factors, ridges and counters, previous
  update, warm-start vectors, timers) rather than orbax: the state is ~3 MB. Training holds no evolving RNG
  state (init uses `seed`, data `selection_seed`, solver start vectors fold the step into `seed`), so resuming is
  exact. Verified: 50 + resume to 100 equals an uninterrupted run bit for bit (metrics, curvature rows,
  eigenvectors, checkpoint).
- **Terminal measurement** at $w_{\text{steps}}$ uses the factors step `steps` would use, without updating. An
  extension (1000 → 3000) drops and regenerates rows from the resumed step, so it is reproduced exactly.
- **Divergence**: training loss non-finite or > `max_loss` (1e3) → `status.json` = `diverged` (or
  `numerical_failure` for a non-finite update/preconditioner), exit 0; the launcher then never resumes it.
- **Sweep grid** (from measured initial curvature, $\lambda_{\max}(H_0)=23.4$, $\lambda_{\max}(S_0)=1.04\times10^4$):
  GD $\eta\in\{0.02,0.04,0.06,0.08\}$ ($\eta\lambda_{\max}(H_0)=0.47$–$1.88$, all stable at init, different times to EOS);
  all Shampoo variants $\eta\in\{10^{-5},3\cdot10^{-5},10^{-4},3\cdot10^{-4}\}$ ($\eta\lambda_{\max}(S_0)=0.10$–$3.11$). The variants
  share $P_0$, so one grid isolates the effect of history; the top value starts above the frozen threshold
  (probed for 200 updates: no variant diverges). Seed 0 for all, so init and data are identical.

## Online vs offline curvature: recommendation

**What the references do.**
- *EOS* (Cohen et al. 2021): online, every `eig_freq` steps. Cold-started scipy `eigsh` with a CPU↔GPU copy
  per product, on an abridged 5k-example set. Only eigenvalues are kept.
- *Central Flows*: online, warm-started blocked LOBPCG every step or every `frequency` steps (Rayleigh quotients
  of the cached vectors in between). Vectors are sign-aligned with the previous ones, and the solver tracks
  more eigenvalues as they cross $1.5/\eta$. Vectors live in memory and are used by the flow.
- *transformer_base / cbs-long-runs*: strictly offline, because the models are 150M+ parameters. Training saves
  orbax checkpoints every 5%; separate Slurm jobs run power iteration or Lanczos on fixed samples and save
  spectra or eigenvector masses, not full vectors.

**Measured here** (29,252 parameters, float64, one CPU process; GPU timings not yet measured):
- Costs: gradient 11 ms, HVP 20 ms, one update ~25 ms. One warm-started top-5 solve takes 65 products, ~3 s
  for $H$ or $S$; a measurement of both plus accuracies takes ~6–8 s (~20 s with 4 jobs on a loaded login node).
- Per 1000 updates at `eig_every=50`: ~25–50 s of training and ~2–3 min of diagnostics. Curvature is about
  80% of the wall time but only minutes in total.
- Storage: one measurement's eigenvectors are 2.3 MB; a checkpoint is ~3 MB.
- Warm starts converged in 0 restarts with 1e-9 to 1e-11 residuals, against ~1e-6 cold.
- Offline replay from a checkpoint reproduced the online eigenvalues to $10^{-14}$.

**Recommendation: hybrid, online-first.** Measure sharpness and save eigenvectors online every 50 updates (as
implemented), and checkpoint at the same cadence so that `analyze.py` can re-measure any step later.
1. At this size online measurement is cheap, needs no second job, and gets warm starts for free, since
   consecutive measurements are sequential. Measuring never changes the trajectory: the warm-start vectors
   affect only the solver.
2. The offline stage covers what a fixed cadence cannot. Pilots show instantaneous Shampoo oscillating with
   $\eta\lambda_{\max}(S_t)$ between ~10 and ~90 across consecutive measurements, so a 50-step cadence aliases
   it. Full-batch training is deterministic, so `analyze.py` replays from the nearest checkpoint and
   measures every step in a chosen window, or with larger $k$ or $m$, without rerunning training. Measuring
   every step of a 3000-update run online would cost ~7 h per run, so keep that offline and targeted.
3. If the model grows by orders of magnitude, curvature will dominate and should move offline in the
   cbs-long-runs style. The code already supports that (`--eig-every` large plus `analyze.py`).

## Pilot observations (500 updates, measured every 100; not results)

See `figures/pilot_scan_500/` (outputs in `/n/netscratch/kempner_sham_lab/Everyone/erolstad/shampoo_eos/pilot/`).
- **GD**: progressive sharpening; at $\eta=0.08$, $\eta\lambda_{\max}(H)\approx2.0$–$2.6$ from update 200, with
  loss spikes. $\eta=0.04$ reaches 1.28 by update 500.
- **EMA Shampoo**: $\eta\lambda_{\max}(S_t)$ settles at **2.3–2.8** for every $\eta\ge3\cdot10^{-5}$, including the
  run that starts above 2. Consecutive-update cosine is $\approx-1$, a period-2 oscillation, as at the edge of
  stability.
- **Accumulated**: $\eta\lambda_{\max}(S_t)$ falls to 0.01–0.3 within 100 updates, even from 3.1. Training slows
  because the history shrinks $P_t$.
- **Instantaneous**: $\eta\lambda_{\max}(S_t)\approx5$–$100\gg2$ while the loss keeps decreasing,
  non-monotonically. With $P_t$ rebuilt from $G_t(w_t)$ every step, the frozen-preconditioner operator
  misses the $\partial P/\partial w$ terms of the update map's Jacobian. Here the benchmark is not a threshold.
- **Ridge sensitivity**: the ridge sets the scale. Hidden-layer gradient singular values span 0.8 to $10^{-6}$
  with $\delta\approx10^{-6}$, so $\|P_t\|_{op}\approx1/\sqrt{\delta_L\delta_R}\sim10^6$, and $\lambda_{\max}(S_0)=1.04\times10^4$
  against $\lambda_{\max}(H_0)=23$. Conclusions about the value 2 should be checked at another `--opt.ridge-rel`.
- Held-out accuracy ~0.38–0.43 against 1.0 on the training set (1,000 examples, as expected).

## Frozen-preconditioner variant

`--opt.variant frozen --opt.frozen-from <source run> --opt.frozen-step t` trains from the same $w_0$ with
$P$ fixed to the source's $P_t$: the exact $L_t, R_t$ that produced the source's update $t$ (replayed
from the latest checkpoint at or before $t$, plus that step's gradient) and the source's ridges. Then
$S_t=P^{1/2}H_tP^{1/2}$ with constant $P$, i.e. preconditioned GD, where the classic threshold 2 applies
exactly. The source run id, step, replay checkpoint, factor hash and $\|P\|_{op}$ per layer are in
`run_info.json` under `numerics.frozen`. Launcher: `sweep_frozen.sh` (default source EMA $\eta=10^{-4}$
at $t=500$, where $\lambda_{\max}(S_0)=6.25\times10^4$; grid $\eta\in\{5,10,20,30\}\times10^{-6}$).
Replay code is shared with `analyze.py` (`replay.py`). Checked on CPU only: factors equal
$\beta L_{500}^{\text{ckpt}}+(1-\beta)G_{500}G_{500}^\top$ to $2\times10^{-16}$ and stay constant across
checkpoints and resume; `analyze.py` reproduces online eigenvalues for frozen and EMA runs.

## Cohen-style setting (5,000 examples)

On 1,000 examples Shampoo interpolates within ~100 updates and its EMA statistics then decay, so $P$ grows
and raw sharpness falls at the preconditioned plateau. `sweep_5k.sh` changes the regime: CIFAR-10, all 10
classes, 500 per class, 10 outputs; smaller learning rates relative to the step-0 sharpness, so progressive
sharpening brings the runs to the edge of stability; 3000 updates; $\beta \in \{0.9, 0.95, 0.99\}$;
curvature every 10 updates. Step-0 values from `calibrate.py` (CPU): $\lambda_{\max}(H_0) = 28.84$,
$\lambda_{\max}(S_0) = 9886$. GD $\eta \in \{0.017, 0.035, 0.052, 0.066\}$, EMA $\eta \in \{1,2,4,8\} \times 10^{-5}$.
Frozen runs take $P$ from EMA $\beta = 0.99$, $\eta = 8 \times 10^{-5}$ at $t = 1500$ and set
$\eta = \text{target} / \lambda_{\max}(S_0)$ in-job for targets 0.1, 0.2, 0.4, 0.8. `bash submit_5k.sh` submits
all 20 tasks; the frozen ones wait for the source via a Slurm dependency.

## Reproducing

```bash
cd /n/home11/erolstad/projects/MIT_18.S995/shampoo-eos
PY=/n/netscratch/kempner_sham_lab/Everyone/erolstad/venvs/jax/bin/python
export JAX_PLATFORMS=cpu   # the pilots and checks below ran on CPU (login node); sweep runs use GPU
# CIFAR-10 binary (once): cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz, MD5 c32a1d4ab5d03f1284b67883e8d87530,
# extracted to /n/netscratch/kempner_sham_lab/Everyone/erolstad/data/cifar10/cifar-10-batches-bin
$PY tests/check_curvature.py                          # dense checks, ~1 min

# Pilot LR scan (CPU, login node, 4 processes, ~10 min)
OUT=/n/netscratch/kempner_sham_lab/Everyone/erolstad/shampoo_eos/pilot
(for lr in 0.01 0.02 0.04 0.08; do echo "opt:gd --opt.lr $lr"; done
 for v in instantaneous accumulated ema; do for lr in 1e-5 3e-5 1e-4 1.8e-4; do
   echo "opt:shampoo --opt.variant $v --opt.lr $lr"; done; done) |
 xargs -P 4 -I{} sh -c "$PY -u train.py --output-root $OUT/scan_500 --steps 500 --eig-every 100 --ckpt-every 500 --eig.k 2 {} > /dev/null 2>&1"
for v in instantaneous accumulated ema; do   # above-threshold probe
  $PY train.py --output-root $OUT/probe_lr3e-4 --steps 200 --eig-every 25 --ckpt-every 200 --eig.k 2 opt:shampoo --opt.variant $v --opt.lr 3e-4; done
$PY plot.py --root $OUT/scan_500 --name pilot_scan_500

# Resume check: 50 + resume to 100 must equal an uninterrupted 100
A="--eig-every 25 --ckpt-every 50 --eig.k 2 opt:shampoo --opt.variant ema --opt.lr 1e-4"
$PY train.py --output-root $OUT/resume_check/a --steps 100 $A
$PY train.py --output-root $OUT/resume_check/b --steps 50 $A
$PY train.py --output-root $OUT/resume_check/b --steps 100 --load-checkpoint \
  $OUT/resume_check/b/shampoo-ema0.99-lr0.0001-seed0/ckpts/50.npz $A

# Sweep (commit first: tasks read the checkout when they start). One H100 per task.
DRY_RUN=1 TASK_ID=5 bash sweep.sh
# First GPU check: 2 tasks (GD, EMA at the largest lr), 100 updates, into a separate output root
OUTPUT_ROOT=/n/netscratch/kempner_sham_lab/Everyone/erolstad/shampoo_eos/gpu_check STEPS=100 EIG_EVERY=25 \
  sbatch --array=3,15 --time=00:20:00 sweep.sh
sbatch sweep.sh                  # 16 tasks x 1000 updates
STEPS=3000 sbatch sweep.sh       # later: extends every run from its 1000-update checkpoint
bash submit_5k.sh                # 5k-example Cohen-style sweep: GD, EMA x 3 betas, frozen (one command)
sbatch sweep_frozen.sh           # frozen P from EMA lr 1e-4 at t=500 (needs that sweep run); SRC_RUN/SRC_STEP to change
$PY plot.py --root /n/netscratch/kempner_sham_lab/Everyone/erolstad/shampoo_eos/runs --name sweep_1000

# Offline curvature at every step of a window (replays from the nearest checkpoint). Replay on the platform
# the run trained on (GPU for sweep runs), e.g. inside
#   sbatch -p kempner_h100 -A kempner_sham_lab --gres=gpu:1 -c 4 --mem=32G -t 01:00:00 --wrap "cd $PWD && \
#     JAX_PLATFORMS=cuda XLA_FLAGS=--xla_gpu_deterministic_ops=true $PY analyze.py ..."
$PY analyze.py --run-dir /n/netscratch/kempner_sham_lab/Everyone/erolstad/shampoo_eos/runs/shampoo-instantaneous-lr1e-4-seed0 \
  --steps $(seq 900 1000) --tag every_step_900_1000
```
