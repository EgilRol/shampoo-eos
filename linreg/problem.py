"""Linear-regression model of shampoo-eos.tex in closed form (JAX, float64; no sampling anywhere).

W in R^{N x N}, W* = 0, x0 ~ N(0, S0), x1 ~ N(0, S1), label noise variance sigma2, loss 1/2 (x1^T W x0 + eps)^2.
  population gradient   Gbar(W) = S1 W S0
  excess loss           R(W) = 1/2 tr(W^T S1 W S0)
  K_j = tr(S_j) S_j + 2 S_j^2
  expected batch stats  L_B(W) = E[G_B G_B^T], R_B(W) = E[G_B^T G_B]   (boxed formulas of Sec. 2, batch_stats)
Decomposition used by the ablation (left side; the right side swaps S0 <-> S1 and W <-> W^T):
  noise     = sigma2 tr(S0) / B * S1                                  (independent of W)
  mean      = Gbar Gbar^T                                             (infinite-batch contribution)
  sampling  = L_B - noise - mean
            = [tr(S1 W K0 W^T) S1 + 2 S1 W K0 W^T S1 - Gbar Gbar^T] / B
            (noise-free single-example gradient covariance over B; PSD)
components() computes the three terms from the expanded form, stacked in COMPONENTS order; batch_stats() codes
the boxed L_B, R_B independently, so their agreement is a real check of the decomposition. Both are pure jnp
functions of (W, B), so they jit and vmap (B may be a traced scalar).

The problem itself (covariances, W_0) is built on the host with numpy, so it does not depend on the device:
eigenvalues log-spaced from 1 down to 1/cond, rescaled so tr(S_j) = N, rotated by independent Haar-random
orthogonal matrices; W_0 has i.i.d. Gaussian entries, rescaled so R(W_0) = init_loss. Everything is drawn from
default_rng(seed) in a fixed order (Q0, Q1, W0).

Thresholds (host floats, from the known eigenvalues eig0, eig1, not from a numerical eigensolve):
  kappa_* = B / sigma2 * sqrt(lambda_max(S0) lambda_max(S1) / (tr S0 tr S1)),   eta_crit = 2 / kappa_*.
Exact preconditioned sharpness of P = R^{-1/2} (x) L^{-1/2} against H = S0 (x) S1:
  lambda_max(P H) = lambda_max(L^{-1/2} S1) * lambda_max(R^{-1/2} S0), each factor the top eigenvalue of the
  similar symmetric matrix S^{1/2} M^{-1/2} S^{1/2} (side_sharpness).
"""
import jax

jax.config.update("jax_enable_x64", True)

from dataclasses import dataclass

import numpy as np
from jax import numpy as jnp

COMPONENTS = ("noise", "sampling", "mean")


@dataclass(frozen=True)
class Problem:
    n: int = 64  # N: W is N x N
    cond0: float = 10.0  # condition number of S0
    cond1: float = 10.0  # condition number of S1
    sigma2: float = 1.0  # label-noise variance
    init_loss: float = 10.0  # excess loss R(W_0)
    seed: int = 0  # covariance rotations and W_0 (identical for every variant and grid cell)

    def build(self):
        return Model(self)


def _haar(rng, n):
    Q, R = np.linalg.qr(rng.standard_normal((n, n)))
    return Q * np.sign(np.diag(R))


def _spd_pow(M, p):
    w, Q = np.linalg.eigh(M)
    return (Q * w ** p) @ Q.T


class Model:
    def __init__(self, p: Problem):
        if p.n < 2 or min(p.cond0, p.cond1) < 1 or p.sigma2 <= 0 or p.init_loss <= 0:
            raise ValueError(f"invalid problem {p}")
        self.p, n = p, p.n
        rng = np.random.default_rng(p.seed)
        self.eig0, self.eig1 = (n * e / e.sum() for e in (np.logspace(0, -np.log10(c), n) for c in (p.cond0, p.cond1)))
        Q0, Q1 = _haar(rng, n), _haar(rng, n)
        sym = lambda M: 0.5 * (M + M.T)
        S0, S1 = sym((Q0 * self.eig0) @ Q0.T), sym((Q1 * self.eig1) @ Q1.T)
        W = rng.standard_normal((n, n))
        W0 = W * np.sqrt(p.init_loss / (0.5 * np.sum((S1 @ W) * (W @ S0))))
        self.tr0, self.tr1 = float(np.trace(S0)), float(np.trace(S1))
        # Host copies (numpy) for saving; device copies (jnp float64) for the dynamics.
        self.host = dict(S0=S0, S1=S1, W0=W0, eig0=self.eig0, eig1=self.eig1)
        self.S0, self.S1, self.W0 = jnp.asarray(S0), jnp.asarray(S1), jnp.asarray(W0)
        self.K0 = jnp.asarray(self.tr0 * S0 + 2 * S0 @ S0)
        self.K1 = jnp.asarray(self.tr1 * S1 + 2 * S1 @ S1)
        self.S0h, self.S1h = jnp.asarray(_spd_pow(S0, 0.5)), jnp.asarray(_spd_pow(S1, 0.5))

    def excess(self, W):
        return 0.5 * jnp.sum((self.S1 @ W) * (W @ self.S0))  # 1/2 tr(W^T S1 W S0)

    def components(self, W, B):
        """Population gradient and the decomposition of L_B(W), R_B(W), each stacked (3, N, N) in COMPONENTS order."""
        S0, S1, s2 = self.S0, self.S1, self.p.sigma2
        G = S1 @ W @ S0
        A, C = W @ self.K0 @ W.T, W.T @ self.K1 @ W
        GGt, GtG = G @ G.T, G.T @ G
        L = jnp.stack([(s2 * self.tr0 / B) * S1, (jnp.sum(S1 * A) * S1 + 2 * S1 @ A @ S1 - GGt) / B, GGt])
        R = jnp.stack([(s2 * self.tr1 / B) * S0, (jnp.sum(S0 * C) * S0 + 2 * S0 @ C @ S0 - GtG) / B, GtG])
        return G, L, R

    def batch_stats(self, W, B):
        """The boxed L_B(W), R_B(W) of shampoo-eos.tex, coded term by term."""
        S0, S1, K0, K1, s2 = self.S0, self.S1, self.K0, self.K1, self.p.sigma2
        L = ((jnp.trace(S1 @ W @ K0 @ W.T) + s2 * jnp.trace(S0)) / B * S1 + (2 / B) * S1 @ W @ K0 @ W.T @ S1
             + (1 - 1 / B) * S1 @ W @ S0 @ S0 @ W.T @ S1)
        R = ((jnp.trace(S0 @ W.T @ K1 @ W) + s2 * jnp.trace(S1)) / B * S0 + (2 / B) * S0 @ W.T @ K1 @ W @ S0
             + (1 - 1 / B) * S0 @ W.T @ S1 @ S1 @ W @ S0)
        return L, R

    def kappa_star(self, B):
        """lambda_max(P_* H) at the noise-only equilibrium (W = 0, L_*, R_*), closed form of the tex."""
        return B / self.p.sigma2 * float(np.sqrt(self.eig0.max() * self.eig1.max() / (self.tr0 * self.tr1)))

    def eta_crit(self, B):
        """Local stability threshold of that equilibrium: eta * kappa_* < 2."""
        return 2 / self.kappa_star(B)

    def side_sharpness(self, inv_sqrt_M, side):
        """lambda_max(L^{-1/2} S1) (side 'L') or lambda_max(R^{-1/2} S0) ('R'), via the similar SPD matrix
        S^{1/2} M^{-1/2} S^{1/2}."""
        Sh = self.S1h if side == "L" else self.S0h
        return jnp.linalg.eigvalsh(Sh @ inv_sqrt_M @ Sh)[-1]


def inv_sqrt(M):
    """(M^{-1/2}, eigenvalues, ok) for a symmetric M; ok is False when M is not numerically positive definite
    (then M^{-1/2} is computed from a placeholder spectrum and must be discarded)."""
    w, Q = jnp.linalg.eigh(0.5 * (M + M.T))
    ok = jnp.all(jnp.isfinite(w)) & (w[0] > 0)
    return (Q / jnp.sqrt(jnp.where(ok, w, 1.0))) @ Q.T, w, ok
