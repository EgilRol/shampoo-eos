"""Linear-regression model of shampoo-eos.tex in closed form (numpy, float64; no sampling anywhere).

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
components() computes the three terms from the expanded form; batch_stats() codes the boxed L_B, R_B
independently, so their agreement is a real check of the decomposition.

Covariances: eigenvalues log-spaced from 1 down to 1/cond, rescaled so tr(S_j) = N, rotated by independent
Haar-random orthogonal matrices. W_0 has i.i.d. Gaussian entries, rescaled so R(W_0) = init_loss.
Everything is drawn from default_rng(seed) in a fixed order (Q0, Q1, W0).
"""
from dataclasses import dataclass

import numpy as np

COMPONENTS = ("noise", "sampling", "mean")


@dataclass(frozen=True)
class Problem:
    n: int = 8  # N: W is N x N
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
        self.S0, self.S1 = sym((Q0 * self.eig0) @ Q0.T), sym((Q1 * self.eig1) @ Q1.T)
        self.tr0, self.tr1 = np.trace(self.S0), np.trace(self.S1)
        self.K0 = self.tr0 * self.S0 + 2 * self.S0 @ self.S0
        self.K1 = self.tr1 * self.S1 + 2 * self.S1 @ self.S1
        self.S0h, self.S1h = _spd_pow(self.S0, 0.5), _spd_pow(self.S1, 0.5)
        W = rng.standard_normal((n, n))
        self.W0 = W * np.sqrt(p.init_loss / self.excess(W))

    def excess(self, W):
        return 0.5 * float(np.sum((self.S1 @ W) * (W @ self.S0)))  # 1/2 tr(W^T S1 W S0)

    def grad(self, W):
        return self.S1 @ W @ self.S0

    def components(self, W, B):
        """Population gradient and the three-term decomposition of L_B(W), R_B(W)."""
        S0, S1, s2 = self.S0, self.S1, self.p.sigma2
        G = S1 @ W @ S0
        A, C = W @ self.K0 @ W.T, W.T @ self.K1 @ W
        GGt, GtG = G @ G.T, G.T @ G
        L = dict(noise=(s2 * self.tr0 / B) * S1, mean=GGt,
                 sampling=(np.sum(S1 * A) * S1 + 2 * S1 @ A @ S1 - GGt) / B)
        R = dict(noise=(s2 * self.tr1 / B) * S0, mean=GtG,
                 sampling=(np.sum(S0 * C) * S0 + 2 * S0 @ C @ S0 - GtG) / B)
        return G, L, R

    def batch_stats(self, W, B):
        """The boxed L_B(W), R_B(W) of shampoo-eos.tex, coded term by term."""
        S0, S1, K0, K1, s2 = self.S0, self.S1, self.K0, self.K1, self.p.sigma2
        L = ((np.trace(S1 @ W @ K0 @ W.T) + s2 * np.trace(S0)) / B * S1 + (2 / B) * S1 @ W @ K0 @ W.T @ S1
             + (1 - 1 / B) * S1 @ W @ S0 @ S0 @ W.T @ S1)
        R = ((np.trace(S0 @ W.T @ K1 @ W) + s2 * np.trace(S1)) / B * S0 + (2 / B) * S0 @ W.T @ K1 @ W @ S0
             + (1 - 1 / B) * S0 @ W.T @ S1 @ S1 @ W @ S0)
        return L, R

    def eta_crit(self, B):
        """Local stability threshold of the noise-only equilibrium (W = 0, L_*, R_*)."""
        return 2 / self.kappa_star(B)

    def kappa_star(self, B):
        return B / self.p.sigma2 * np.sqrt(self.eig0.max() * self.eig1.max() / (self.tr0 * self.tr1))

    def side_sharpness(self, inv_sqrt, side):
        """lambda_max(L^{-1/2} S1) (side 'L') or lambda_max(R^{-1/2} S0) ('R'), via the similar SPD matrix
        S^{1/2} M^{-1/2} S^{1/2}."""
        Sh = self.S1h if side == "L" else self.S0h
        return float(np.linalg.eigvalsh(Sh @ inv_sqrt @ Sh)[-1])


def inv_sqrt(M):
    """M^{-1/2} of a symmetric matrix and its eigenvalues; None when M is not numerically positive definite."""
    w, Q = np.linalg.eigh(0.5 * (M + M.T))
    if not (np.all(np.isfinite(w)) and w[0] > 0):
        return None, w
    return (Q / np.sqrt(w)) @ Q.T, w
