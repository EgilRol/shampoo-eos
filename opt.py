"""Full-batch gradient descent and Shampoo with exponent 1/2 on each side.

For a layer W in R^{m x d} (bias as last column) with full-batch gradient G_t:
    A_t = G_t G_t^T,  D_t = G_t^T G_t
    instantaneous: L_t = A_t                          R_t = D_t
    accumulated:   L_t = sum_{s<=t} A_s               R_t = sum_{s<=t} D_s
    ema:           L_t = beta L_{t-1} + (1-beta) A_t,  L_0 = A_0 (no bias correction); R likewise
    frozen:        L_t = L*, R_t = R* for every t: the statistics a source Shampoo run used for its update
                   at step frozen_step (including that step's gradient), with the source's ridges, so the
                   frozen P equals the source's P_{frozen_step} exactly (replay.frozen_factors)
    W_{t+1} = W_t - lr * (L_t + dL I)^{-1/2} G_t (R_t + dR I)^{-1/2}
The current gradient enters the statistics before the update. Standard Shampoo uses exponent 1/4;
this experiment deliberately uses 1/2 (EXPONENT), matching the theory. No grafting, momentum or
scalar normalization.

P_t is the linear map applied to the gradient, w_{t+1} = w_t - lr P_t grad L(w_t); the learning rate
is outside P_t. Per layer P_t[E] = c (L + dL)^{-1/2} E (R + dR)^{-1/2}, block diagonal across layers,
and P_t^a[E] = c^a (L + dL)^{-a/2} E (R + dR)^{-a/2}. c is the per-layer learning-rate multiplier:
1 for Shampoo (the exponent-1/2 update is homogeneous of degree -1 in the gradient, so muP's
spectral scaling needs no width-dependent multiplier) and for GD (P_t = I) unless GD.mup is set.

Matrix powers come from an eigendecomposition of each factor every step. Numerical fallback:
eigenvalues of L or R below zero (roundoff on a PSD matrix) are clamped to zero before the ridge
is added; the clamp count and the most negative raw eigenvalue are logged every step.

Ridges are fixed at the first step of a fresh run: dL = ridge_rel * tr(A_0)/m, dR = ridge_rel *
tr(D_0)/d, unless given explicitly. Fallback: if tr(A_0)/m is zero (a layer with zero gradient),
the ridge is ridge_floor and the layer's ridge_fallback flag is set. Ridges are stored in the
optimizer state and checkpoints and never change afterwards.
"""
from dataclasses import dataclass
from typing import Literal, NamedTuple

import jax
from jax import numpy as jnp

EXPONENT = 0.5


class GDState(NamedTuple):
    count: jax.Array
    prev_update: list  # previous parameter update w_t - w_{t-1} (zeros before the first step)


class ShampooState(NamedTuple):
    count: jax.Array
    L: list
    R: list
    ridge_L: jax.Array        # (layers,)
    ridge_R: jax.Array
    ridge_fallback: jax.Array  # (layers,) bool: ridge_floor used
    prev_update: list


@dataclass(frozen=True)
class GD:
    lr: float
    mup: bool = False  # per-layer multipliers fan_out/fan_in (spectral muP for SGD); then P_t = diag(c)
    name = "gd"

    def multipliers(self, params):
        return [(W.shape[0] / (W.shape[1] - 1)) if self.mup else 1.0 for W in params]

    def init(self, params, grads0):
        return GDState(count=jnp.array(0, jnp.int32), prev_update=jax.tree.map(jnp.zeros_like, params))

    def precondition(self, grads, state):
        """(P_t G_t per layer, state with count advanced, factors describing P_t)."""
        c = self.multipliers(grads)
        factors = dict(mult=jnp.asarray(c, grads[0].dtype))
        dirs = [ci * g for ci, g in zip(c, grads)]
        return dirs, state._replace(count=state.count + 1), factors

    @staticmethod
    def apply_power(factors, E, a):
        return [factors["mult"][i] ** a * e for i, e in enumerate(E)]

    @staticmethod
    def factor_logs(factors):
        return dict(P_opnorm=factors["mult"], P_min=factors["mult"])


def _sym(M):
    return 0.5 * (M + M.T)


def _power(Q, evals, ridge, p):
    """Q diag((evals + ridge)^p) Q^T."""
    return (Q * (evals + ridge) ** p) @ Q.T


@dataclass(frozen=True)
class Shampoo:
    lr: float
    variant: Literal["instantaneous", "accumulated", "ema", "frozen"] = "ema"
    beta: float = 0.99
    ridge_rel: float = 1e-4
    ridge_left: float | None = None   # explicit dL for every layer, overriding ridge_rel
    ridge_right: float | None = None  # explicit dR for every layer
    ridge_floor: float = 1e-30
    frozen_from: str | None = None  # frozen: source run directory
    frozen_step: int = 0            # frozen: source step t whose L_t, R_t (and P_t) are used
    name = "shampoo"

    def __post_init__(self):
        if self.variant == "ema" and not 0 < self.beta < 1:
            raise ValueError("EMA Shampoo needs 0 < beta < 1")
        if self.ridge_rel <= 0 and (self.ridge_left is None or self.ridge_right is None):
            raise ValueError("ridge_rel must be positive unless both ridges are given explicitly")
        if (self.variant == "frozen") != (self.frozen_from is not None):
            raise ValueError("frozen_from is required by, and only allowed for, the frozen variant")
        if self.variant == "frozen" and (self.ridge_left is not None or self.ridge_right is not None):
            raise ValueError("the frozen variant takes its ridges from the source run")

    def init(self, params, grads0, frozen=None):
        """Zero statistics and the fixed ridges, computed from the step-0 gradient G_0. For the frozen
        variant, frozen = dict(L, R, ridge_L, ridge_R, ridge_fallback) from the source run."""
        if self.variant == "frozen":
            if frozen is None:
                raise ValueError("the frozen variant needs the source factors (replay.initial_state)")
            return ShampooState(
                count=jnp.array(0, jnp.int32), L=[jnp.asarray(M) for M in frozen["L"]],
                R=[jnp.asarray(M) for M in frozen["R"]], ridge_L=jnp.asarray(frozen["ridge_L"]),
                ridge_R=jnp.asarray(frozen["ridge_R"]), ridge_fallback=jnp.asarray(frozen["ridge_fallback"]),
                prev_update=jax.tree.map(jnp.zeros_like, params))
        def ridge(M, n, explicit):
            if explicit is not None:
                return jnp.asarray(explicit, M.dtype), jnp.array(False)
            r = self.ridge_rel * jnp.trace(M) / n
            ok = jnp.isfinite(r) & (r > 0)
            return jnp.where(ok, r, self.ridge_floor), ~ok

        left = [ridge(g @ g.T, g.shape[0], self.ridge_left) for g in grads0]
        right = [ridge(g.T @ g, g.shape[1], self.ridge_right) for g in grads0]
        return ShampooState(
            count=jnp.array(0, jnp.int32),
            L=[jnp.zeros((W.shape[0],) * 2, W.dtype) for W in params],
            R=[jnp.zeros((W.shape[1],) * 2, W.dtype) for W in params],
            ridge_L=jnp.stack([r for r, _ in left]), ridge_R=jnp.stack([r for r, _ in right]),
            ridge_fallback=jnp.stack([a | b for (_, a), (_, b) in zip(left, right)]),
            prev_update=jax.tree.map(jnp.zeros_like, params))

    def _accumulate(self, old, new, count):
        if self.variant == "frozen":
            return old
        if self.variant == "instantaneous":
            return new
        if self.variant == "accumulated":
            return old + new
        return jnp.where(count == 0, new, self.beta * old + (1 - self.beta) * new)

    def precondition(self, grads, state):
        L = [_sym(self._accumulate(Lo, g @ g.T, state.count)) for Lo, g in zip(state.L, grads)]
        R = [_sym(self._accumulate(Ro, g.T @ g, state.count)) for Ro, g in zip(state.R, grads)]
        eL = [jnp.linalg.eigh(M) for M in L]
        eR = [jnp.linalg.eigh(M) for M in R]
        factors = dict(
            mult=jnp.ones(len(grads), grads[0].dtype),
            L_raw=[e[0] for e in eL], L_Q=[e[1] for e in eL],
            R_raw=[e[0] for e in eR], R_Q=[e[1] for e in eR],
            ridge_L=state.ridge_L, ridge_R=state.ridge_R)
        dirs = self.apply_power(factors, grads, 1.0)
        return dirs, state._replace(count=state.count + 1, L=L, R=R), factors

    @staticmethod
    def apply_power(factors, E, a):
        """P_t^a applied to per-layer matrices E: c^a (L + dL)^{-a/2} E (R + dR)^{-a/2}."""
        out = []
        for i, e in enumerate(E):
            lam_L = jnp.maximum(factors["L_raw"][i], 0.0)
            lam_R = jnp.maximum(factors["R_raw"][i], 0.0)
            left = _power(factors["L_Q"][i], lam_L, factors["ridge_L"][i], -a / 2)
            right = _power(factors["R_Q"][i], lam_R, factors["ridge_R"][i], -a / 2)
            out.append(factors["mult"][i] ** a * (left @ e @ right))
        return out

    @staticmethod
    def factor_logs(factors):
        """Per-layer statistics of L_t, R_t (raw, before the ridge) and of P_t."""
        rows = {}
        for side in "LR":
            raw = factors[f"{side}_raw"]
            rows[f"{side}_trace"] = jnp.stack([e.sum() for e in raw])
            rows[f"{side}_eig_min"] = jnp.stack([e[0] for e in raw])
            rows[f"{side}_eig_max"] = jnp.stack([e[-1] for e in raw])
            rows[f"{side}_neg_clamped"] = jnp.stack([jnp.sum(e < 0) for e in raw])
        lo_L = jnp.maximum(rows["L_eig_min"], 0) + factors["ridge_L"]
        lo_R = jnp.maximum(rows["R_eig_min"], 0) + factors["ridge_R"]
        hi_L = jnp.maximum(rows["L_eig_max"], 0) + factors["ridge_L"]
        hi_R = jnp.maximum(rows["R_eig_max"], 0) + factors["ridge_R"]
        rows["P_opnorm"] = factors["mult"] / jnp.sqrt(lo_L * lo_R)  # largest eigenvalue of P_t's block
        rows["P_min"] = factors["mult"] / jnp.sqrt(hi_L * hi_R)     # smallest
        return rows


def describe(opt) -> str:
    if isinstance(opt, GD):
        return "gd-mup" if opt.mup else "gd"
    return f"shampoo-{opt.variant}" + (f"{opt.beta:g}" if opt.variant == "ema" else "")
