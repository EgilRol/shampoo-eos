"""Top eigenpairs of the raw Hessian H_t and the preconditioned Hessian S_t = P_t^{1/2} H_t P_t^{1/2}.

H_t is the full-batch Hessian of the training loss over all parameters in the flat (row-major, layer
order) vector, so blocks coupling different layers are included. Products are forward-over-reverse
(jvp of grad) per microbatch, summed and divided by n: the same objective as training. In S_t the
optimizer factors are constants (closed over, never differentiated), the ridge is included, and the
learning rate is not: the stability diagnostic is lr * lambda_max(S_t) against 2.
(Reference code often calls the inverse of our P_t "the preconditioner" and measures P^{-1/2} H P^{-1/2}.)

Eigensolver: Lanczos with full reorthogonalization (two Gram-Schmidt passes against every previous
basis vector), jitted with a fixed Krylov dimension m. On breakdown (beta ~ 0, an invariant subspace)
the next basis vector is a fresh random vector orthogonalized against the basis, with beta = 0, so the
tridiagonal matrix stays exact. The top-k Ritz pairs by algebraic value are returned with explicit
residuals ||A u - theta u|| (k extra products). If max_i residual_i / |theta_1| > tol, Lanczos restarts
from the sum of the current top-k Ritz vectors, at most max_restarts times; unconverged results are
returned and flagged, never dropped. Warm start (as in Central Flows): the start vector is the sum of
the previous measurement's top-k eigenvectors plus a random component of relative size warm_noise.
"""
from dataclasses import dataclass
import time

import jax
import numpy as np
from jax import numpy as jnp
from jax import random as jr
from jax.flatten_util import ravel_pytree

from model import batch_sum, squared_error_sum


@dataclass(frozen=True)
class EigConfig:
    k: int = 5                 # eigenpairs per operator (stored with their eigenvectors)
    m: int = 60                # Lanczos basis size per (re)start
    tol: float = 1e-6          # converged when max_i ||A u_i - theta_i u_i|| / |theta_1| <= tol
    max_restarts: int = 4
    warm_start: bool = True
    warm_noise: float = 0.1


def make_hvp(model, x, y, microbatch, unravel):
    """v -> H(w) v for the flat parameter vector w; full-batch training loss."""
    n = x.shape[0]

    def hvp(flat, v):
        def mb(xb, yb):
            g = jax.grad(lambda f: squared_error_sum(model, unravel(f), xb, yb))
            return jax.jvp(g, (flat,), (v,))[1]
        return batch_sum(mb, x, y, microbatch) / n

    return hvp


def lanczos(matvec, v0, m, key):
    """m-step Lanczos with full reorthogonalization. Returns (alphas, betas, V) with V of shape (m, q)."""
    q = v0.shape[0]
    V = jnp.zeros((m + 1, q), v0.dtype).at[0].set(v0 / jnp.linalg.norm(v0))
    alphas = jnp.zeros(m, v0.dtype)
    betas = jnp.zeros(m, v0.dtype)
    keys = jr.split(key, m)

    def orth(V, w):
        for _ in range(2):
            w = w - V.T @ (V @ w)
        return w

    def body(j, carry):
        V, alphas, betas = carry
        w = matvec(V[j])
        alpha = jnp.vdot(V[j], w)
        w = orth(V, w)  # rows > j are still zero, so this projects onto span(V[:j+1]) only
        beta = jnp.linalg.norm(w)
        scale = jnp.maximum(jnp.abs(alpha), jnp.max(jnp.abs(alphas)))
        broke = beta <= 1e-10 * jnp.maximum(scale, 1e-300)
        r = orth(V, jr.normal(keys[j], (q,), v0.dtype))
        nxt = jnp.where(broke, r / jnp.linalg.norm(r), w / jnp.where(broke, 1.0, beta))
        return V.at[j + 1].set(nxt), alphas.at[j].set(alpha), betas.at[j].set(jnp.where(broke, 0.0, beta))

    V, alphas, betas = jax.lax.fori_loop(0, m, body, (V, alphas, betas))
    return alphas, betas, V[:m]


def ritz_topk(matvec, v0, m, k, key):
    alphas, betas, V = lanczos(matvec, v0, m, key)
    T = jnp.diag(alphas) + jnp.diag(betas[:-1], 1) + jnp.diag(betas[:-1], -1)
    theta, Y = jnp.linalg.eigh(T)
    theta, Y = theta[::-1], Y[:, ::-1]
    U = (V.T @ Y[:, :k]).T
    U = U / jnp.linalg.norm(U, axis=1, keepdims=True)
    AU = jax.vmap(matvec)(U)
    resid = jnp.linalg.norm(AU - theta[:k, None] * U, axis=1)
    return theta, U, resid, jnp.min(jnp.where(jnp.arange(m) < m - 1, betas, jnp.inf))


class Curvature:
    """Online/offline top-k eigensolver for H_t and S_t, sharing the training objective."""

    def __init__(self, model, opt, x, y, microbatch, params_template, cfg: EigConfig):
        self.cfg, self.opt = cfg, opt
        _, self.unravel = ravel_pytree(params_template)
        self.q = sum(p.size for p in params_template)
        hvp = make_hvp(model, x, y, microbatch, self.unravel)
        self.x, self.y = x, y

        def op_raw(flat, factors, v):
            return hvp(flat, v)

        def op_pre(flat, factors, v):
            half = lambda u: ravel_pytree(opt.apply_power(factors, self.unravel(u), 0.5))[0]
            return half(hvp(flat, half(v)))

        def solve(op):
            @jax.jit
            def f(flat, factors, v0, key):
                return ritz_topk(lambda v: op(flat, factors, v), v0, cfg.m, cfg.k, key)
            return f

        self._solve = dict(H=solve(op_raw), S=solve(op_pre))

    def measure(self, which, flat, factors, key, prev=None):
        """Top-k eigenpairs of H ('H') or S ('S') at flat params with frozen factors.

        prev: (k, q) eigenvectors from the previous measurement, for the warm start and sign alignment.
        Returns (eigenvalues (k,), eigenvectors (k, q), diagnostics dict, ritz values of the last start).
        """
        cfg = self.cfg
        k0, key = jr.split(key)
        noise = jr.normal(k0, (self.q,), flat.dtype)
        warm = cfg.warm_start and prev is not None and np.all(np.isfinite(prev))
        if warm:
            base = jnp.asarray(prev).sum(0)
            v0 = base / jnp.linalg.norm(base) + cfg.warm_noise * noise / jnp.linalg.norm(noise)
        else:
            v0 = noise
        started = time.perf_counter()
        restarts = 0
        while True:
            key, sub = jr.split(key)
            theta, U, resid, min_beta = jax.block_until_ready(self._solve[which](flat, factors, v0, sub))
            theta, U, resid = np.asarray(theta), np.asarray(U), np.asarray(resid)
            rel = resid / max(abs(theta[0]), 1e-300)
            finite = np.all(np.isfinite(theta)) and np.all(np.isfinite(U))
            converged = bool(finite and rel.max() <= cfg.tol)
            if converged or not finite or restarts >= cfg.max_restarts:
                break
            restarts += 1
            v0 = jnp.asarray(U.sum(0))
        evals = theta[:cfg.k].copy()
        if prev is not None and np.all(np.isfinite(prev)):  # align signs with the previous eigenvectors
            U = U * np.where(np.sum(U * prev, axis=1) < 0, -1.0, 1.0)[:, None]
        else:  # otherwise make each vector's largest-magnitude entry positive
            U = U * np.sign(U[np.arange(len(U)), np.abs(U).argmax(1)])[:, None]
        diag = dict(converged=converged, finite=bool(finite), restarts=restarts,
                    matvecs=(restarts + 1) * (cfg.m + cfg.k), residual=resid.tolist(),
                    rel_residual=rel.tolist(), min_beta=float(min_beta), warm_start=bool(warm),
                    seconds=time.perf_counter() - started)
        if prev is not None and np.all(np.isfinite(prev)):
            diag["overlap_prev_top1"] = float(abs(U[0] @ prev[0]))
        return evals, U, diag, theta
