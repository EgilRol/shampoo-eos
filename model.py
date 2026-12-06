"""Tanh MLP whose layers are stored as matrices W = [weight | bias] of shape (fan_out, fan_in + 1).

The bias is the last column, so Shampoo's left/right factors and every curvature product use one
parameter convention: layer l acts as h -> W_l [h; 1]. Parameters are a list of these matrices,
flattened row-major in layer order (jax.flatten_util.ravel_pytree) for curvature vectors.
Initialization: weight entries N(0, 1/fan_in), fan_in excluding the bias; bias column zero.

Loss: L(w) = 1/(2n) sum_i ||f_w(x_i) - e_{y_i}||^2, summed over output coordinates and averaged
over examples only. Sums are accumulated over physical microbatches and divided by n once, so
microbatching changes rounding but not the objective or its derivatives.
"""
from dataclasses import dataclass

import jax
from jax import numpy as jnp
from jax import random as jr


@dataclass(frozen=True)
class Param:
    """As in cbs-long-runs transformer.Param: shape and init std of one layer matrix."""
    shape: tuple[int, int]
    std: float


@dataclass(frozen=True)
class MLP:
    d_in: int = 192
    width: int = 64
    depth: int = 5  # hidden layers
    d_out: int = 4

    @property
    def specs(self) -> list[Param]:
        fan_ins = [self.d_in] + [self.width] * self.depth
        fan_outs = [self.width] * self.depth + [self.d_out]
        return [Param((o, i + 1), i ** -0.5) for i, o in zip(fan_ins, fan_outs)]

    @property
    def n_params(self) -> int:
        return sum(s.shape[0] * s.shape[1] for s in self.specs)

    def init(self, key, dtype=jnp.float64):
        params = []
        for spec, k in zip(self.specs, jr.split(key, len(self.specs))):
            w = spec.std * jr.normal(k, (spec.shape[0], spec.shape[1] - 1), dtype=dtype)
            params.append(jnp.concatenate([w, jnp.zeros((spec.shape[0], 1), dtype)], axis=1))
        return params

    def apply(self, params, x, return_acts=False):
        acts = []
        h = x
        for i, W in enumerate(params):
            z = h @ W[:, :-1].T + W[:, -1]
            h = jnp.tanh(z) if i < len(params) - 1 else z
            acts.append(h)
        return (h, acts) if return_acts else h


def batch_sum(fn, x, y, microbatch):
    """sum over microbatches of fn(x_mb, y_mb) (a pytree of sums); x, y may be pytrees whose
    leaves share a leading example axis. microbatch <= 0 means one batch."""
    n = jax.tree.leaves(x)[0].shape[0]
    if microbatch <= 0 or microbatch >= n:
        return fn(x, y)
    if n % microbatch:
        raise ValueError(f"microbatch {microbatch} must divide n = {n}")
    k = n // microbatch
    split = lambda t: jax.tree.map(lambda a: a.reshape(k, microbatch, *a.shape[1:]), t)
    xs, ys = split(x), split(y)
    first = fn(*jax.tree.map(lambda a: a[0], (xs, ys)))

    def body(acc, xy):
        return jax.tree.map(jnp.add, acc, fn(*xy)), None

    return jax.lax.scan(body, first, jax.tree.map(lambda a: a[1:], (xs, ys)))[0]


def squared_error_sum(model, params, x, y):
    """0.5 * sum_i ||f(x_i) - y_i||^2 (not yet divided by n)."""
    return 0.5 * jnp.sum((model.apply(params, x) - y) ** 2)


def loss_and_grad(model, params, x, y, microbatch=0):
    """Full-batch loss, exact full-batch gradient and per-layer activation RMS."""
    n = x.shape[0]

    def mb(xb, yb):
        def f(p):
            out, acts = model.apply(p, xb, return_acts=True)
            return 0.5 * jnp.sum((out - yb) ** 2), [jnp.sum(a ** 2) / a.shape[1] for a in acts]
        (s, act_sq), g = jax.value_and_grad(f, has_aux=True)(params)
        return s, g, act_sq

    s, g, act_sq = batch_sum(mb, x, y, microbatch)
    return s / n, jax.tree.map(lambda a: a / n, g), [jnp.sqrt(a / n) for a in act_sq]


def evaluate(model, params, x, y_onehot, labels, microbatch=0):
    """(loss, accuracy) on a split, with the training objective's normalization."""
    def mb(xb, yb):
        out = model.apply(params, xb)
        return 0.5 * jnp.sum((out - yb[0]) ** 2), jnp.sum(jnp.argmax(out, -1) == yb[1])
    s, correct = batch_sum(mb, x, (y_onehot, labels), microbatch)
    return s / x.shape[0], correct / x.shape[0]
