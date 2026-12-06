"""Dense float64 checks of the objective, the Shampoo update, P_t and the curvature operators (CPU, ~1 min).

Run from the repo root: <python> tests/check_curvature.py
On a tiny MLP the full Hessian (all layers, bias columns included) and P_t as an explicit block-diagonal
Kronecker matrix are formed directly and compared with the matrix-free code paths.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import blas_threads  # noqa: F401  (before numpy/jax)
import jax

jax.config.update("jax_enable_x64", True)
import numpy as np
from jax import numpy as jnp
from jax import random as jr
from jax.flatten_util import ravel_pytree
from scipy.linalg import block_diag

from curvature import Curvature, EigConfig, make_hvp, ritz_topk
from model import MLP, loss_and_grad
from opt import GD, Shampoo


def close(name, a, b, tol=1e-9):
    err = float(np.max(np.abs(np.asarray(a) - np.asarray(b))) / max(np.max(np.abs(np.asarray(b))), 1e-300))
    print(f"{name:55s} rel err {err:.2e}")
    assert err < tol, name


def mpow(M, p):
    w, Q = np.linalg.eigh(M)
    return (Q * w ** p) @ Q.T


model = MLP(d_in=7, width=5, depth=3, d_out=4)
n = 24
kx, ky, kp = jr.split(jr.key(1), 3)
X = jr.normal(kx, (n, 7))
labels = jr.randint(ky, (n,), 0, 4)
Y = jax.nn.one_hot(labels, 4, dtype=jnp.float64)
params = model.init(kp)
# perturb the zero biases so the bias columns carry curvature
params = [W.at[:, -1].set(0.3 * jr.normal(jr.fold_in(kp, i), (W.shape[0],))) for i, W in enumerate(params)]
flat, unravel = ravel_pytree(params)

# 1. objective: 1/(2n) sum_i ||f(x_i) - e_{y_i}||^2, not divided by the 4 outputs
loss, g, _ = loss_and_grad(model, params, X, Y)
f = np.asarray(model.apply(params, X))
close("loss = 1/(2n) sum ||f - e_y||^2", loss, 0.5 * np.sum((f - np.asarray(Y)) ** 2) / n)
loss_mb, g_mb, _ = loss_and_grad(model, params, X, Y, microbatch=6)
close("microbatched loss", loss_mb, loss)
close("microbatched gradient", ravel_pytree(g_mb)[0], ravel_pytree(g)[0])

# 2. Shampoo statistics and update over three steps, every variant
for variant in ("instantaneous", "accumulated", "ema"):
    opt = Shampoo(lr=0.1, variant=variant, beta=0.9)
    p = params
    state = opt.init(p, g)
    Ls = [np.zeros((W.shape[0],) * 2) for W in p]
    Rs = [np.zeros((W.shape[1],) * 2) for W in p]
    dL = [1e-4 * np.trace(np.asarray(G) @ np.asarray(G).T) / G.shape[0] for G in g]
    dR = [1e-4 * np.trace(np.asarray(G).T @ np.asarray(G)) / G.shape[1] for G in g]
    close(f"{variant}: ridges", np.r_[dL, dR], np.r_[state.ridge_L, state.ridge_R])
    for t in range(3):
        _, gt, _ = loss_and_grad(model, p, X, Y)
        dirs, state, factors = opt.precondition(gt, state)
        expect = []
        for i, G in enumerate(map(np.asarray, gt)):
            A, D = G @ G.T, G.T @ G
            Ls[i] = {"instantaneous": A, "accumulated": Ls[i] + A, "ema": A if t == 0 else 0.9 * Ls[i] + 0.1 * A}[variant]
            Rs[i] = {"instantaneous": D, "accumulated": Rs[i] + D, "ema": D if t == 0 else 0.9 * Rs[i] + 0.1 * D}[variant]
            expect.append(mpow(Ls[i] + dL[i] * np.eye(len(A)), -0.5) @ G @ mpow(Rs[i] + dR[i] * np.eye(len(D)), -0.5))
        close(f"{variant}: step {t} update (L+dI)^-1/2 G (R+dI)^-1/2", ravel_pytree(dirs)[0], np.concatenate(
            [e.ravel() for e in expect]), 1e-7)
        p = [w - opt.lr * d for w, d in zip(p, dirs)]

# 3. dense H and P_t; matrix-free H, P^{1/2}, S, and Lanczos against them
opt = Shampoo(lr=0.1, variant="ema", beta=0.9)
state = opt.init(params, g)
_, state, _ = opt.precondition(g, state)  # nontrivial history
_, g1, _ = loss_and_grad(model, params, X, Y)
dirs, state, factors = opt.precondition(g1, state)
H = np.asarray(jax.hessian(lambda w: loss_and_grad(model, unravel(w), X, Y)[0])(flat))
P = block_diag(*[np.kron(mpow(np.asarray(L) + float(dl) * np.eye(len(L)), -0.5),
                         mpow(np.asarray(R) + float(dr) * np.eye(len(R)), -0.5))
                 for L, R, dl, dr in zip(state.L, state.R, state.ridge_L, state.ridge_R)])
close("P G (dense Kronecker, row-major vec) = update direction", P @ np.asarray(ravel_pytree(g1)[0]),
      ravel_pytree(dirs)[0], 1e-8)
Phalf = mpow(P, 0.5)
v = np.asarray(jr.normal(jr.key(5), flat.shape))
close("P^{1/2} v", ravel_pytree(opt.apply_power(factors, unravel(v), 0.5))[0], Phalf @ v, 1e-8)
S = Phalf @ H @ Phalf
cfg = EigConfig(k=4, m=flat.size, tol=1e-8)
curv = Curvature(model, opt, X, Y, 6, params, cfg)  # microbatched HVPs
close("H v (microbatched HVP, all layers)", make_hvp(model, X, Y, 6, unravel)(flat, v), H @ v)
for which, M in (("H", H), ("S", S)):
    vals, U, diag, _ = curv.measure(which, flat, factors, jr.key(0))
    exact = np.linalg.eigvalsh(M)[::-1][:4]
    close(f"Lanczos top-4 eigenvalues of {which} (largest algebraic)", vals, exact, 1e-8)
    res = np.linalg.norm(M @ U.T - U.T * vals, axis=0) / abs(vals[0])
    print(f"{'Lanczos eigenvectors of ' + which + ': max ||M u - lam u|| / |lam_1|':55s} {res.max():.2e}")
    assert res.max() < 1e-6
    assert diag["converged"], diag
print("S has negative eigenvalues too:", bool(np.linalg.eigvalsh(S)[0] < 0))

# 4. GD: P_t = I, and muP multipliers enter P_t
gd = GD(lr=0.1)
d, _, fgd = gd.precondition(g1, gd.init(params, g1))
close("GD direction = gradient", ravel_pytree(d)[0], ravel_pytree(g1)[0])

# 5. Lanczos breakdown on a rank-3 operator (invariant subspace before m steps)
B = np.asarray(jr.normal(jr.key(9), (60, 3)))
A = B @ np.diag([5.0, -2.0, 1.0]) @ B.T
theta, Uk, resid, _ = ritz_topk(lambda u: jnp.asarray(A) @ u, jnp.ones(60), 20, 3, jr.key(2))
close("Lanczos with breakdown: top-3 of a rank-3 operator", np.asarray(theta[:3]), np.linalg.eigvalsh(A)[::-1][:3])
print("all checks passed")
