"""Import first, before numpy/jax (as cbs-long-runs' pretrain.py imports xla_flags first).

LAPACK eigh on 65x65 / 193x193 factors took ~1 s with OpenBLAS's default thread pool on a loaded node
(threads spin-wait) and ~0.3 / 3 ms single-threaded. These matrices are far too small to benefit from
BLAS threads, so pin them to one unless the caller set them explicitly."""
import os

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")
