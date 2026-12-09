"""Transfer (distillation) set construction.

The teacher can label any input, so the student does not have to be fitted on the
teacher's training points only.  Following the model-compression literature
(Bucilua et al., 2006), the real inputs are complemented with synthetic ones:
each synthetic point is a real row in which every feature is replaced, with
probability q, by an independent draw from that feature's empirical marginal.

q = 0  -> on-manifold copies of real rows,
q = 1  -> product of the marginals (fully independent inputs, the measure under which
          the PCE basis is orthonormal and Sobol' indices are defined).
"""
import numpy as np


def swap_augment(X, n_new, q, rng):
    n, d = X.shape
    out = X[rng.integers(0, n, n_new)].copy()
    for j in range(d):
        m = rng.random(n_new) < q
        out[m, j] = X[rng.integers(0, n, int(m.sum())), j]
    return out


def build_transfer(X_fit, teacher, n_total, q, rng, include_real=True):
    """Return (X_T, z_T): transfer inputs and the teacher's logits on them."""
    parts = [X_fit] if include_real else []
    n_new = n_total - (len(X_fit) if include_real else 0)
    if n_new > 0:
        parts.append(swap_augment(X_fit, n_new, q, rng))
    X_T = np.vstack(parts)
    return X_T, teacher.logit(X_T)
