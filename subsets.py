"""Choose well-conditioned direction sets, using antipodal farthest-point sampling as a fallback."""
import numpy as np


def dti_design(g):
    x, y, z = g.T
    return np.stack([x * x, 2 * x * y, y * y, 2 * x * z, 2 * y * z, z * z], 1)


def is_well_conditioned(g, max_cond=100.0):
    return np.linalg.cond(dti_design(g)) < max_cond


def spread_subset(bvecs, n, start=0):
    g = bvecs / np.linalg.norm(bvecs, axis=1, keepdims=True)
    chosen = [start]
    max_cos = np.abs(g @ g[start])
    max_cos[start] = np.inf
    while len(chosen) < n:
        nxt = int(np.argmin(max_cos))
        chosen.append(nxt)
        max_cos = np.maximum(max_cos, np.abs(g @ g[nxt]))
        max_cos[chosen] = np.inf
    return np.sort(np.array(chosen))


def random_subset(bvecs, n, rng, max_cond=100.0, tries=50):
    for _ in range(tries):
        idx = rng.choice(len(bvecs), n, replace=False)
        if is_well_conditioned(bvecs[idx], max_cond):
            return np.sort(idx)
    return spread_subset(bvecs, n, start=int(rng.integers(len(bvecs))))
