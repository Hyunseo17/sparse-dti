"""Tensor components follow DIPY lower-triangular order, with tensor values and MD scaled by 1000."""
import numpy as np

ORDER = ("Dxx", "Dxy", "Dyy", "Dxz", "Dyz", "Dzz")


def lowtri_to_matrix(d):
    dxx, dxy, dyy, dxz, dyz, dzz = np.moveaxis(d, -1, 0)
    row0 = np.stack([dxx, dxy, dxz], -1)
    row1 = np.stack([dxy, dyy, dyz], -1)
    row2 = np.stack([dxz, dyz, dzz], -1)
    return np.stack([row0, row1, row2], -2)


def tensor_maps(d, eps=1e-8):
    """Derive FA, MD and the principal direction from the eigenvalues and eigenvectors of each tensor."""
    w, v = np.linalg.eigh(lowtri_to_matrix(d).astype(np.float64))
    w = np.clip(w, 0, None)
    md = w.mean(-1)
    num = ((w - md[..., None]) ** 2).sum(-1)
    den = (w ** 2).sum(-1)
    fa = np.sqrt(1.5 * num / np.maximum(den, eps))
    fa = np.where(den > eps, fa, 0.0)
    evec = v[..., :, -1]
    return fa.astype(np.float32), md.astype(np.float32), evec.astype(np.float32)


def angular_error_deg(v1, v2, eps=1e-8):
    dot = np.abs((v1 * v2).sum(-1))
    norms = np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1)
    cos = np.clip(dot / np.maximum(norms, eps), 0.0, 1.0)
    return np.degrees(np.arccos(cos))


def chol_to_lowtri_torch(p, eps=1e-6):
    import torch
    import torch.nn.functional as F
    l11 = F.softplus(p[..., 0]) + eps
    l21 = p[..., 1]
    l22 = F.softplus(p[..., 2]) + eps
    l31 = p[..., 3]
    l32 = p[..., 4]
    l33 = F.softplus(p[..., 5]) + eps
    return torch.stack([
        l11 * l11,
        l11 * l21,
        l21 * l21 + l22 * l22,
        l11 * l31,
        l21 * l31 + l22 * l32,
        l31 * l31 + l32 * l32 + l33 * l33,
    ], -1)
