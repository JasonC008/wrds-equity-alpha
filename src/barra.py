"""Differentiable Barra-style risk-factor neutralization layer.

Projects raw cross-sectional scores z (B, N) onto the nullspace of
B_risk (B, N, K) = [1, FF11 sector dummies, beta_12m, log_mcap, ivol_12m],
with exact L1 gross-exposure scaling and single-stock weight caps.
"""

from __future__ import annotations

import numpy as np
import torch


def _orth_project_barra_torch(
    z: torch.Tensor,
    B: torch.Tensor,
    mask: torch.Tensor,
    ridge: float = 1e-4,
) -> torch.Tensor:
    """Orthogonally project z (B, N) onto {w: B^T w = 0, w[~mask] = 0}."""
    m = mask.unsqueeze(-1)  # (B, N, 1)
    z_m = z * mask
    B_m = B * m  # (B, N, K)
    K = B_m.size(-1)
    eye = torch.eye(K, device=B.device, dtype=B.dtype).unsqueeze(0)
    gram = torch.bmm(B_m.transpose(1, 2), B_m) + ridge * eye  # (B, K, K)
    rhs = torch.bmm(B_m.transpose(1, 2), z_m.unsqueeze(-1))  # (B, K, 1)
    lam = torch.linalg.solve(gram, rhs)  # (B, K, 1)
    proj = z_m - torch.bmm(B_m, lam).squeeze(-1)
    return proj * mask


def project_barra_neutral_torch(
    raw_scores: torch.Tensor,
    B: torch.Tensor,
    eligible: torch.Tensor,
    gross_target: float = 2.0,
    max_abs_w: float = 0.025,
    n_iters: int = 2,
) -> torch.Tensor:
    """Differentiable Barra-neutral, gross-scaled, capped portfolio projector.

    Args:
        raw_scores: (batch, N) unbounded conviction scores.
        B: (batch, N, K) risk exposure matrix [1, sector dummies, beta, size, ivol].
        eligible: (batch, N) bool or 0/1 mask.
        gross_target: target sum(|w_i|), default 2.0 (+100% long / -100% short).
        max_abs_w: single-stock cap (default 0.025 = 2.5%).
        n_iters: alternating cap + exact orthogonal projection iterations.
    """
    mask = eligible.to(dtype=raw_scores.dtype)
    w = _orth_project_barra_torch(raw_scores, B, mask)
    l1 = w.abs().sum(dim=1, keepdim=True).clamp(min=1e-6)
    w = w * (gross_target / l1)

    for _ in range(n_iters):
        w = w.clamp(min=-max_abs_w, max=max_abs_w)
        w = _orth_project_barra_torch(w, B, mask)
        l1 = w.abs().sum(dim=1, keepdim=True).clamp(min=1e-6)
        w = w * (gross_target / l1)

    return w


def project_barra_neutral_np(
    raw_scores: np.ndarray,
    B: np.ndarray,
    eligible: np.ndarray,
    gross_target: float = 2.0,
    max_abs_w: float = 0.025,
    n_iters: int = 2,
) -> np.ndarray:
    """Exact NumPy mirror of differentiable Barra-neutral projection."""
    with torch.no_grad():
        w = project_barra_neutral_torch(
            torch.from_numpy(np.asarray(raw_scores, dtype=np.float64)),
            torch.from_numpy(np.asarray(B, dtype=np.float64)),
            torch.from_numpy(np.asarray(eligible, dtype=bool)),
            gross_target=gross_target,
            max_abs_w=max_abs_w,
            n_iters=n_iters,
        )
    return w.numpy().astype(np.float64)
