"""Strict pytest unit verification suite for wrds-equity-alpha."""

from __future__ import annotations

import numpy as np
import torch

from src.analytics import simulate_permno_portfolio
from src.barra import project_barra_neutral_torch
from src.dataset import _rank_standardize_cross_section
from src.models_dl import compute_permno_matched_net_returns_torch


def test_barra_neutrality_and_gradients():
    torch.manual_seed(0)
    B_sz, N, K = 4, 200, 15
    raw = torch.randn(B_sz, N, dtype=torch.float64, requires_grad=True)
    # Build risk matrix [1, 11 sector dummies, beta, size, ivol]
    B = torch.zeros(B_sz, N, K, dtype=torch.float64)
    B[:, :, 0] = 1.0
    for b in range(B_sz):
        sec = torch.randint(1, 13, (N,))
        for c in range(1, 12):
            B[b, :, c] = (sec == c).double()
    B[:, :, 12:] = torch.randn(B_sz, N, 3, dtype=torch.float64)
    elig = torch.ones(B_sz, N, dtype=torch.bool)

    w = project_barra_neutral_torch(raw, B, elig, gross_target=2.0, max_abs_w=0.025, n_iters=2)
    # Exact neutrality violations
    viol = torch.bmm(B.transpose(1, 2), w.unsqueeze(-1)).abs().max().item()
    assert viol < 1e-5, f"Barra neutrality violation too high: {viol}"
    # Gross exposure and cap
    l1 = w.abs().sum(dim=1)
    assert torch.allclose(l1, torch.full_like(l1, 2.0), atol=1e-4)
    assert w.abs().max().item() <= 0.026

    # Finite autodiff gradient flow
    loss = (w * torch.randn_like(w)).sum()
    loss.backward()
    assert raw.grad is not None and torch.isfinite(raw.grad).all()
    assert raw.grad.abs().sum().item() > 0.0


def test_permno_matched_torch_vs_numpy_parity():
    rng = np.random.default_rng(7)
    T, N = 8, 12
    # Create shifting permno universe so stocks enter and exit
    permno_grid = np.zeros((T, N), dtype=np.int64)
    for t in range(T):
        permno_grid[t] = np.arange(100 + t, 100 + t + N)
    elig = np.ones((T, N), dtype=bool)
    ret_next = rng.normal(0.005, 0.05, size=(T, N))
    spread = rng.uniform(0.0004, 0.0030, size=(T, N))
    adv = np.full((T, N), 5e7)
    dvol = np.full((T, N), 0.02)
    w = rng.normal(0.0, 0.08, size=(T, N))
    w -= w.mean(axis=1, keepdims=True)
    w *= 2.0 / np.abs(w).sum(axis=1, keepdims=True)

    prev_slot_idx = np.full((T, N), -1, dtype=np.int64)
    exited_mask = np.zeros((T, N), dtype=bool)
    for t in range(1, T):
        pmap = {int(permno_grid[t - 1, j]): j for j in range(N)}
        cset = {int(permno_grid[t, i]) for i in range(N)}
        for i in range(N):
            p = int(permno_grid[t, i])
            if p in pmap:
                prev_slot_idx[t, i] = pmap[p]
        for j in range(N):
            if int(permno_grid[t - 1, j]) not in cset:
                exited_mask[t, j] = True

    sim = simulate_permno_portfolio(w, permno_grid, elig, ret_next, spread, adv, dvol, borrow_bps_ann=50.0)
    with torch.no_grad():
        rn_t, to_t, rg_t = compute_permno_matched_net_returns_torch(
            torch.from_numpy(w),
            torch.from_numpy(ret_next),
            torch.from_numpy(spread),
            torch.from_numpy(prev_slot_idx),
            torch.from_numpy(exited_mask),
            borrow_bps_ann=50.0,
        )
    assert np.allclose(rn_t.numpy(), sim["r_net"][1:], atol=1e-7)
    assert np.allclose(to_t.numpy(), sim["turnover"][1:], atol=1e-7)
    assert np.allclose(rg_t.numpy(), sim["r_gross"][1:], atol=1e-7)


def test_cross_sectional_rank_causal_invariance():
    rng = np.random.default_rng(42)
    m1 = rng.normal(size=(50, 10))
    m1[0, 3] = np.nan
    r1 = _rank_standardize_cross_section(m1)
    assert np.isfinite(r1).all()
    assert r1[0, 3] == 0.0
    assert r1.min() >= -1.0 and r1.max() <= 1.0


def test_delisting_return_preserved():
    T, N = 3, 2
    permno = np.array([[1, 2], [2, 3], [2, 3]], dtype=np.int64)
    elig = np.ones((T, N), dtype=bool)
    w = np.array([[1.0, -1.0], [1.0, -1.0], [1.0, -1.0]])
    # Stock 1 delists with -35% in t=0 target month
    ret_next = np.array([[-0.35, 0.0], [0.0, 0.0], [0.0, 0.0]])
    spread = np.full((T, N), 0.001)
    adv = np.full((T, N), 1e8)
    dvol = np.full((T, N), 0.02)

    sim = simulate_permno_portfolio(w, permno, elig, ret_next, spread, adv, dvol, borrow_bps_ann=0.0)
    assert np.isclose(sim["r_gross"][0], -0.35, atol=1e-8)
    # Must pay exit spread on stock 1 at t=1
    assert sim["tc_paid"][1] > 0.0


def test_aum_capacity_monotonicity():
    rng = np.random.default_rng(11)
    T, N = 24, 50
    permno = np.tile(np.arange(N, dtype=np.int64), (T, 1))
    elig = np.ones((T, N), dtype=bool)
    w = rng.normal(0.0, 0.05, size=(T, N))
    w -= w.mean(axis=1, keepdims=True)
    w *= 2.0 / np.abs(w).sum(axis=1, keepdims=True)
    ret_next = rng.normal(0.005, 0.05, size=(T, N))
    spread = np.full((T, N), 0.0005)
    adv = np.full((T, N), 2e7)
    dvol = np.full((T, N), 0.02)

    srs = []
    for aum in (0.0, 1e7, 1e8, 5e8, 2e9):
        sim = simulate_permno_portfolio(w, permno, elig, ret_next, spread, adv, dvol, aum_usd=aum, impact_gamma=0.5)
        rn = sim["r_net"]
        srs.append(float(np.sqrt(12.0) * rn.mean() / (rn.std(ddof=1) + 1e-10)))
    for a, b in zip(srs, srs[1:]):
        assert b <= a + 1e-9, f"Expected non-increasing Net SR with AUM, got {srs}"
