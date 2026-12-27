"""Macro-FiLM Cross-Sectional Multi-Head Attention (Fused SDPA) + Differentiable Barra Net-Sharpe Loss.

Uses exact PERMNO-matched monthly weight drift, entry/exit/rebalance turnover,
and real stock-specific CRSP half-spread costs inside the PyTorch loss.
"""

from __future__ import annotations

import copy
import math
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.barra import project_barra_neutral_torch


class CrossSectionalAttentionLayer(nn.Module):
    """Multi-head self-attention across all N=1,000 stocks using fused SDPA."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, dropout: float = 0.25):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.proj = nn.Linear(d_model, d_model)
        self.drop_p = dropout
        self.out_drop = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B, N, D)
        B, N, D = h.shape
        qkv = self.qkv(h).view(B, N, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, N, d_head)
        dp = self.drop_p if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=dp)  # fused Flash/SDPA
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        out = self.out_drop(self.proj(out))
        h = self.norm1(h + out)
        h = self.norm2(h + self.ffn(h))
        return h


class MacroConditionedCrossAttention(nn.Module):
    """Macro-FiLM + 2-layer Cross-Sectional Attention over Top-1,000 US stocks."""

    def __init__(
        self,
        n_stock_feats: int = 42,
        n_macro_feats: int = 5,
        d_model: int = 64,
        n_heads: int = 4,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.film = nn.Sequential(
            nn.Linear(n_macro_feats, 32),
            nn.GELU(),
            nn.Linear(32, n_stock_feats * 2),
        )
        self.in_proj = nn.Sequential(
            nn.Linear(n_stock_feats + n_macro_feats, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.layer1 = CrossSectionalAttentionLayer(d_model, n_heads, dropout)
        self.layer2 = CrossSectionalAttentionLayer(d_model, n_heads, dropout)
        self.head = nn.Linear(d_model, 1)

    def forward_scores(self, x_stock: torch.Tensor, x_mac: torch.Tensor) -> torch.Tensor:
        gb = self.film(x_mac)  # (B, 2*F)
        gamma, beta = gb.chunk(2, dim=-1)
        x_mod = x_stock * (1.0 + 0.5 * torch.tanh(gamma[:, None, :])) + 0.5 * torch.tanh(beta[:, None, :])
        mac_exp = x_mac[:, None, :].expand(-1, x_stock.size(1), -1)
        h = self.in_proj(torch.cat([x_mod, mac_exp], dim=-1))
        h = self.layer1(h)
        h = self.layer2(h)
        return self.head(h).squeeze(-1)  # (B, N)

    def forward(
        self,
        x_stock: torch.Tensor,
        x_mac: torch.Tensor,
        B: torch.Tensor,
        eligible: torch.Tensor,
        gross_target: float = 2.0,
        max_abs_w: float = 0.025,
    ) -> torch.Tensor:
        scores = self.forward_scores(x_stock, x_mac)
        return project_barra_neutral_torch(scores.float(), B.float(), eligible, gross_target, max_abs_w)


def compute_permno_matched_net_returns_torch(
    weights: torch.Tensor,
    ret_next: torch.Tensor,
    spread_cost: torch.Tensor,
    prev_slot_idx: torch.Tensor,
    exited_mask: torch.Tensor,
    borrow_bps_ann: float = 50.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact PERMNO-matched monthly net returns, turnover, and gross returns.

    All inputs cover a contiguous trajectory t=0..L-1 (evaluates steps t=1..L-1):
      weights:       (L, N) target weights formed at end of month t for month t+1
      ret_next:      (L, N) realized month t+1 returns
      spread_cost:   (L, N) stock-specific one-way half-spread + comm
      prev_slot_idx: (L, N) slot index in t-1 for permno[t, i], or -1 if newly entered
      exited_mask:   (L, N) bool, True if permno[t-1, j] left the universe at t
    """
    r_gross = (weights * ret_next).sum(dim=1)  # (L,)
    denom = (1.0 + r_gross[:-1].clamp(min=-0.5)).unsqueeze(1)  # (L-1, 1)
    w_drift_prev = weights[:-1] * (1.0 + ret_next[:-1]) / denom  # (L-1, N)

    # Gather drifted prior weight for each slot at t=1..L-1
    idx_raw = prev_slot_idx[1:]  # (L-1, N)
    has_prev = idx_raw >= 0
    idx_safe = idx_raw.clamp(min=0)
    w_prev_aligned = torch.gather(w_drift_prev, dim=1, index=idx_safe) * has_prev.to(weights.dtype)

    # Active continuing + newly entered trades at t, priced at spread_cost[t]
    trade_cur = (weights[1:] - w_prev_aligned).abs()
    cost_cur = (trade_cur * spread_cost[1:]).sum(dim=1)
    to_cur = trade_cur.sum(dim=1)

    # Exited stocks sold out at t, priced at spread_cost[t-1]
    ex_m = exited_mask[1:].to(weights.dtype)
    trade_exit = (w_drift_prev.abs() * ex_m)
    cost_exit = (trade_exit * spread_cost[:-1]).sum(dim=1)
    to_exit = trade_exit.sum(dim=1)

    turnover = to_cur + to_exit
    borrow = (borrow_bps_ann / 1e4 / 12.0) * (-weights[1:]).clamp(min=0.0).sum(dim=1)
    r_net = r_gross[1:] - cost_cur - cost_exit - borrow
    return r_net, turnover, r_gross[1:]


def differentiable_monthly_net_sharpe_loss(
    weights: torch.Tensor,
    ret_next: torch.Tensor,
    spread_cost: torch.Tensor,
    prev_slot_idx: torch.Tensor,
    exited_mask: torch.Tensor,
    borrow_bps_ann: float = 50.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r_net, _, _ = compute_permno_matched_net_returns_torch(
        weights, ret_next, spread_cost, prev_slot_idx, exited_mask, borrow_bps_ann=borrow_bps_ann
    )
    sr_ann = (r_net.mean() / (r_net.std(unbiased=True) + 1e-6)) * math.sqrt(12.0)
    return -sr_ann, r_net


def _rank_ic_np(scores: np.ndarray, ret: np.ndarray, elig: np.ndarray) -> float:
    ics = []
    for t in range(scores.shape[0]):
        m = elig[t]
        if m.sum() < 20:
            continue
        s = scores[t, m]
        r = ret[t, m]
        if np.std(s) < 1e-8 or np.std(r) < 1e-8:
            continue
        sr = np.argsort(np.argsort(s)).astype(np.float64)
        rr = np.argsort(np.argsort(r)).astype(np.float64)
        sr -= sr.mean()
        rr -= rr.mean()
        denom = np.sqrt((sr ** 2).sum() * (rr ** 2).sum())
        if denom > 1e-8:
            ics.append(float((sr * rr).sum() / denom))
    return float(np.mean(ics)) if ics else 0.0


def _eval_net_sr_np(
    w: np.ndarray,
    ret_next: np.ndarray,
    spread_cost: np.ndarray,
    prev_slot_idx: np.ndarray,
    exited_mask: np.ndarray,
    borrow_bps_ann: float = 50.0,
) -> float:
    if len(w) < 6:
        return -1e6
    with torch.no_grad():
        r_net, _, _ = compute_permno_matched_net_returns_torch(
            torch.from_numpy(w.astype(np.float64)),
            torch.from_numpy(ret_next.astype(np.float64)),
            torch.from_numpy(spread_cost.astype(np.float64)),
            torch.from_numpy(prev_slot_idx.astype(np.int64)),
            torch.from_numpy(exited_mask.astype(bool)),
            borrow_bps_ann=borrow_bps_ann,
        )
        rn = r_net.numpy()
    sd = float(rn.std(ddof=1))
    if sd < 1e-8 or not np.isfinite(sd):
        return -1e6
    return float(np.sqrt(12.0) * rn.mean() / sd)


def train_fold_cross_attn(
    X: np.ndarray,
    X_mac: np.ndarray,
    B: np.ndarray,
    eligible: np.ndarray,
    ret_next: np.ndarray,
    spread_cost: np.ndarray,
    prev_slot_idx: np.ndarray,
    exited_mask: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    loss_mode: str = "net_sharpe",
    seed: int = 42,
    chunk_len: int = 24,
    max_epochs: int = 45,
    patience: int = 10,
    lr: float = 1.2e-3,
    weight_decay: float = 2e-2,
    borrow_bps_ann: float = 50.0,
    device: torch.device | None = None,
) -> Tuple[MacroConditionedCrossAttention, Dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MacroConditionedCrossAttention(
        n_stock_feats=X.shape[2],
        n_macro_feats=X_mac.shape[1],
        d_model=64,
        n_heads=4,
        dropout=0.25,
    ).to(device)

    # Precompute cross-sectionally demeaned clipped target for MSE/Huber mode
    y_dm = np.zeros_like(ret_next, dtype=np.float32)
    for t in range(ret_next.shape[0]):
        m = eligible[t]
        if m.any():
            r = ret_next[t, m]
            y_dm[t, m] = np.clip(r - r.mean(), -0.5, 0.5)

    # Move fold arrays to GPU VRAM once
    Xg = torch.from_numpy(X).to(device)
    Mg = torch.from_numpy(X_mac).to(device)
    Bg = torch.from_numpy(B).to(device)
    Eg = torch.from_numpy(eligible).to(device)
    Rg = torch.from_numpy(ret_next).to(device)
    Yg = torch.from_numpy(y_dm).to(device)
    Sg = torch.from_numpy(spread_cost).to(device)
    Pg = torch.from_numpy(prev_slot_idx).to(device)
    Exg = torch.from_numpy(exited_mask).to(device)

    tr_g = torch.from_numpy(train_idx).to(device=device, dtype=torch.long)
    va_g = torch.from_numpy(val_idx).to(device=device, dtype=torch.long)

    starts: List[int] = list(range(0, max(1, len(train_idx) - chunk_len + 1), chunk_len))
    if len(train_idx) >= chunk_len and (len(train_idx) - chunk_len) not in starts:
        starts.append(len(train_idx) - chunk_len)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=lr * 0.1)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score = -1e9
    best_state = copy.deepcopy(model.state_dict())
    no_imp = 0
    rng = np.random.default_rng(seed)

    for epoch in range(1, max_epochs + 1):
        model.train()
        for sp in rng.permutation(starts):
            sub = tr_g[sp : min(sp + chunk_len, len(train_idx))]
            if len(sub) < 6:
                continue
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                scores = model.forward_scores(Xg[sub], Mg[sub])
            scores_f = scores.float()
            if loss_mode == "mse":
                m = Eg[sub]
                loss = F.huber_loss(scores_f[m], Yg[sub][m], delta=0.15)
            else:
                w = project_barra_neutral_torch(scores_f, Bg[sub].float(), Eg[sub], gross_target=2.0, max_abs_w=0.025)
                loss, _ = differentiable_monthly_net_sharpe_loss(
                    w, Rg[sub].float(), Sg[sub].float(), Pg[sub], Exg[sub], borrow_bps_ann=borrow_bps_ann
                )
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        # Validation selection
        model.eval()
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                vs = model.forward_scores(Xg[va_g], Mg[va_g])
            vs_f = vs.float()
            if loss_mode == "mse":
                val_score = _rank_ic_np(vs_f.cpu().numpy(), ret_next[val_idx], eligible[val_idx])
            else:
                vw = project_barra_neutral_torch(vs_f, Bg[va_g].float(), Eg[va_g], gross_target=2.0, max_abs_w=0.025).cpu().numpy()
                val_score = _eval_net_sr_np(
                    vw, ret_next[val_idx], spread_cost[val_idx], prev_slot_idx[val_idx], exited_mask[val_idx], borrow_bps_ann
                )
        if val_score > best_score + 1e-6:
            best_score = val_score
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(best_state)
    return model, {"best_val_score": float(best_score), "epochs": epoch}


def predict_cross_attn(
    model: MacroConditionedCrossAttention,
    X: np.ndarray,
    X_mac: np.ndarray,
    B: np.ndarray,
    eligible: np.ndarray,
    idx: np.ndarray,
    device: torch.device,
    collect_diagnostics: bool = False,
) -> Tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Return (barra_weights [T, N], stock_saliency [F] or None, macro_saliency [F_m] or None)."""
    model.eval()
    xi = torch.from_numpy(X[idx]).to(device)
    xm = torch.from_numpy(X_mac[idx]).to(device)
    bt = torch.from_numpy(B[idx]).to(device)
    el = torch.from_numpy(eligible[idx]).to(device)

    if collect_diagnostics:
        xi_s = xi.clone().detach().requires_grad_(True)
        xm_s = xm.clone().detach().requires_grad_(True)
        scores = model.forward_scores(xi_s, xm_s)
        w = project_barra_neutral_torch(scores.float(), bt.float(), el, gross_target=2.0, max_abs_w=0.025)
        scores.abs().mean().backward()
        st_sal = xi_s.grad.abs().mean(dim=(0, 1)).cpu().numpy()
        ma_sal = xm_s.grad.abs().mean(dim=0).cpu().numpy()
        return w.detach().cpu().numpy().astype(np.float64), st_sal, ma_sal

    with torch.no_grad():
        scores = model.forward_scores(xi, xm)
        w = project_barra_neutral_torch(scores.float(), bt.float(), el, gross_target=2.0, max_abs_w=0.025)
    return w.cpu().numpy().astype(np.float64), None, None
