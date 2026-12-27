"""Baselines for WRDS US Equity Top-1,000: Academic EW, Ridge, and LightGBM (with modality subset support)."""

from __future__ import annotations

from typing import List, Optional, Tuple

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import Ridge

from src.barra import project_barra_neutral_np


def _demean_clip_target(ret_next: np.ndarray, eligible: np.ndarray, clip: float = 0.5) -> np.ndarray:
    """Cross-sectionally demean and clip TRAINING target only (eval uses exact unclipped ret_next)."""
    y = np.zeros_like(ret_next, dtype=np.float64)
    for t in range(ret_next.shape[0]):
        m = eligible[t]
        if m.any():
            r = ret_next[t, m].astype(np.float64)
            r = np.clip(r - r.mean(), -clip, clip)
            y[t, m] = r
    return y


def predict_academic_ew(
    X: np.ndarray,
    B: np.ndarray,
    eligible: np.ndarray,
    feat_names: List[str],
    idx: np.ndarray,
) -> np.ndarray:
    """Equal-weight composite of 7 canonical signed multi-modal signals."""
    signed_specs = [
        ("mom_12_1", +1.0),
        ("bm", +1.0),
        ("gprof", +1.0),
        ("eps_rev_3m", +1.0),
        ("sue_qtr", +1.0),
        ("iv_skew_25d", -1.0),
        ("iv_cp_spread", +1.0),
    ]
    raw = np.zeros((len(idx), X.shape[1]), dtype=np.float64)
    for name, sgn in signed_specs:
        if name in feat_names:
            j = feat_names.index(name)
            raw += sgn * X[idx, :, j].astype(np.float64)
    return project_barra_neutral_np(raw, B[idx], eligible[idx], gross_target=2.0, max_abs_w=0.025)


def fit_predict_ridge(
    X: np.ndarray,
    B: np.ndarray,
    eligible: np.ndarray,
    ret_next: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    alphas=(100.0, 1000.0, 10000.0, 100000.0),
    feat_idx: Optional[List[int]] = None,
) -> Tuple[np.ndarray, float]:
    Xf = X[:, :, feat_idx] if feat_idx is not None else X
    y_all = _demean_clip_target(ret_next, eligible, clip=0.5)

    x_tr = Xf[tr_idx][eligible[tr_idx]]
    y_tr = y_all[tr_idx][eligible[tr_idx]]
    x_va = Xf[va_idx][eligible[va_idx]]
    y_va = y_all[va_idx][eligible[va_idx]]

    best_a, best_mse, best_m = float(alphas[0]), 1e18, None
    for a in alphas:
        m = Ridge(alpha=float(a))
        m.fit(x_tr, y_tr)
        mse = float(np.mean((m.predict(x_va) - y_va) ** 2))
        if mse < best_mse:
            best_mse, best_a, best_m = mse, float(a), m

    raw_te = np.zeros((len(te_idx), X.shape[1]), dtype=np.float64)
    m_te = eligible[te_idx]
    if m_te.any():
        raw_te[m_te] = best_m.predict(Xf[te_idx][m_te])
    w_te = project_barra_neutral_np(raw_te, B[te_idx], m_te, gross_target=2.0, max_abs_w=0.025)
    return w_te, best_a


def fit_predict_lightgbm(
    X: np.ndarray,
    B: np.ndarray,
    eligible: np.ndarray,
    ret_next: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    seed: int = 42,
    feat_idx: Optional[List[int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    Xf = X[:, :, feat_idx] if feat_idx is not None else X
    y_all = _demean_clip_target(ret_next, eligible, clip=0.5)

    x_tr = Xf[tr_idx][eligible[tr_idx]]
    y_tr = y_all[tr_idx][eligible[tr_idx]]
    x_va = Xf[va_idx][eligible[va_idx]]
    y_va = y_all[va_idx][eligible[va_idx]]

    model = lgb.LGBMRegressor(
        n_estimators=500,
        learning_rate=0.03,
        max_depth=4,
        num_leaves=15,
        min_child_samples=300,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_lambda=25.0,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        x_tr,
        y_tr,
        eval_set=[(x_va, y_va)],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    raw_te = np.zeros((len(te_idx), X.shape[1]), dtype=np.float64)
    m_te = eligible[te_idx]
    if m_te.any():
        raw_te[m_te] = model.predict(Xf[te_idx][m_te])
    w_te = project_barra_neutral_np(raw_te, B[te_idx], m_te, gross_target=2.0, max_abs_w=0.025)
    gains = model.booster_.feature_importance(importance_type="gain").astype(np.float64)
    return w_te, gains
