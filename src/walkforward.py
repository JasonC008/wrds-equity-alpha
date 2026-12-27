"""Purged expanding walk-forward engine (22-year OOS 2004-2025, untouched 2016-2025 holdout)."""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np
import torch

from src.analytics import simulate_permno_portfolio, summarize_strategy
from src.models_baselines import fit_predict_lightgbm, fit_predict_ridge, predict_academic_ew
from src.models_dl import predict_cross_attn, train_fold_cross_attn


def generate_expanding_folds(
    target_months: np.ndarray,
    first_test_ym: int = 200401,
    test_len: int = 24,
    val_len: int = 36,
    purge: int = 1,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Generate expanding (train_idx, val_idx, test_idx) with strict purge gaps."""
    T = len(target_months)
    first_te = int(np.searchsorted(target_months, first_test_ym))
    folds: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    te_start = first_te
    while te_start < T:
        te_end = min(te_start + test_len, T)
        va_end = te_start - purge
        va_start = va_end - val_len
        tr_end = va_start - purge
        if tr_end >= 24 and va_start >= 0 and (te_end - te_start) >= 6:
            tr_idx = np.arange(0, tr_end, dtype=np.int64)
            va_idx = np.arange(va_start, va_end, dtype=np.int64)
            te_idx = np.arange(te_start, te_end, dtype=np.int64)
            folds.append((tr_idx, va_idx, te_idx))
        te_start += test_len
    return folds


def run_walkforward_suite(
    data: Dict[str, np.ndarray],
    meta: Dict,
    seeds_mse: Tuple[int, ...] = (42, 101, 202),
    seeds_sharpe: Tuple[int, ...] = (42, 101, 202, 303, 404),
) -> Dict:
    X = data["X"]
    X_mac = data["X_mac"]
    B = data["B"]
    eligible = data["eligible"]
    ret_next = data["ret_next"]
    spread_cost = data["spread_cost"]
    prev_slot_idx = data["prev_slot_idx"]
    exited_mask = data["exited_mask"]
    permno_grid = data["permno_grid"]
    adv_usd = data["adv_usd"]
    dvol_daily = data["dvol_daily"]
    target_months = data["target_months"]
    fac_next = data["fac_next"]
    feat_names = meta["stock_features"]
    mod_idx = meta["modality_indices"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[wf] Device: {device} | CUDA available: {torch.cuda.is_available()}", flush=True)

    folds = generate_expanding_folds(target_months, first_test_ym=200401, test_len=24, val_len=36, purge=1)
    oos_idx = np.concatenate([te for _, _, te in folds])
    oos_months = target_months[oos_idx]
    T_oos, N = len(oos_idx), X.shape[1]
    print(f"[wf] {len(folds)} purged expanding folds | OOS: {oos_months[0]} -> {oos_months[-1]} ({T_oos} months)", flush=True)

    model_names = [
        "Academic_MultiModal_EW",
        "Ridge_Barra",
        "LightGBM_Barra",
        "CrossAttn_MSE_3Seed",
        "CrossAttn_NetSharpe_5Seed",
    ]
    weights_oos = {m: np.zeros((T_oos, N), dtype=np.float64) for m in model_names}
    seed_weights_ns = {s: np.zeros((T_oos, N), dtype=np.float64) for s in seeds_sharpe}

    # Waterfall LightGBM cumulative modalities
    waterfall_specs = [
        ("1_CRSP", mod_idx["CRSP"]),
        ("2_+Compustat", mod_idx["CRSP"] + mod_idx["Compustat"]),
        ("3_+IBES", mod_idx["CRSP"] + mod_idx["Compustat"] + mod_idx["IBES"]),
        ("4_+OptionMetrics", mod_idx["CRSP"] + mod_idx["Compustat"] + mod_idx["IBES"] + mod_idx["OptionMetrics"]),
    ]
    wf_weights = {nm: np.zeros((T_oos, N), dtype=np.float64) for nm, _ in waterfall_specs}

    lgb_gains_acc = np.zeros(X.shape[2], dtype=np.float64)
    st_sal_acc = np.zeros(X.shape[2], dtype=np.float64)
    ma_sal_acc = np.zeros(X_mac.shape[1], dtype=np.float64)
    sal_count = 0

    pos = 0
    for f_i, (tr_idx, va_idx, te_idx) in enumerate(folds):
        t0 = time.time()
        L = len(te_idx)
        print(
            f"[fold {f_i+1:02d}/{len(folds)}] tr={target_months[tr_idx[0]]}..{target_months[tr_idx[-1]]} "
            f"va={target_months[va_idx[0]]}..{target_months[va_idx[-1]]} "
            f"te={target_months[te_idx[0]]}..{target_months[te_idx[-1]]}",
            flush=True,
        )

        # 1. Academic EW
        weights_oos["Academic_MultiModal_EW"][pos : pos + L] = predict_academic_ew(X, B, eligible, feat_names, te_idx)

        # 2. Ridge
        w_r, best_a = fit_predict_ridge(X, B, eligible, ret_next, tr_idx, va_idx, te_idx)
        weights_oos["Ridge_Barra"][pos : pos + L] = w_r

        # 3. LightGBM (Full)
        w_l, gains = fit_predict_lightgbm(X, B, eligible, ret_next, tr_idx, va_idx, te_idx, seed=42 + f_i)
        weights_oos["LightGBM_Barra"][pos : pos + L] = w_l
        if gains.sum() > 0:
            lgb_gains_acc += gains / gains.sum()

        # Waterfall ablations (reuse full LightGBM for step 4)
        for nm, fidx in waterfall_specs[:-1]:
            w_sub, _ = fit_predict_lightgbm(X, B, eligible, ret_next, tr_idx, va_idx, te_idx, seed=42 + f_i, feat_idx=fidx)
            wf_weights[nm][pos : pos + L] = w_sub
        wf_weights[waterfall_specs[-1][0]][pos : pos + L] = w_l

        # 4. CrossAttn MSE (3 seeds)
        w_mse_sum = np.zeros((L, N), dtype=np.float64)
        for s in seeds_mse:
            mdl, _ = train_fold_cross_attn(
                X, X_mac, B, eligible, ret_next, spread_cost, prev_slot_idx, exited_mask,
                tr_idx, va_idx, loss_mode="mse", seed=s + f_i * 7, device=device,
            )
            ws, _, _ = predict_cross_attn(mdl, X, X_mac, B, eligible, te_idx, device, collect_diagnostics=False)
            w_mse_sum += ws
        weights_oos["CrossAttn_MSE_3Seed"][pos : pos + L] = w_mse_sum / len(seeds_mse)

        # 5. CrossAttn NetSharpe (5 seeds, differentiable Barra + real stock spread)
        w_ns_sum = np.zeros((L, N), dtype=np.float64)
        for s in seeds_sharpe:
            mdl, _ = train_fold_cross_attn(
                X, X_mac, B, eligible, ret_next, spread_cost, prev_slot_idx, exited_mask,
                tr_idx, va_idx, loss_mode="net_sharpe", seed=s + f_i * 11, device=device,
            )
            ws, st_s, ma_s = predict_cross_attn(mdl, X, X_mac, B, eligible, te_idx, device, collect_diagnostics=True)
            seed_weights_ns[s][pos : pos + L] = ws
            w_ns_sum += ws
            if st_s is not None and ma_s is not None:
                st_sal_acc += st_s
                ma_sal_acc += ma_s
                sal_count += 1
        weights_oos["CrossAttn_NetSharpe_5Seed"][pos : pos + L] = w_ns_sum / len(seeds_sharpe)

        print(f"  [fold {f_i+1:02d}] done in {time.time() - t0:.1f}s (ridge alpha={best_a:.0f})", flush=True)
        pos += L

    # Slice OOS arrays
    p_oos = permno_grid[oos_idx]
    e_oos = eligible[oos_idx]
    r_oos = ret_next[oos_idx]
    r1_oos = data["ret_lag1"][oos_idx]
    r2_oos = data["ret_lag2"][oos_idx]
    r5_oos = data["ret_lag5"][oos_idx]
    sp_oos = spread_cost[oos_idx]
    adv_oos = adv_usd[oos_idx]
    dv_oos = dvol_daily[oos_idx]
    fac_oos = fac_next[oos_idx]
    holdout_mask = oos_months >= 201601

    # Evaluate all 5 models (Full 22-yr OOS + Untouched 2016-2025 Holdout)
    sims = {}
    metrics_full = {}
    metrics_holdout = {}
    for m in model_names:
        w = weights_oos[m]
        sim = simulate_permno_portfolio(w, p_oos, e_oos, r_oos, sp_oos, adv_oos, dv_oos, flat_tc_bps=None, borrow_bps_ann=50.0)
        sim10 = simulate_permno_portfolio(w, p_oos, e_oos, r_oos, sp_oos, adv_oos, dv_oos, flat_tc_bps=10.0, borrow_bps_ann=50.0)
        sims[m] = sim
        metrics_full[m] = summarize_strategy(sim, sim10, w, r_oos, e_oos, fac_oos, n_trials=9)

        sim_h = {k: v[holdout_mask] for k, v in sim.items()}
        sim10_h = {k: v[holdout_mask] for k, v in sim10.items()}
        metrics_holdout[m] = summarize_strategy(
            sim_h, sim10_h, w[holdout_mask], r_oos[holdout_mask], e_oos[holdout_mask], fac_oos[holdout_mask], n_trials=9
        )

    # Evaluate individual NetSharpe seeds
    seed_metrics = {}
    for s in seeds_sharpe:
        ws = seed_weights_ns[s]
        sim = simulate_permno_portfolio(ws, p_oos, e_oos, r_oos, sp_oos, adv_oos, dv_oos, borrow_bps_ann=50.0)
        sim10 = simulate_permno_portfolio(ws, p_oos, e_oos, r_oos, sp_oos, adv_oos, dv_oos, flat_tc_bps=10.0, borrow_bps_ann=50.0)
        seed_metrics[s] = summarize_strategy(sim, sim10, ws, r_oos, e_oos, fac_oos, n_trials=9)

    # Evaluate 4-Modality Waterfall (LightGBM)
    waterfall_metrics = {}
    for nm, _ in waterfall_specs:
        w = wf_weights[nm]
        sim = simulate_permno_portfolio(w, p_oos, e_oos, r_oos, sp_oos, adv_oos, dv_oos, borrow_bps_ann=50.0)
        sim10 = simulate_permno_portfolio(w, p_oos, e_oos, r_oos, sp_oos, adv_oos, dv_oos, flat_tc_bps=10.0, borrow_bps_ann=50.0)
        waterfall_metrics[nm] = summarize_strategy(sim, sim10, w, r_oos, e_oos, fac_oos, n_trials=9)

    # AUM Capacity Curve ($0, $10M, $50M, $100M, $250M, $500M, $1B, $2B)
    aum_grid = [0.0, 1e7, 5e7, 1e8, 2.5e8, 5e8, 1e9, 2e9]
    capacity = {}
    for m in ("Academic_MultiModal_EW", "LightGBM_Barra", "CrossAttn_NetSharpe_5Seed"):
        srs = []
        w = weights_oos[m]
        for aum in aum_grid:
            sim_a = simulate_permno_portfolio(w, p_oos, e_oos, r_oos, sp_oos, adv_oos, dv_oos, aum_usd=aum, impact_gamma=0.5)
            rn = sim_a["r_net"]
            sr = float(np.sqrt(12.0) * rn.mean() / (rn.std(ddof=1) + 1e-10))
            srs.append(sr)
        capacity[m] = srs

    # Implementation-Lag Decay (T+0, T+1, T+2, T+5)
    lag_decay = {}
    for m in ("Academic_MultiModal_EW", "Ridge_Barra", "LightGBM_Barra", "CrossAttn_NetSharpe_5Seed"):
        w = weights_oos[m]
        vals = {}
        for lbl, ra in (("T+0", r_oos), ("T+1", r1_oos), ("T+2", r2_oos), ("T+5", r5_oos)):
            sim_l = simulate_permno_portfolio(w, p_oos, e_oos, ra, sp_oos, adv_oos, dv_oos)
            rn = sim_l["r_net"]
            vals[lbl] = float(np.sqrt(12.0) * rn.mean() / (rn.std(ddof=1) + 1e-10))
        lag_decay[m] = vals

    # Normalize importances
    lgb_imp = lgb_gains_acc / max(lgb_gains_acc.sum(), 1e-12)
    st_sal = st_sal_acc / max(sal_count, 1)
    ma_sal = ma_sal_acc / max(sal_count, 1)

    return {
        "oos_months": oos_months,
        "model_names": model_names,
        "sims": sims,
        "metrics_full": metrics_full,
        "metrics_holdout": metrics_holdout,
        "seed_metrics": seed_metrics,
        "waterfall_metrics": waterfall_metrics,
        "aum_grid": aum_grid,
        "capacity": capacity,
        "lag_decay": lag_decay,
        "lgb_importance": lgb_imp,
        "dl_stock_saliency": st_sal,
        "dl_macro_saliency": ma_sal,
        "fac_oos": fac_oos,
        "weights_oos": weights_oos,
    }
