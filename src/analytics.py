"""Exact PERMNO-keyed portfolio simulator, AUM capacity curve, lag decay, FF6+PS alpha & DSR."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm
import statsmodels.api as sm


def simulate_permno_portfolio(
    weights: np.ndarray,
    permno_grid: np.ndarray,
    eligible: np.ndarray,
    ret_next: np.ndarray,
    spread_cost: np.ndarray,
    adv_usd: np.ndarray,
    dvol_daily: np.ndarray,
    flat_tc_bps: Optional[float] = None,
    borrow_bps_ann: float = 50.0,
    aum_usd: float = 0.0,
    impact_gamma: float = 0.5,
) -> Dict[str, np.ndarray]:
    """Exact PERMNO-keyed monthly simulator with drift, entry/exit spreads & Almgren-Chriss impact.

    Args:
        weights: (T, N) target portfolio weights formed at end of month t.
        permno_grid: (T, N) permno identifier for each slot.
        eligible: (T, N) bool mask.
        ret_next: (T, N) realized month t+1 returns (delisting-adjusted!).
        spread_cost: (T, N) one-way half-spread + commission.
        adv_usd: (T, N) average daily dollar volume.
        dvol_daily: (T, N) daily return volatility.
        flat_tc_bps: if set, override stock-specific spread_cost with flat bps.
        aum_usd: fund equity AUM in USD; >0 adds Almgren-Chriss sqrt impact.
    """
    T, N = weights.shape
    r_gross = np.zeros(T, dtype=np.float64)
    r_net = np.zeros(T, dtype=np.float64)
    turnover = np.zeros(T, dtype=np.float64)
    tc_paid = np.zeros(T, dtype=np.float64)
    imp_paid = np.zeros(T, dtype=np.float64)
    borrow_paid = np.zeros(T, dtype=np.float64)

    prev_drift: Dict[int, float] = {}
    prev_spread: Dict[int, float] = {}
    prev_adv: Dict[int, float] = {}
    prev_dvol: Dict[int, float] = {}

    flat_c = None if flat_tc_bps is None else flat_tc_bps / 1e4

    for t in range(T):
        w_row = weights[t]
        el_row = eligible[t]
        p_row = permno_grid[t]
        r_row = ret_next[t]
        sp_row = spread_cost[t]
        adv_row = adv_usd[t]
        dv_row = dvol_daily[t]

        rg = float(np.sum(w_row[el_row] * r_row[el_row]))
        r_gross[t] = rg

        if t == 0:
            # Initial deployment cost excluded from steady-state step 0? Track it cleanly.
            to = 0.0
            tc = 0.0
            imp = 0.0
            bo = (borrow_bps_ann / 1e4 / 12.0) * float(np.sum(np.maximum(0.0, -w_row[el_row])))
        else:
            cur_map: Dict[int, Tuple[float, float, float, float]] = {}
            to = 0.0
            tc = 0.0
            imp = 0.0
            for i in range(N):
                if not el_row[i]:
                    continue
                p = int(p_row[i])
                wt = float(w_row[i])
                c = flat_c if flat_c is not None else float(sp_row[i])
                adv = max(float(adv_row[i]), 1e5)
                dv = float(dv_row[i])
                cur_map[p] = (wt, c, adv, dv)
                w_old = prev_drift.get(p, 0.0)
                dw = abs(wt - w_old)
                if dw > 0:
                    to += dw
                    tc += dw * c
                    if aum_usd > 0.0:
                        trade_usd = dw * aum_usd
                        imp += dw * impact_gamma * dv * math.sqrt(trade_usd / adv)
            # Exited stocks liquidated at prior spread
            for p, w_old in prev_drift.items():
                if p not in cur_map and abs(w_old) > 0:
                    dw = abs(w_old)
                    c = flat_c if flat_c is not None else prev_spread.get(p, 0.0007)
                    adv = max(prev_adv.get(p, 5e7), 1e5)
                    dv = prev_dvol.get(p, 0.02)
                    to += dw
                    tc += dw * c
                    if aum_usd > 0.0:
                        trade_usd = dw * aum_usd
                        imp += dw * impact_gamma * dv * math.sqrt(trade_usd / adv)
            bo = (borrow_bps_ann / 1e4 / 12.0) * float(np.sum(np.maximum(0.0, -w_row[el_row])))

        turnover[t] = to
        tc_paid[t] = tc
        imp_paid[t] = imp
        borrow_paid[t] = bo
        r_net[t] = rg - tc - imp - bo

        # Drift weights through realized month t+1 returns
        denom = max(0.1, 1.0 + rg)
        prev_drift = {}
        prev_spread = {}
        prev_adv = {}
        prev_dvol = {}
        for i in range(N):
            if not el_row[i]:
                continue
            p = int(p_row[i])
            w_end = float(w_row[i]) * (1.0 + float(r_row[i])) / denom
            prev_drift[p] = w_end
            prev_spread[p] = float(sp_row[i])
            prev_adv[p] = float(adv_row[i])
            prev_dvol[p] = float(dv_row[i])

    return {
        "r_gross": r_gross,
        "r_net": r_net,
        "turnover": turnover,
        "tc_paid": tc_paid,
        "imp_paid": imp_paid,
        "borrow_paid": borrow_paid,
    }


def _max_drawdown(r: np.ndarray) -> float:
    eq = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.insert(eq, 0, 1.0))[1:]
    dd = eq / np.maximum(peak, 1e-12) - 1.0
    return float(dd.min()) if len(dd) else 0.0


def _sharpe_ann(r: np.ndarray) -> float:
    if len(r) < 3:
        return 0.0
    sd = float(np.std(r, ddof=1))
    return float(math.sqrt(12.0) * np.mean(r) / sd) if sd > 1e-10 else 0.0


def deflated_sharpe_ratio(r: np.ndarray, n_trials: int = 8) -> float:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (monthly)."""
    T = len(r)
    if T < 12:
        return 0.0
    sr = float(np.mean(r) / (np.std(r, ddof=1) + 1e-12))
    s = pd.Series(r)
    skew = float(s.skew())
    kurt = float(s.kurt() + 3.0)  # non-excess kurtosis
    gamma_e = 0.5772156649
    # Expected max SR under null across n_trials
    sr0 = math.sqrt(1.0 / T) * (
        (1.0 - gamma_e) * norm.ppf(1.0 - 1.0 / max(n_trials, 2))
        + gamma_e * norm.ppf(1.0 - 1.0 / (max(n_trials, 2) * math.e))
    )
    denom = math.sqrt(max(1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr * sr, 1e-8))
    z = (sr - sr0) * math.sqrt(T - 1) / denom
    return float(norm.cdf(z))


def monthly_rank_ic(weights: np.ndarray, ret_next: np.ndarray, eligible: np.ndarray) -> Tuple[float, float]:
    ics = []
    for t in range(weights.shape[0]):
        m = eligible[t]
        if m.sum() < 20:
            continue
        s = weights[t, m]
        r = ret_next[t, m]
        if np.std(s) < 1e-10 or np.std(r) < 1e-10:
            continue
        sr = np.argsort(np.argsort(s)).astype(np.float64)
        rr = np.argsort(np.argsort(r)).astype(np.float64)
        sr -= sr.mean()
        rr -= rr.mean()
        den = math.sqrt(float((sr ** 2).sum() * (rr ** 2).sum()))
        if den > 1e-10:
            ics.append(float((sr * rr).sum() / den))
    if not ics:
        return 0.0, 0.0
    m_ic = float(np.mean(ics))
    sd_ic = float(np.std(ics, ddof=1))
    return m_ic, (m_ic / sd_ic * math.sqrt(12.0) if sd_ic > 1e-8 else 0.0)


def ff6_ps_regression(r_net: np.ndarray, fac: np.ndarray) -> Dict[str, float]:
    """Newey-West HAC regression against FF6 (Mkt, SMB, HML, RMW, CMA, UMD) + PS Liquidity."""
    X_fac = sm.add_constant(fac[:, [0, 1, 2, 3, 4, 5, 7]])  # ps_innov at col 7
    res = sm.OLS(r_net, X_fac).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
    names = ["alpha_ann", "beta_mkt", "beta_smb", "beta_hml", "beta_rmw", "beta_cma", "beta_umd", "beta_ps"]
    out: Dict[str, float] = {}
    for k, nm in enumerate(names):
        val = float(res.params[k])
        if nm == "alpha_ann":
            val *= 12.0
        out[nm] = val
    out["alpha_t"] = float(res.tvalues[0])
    out["r2"] = float(res.rsquared)
    return out


def summarize_strategy(
    sim: Dict[str, np.ndarray],
    sim_flat10: Dict[str, np.ndarray],
    weights: np.ndarray,
    ret_next: np.ndarray,
    eligible: np.ndarray,
    fac: np.ndarray,
    n_trials: int = 8,
) -> Dict[str, float]:
    rg = sim["r_gross"]
    rn = sim["r_net"]
    rf10 = sim_flat10["r_net"]
    cagr = float(np.prod(1.0 + rn) ** (12.0 / len(rn)) - 1.0) if len(rn) else 0.0
    vol = float(np.std(rn, ddof=1) * math.sqrt(12.0)) if len(rn) > 2 else 0.0
    to_ann = float(np.mean(sim["turnover"][1:]) * 12.0) if len(rn) > 1 else 0.0
    ic, icir = monthly_rank_ic(weights, ret_next, eligible)
    reg = ff6_ps_regression(rn, fac)
    return {
        "cagr": cagr,
        "vol": vol,
        "gross_sr": _sharpe_ann(rg),
        "net_sr": _sharpe_ann(rn),
        "net_sr_flat10": _sharpe_ann(rf10),
        "max_dd": _max_drawdown(rn),
        "to_ann": to_ann,
        "tc_bps_ann": float(np.mean(sim["tc_paid"][1:]) * 12.0 * 1e4),
        "rank_ic": ic,
        "icir": icir,
        "dsr": deflated_sharpe_ratio(rn, n_trials=n_trials),
        "ff6_alpha_ann": reg["alpha_ann"],
        "ff6_alpha_t": reg["alpha_t"],
        "beta_mkt": reg["beta_mkt"],
        "beta_smb": reg["beta_smb"],
        "beta_hml": reg["beta_hml"],
        "beta_umd": reg["beta_umd"],
        "r2": reg["r2"],
    }
