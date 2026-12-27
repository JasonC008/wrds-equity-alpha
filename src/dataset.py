"""Survivorship-free Top-1,000 US equity panel builder & tensor cache.

Merges CRSP v2 (monthly + daily agg + delisting returns), Compustat/WRDS
point-in-time financial ratios, LSEG I/B/E/S ex-ante consensus + QTR actuals
(strictly point-in-time SUE), OptionMetrics EOM vol surfaces, and macro/liquidity
factors into a clean (T, N=1000, F=42) panel bundle for walk-forward ML/DL.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_CACHE = PROJECT_ROOT / "data_cache"

CRSP_FEATS = [
    "mom_12_1",
    "mom_6_1",
    "mom_3_1",
    "rev_1m",
    "mom_36_12",
    "rvol_1m",
    "rvol_3m",
    "ivol_12m",
    "down_vol_1m",
    "max_ret_1m",
    "amihud_1m",
    "turnover_1m",
    "qspread_1m",
    "hl_range_1m",
    "clv_1m",
]

RATIO_FEATS = [
    "bm",
    "ebitda_ev",
    "ep",
    "cfp",
    "gprof",
    "roe",
    "roa",
    "opmad",
    "debt_invcap",
    "neg_accrual",
]

IBES_FEATS = [
    "eps_rev_1m",
    "eps_rev_3m",
    "eps_rev_fy2_3m",
    "rev_breadth",
    "analyst_disp",
    "sue_qtr",
    "log_numest",
]

OPTION_FEATS = [
    "iv_30d_atm",
    "vrp_30d",
    "iv_skew_25d",
    "iv_cp_spread",
    "iv_term_slope",
    "iv_chg_1m",
    "iv_skew_chg_1m",
]

FLAG_FEATS = ["has_ratios", "has_ibes", "has_optionm"]

NUMERIC_FEATS = CRSP_FEATS + RATIO_FEATS + IBES_FEATS + OPTION_FEATS
ALL_STOCK_FEATS = NUMERIC_FEATS + FLAG_FEATS

MACRO_FEATS = [
    "mkt_vol_3m",
    "mkt_ret_12m",
    "rf_level",
    "term_spread_10y3m",
    "ps_liq_level",
]

MODALITY_INDICES: Dict[str, List[int]] = {
    "CRSP": [ALL_STOCK_FEATS.index(c) for c in CRSP_FEATS],
    "Compustat": [ALL_STOCK_FEATS.index(c) for c in RATIO_FEATS] + [ALL_STOCK_FEATS.index("has_ratios")],
    "IBES": [ALL_STOCK_FEATS.index(c) for c in IBES_FEATS] + [ALL_STOCK_FEATS.index("has_ibes")],
    "OptionMetrics": [ALL_STOCK_FEATS.index(c) for c in OPTION_FEATS] + [ALL_STOCK_FEATS.index("has_optionm")],
}


def _sic_to_ff12(sic: np.ndarray) -> np.ndarray:
    """Fallback Fama-French 12-industry mapper from 4-digit SIC code (1..12)."""
    s = np.asarray(sic, dtype=np.int64)
    ff = np.full(len(s), 12, dtype=np.int64)
    # 1 NoDur
    m1 = (
        ((s >= 100) & (s <= 999))
        | ((s >= 2000) & (s <= 2399))
        | ((s >= 2700) & (s <= 2749))
        | ((s >= 2770) & (s <= 2799))
        | ((s >= 3100) & (s <= 3199))
        | ((s >= 3940) & (s <= 3989))
    )
    # 2 Durbl
    m2 = (
        ((s >= 2500) & (s <= 2519))
        | ((s >= 2590) & (s <= 2599))
        | ((s >= 3630) & (s <= 3659))
        | ((s >= 3710) & (s <= 3711))
        | (s == 3714) | (s == 3716)
        | ((s >= 3750) & (s <= 3751))
        | (s == 3792)
        | ((s >= 3900) & (s <= 3939))
        | ((s >= 3990) & (s <= 3999))
    )
    # 3 Manuf
    m3 = (
        ((s >= 2520) & (s <= 2589))
        | ((s >= 2600) & (s <= 2699))
        | ((s >= 2750) & (s <= 2769))
        | ((s >= 3000) & (s <= 3099))
        | ((s >= 3200) & (s <= 3569))
        | ((s >= 3580) & (s <= 3629))
        | ((s >= 3700) & (s <= 3709))
        | ((s >= 3712) & (s <= 3713))
        | (s == 3715)
        | ((s >= 3717) & (s <= 3749))
        | ((s >= 3752) & (s <= 3791))
        | ((s >= 3793) & (s <= 3799))
        | ((s >= 3830) & (s <= 3839))
        | ((s >= 3860) & (s <= 3899))
    )
    # 4 Enrgy
    m4 = ((s >= 1200) & (s <= 1399)) | ((s >= 2900) & (s <= 2999))
    # 5 Chems
    m5 = ((s >= 2800) & (s <= 2829)) | ((s >= 2840) & (s <= 2899))
    # 6 BusEq
    m6 = (
        ((s >= 3570) & (s <= 3579))
        | ((s >= 3660) & (s <= 3692))
        | ((s >= 3694) & (s <= 3699))
        | ((s >= 3810) & (s <= 3829))
        | ((s >= 7370) & (s <= 7379))
    )
    # 7 Telcm
    m7 = (s >= 4800) & (s <= 4899)
    # 8 Utils
    m8 = (s >= 4900) & (s <= 4949)
    # 9 Shops
    m9 = ((s >= 5000) & (s <= 5999)) | ((s >= 7200) & (s <= 7299)) | ((s >= 7600) & (s <= 7699))
    # 10 Hlth
    m10 = ((s >= 2830) & (s <= 2839)) | (s == 3693) | ((s >= 3840) & (s <= 3859)) | ((s >= 8000) & (s <= 8099))
    # 11 Money
    m11 = (s >= 6000) & (s <= 6999)

    for code, mask in [
        (1, m1), (2, m2), (3, m3), (4, m4), (5, m5), (6, m6),
        (7, m7), (8, m8), (9, m9), (10, m10), (11, m11),
    ]:
        ff[mask] = code
    return ff


def _month_add(yyyymm: pd.Series, k: int) -> pd.Series:
    y = yyyymm // 100
    m = yyyymm % 100
    total = (y * 12 + (m - 1)) + k
    return (total // 12) * 100 + (total % 12 + 1)


def _rank_standardize_cross_section(mat: np.ndarray) -> np.ndarray:
    """Rank-transform each column of mat (N, F) to [-1, +1]; NaN -> 0.0."""
    N, F = mat.shape
    out = np.zeros((N, F), dtype=np.float32)
    for j in range(F):
        col = mat[:, j]
        valid = np.isfinite(col)
        nv = int(valid.sum())
        if nv < 5:
            continue
        vals = col[valid]
        s = pd.Series(vals).rank(method="average").to_numpy(dtype=np.float64)
        out[valid, j] = (2.0 * (s - 0.5) / nv - 1.0).astype(np.float32)
    return out


def _build_ibes_features(crsp_keys: pd.DataFrame) -> pd.DataFrame:
    """Build strictly point-in-time I/B/E/S monthly features keyed on (permno, yyyymm)."""
    print("[dataset] Building point-in-time I/B/E/S features...", flush=True)
    cons = pd.read_parquet(DATA_CACHE / "ibes_consensus.parquet")
    act = pd.read_parquet(DATA_CACHE / "ibes_actuals.parquet")

    # Ensure numeric types
    for c in ("numest", "numup", "numdown", "meanest", "stdev"):
        cons[c] = pd.to_numeric(cons[c], errors="coerce")
    cons["fpi"] = cons["fpi"].astype(str)

    # Deduplicate monthly consensus per (permno, yyyymm, fpi) keeping latest statpers
    cons = cons.sort_values(["permno", "fpi", "yyyymm", "statpers"])
    fy1 = cons[cons["fpi"] == "1"].drop_duplicates(["permno", "yyyymm"], keep="last").copy()
    fy2 = cons[cons["fpi"] == "2"].drop_duplicates(["permno", "yyyymm"], keep="last").copy()

    # Create continuous monthly panel index for FY1/FY2 lags via calendar offset
    fy1 = fy1.sort_values(["permno", "yyyymm"])
    fy1["ym_prev1"] = _month_add(fy1["yyyymm"], -1)
    fy1["ym_prev3"] = _month_add(fy1["yyyymm"], -3)
    m_prev1 = fy1[["permno", "yyyymm", "meanest"]].rename(columns={"yyyymm": "ym_prev1", "meanest": "meanest_1m"})
    m_prev3 = fy1[["permno", "yyyymm", "meanest"]].rename(columns={"yyyymm": "ym_prev3", "meanest": "meanest_3m"})
    fy1 = fy1.merge(m_prev1, on=["permno", "ym_prev1"], how="left")
    fy1 = fy1.merge(m_prev3, on=["permno", "ym_prev3"], how="left")

    fy1["rev_1m_raw"] = fy1["meanest"] - fy1["meanest_1m"]
    fy1["rev_3m_raw"] = fy1["meanest"] - fy1["meanest_3m"]
    fy1["rev_breadth"] = (fy1["numup"].fillna(0) - fy1["numdown"].fillna(0)) / fy1["numest"].replace(0, np.nan)
    fy1["log_numest"] = np.log1p(np.maximum(0.0, fy1["numest"].fillna(0.0)))

    fy2 = fy2.sort_values(["permno", "yyyymm"])
    fy2["ym_prev3"] = _month_add(fy2["yyyymm"], -3)
    fy2_p3 = fy2[["permno", "yyyymm", "meanest"]].rename(columns={"yyyymm": "ym_prev3", "meanest": "fy2_meanest_3m"})
    fy2 = fy2.merge(fy2_p3, on=["permno", "ym_prev3"], how="left")
    fy2["rev_fy2_3m_raw"] = fy2["meanest"] - fy2["fy2_meanest_3m"]

    out = fy1[["permno", "yyyymm", "rev_1m_raw", "rev_3m_raw", "rev_breadth", "stdev", "log_numest"]].merge(
        fy2[["permno", "yyyymm", "rev_fy2_3m_raw"]],
        on=["permno", "yyyymm"],
        how="left",
    )

    # Strictly causal QTR SUE: match each actual earnings announcement to latest fpi='6'
    # consensus whose statpers < anndats AND fpedats == pends
    q_cons = cons[cons["fpi"] == "6"][["permno", "fpedats", "statpers", "meanest", "stdev"]].dropna(subset=["fpedats", "meanest"]).copy()
    q_cons = q_cons.rename(columns={"fpedats": "pends", "meanest": "q_meanest", "stdev": "q_stdev"})
    act_q = act[["permno", "pends", "anndats", "actual_eps"]].dropna(subset=["pends", "anndats", "actual_eps"]).copy()

    # Exact merge on (permno, pends) then keep only statpers < anndats (STRICTLY CAUSAL)
    sue_m = act_q.merge(q_cons, on=["permno", "pends"], how="inner")
    sue_m = sue_m[sue_m["statpers"] < sue_m["anndats"]].copy()
    sue_m = sue_m.sort_values(["permno", "pends", "statpers"]).drop_duplicates(["permno", "pends"], keep="last")
    sue_m["sue_num"] = sue_m["actual_eps"] - sue_m["q_meanest"]
    sue_m["sue_den"] = sue_m["q_stdev"].clip(lower=0.05)
    sue_m["sue_raw"] = (sue_m["sue_num"] / sue_m["sue_den"]).clip(-10.0, 10.0)
    sue_m["yyyymm"] = (sue_m["anndats"].dt.year * 100 + sue_m["anndats"].dt.month).astype(np.int64)
    sue_m = sue_m.sort_values(["permno", "yyyymm", "anndats"]).drop_duplicates(["permno", "yyyymm"], keep="last")

    # Map SUE onto crsp_keys via forward-fill within 3 months per permno
    sue_df = crsp_keys.merge(sue_m[["permno", "yyyymm", "sue_raw"]], on=["permno", "yyyymm"], how="left")
    sue_df = sue_df.sort_values(["permno", "yyyymm"])
    sue_df["sue_qtr"] = sue_df.groupby("permno")["sue_raw"].ffill(limit=3)

    out = out.merge(sue_df[["permno", "yyyymm", "sue_qtr"]], on=["permno", "yyyymm"], how="outer")
    return out


def build_panel_bundle(force: bool = False, start_yyyymm: int = 199601, end_yyyymm: int = 202511, top_n: int = 1000) -> Path:
    bundle_path = DATA_CACHE / "panel_bundle.npz"
    meta_path = DATA_CACHE / "panel_meta.json"
    if bundle_path.exists() and meta_path.exists() and not force:
        print(f"[skip] {bundle_path.name} already built", flush=True)
        return bundle_path

    print("[dataset] Loading raw WRDS parquet caches...", flush=True)
    msf = pd.read_parquet(DATA_CACHE / "crsp_monthly.parquet")
    dsf_agg = pd.read_parquet(DATA_CACHE / "crsp_daily_agg.parquet")
    ratios = pd.read_parquet(DATA_CACHE / "firm_ratios.parquet")
    opt = pd.read_parquet(DATA_CACHE / "optionm_monthly.parquet")
    macro = pd.read_parquet(DATA_CACHE / "macro_factors.parquet")

    # Clean monthly CRSP
    msf = msf.sort_values(["permno", "yyyymm"]).drop_duplicates(["permno", "yyyymm"], keep="last").reset_index(drop=True)
    msf["mthprc_abs"] = msf["mthprc"].abs()
    msf["mthcap"] = pd.to_numeric(msf["mthcap"], errors="coerce")

    # Merge daily server-side agg
    df = msf.merge(dsf_agg, on=["permno", "yyyymm"], how="left")

    # Exact safe implementation-lag returns (fallback to mthret on wipeout or invalid skip)
    for k in (1, 2, 5):
        valid_col = f"skip{k}_valid"
        raw_col = f"ret_skip{k}"
        use_skip = (df[valid_col].fillna(0) == 1) & (df["has_wipeout"].fillna(0) == 0) & df[raw_col].notna()
        df[f"ret_lag{k}"] = np.where(use_skip, df[raw_col], df["mthret"])

    # Compute exact 12-month rolling daily beta & idio vol from monthly sufficient stats
    print("[dataset] Computing rolling 12m daily OLS beta & idio vol...", flush=True)
    df = df.sort_values(["permno", "yyyymm"]).reset_index(drop=True)
    stat_cols = ["n_dm", "sum_r", "sum_m", "sum_r2", "sum_m2", "sum_rm"]
    for c in stat_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    g = df.groupby("permno", sort=False)
    rn = g["n_dm"].rolling(12, min_periods=1).sum().reset_index(level=0, drop=True)
    sr = g["sum_r"].rolling(12, min_periods=1).sum().reset_index(level=0, drop=True)
    sm = g["sum_m"].rolling(12, min_periods=1).sum().reset_index(level=0, drop=True)
    sr2 = g["sum_r2"].rolling(12, min_periods=1).sum().reset_index(level=0, drop=True)
    sm2 = g["sum_m2"].rolling(12, min_periods=1).sum().reset_index(level=0, drop=True)
    srm = g["sum_rm"].rolling(12, min_periods=1).sum().reset_index(level=0, drop=True)

    mean_r = sr / np.maximum(rn, 1.0)
    mean_m = sm / np.maximum(rn, 1.0)
    var_m = np.maximum(sm2 / np.maximum(rn, 1.0) - mean_m ** 2, 1e-10)
    var_r = np.maximum(sr2 / np.maximum(rn, 1.0) - mean_r ** 2, 0.0)
    cov_rm = srm / np.maximum(rn, 1.0) - mean_r * mean_m
    beta_raw = np.where(rn >= 60, cov_rm / var_m, np.nan)
    beta_raw = np.clip(beta_raw, -1.0, 4.0)
    resid_var = np.maximum(var_r - np.nan_to_num(beta_raw, 0.0) * cov_rm, 0.0)
    ivol_raw = np.where(rn >= 60, np.sqrt(resid_var * 252.0), np.nan)
    df["beta_12m"] = beta_raw
    df["ivol_12m"] = ivol_raw

    # CRSP momentum / vol / liquidity features (strictly causal using mthret shifts)
    print("[dataset] Computing CRSP return & microstructure features...", flush=True)
    df["log_ret"] = np.log1p(df["mthret"].clip(lower=-0.999))
    g = df.groupby("permno", sort=False)
    df["log_ret_s1"] = g["log_ret"].shift(1)
    g = df.groupby("permno", sort=False)
    df["mom_12_1"] = np.expm1(g["log_ret_s1"].rolling(11, min_periods=8).sum().reset_index(level=0, drop=True))
    df["mom_6_1"] = np.expm1(g["log_ret_s1"].rolling(5, min_periods=4).sum().reset_index(level=0, drop=True))
    df["mom_3_1"] = np.expm1(g["log_ret_s1"].rolling(2, min_periods=2).sum().reset_index(level=0, drop=True))
    df["rev_1m"] = -df["mthret"]
    df["log_ret_s12"] = g["log_ret"].shift(12)
    g = df.groupby("permno", sort=False)
    df["mom_36_12"] = np.expm1(g["log_ret_s12"].rolling(24, min_periods=12).sum().reset_index(level=0, drop=True))
    df["rvol_3m"] = g["rvol_1m"].rolling(3, min_periods=2).mean().reset_index(level=0, drop=True)
    df["amihud_1m"] = np.log1p(pd.to_numeric(df["amihud_1m"], errors="coerce").clip(lower=0.0))
    df["turnover_1m"] = np.log((df["mthvol"].clip(lower=0.0) / df["shrout"].replace(0, np.nan)).clip(lower=1e-6))
    df["qspread_raw"] = pd.to_numeric(df["qspread_1m"], errors="coerce")
    df["qspread_1m"] = np.log1p(df["qspread_raw"].clip(lower=0.0))

    # Merge WRDS Financial Ratios (strictly point-in-time public_date <= month_end)
    print("[dataset] Merging WRDS Financial Ratios...", flush=True)
    ratio_cols = [
        "permno", "yyyymm", "bm", "evm", "pe_exi", "pcf", "gprof",
        "roe", "roa", "opmad", "debt_invcap", "accrual", "ffi12",
    ]
    df = df.merge(ratios[ratio_cols], on=["permno", "yyyymm"], how="left")
    df["has_ratios"] = df[["bm", "roe", "gprof"]].notna().any(axis=1).astype(np.float32)
    evm = pd.to_numeric(df["evm"], errors="coerce")
    df["ebitda_ev"] = np.where(evm > 0.5, 1.0 / evm, np.nan)
    pe = pd.to_numeric(df["pe_exi"], errors="coerce")
    df["ep"] = np.where(pe.abs() > 0.5, np.clip(1.0 / pe, -1.0, 1.0), np.nan)
    pcf = pd.to_numeric(df["pcf"], errors="coerce")
    df["cfp"] = np.where(pcf.abs() > 0.5, np.clip(1.0 / pcf, -1.0, 1.0), np.nan)
    df["neg_accrual"] = -pd.to_numeric(df["accrual"], errors="coerce")

    # Industry code: ffi12 with SIC fallback (1..12)
    ffi12_num = pd.to_numeric(df["ffi12"], errors="coerce")
    sic_fb = _sic_to_ff12(df["siccd"].to_numpy())
    df["ff12_code"] = np.where(ffi12_num.between(1, 12), ffi12_num.fillna(0).astype(np.int64), sic_fb)

    # Merge point-in-time I/B/E/S features
    ibes = _build_ibes_features(df[["permno", "yyyymm"]])
    df = df.merge(ibes, on=["permno", "yyyymm"], how="left")
    prc_safe = df["mthprc_abs"].clip(lower=1.0)
    df["eps_rev_1m"] = df["rev_1m_raw"] / prc_safe
    df["eps_rev_3m"] = df["rev_3m_raw"] / prc_safe
    df["eps_rev_fy2_3m"] = df["rev_fy2_3m_raw"] / prc_safe
    df["analyst_disp"] = df["stdev"] / prc_safe
    df["has_ibes"] = df[["eps_rev_1m", "rev_breadth", "analyst_disp", "sue_qtr"]].notna().any(axis=1).astype(np.float32)

    # Merge OptionMetrics EOM volatility surface features
    print("[dataset] Merging OptionMetrics EOM vol surfaces...", flush=True)
    df = df.merge(opt, on=["permno", "yyyymm"], how="left")
    df["iv_30d_atm"] = 0.5 * (df["iv_30_c50"] + df["iv_30_p50"])
    df["iv_91d_atm"] = 0.5 * (df["iv_91_c50"] + df["iv_91_p50"])
    df["vrp_30d"] = df["iv_30d_atm"] - df["rvol_1m"]
    df["iv_skew_25d"] = df["iv_30_p25"] - df["iv_30_c25"]
    df["iv_cp_spread"] = df["iv_30_c50"] - df["iv_30_p50"]
    df["iv_term_slope"] = df["iv_30d_atm"] - df["iv_91d_atm"]
    df = df.sort_values(["permno", "yyyymm"]).reset_index(drop=True)
    g = df.groupby("permno", sort=False)
    df["iv_chg_1m"] = df["iv_30d_atm"] - g["iv_30d_atm"].shift(1)
    df["iv_skew_chg_1m"] = df["iv_skew_25d"] - g["iv_skew_25d"].shift(1)
    df["has_optionm"] = df[["iv_30d_atm", "iv_skew_25d", "iv_cp_spread"]].notna().any(axis=1).astype(np.float32)

    # Build strict next-month target table (calendar t+1, NO survivorship filter!)
    print("[dataset] Linking exact next-month (t+1) returns including delistings...", flush=True)
    df["ym_next"] = _month_add(df["yyyymm"], 1)
    nxt = df[["permno", "yyyymm", "mthret", "ret_lag1", "ret_lag2", "ret_lag5", "mthdelflg"]].rename(
        columns={
            "yyyymm": "ym_next",
            "mthret": "ret_next",
            "ret_lag1": "ret_next_lag1",
            "ret_lag2": "ret_next_lag2",
            "ret_lag5": "ret_next_lag5",
            "mthdelflg": "next_delflg",
        }
    )
    df = df.merge(nxt, on=["permno", "ym_next"], how="left")

    # Filter signal months start_yyyymm .. end_yyyymm
    months = sorted(int(m) for m in df["yyyymm"].unique() if start_yyyymm <= m <= end_yyyymm)
    T = len(months)
    N = top_n
    F = len(ALL_STOCK_FEATS)
    K = 15  # 1 intercept + 11 FF12 dummies + beta + log_mcap + ivol

    X = np.zeros((T, N, F), dtype=np.float32)
    B = np.zeros((T, N, K), dtype=np.float32)
    permno_grid = np.zeros((T, N), dtype=np.int64)
    eligible = np.zeros((T, N), dtype=bool)
    ret_next = np.zeros((T, N), dtype=np.float32)
    ret_lag1 = np.zeros((T, N), dtype=np.float32)
    ret_lag2 = np.zeros((T, N), dtype=np.float32)
    ret_lag5 = np.zeros((T, N), dtype=np.float32)
    spread_cost = np.zeros((T, N), dtype=np.float32)
    adv_usd = np.zeros((T, N), dtype=np.float32)
    dvol_daily = np.zeros((T, N), dtype=np.float32)

    missing_next_cnt = 0
    total_slots = 0
    cov_ratios, cov_ibes, cov_opt = [], [], []

    print(f"[dataset] Packing Top-{N} ex-ante panels across {T} months ({months[0]}->{months[-1]})...", flush=True)
    grouped = {int(ym): grp for ym, grp in df[(df["yyyymm"] >= start_yyyymm) & (df["yyyymm"] <= end_yyyymm)].groupby("yyyymm")}

    for t, ym in enumerate(months):
        sub = grouped[ym]
        # Ex-ante investability filter ONLY (never filter on ret_next!)
        sub = sub[
            (sub["mthprc_abs"] >= 5.0)
            & (sub["mthcap"] > 0.0)
            & (sub["n_days"].fillna(0) >= 12)
            & (sub["mthret"].notna())
        ].sort_values("mthcap", ascending=False).head(N)

        m = len(sub)
        if m == 0:
            continue

        eligible[t, :m] = True
        permno_grid[t, :m] = sub["permno"].to_numpy(dtype=np.int64)

        # Target returns: preserve delisting returns; impute rare missing
        r0 = sub["ret_next"].to_numpy(dtype=np.float64)
        miss = ~np.isfinite(r0)
        missing_next_cnt += int(miss.sum())
        total_slots += m
        r0 = np.where(miss, 0.0, r0)
        ret_next[t, :m] = r0.astype(np.float32)

        for arr, col in ((ret_lag1, "ret_next_lag1"), (ret_lag2, "ret_next_lag2"), (ret_lag5, "ret_next_lag5")):
            rk = sub[col].to_numpy(dtype=np.float64)
            rk = np.where(np.isfinite(rk), rk, r0)
            arr[t, :m] = rk.astype(np.float32)

        # Real CRSP closing quoted half-spread [2, 100] bps + 2 bps slippage/commission
        qs = sub["qspread_raw"].to_numpy(dtype=np.float64)
        qs_med = float(np.nanmedian(qs)) if np.isfinite(qs).any() else 0.0005
        qs = np.where(np.isfinite(qs), qs, qs_med)
        spread_cost[t, :m] = (np.clip(qs, 0.0002, 0.0100) + 0.0002).astype(np.float32)

        adv = sub["adv_1m"].to_numpy(dtype=np.float64)
        adv_med = float(np.nanmedian(adv)) if np.isfinite(adv).any() else 5e7
        adv_usd[t, :m] = np.clip(np.where(np.isfinite(adv) & (adv > 0), adv, adv_med), 1e5, 1e12).astype(np.float32)

        rv = sub["rvol_1m"].to_numpy(dtype=np.float64)
        rv_med = float(np.nanmedian(rv)) if np.isfinite(rv).any() else 0.30
        dvol_daily[t, :m] = (np.where(np.isfinite(rv) & (rv > 0), rv, rv_med) / np.sqrt(252.0)).astype(np.float32)

        # Cross-sectional rank-standardize 39 numeric features to [-1, +1]
        num_mat = sub[NUMERIC_FEATS].to_numpy(dtype=np.float64)
        X[t, :m, : len(NUMERIC_FEATS)] = _rank_standardize_cross_section(num_mat)
        # 3 binary modality coverage flags
        flag_mat = sub[FLAG_FEATS].to_numpy(dtype=np.float32)
        X[t, :m, len(NUMERIC_FEATS) :] = np.nan_to_num(flag_mat, 0.0)

        cov_ratios.append(float(flag_mat[:, 0].mean()))
        cov_ibes.append(float(flag_mat[:, 1].mean()))
        cov_opt.append(float(flag_mat[:, 2].mean()))

        # Barra risk matrix B_t (1 + 11 FF12 dummies + beta_12m + log_mcap + ivol_12m)
        B[t, :m, 0] = 1.0
        ff12 = sub["ff12_code"].to_numpy(dtype=np.int64)
        for c_idx in range(1, 12):
            B[t, :m, c_idx] = (ff12 == c_idx).astype(np.float32)

        for col_pos, vals in [
            (12, sub["beta_12m"].to_numpy(dtype=np.float64)),
            (13, np.log(np.maximum(sub["mthcap"].to_numpy(dtype=np.float64), 1.0))),
            (14, sub["ivol_12m"].to_numpy(dtype=np.float64)),
        ]:
            med = float(np.nanmedian(vals)) if np.isfinite(vals).any() else 0.0
            v = np.where(np.isfinite(vals), vals, med)
            sd = float(np.std(v))
            if sd > 1e-8:
                v = np.clip((v - np.mean(v)) / sd, -3.0, 3.0)
            else:
                v = np.zeros_like(v)
            B[t, :m, col_pos] = v.astype(np.float32)

    # Precompute exact PERMNO-matched turnover maps for differentiable PyTorch loss
    prev_slot_idx = np.full((T, N), -1, dtype=np.int64)
    exited_mask = np.zeros((T, N), dtype=bool)
    for t in range(1, T):
        prev_map = {int(permno_grid[t - 1, j]): j for j in range(N) if eligible[t - 1, j]}
        cur_set = {int(permno_grid[t, i]) for i in range(N) if eligible[t, i]}
        for i in range(N):
            if eligible[t, i]:
                p = int(permno_grid[t, i])
                if p in prev_map:
                    prev_slot_idx[t, i] = prev_map[p]
        for j in range(N):
            if eligible[t - 1, j] and int(permno_grid[t - 1, j]) not in cur_set:
                exited_mask[t, j] = True

    # Macro conditioning vector (strictly causal expanding z-score)
    macro = macro.sort_values("yyyymm").reset_index(drop=True)
    macro["mkt_vol_3m"] = macro["mktrf"].rolling(3, min_periods=2).std() * np.sqrt(12.0)
    macro["mkt_ret_12m"] = np.expm1(np.log1p(macro["mktrf"].clip(-0.99)).rolling(12, min_periods=6).sum())
    macro["rf_level"] = macro["rf"] * 12.0
    macro["ps_liq_level"] = pd.to_numeric(macro["ps_level"], errors="coerce").ffill().fillna(0.0)
    mac_raw = macro.set_index("yyyymm")[MACRO_FEATS].reindex(months).ffill().fillna(0.0)
    mac_z = mac_raw.copy()
    for c in MACRO_FEATS:
        mu = mac_raw[c].expanding(min_periods=12).mean()
        sd = mac_raw[c].expanding(min_periods=12).std().replace(0, np.nan)
        mac_z[c] = ((mac_raw[c] - mu) / sd).clip(-3.0, 3.0).fillna(0.0)
    X_mac = mac_z.to_numpy(dtype=np.float32)

    # Align FF6 + PS liquidity factor returns to target month (t+1!)
    target_months = [int(_month_add(pd.Series([ym]), 1).iloc[0]) for ym in months]
    fac_idx = macro.set_index("yyyymm")
    fac_cols = ["mktrf", "smb", "hml", "rmw", "cma", "umd", "rf", "ps_innov", "ps_vwf"]
    fac_next = fac_idx.reindex(target_months)[fac_cols].fillna(0.0).to_numpy(dtype=np.float64)

    np.savez_compressed(
        bundle_path,
        X=X,
        X_mac=X_mac,
        B=B,
        permno_grid=permno_grid,
        eligible=eligible,
        ret_next=ret_next,
        ret_lag1=ret_lag1,
        ret_lag2=ret_lag2,
        ret_lag5=ret_lag5,
        spread_cost=spread_cost,
        adv_usd=adv_usd,
        dvol_daily=dvol_daily,
        prev_slot_idx=prev_slot_idx,
        exited_mask=exited_mask,
        months=np.array(months, dtype=np.int64),
        target_months=np.array(target_months, dtype=np.int64),
        fac_next=fac_next,
    )

    meta = {
        "T": T,
        "N": N,
        "F": F,
        "K": K,
        "start_signal_yyyymm": int(months[0]),
        "end_signal_yyyymm": int(months[-1]),
        "start_target_yyyymm": int(target_months[0]),
        "end_target_yyyymm": int(target_months[-1]),
        "stock_features": ALL_STOCK_FEATS,
        "macro_features": MACRO_FEATS,
        "factor_cols": fac_cols,
        "modality_indices": MODALITY_INDICES,
        "mean_coverage_ratios": round(float(np.mean(cov_ratios)), 4),
        "mean_coverage_ibes": round(float(np.mean(cov_ibes)), 4),
        "mean_coverage_optionm": round(float(np.mean(cov_opt)), 4),
        "missing_next_ret_rate": round(float(missing_next_cnt / max(total_slots, 1)), 6),
        "mean_spread_bps": round(float(np.mean(spread_cost[eligible]) * 1e4), 2),
        "median_spread_bps": round(float(np.median(spread_cost[eligible]) * 1e4), 2),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[done] {bundle_path.name}: T={T}, N={N}, F={F}, K={K}", flush=True)
    print(f"  Coverage: Ratios={meta['mean_coverage_ratios']:.1%}, IBES={meta['mean_coverage_ibes']:.1%}, OptionM={meta['mean_coverage_optionm']:.1%}", flush=True)
    print(f"  Missing next-month return rate: {meta['missing_next_ret_rate']:.4%} | Mean half-spread+comm: {meta['mean_spread_bps']:.1f} bps (median {meta['median_spread_bps']:.1f} bps)", flush=True)
    return bundle_path


def load_panel_bundle() -> Tuple[Dict[str, np.ndarray], Dict]:
    bundle_path = DATA_CACHE / "panel_bundle.npz"
    meta_path = DATA_CACHE / "panel_meta.json"
    npz = np.load(bundle_path)
    data = {k: npz[k] for k in npz.files}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return data, meta


if __name__ == "__main__":
    build_panel_bundle()
