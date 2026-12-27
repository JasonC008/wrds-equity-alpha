"""Generate 6 publication-grade 300-DPI charts for wrds-equity-alpha."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PALETTE = {
    "Academic_MultiModal_EW": "#64748b",
    "Ridge_Barra": "#0ea5e9",
    "LightGBM_Barra": "#f59e0b",
    "CrossAttn_MSE_3Seed": "#8b5cf6",
    "CrossAttn_NetSharpe_5Seed": "#10b981",
}

SHORT_LABELS = {
    "Academic_MultiModal_EW": "Academic EW",
    "Ridge_Barra": "Ridge Barra",
    "LightGBM_Barra": "LightGBM",
    "CrossAttn_MSE_3Seed": "CrossAttn MSE",
    "CrossAttn_NetSharpe_5Seed": "CrossAttn NetSR (5s)",
}


def _ym_to_dt(ym: np.ndarray) -> pd.DatetimeIndex:
    return pd.to_datetime([f"{int(x)//100}-{int(x)%100:02d}-28" for x in ym])


def _setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#fafbfc",
        "axes.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linewidth": 0.6,
        "font.size": 9.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#e2e8f0",
    })


def generate_all_plots(res: Dict, meta: Dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    _setup_style()

    dt = _ym_to_dt(res["oos_months"])
    models = res["model_names"]
    sims = res["sims"]
    mf = res["metrics_full"]
    mh = res["metrics_holdout"]

    # 1. Cumulative Net Equity & Drawdowns (22-yr OOS)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
    for m in models:
        rn = sims[m]["r_net"]
        eq = np.cumprod(1.0 + rn)
        pk = np.maximum.accumulate(np.insert(eq, 0, 1.0))[1:]
        dd = (eq / np.maximum(pk, 1e-12) - 1.0) * 100.0
        lw = 2.4 if m == "CrossAttn_NetSharpe_5Seed" else 1.6
        lbl = f"{SHORT_LABELS[m]} (SR={mf[m]['net_sr']:+.2f}, TO={mf[m]['to_ann']:.1f}×)"
        ax1.plot(dt, eq, label=lbl, color=PALETTE[m], linewidth=lw)
        ax2.plot(dt, dd, color=PALETTE[m], linewidth=lw * 0.85, alpha=0.9)

    ax1.axvspan(pd.Timestamp("2016-01-01"), dt[-1], color="#10b981", alpha=0.06, label="Untouched Holdout (2016–2025)")
    ax2.axvspan(pd.Timestamp("2016-01-01"), dt[-1], color="#10b981", alpha=0.06)
    ax1.set_yscale("log")
    ax1.set_ylabel("Cumulative Growth of $1 (Log Scale)")
    ax1.set_title("WRDS Top-1,000 US Equities (2004–2025 OOS): Real-Spread Net Equity Curves & Drawdowns")
    ax1.legend(loc="upper left", fontsize=8.5, ncol=2)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(out_dir / "wrds_fig1_oos_equity_and_drawdowns.png", dpi=300)
    plt.close(fig)

    # 2. Gross vs Net Sharpe & Annualized FF6+PS Alpha
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.9))
    x = np.arange(len(models))
    w = 0.27
    gsr = [mf[m]["gross_sr"] for m in models]
    nsr = [mf[m]["net_sr"] for m in models]
    hsr = [mh[m]["net_sr"] for m in models]
    ax1.bar(x - w, gsr, w, label="Gross SR (2004–25)", color="#94a3b8")
    ax1.bar(x, nsr, w, label="Net SR Real Spread (2004–25)", color="#0ea5e9")
    ax1.bar(x + w, hsr, w, label="Net SR Holdout (2016–25)", color="#10b981")
    ax1.axhline(0, color="#334155", linewidth=0.8)
    for xi, v in zip(x, nsr):
        ax1.text(xi, v + (0.04 if v >= 0 else -0.09), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([SHORT_LABELS[m] for m in models], rotation=15, ha="right", fontsize=8.5)
    ax1.set_ylabel("Annualized Sharpe Ratio")
    ax1.set_title("Gross vs. Real-Spread Net Sharpe")
    ax1.legend(fontsize=7.8, loc="upper left")

    alphas = [mf[m]["ff6_alpha_ann"] * 100.0 for m in models]
    tstats = [mf[m]["ff6_alpha_t"] for m in models]
    bars = ax2.bar(x, alphas, 0.55, color=[PALETTE[m] for m in models])
    ax2.axhline(0, color="#334155", linewidth=0.8)
    for b, a, t in zip(bars, alphas, tstats):
        ax2.text(b.get_x() + b.get_width() / 2, a + (0.3 if a >= 0 else -0.45), f"{a:+.1f}%\n(t={t:+.1f})", ha="center", va="bottom" if a >= 0 else "top", fontsize=7.8)
    ax2.set_ylim(min(alphas) - 1.15, max(alphas) + 1.15)
    ax2.set_xticks(x)
    ax2.set_xticklabels([SHORT_LABELS[m] for m in models], rotation=15, ha="right", fontsize=8.5)
    ax2.set_ylabel("Annualized FF6 + PS Liq Alpha (%)")
    ax2.set_title("FF6 + Pastor–Stambaugh Alpha (NW HAC t-stat)", pad=10)
    fig.tight_layout()
    fig.savefig(out_dir / "wrds_fig2_model_ablation_and_ff6_alpha.png", dpi=300)
    plt.close(fig)

    # 3. 4-Modality Alpha Waterfall & Modality Attribution
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    wf_names = list(res["waterfall_metrics"].keys())
    wf_nsr = [res["waterfall_metrics"][k]["net_sr"] for k in wf_names]
    wf_gsr = [res["waterfall_metrics"][k]["gross_sr"] for k in wf_names]
    xw = np.arange(len(wf_names))
    ax1.bar(xw - 0.17, wf_gsr, 0.34, label="Gross Sharpe", color="#94a3b8")
    ax1.bar(xw + 0.17, wf_nsr, 0.34, label="Net Sharpe (Real Spread)", color="#f59e0b")
    for xi, v in zip(xw + 0.17, wf_nsr):
        ax1.text(xi, v + (0.04 if v >= 0 else -0.09), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.2, fontweight="bold")
    ax1.axhline(0, color="#334155", linewidth=0.8)
    ax1.set_xticks(xw)
    ax1.set_xticklabels(wf_names, rotation=12, ha="right", fontsize=8.5)
    ax1.set_ylabel("Annualized Sharpe Ratio")
    ax1.set_title("4-Modality Alpha Waterfall (LightGBM, 2004–2025 OOS)")
    ax1.legend(fontsize=8.2, loc="upper left")

    # Modality share: LightGBM gain vs CrossAttn input saliency
    mod_idx = meta["modality_indices"]
    mods = ["CRSP", "Compustat", "IBES", "OptionMetrics"]
    lgb_m = [float(res["lgb_importance"][mod_idx[k]].sum()) * 100.0 for k in mods]
    dl_s = res["dl_stock_saliency"]
    dl_s_norm = dl_s / max(dl_s.sum(), 1e-12)
    dl_m = [float(dl_s_norm[mod_idx[k]].sum()) * 100.0 for k in mods]
    xm = np.arange(len(mods))
    ax2.bar(xm - 0.18, lgb_m, 0.36, label="LightGBM Gain Share (%)", color="#f59e0b")
    ax2.bar(xm + 0.18, dl_m, 0.36, label="CrossAttn Saliency Share (%)", color="#10b981")
    ax2.set_xticks(xm)
    ax2.set_xticklabels(mods, fontsize=9)
    ax2.set_ylabel("Share of Total Signal Importance (%)")
    ax2.set_title("Feature Importance by Institutional Data Modality")
    ax2.legend(fontsize=8.2)
    fig.tight_layout()
    fig.savefig(out_dir / "wrds_fig3_modality_waterfall_and_attribution.png", dpi=300)
    plt.close(fig)

    # 4. AUM Capacity Curve & Implementation-Lag Decay
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8))
    aums_m = [a / 1e6 for a in res["aum_grid"]]
    aum_labels = ["$0", "$10M", "$50M", "$100M", "$250M", "$500M", "$1B", "$2B"]
    xa = np.arange(len(aums_m))
    for m, srs in res["capacity"].items():
        ax1.plot(xa, srs, marker="o", linewidth=2.0, color=PALETTE[m], label=SHORT_LABELS[m])
    ax1.axhline(0, color="#334155", linewidth=0.8)
    ax1.set_xticks(xa)
    ax1.set_xticklabels(aum_labels, rotation=20, ha="right", fontsize=8.5)
    ax1.set_ylabel("Net Sharpe (Spread + Almgren–Chriss Impact)")
    ax1.set_title("Strategy Capacity Curve ($0 → $2B AUM)")
    ax1.legend(fontsize=8.2)

    lags = ["T+0", "T+1", "T+2", "T+5"]
    xl = np.arange(len(lags))
    for m, dvals in res["lag_decay"].items():
        ax2.plot(xl, [dvals[l] for l in lags], marker="s", linewidth=2.0, color=PALETTE[m], label=SHORT_LABELS[m])
    ax2.axhline(0, color="#334155", linewidth=0.8)
    ax2.set_xticks(xl)
    ax2.set_xticklabels(["T+0 (EOM)", "T+1 Day", "T+2 Days", "T+5 Days"], fontsize=8.8)
    ax2.set_ylabel("Net Sharpe (Real CRSP Spread)")
    ax2.set_title("Implementation-Lag Decay Audit (crsp.dsf_v2)")
    ax2.legend(fontsize=8.2)
    fig.tight_layout()
    fig.savefig(out_dir / "wrds_fig4_capacity_and_lag_decay.png", dpi=300)
    plt.close(fig)

    # 5. Realized FF6 Factor Betas & Regime Net Sharpe
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    fb_keys = ["beta_mkt", "beta_smb", "beta_hml", "beta_umd"]
    fb_labels = ["Mkt-RF", "SMB (Size)", "HML (Value)", "UMD (Mom)"]
    xb = np.arange(len(fb_keys))
    bw = 0.16
    for i, m in enumerate(models):
        vals = [mf[m][k] for k in fb_keys]
        ax1.bar(xb + (i - 2) * bw, vals, bw, color=PALETTE[m], label=SHORT_LABELS[m])
    ax1.axhline(0, color="#334155", linewidth=0.8)
    ax1.set_xticks(xb)
    ax1.set_xticklabels(fb_labels, fontsize=9)
    ax1.set_ylabel("Realized Factor Beta (FF6+PS)")
    ax1.set_title("Realized Factor Exposures (Barra Neutrality Check)")
    ax1.legend(fontsize=7.6, ncol=2)

    regimes = [
        ("2004–07\nPre-GFC", 200401, 200712),
        ("2008–09\nGFC", 200801, 200912),
        ("2010–19\nPost-GFC", 201001, 201912),
        ("2020–21\nCOVID", 202001, 202112),
        ("2022–25\nRates/AI", 202201, 202512),
    ]
    xr = np.arange(len(regimes))
    om = res["oos_months"]
    for i, m in enumerate(("Academic_MultiModal_EW", "LightGBM_Barra", "CrossAttn_NetSharpe_5Seed")):
        rsrs = []
        rn = sims[m]["r_net"]
        for _, y0, y1 in regimes:
            msk = (om >= y0) & (om <= y1)
            sub_r = rn[msk]
            sr = float(np.sqrt(12.0) * sub_r.mean() / (sub_r.std(ddof=1) + 1e-10)) if len(sub_r) > 2 else 0.0
            rsrs.append(sr)
        ax2.bar(xr + (i - 1) * 0.25, rsrs, 0.25, color=PALETTE[m], label=SHORT_LABELS[m])
    ax2.axhline(0, color="#334155", linewidth=0.8)
    ax2.set_xticks(xr)
    ax2.set_xticklabels([r[0] for r in regimes], fontsize=8.3)
    ax2.set_ylabel("Regime Net Sharpe")
    ax2.set_title("Net Sharpe Across Macro Regimes (2004–2025)")
    ax2.legend(fontsize=8.0)
    fig.tight_layout()
    fig.savefig(out_dir / "wrds_fig5_barra_neutrality_and_regimes.png", dpi=300)
    plt.close(fig)

    # 6. CrossAttn Seed Stability & Macro-FiLM Saliency
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))
    seeds = sorted(res["seed_metrics"].keys())
    s_nsr = [res["seed_metrics"][s]["net_sr"] for s in seeds]
    s_labels = [f"Seed {s}" for s in seeds] + ["5-Seed\nEnsemble"]
    s_vals = s_nsr + [mf["CrossAttn_NetSharpe_5Seed"]["net_sr"]]
    cols = ["#93c5fd"] * len(seeds) + ["#10b981"]
    xs = np.arange(len(s_vals))
    bars = ax1.bar(xs, s_vals, 0.6, color=cols)
    ax1.axhline(0, color="#334155", linewidth=0.8)
    for b, v in zip(bars, s_vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + (0.04 if v >= 0 else -0.09), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.2, fontweight="bold")
    ax1.set_ylim(0.0, max(s_vals) + 0.22)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(s_labels, fontsize=8.5)
    ax1.set_ylabel("Full OOS Net Sharpe (2004–2025)")
    ax1.set_title("CrossAttn NetSharpe: Multi-Seed Stability", pad=10)

    # Top 12 stock features + Macro-FiLM saliency
    mnames = meta["macro_features"]
    msal = res["dl_macro_saliency"]
    msal_pct = msal / max(msal.sum(), 1e-12) * 100.0
    order = np.argsort(msal_pct)
    ax2.barh([mnames[i] for i in order], msal_pct[order], color="#6366f1")
    ax2.set_xlabel("Share of Macro-FiLM Gradient Saliency (%)")
    ax2.set_title("Learned Macro-FiLM Conditioning Importance")
    fig.tight_layout()
    fig.savefig(out_dir / "wrds_fig6_seed_stability_and_film.png", dpi=300)
    plt.close(fig)

    print(f"[plots] Saved 6 charts to {out_dir}", flush=True)
