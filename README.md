# wrds-equity-alpha

Multi-Modal Institutional US Equity Cross-Sectional ML & Deep Learning Engine (`1996–2025`, Top-1,000 survivorship-free US stocks).

Combines **4 institutional WRDS databases** under one shared **differentiable Barra-style risk model** (dollar-, 12-sector-, beta-, size-, and idiosyncratic-vol-neutral), evaluated over **22 purged expanding out-of-sample years (`2004–2025`)** with **real stock-level CRSP closing quoted half-spreads**, **Almgren–Chriss AUM capacity curves**, and **`T+1/T+2/T+5` implementation-lag decay audits**.

> **Data Notice:** This repository contains **code, unit tests, aggregate summary metrics, and charts only**. Raw WRDS data (`data_cache/`) is strictly excluded per WRDS licensing agreements. Reproducing the backtest requires an active WRDS subscription with access to CRSP v2, Compustat/WRDS Financial Ratios, LSEG I/B/E/S, and OptionMetrics.

---

## Architecture & Institutional Hygiene

| WRDS Database | Table(s) | Coverage on Top-1,000 | Key Institutional Detail |
| :--- | :--- | :---: | :--- |
| **CRSP v2 Monthly** | `crsp.msf_v2` | `100.0%` | US common shares (`NS/EQTY/COM/Y/N-A-Q`), **integrated delisting returns** (`0.2256%` missing next-month rate) |
| **CRSP v2 Daily Agg** | `crsp.dsf_v2` + `ff.factors_daily` | `100.0%` | Server-side 12m daily OLS `beta`/`ivol`, closing quoted half-spread (`15.7 bps` mean / `5.3 bps` median), `ADV`, `T+1/T+2/T+5` lag returns |
| **Compustat / Ratios** | `wrdsapps.firm_ratio_ccm` | **`98.8%`** | Strictly point-in-time (`public_date <= month_end`) value, profitability, quality, leverage, accruals |
| **LSEG I/B/E/S** | `statsum_epsus` + `act_epsus` + `ibcrsphist` | **`98.7%`** | **Ex-ante consensus only** (excludes `actual` lookahead) + strictly causal QTR SUE (`statpers < anndats`) |
| **OptionMetrics** | `vsurfd1996..2025` + `opcrsphist` | **`94.8%`** | EOM 30d/91d vol surfaces: ATM IV, VRP (`IV - RV`), 25Δ skew, 50Δ call–put IV spread, term slope |
| **Factors & Macro** | `ff.fivefactors_monthly`, `ff.liq_ps`, `^TNX/^IRX` | `100.0%` | FF6 + Pastor–Stambaugh Liquidity evaluation & 5 causal Macro-FiLM conditioning features |

### Models (Shared Differentiable Barra Projection: `gross = 2.0`, `|w_i| <= 2.5%`)
1. **`Academic_MultiModal_EW`** — Equal-weight composite of 7 canonical signed signals.
2. **`Ridge_Barra`** — L2 linear regression with validation-tuned `alpha`.
3. **`LightGBM_Barra`** — Regularized GBDT (+ 4-Modality Alpha Waterfall).
4. **`CrossAttn_MSE_3Seed`** — Macro-FiLM + 2-layer Cross-Sectional Multi-Head Attention (fused SDPA, FP16 AMP), Huber loss (3 seeds).
5. **`CrossAttn_NetSharpe_5Seed`** — Identical attention architecture trained **end-to-end on PERMNO-matched, real-spread Net Sharpe** through the differentiable Barra projection (5 seeds).

---

## Out-of-Sample Results (`2004–2025` & Untouched `2016–2025` Holdout)

### Full 22-Year OOS (`2004-01 -> 2025-12`, Real CRSP Half-Spread + 2 bps + 50 bps/yr Borrow)

| Model | Gross SR | **Net SR (Real Spread)** | Net SR (Flat 10 bps) | CAGR | Vol | Max DD | TO/yr | Rank-IC | **FF6+PS α (NW t)** | **DSR** | `β_Mkt` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Academic_MultiModal_EW` | `+0.54` | `+0.23` | `+0.06` | `+1.1%` | `5.6%` | `-28.7%` | `21.5×` | `+0.0126` | `+0.2% (t=+0.26)` | `0.33` | `+0.01` |
| `Ridge_Barra` | `+1.00` | `+0.62` | `+0.41` | `+2.9%` | `4.9%` | `-13.9%` | `23.9×` | `+0.0210` | `+1.9% (t=+2.16)` | `0.92` | `+0.02` |
| `LightGBM_Barra` | `+1.26` | **`+0.94`** | `+0.79` | `+5.0%` | `5.3%` | `-11.9%` | `19.6×` | `+0.0191` | **`+3.9% (t=+4.16)`** | **`1.00`** | `+0.04` |
| `CrossAttn_MSE_3Seed` | `+0.46` | `+0.03` | `-0.20` | `+0.1%` | `3.0%` | `-11.9%` | `16.8×` | `+0.0111` | `-0.2% (t=-0.23)` | `0.09` | `+0.00` |
| `CrossAttn_NetSharpe_5Seed` | **`+1.72`** | **`+1.31`** | **`+1.07`** | `+4.9%` | **`3.7%`** | **`-11.2%`** | `19.8×` | **`+0.0262`** | **`+4.4% (t=+4.21)`** | **`1.00`** | `+0.03` |

### Untouched 10-Year Holdout (`2016-01 -> 2025-12`)

| Model | Gross SR | **Net SR (Real Spread)** | Net SR (Flat 10 bps) | CAGR | Max DD | **FF6+PS α (NW t)** | **DSR** | `β_Mkt` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Academic_MultiModal_EW` | `+0.64` | `+0.35` | `+0.15` | `+1.8%` | `-17.2%` | `+1.3% (t=+0.89)` | `0.34` | `+0.02` |
| `Ridge_Barra` | `+0.70` | `+0.41` | `+0.20` | `+2.2%` | `-13.9%` | `+0.7% (t=+0.48)` | `0.41` | `+0.06` |
| `LightGBM_Barra` | **`+1.13`** | **`+0.91`** | **`+0.76`** | **`+5.7%`** | `-11.9%` | **`+4.5% (t=+3.22)`** | **`0.92`** | `+0.03` |
| `CrossAttn_MSE_3Seed` | `+0.30` | `-0.04` | `-0.29` | `-0.2%` | `-11.9%` | `-0.1% (t=-0.11)` | `0.05` | `+0.00` |
| `CrossAttn_NetSharpe_5Seed` | `+0.93` | `+0.53` | `+0.24` | `+1.9%` | **`-11.2%`** | `+1.2% (t=+1.14)` | `0.56` | `+0.02` |

### 4-Modality Alpha Waterfall (`LightGBM_Barra`, `2004–2025` OOS)

| Cumulative Stack | Gross SR | **Net SR** | Max DD | TO/yr | Rank-IC | **FF6+PS α (NW t)** | **DSR** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_CRSP` | `+0.76` | `+0.38` | `-23.8%` | `27.9×` | `+0.0048` | `+1.2% (t=+0.94)` | `0.60` |
| `2_+Compustat` | `+1.02` | `+0.73` | `-16.4%` | `19.7×` | `+0.0171` | `+3.0% (t=+3.12)` | `0.97` |
| `3_+IBES` | **`+1.31`** | **`+1.01`** | **`-9.7%`** | **`19.1×`** | **`+0.0203`** | **`+4.5% (t=+4.64)`** | **`1.00`** |
| `4_+OptionMetrics` | `+1.26` | `+0.94` | `-11.9%` | `19.6×` | `+0.0191` | `+3.9% (t=+4.16)` | `1.00` |

### AUM Capacity Curve & Implementation-Lag Decay (`2004–2025` OOS Net SR)

| Strategy | `$0M` | `$10M` | `$50M` | `$100M` | `$250M` | `$500M` | `$1B` | `T+1` | `T+2` | `T+5` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LightGBM_Barra` | `+0.94` | `+0.83` | `+0.68` | `+0.57` | `+0.36` | `+0.13` | `-0.20` | `+0.79` | **`+0.80`** | `+0.55` |
| `CrossAttn_NetSharpe_5Seed` | **`+1.31`** | **`+1.20`** | **`+1.06`** | **`+0.95`** | **`+0.73`** | **`+0.48`** | **`+0.12`** | **`+1.06`** | **`+1.02`** | **`+0.70`** |

> **Holdout Forensic Note:** `CrossAttn_NetSharpe_5Seed` reached an all-time high through mid-2024 (`<4%` drawdown for 20 years, beating `LightGBM` across 2004–07, GFC, 2010–19, and COVID), before softening in late 2024–2025 due to post-2015 OptionMetrics alpha decay (`iv_cp_spread` IC dropped from `+0.0184` to `+0.0009` / `-0.0073`), `optionm.vsurfd2025` ending Aug 2025, and the 2024–2025 speculative squeeze flipping quality/dispersion signals. The 2016–2025 holdout was kept strictly untouched.

---

## Visual Diagnostics

![OOS Net Equity Curves and Drawdowns](figures/wrds_fig1_oos_equity_and_drawdowns.png)
![Gross vs Net Sharpe and FF6+PS Alpha](figures/wrds_fig2_model_ablation_and_ff6_alpha.png)
![4-Modality Alpha Waterfall and Feature Attribution](figures/wrds_fig3_modality_waterfall_and_attribution.png)
![AUM Capacity Curve and Implementation-Lag Decay](figures/wrds_fig4_capacity_and_lag_decay.png)
![Realized Factor Exposures and Regime Net Sharpe](figures/wrds_fig5_barra_neutrality_and_regimes.png)
![CrossAttn Multi-Seed Stability and Macro-FiLM Conditioning](figures/wrds_fig6_seed_stability_and_film.png)

---

## Reproduce

```bash
pip install -r requirements.txt
export WRDS_USERNAME="your_wrds_username"   # uses local ~/.pgpass

# 1. Verify unit tests (Barra neutrality, PERMNO parity, zero-lookahead, delistings, capacity)
pytest tests/test_wrds_alpha.py -v

# 2. Pull WRDS data (4-way parallel COPY TO STDOUT streaming into data_cache/)
python -m src.wrds_pull

# 3. Build Top-1,000 panel & run full 22-year walk-forward experiment
python run_experiment.py
```

---

## Repository Structure
- `src/wrds_pull.py` — Resumable, parallel WRDS `COPY TO STDOUT` data puller
- `src/dataset.py` — Survivorship-free Top-1,000 panel builder & causal rank standardization
- `src/barra.py` — Differentiable Barra-style orthogonal projection layer
- `src/models_baselines.py` — `Academic_MultiModal_EW`, `Ridge_Barra`, `LightGBM_Barra`
- `src/models_dl.py` — Macro-FiLM Cross-Sectional Attention (fused SDPA) + Net-Sharpe loss
- `src/analytics.py` — Exact PERMNO-keyed simulator, AUM capacity, lag decay, FF6+PS alpha, DSR
- `src/walkforward.py` — Purged expanding walk-forward engine
- `src/plots.py` — 300-DPI diagnostic chart generator
- `tests/test_wrds_alpha.py` — 5 strict `pytest` unit tests
- `results/summary.json` — Complete aggregate OOS metrics
- `figures/` — 6 verified diagnostic charts
