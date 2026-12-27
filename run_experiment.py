"""End-to-end runner for wrds-equity-alpha."""

from __future__ import annotations

import json
from pathlib import Path

from src.dataset import build_panel_bundle, load_panel_bundle
from src.plots import generate_all_plots
from src.walkforward import run_walkforward_suite


FIGURES_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR = Path(__file__).resolve().parent / "results"


def _fmt_row(name: str, m: dict) -> str:
    return (
        f"{name:<27s} | GSR {m['gross_sr']:+5.2f} | NSR {m['net_sr']:+5.2f} | "
        f"Flat10 {m['net_sr_flat10']:+5.2f} | CAGR {m['cagr']*100:+5.1f}% | "
        f"Vol {m['vol']*100:4.1f}% | DD {m['max_dd']*100:+5.1f}% | "
        f"TO {m['to_ann']:4.1f}x | IC {m['rank_ic']:+.4f} | "
        f"FF6a {m['ff6_alpha_ann']*100:+5.1f}% (t={m['ff6_alpha_t']:+4.2f}) | "
        f"DSR {m['dsr']:.2f} | bMkt {m['beta_mkt']:+.2f}"
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_panel_bundle()
    data, meta = load_panel_bundle()
    res = run_walkforward_suite(data, meta)

    print("\n" + "=" * 120)
    print("FULL 22-YEAR OOS RESULTS (2004-01 -> 2025-12, Real CRSP Quoted Half-Spread + 2bps + 50bps/yr Borrow)")
    print("=" * 120)
    for m in res["model_names"]:
        print(_fmt_row(m, res["metrics_full"][m]))

    print("\n" + "=" * 120)
    print("UNTOUCHED 10-YEAR HOLDOUT (2016-01 -> 2025-12)")
    print("=" * 120)
    for m in res["model_names"]:
        print(_fmt_row(m, res["metrics_holdout"][m]))

    print("\n" + "=" * 120)
    print("4-MODALITY ALPHA WATERFALL (LightGBM, 2004-2025 OOS)")
    print("=" * 120)
    for nm, m in res["waterfall_metrics"].items():
        print(_fmt_row(nm, m))

    print("\n" + "=" * 120)
    print("INDIVIDUAL CROSSATTN NETSHARPE SEEDS (2004-2025 OOS)")
    print("=" * 120)
    for s, m in res["seed_metrics"].items():
        print(_fmt_row(f"CrossAttn_Seed_{s}", m))

    print("\nAUM Capacity Curve (Net SR):")
    for m, srs in res["capacity"].items():
        lbls = " | ".join(f"${a/1e6:.0f}M:{sr:+.2f}" for a, sr in zip(res["aum_grid"], srs))
        print(f"  {m:<26s}: {lbls}")

    print("\nImplementation-Lag Decay (Net SR):")
    for m, d in res["lag_decay"].items():
        print(f"  {m:<26s}: " + " | ".join(f"{k}:{v:+.2f}" for k, v in d.items()))

    # Save JSON summary
    summary = {
        "meta": meta,
        "metrics_full": res["metrics_full"],
        "metrics_holdout": res["metrics_holdout"],
        "seed_metrics": {str(k): v for k, v in res["seed_metrics"].items()},
        "waterfall_metrics": res["waterfall_metrics"],
        "aum_grid": res["aum_grid"],
        "capacity": res["capacity"],
        "lag_decay": res["lag_decay"],
        "lgb_top_features": [
            (meta["stock_features"][i], float(res["lgb_importance"][i]))
            for i in sorted(range(len(meta["stock_features"])), key=lambda k: -res["lgb_importance"][k])[:15]
        ],
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Render charts to figures/
    generate_all_plots(res, meta, FIGURES_DIR)
    print("\n[done] Experiment complete. Summary saved to results/summary.json", flush=True)


if __name__ == "__main__":
    main()
