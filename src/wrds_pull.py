"""Fast, resumable, 4-way parallel WRDS puller using COPY TO STDOUT CSV streaming.

100% survivorship-free: first pulls the exact set of DISTINCT permnos that EVER
ranked in the Top 1,350 by mthcap (|mthprc| >= 4.0) in any month 1994-01..2025-12,
then downloads the COMPLETE 1994-2025 history (including low-price and delisting
months) for those permnos across all 4 institutional databases:
  1. crsp_monthly.parquet     (crsp.msf_v2, integrated delisting returns)
  2. macro_factors.parquet    (ff.fivefactors_monthly + ff.liq_ps + Yahoo ^TNX/^IRX)
  3. firm_ratios.parquet      (wrdsapps.firm_ratio_ccm point-in-time fundamentals)
  4. ibes_consensus.parquet   (ibes.statsum_epsus + ibcrsphist, EX-ANTE only)
  5. ibes_actuals.parquet     (ibes.act_epsus + ibcrsphist, point-in-time QTR EPS)
  6. optionm_monthly.parquet  (optionm.vsurfd1996..2025 + opcrsphist, EOM pivot)
  7. crsp_daily_agg.parquet   (crsp.dsf_v2 + ff.factors_daily server-side agg)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import os
from pathlib import Path
import queue
import threading
import time
from typing import Callable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import wrds


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_CACHE = PROJECT_ROOT / "data_cache"
DEFAULT_USERNAME = os.environ.get("WRDS_USERNAME", "")
MAX_WORKERS = 3

COMMON_FILTER = """
    sharetype = 'NS'
    AND securitytype = 'EQTY'
    AND securitysubtype = 'COM'
    AND usincflg = 'Y'
    AND issuertype IN ('ACOR', 'CORP')
    AND primaryexch IN ('N', 'A', 'Q')
"""

_pool: queue.Queue[wrds.Connection] = queue.Queue()
_all_conns: List[wrds.Connection] = []
_pool_ready = False
_init_lock = threading.Lock()


def _init_pool(username: str, size: int = MAX_WORKERS) -> None:
    """Open WRDS connections sequentially on main thread to avoid .pgpass races."""
    global _pool_ready
    with _init_lock:
        if _pool_ready:
            return
        label = username or "default"
        print(f"[wrds] Opening {size} pooled connections sequentially as '{label}'...", flush=True)
        for i in range(size):
            c = wrds.Connection(wrds_username=username) if username else wrds.Connection()
            _all_conns.append(c)
            _pool.put(c)
        _pool_ready = True
        print(f"[wrds] Pool of {size} connections ready.", flush=True)


def _close_all_conns() -> None:
    global _pool_ready
    for c in _all_conns:
        try:
            c.close()
        except Exception:
            pass
    _all_conns.clear()
    _pool_ready = False


def _copy_sql(username: str, sql: str, label: str = "") -> Tuple[pd.DataFrame, float, float]:
    """Stream SQL query via PostgreSQL COPY TO STDOUT WITH CSV HEADER using pooled conns."""
    _init_pool(username)
    last_exc: Exception | None = None
    for attempt in range(2):
        t0 = time.time()
        db = _pool.get()
        replace_conn = False
        try:
            raw_conn = db.connection.connection
            buf = io.BytesIO()
            with raw_conn.cursor() as cur:
                cur.copy_expert(f"COPY ({sql}) TO STDOUT WITH CSV HEADER", buf)
            nbytes = buf.getbuffer().nbytes
            buf.seek(0)
            df = pd.read_csv(buf, low_memory=False)
            dt = time.time() - t0
            return df, nbytes / 1e6, dt
        except Exception as exc:
            last_exc = exc
            replace_conn = True
            if attempt == 0:
                print(f"  [retry] {label} failed ({exc}); reconnecting in 2s...", flush=True)
                time.sleep(2.0)
        finally:
            if replace_conn:
                try:
                    db.close()
                except Exception:
                    pass
                with _init_lock:
                    new_c = wrds.Connection(wrds_username=username) if username else wrds.Connection()
                    _all_conns.append(new_c)
                    _pool.put(new_c)
            else:
                _pool.put(db)
    raise RuntimeError(f"Query failed for {label}: {last_exc}")


def _run_parallel_tasks(
    items: Sequence,
    worker_fn: Callable,
    max_workers: int = MAX_WORKERS,
) -> List:
    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(worker_fn, item) for item in items]
        for fut in as_completed(futs):
            results.append(fut.result())
    return results


def _permno_any_clause(permnos: np.ndarray, col: str = "permno") -> str:
    arr = ",".join(str(int(p)) for p in permnos)
    return f"{col} = ANY(ARRAY[{arr}]::int[])"


def pull_universe_permnos(username: str, force: bool = False) -> np.ndarray:
    out = DATA_CACHE / "universe_permnos.parquet"
    if out.exists() and not force:
        p = pd.read_parquet(out)["permno"].to_numpy(dtype=np.int64)
        print(f"[skip] {out.name}: {len(p):,} survivorship-free permnos", flush=True)
        return p

    print("[pull] Computing survivorship-free Top-1,350-ever PERMNO list (1994-2025)...", flush=True)
    sql = f"""
        WITH ranked AS (
            SELECT
                permno,
                ROW_NUMBER() OVER (PARTITION BY yyyymm ORDER BY mthcap DESC NULLS LAST) AS rk
            FROM crsp.msf_v2
            WHERE mthcaldt >= '1994-01-01'
              AND mthcaldt <= '2025-12-31'
              AND ABS(mthprc) >= 4.0
              AND mthcap > 0
              AND {COMMON_FILTER}
        )
        SELECT DISTINCT permno
        FROM ranked
        WHERE rk <= 1350
        ORDER BY permno
    """
    df, mb, dt = _copy_sql(username, sql, "universe_permnos")
    df["permno"] = df["permno"].astype(np.int64)
    df.to_parquet(out, index=False)
    print(f"[done] {out.name}: {len(df):,} unique permnos ({mb:.2f} MB in {dt:.1f}s)", flush=True)
    return df["permno"].to_numpy(dtype=np.int64)


def pull_macro_factors(username: str, force: bool = False) -> Path:
    out = DATA_CACHE / "macro_factors.parquet"
    if out.exists() and not force:
        print(f"[skip] {out.name} already cached", flush=True)
        return out
    print("[pull] ff.fivefactors_monthly + ff.liq_ps + Yahoo ^TNX/^IRX...", flush=True)
    ff5, _, _ = _copy_sql(
        username,
        """
        SELECT date, mktrf, smb, hml, rmw, cma, umd, rf
        FROM ff.fivefactors_monthly
        WHERE date >= '1994-01-01' AND date <= '2025-12-31'
        ORDER BY date
        """,
        "ff5",
    )
    ff5["date"] = pd.to_datetime(ff5["date"])
    ff5["yyyymm"] = (ff5["date"].dt.year * 100 + ff5["date"].dt.month).astype(np.int64)

    ps, _, _ = _copy_sql(
        username,
        """
        SELECT date, ps_level, ps_innov, ps_vwf
        FROM ff.liq_ps
        WHERE date >= '1994-01-01' AND date <= '2025-12-31'
        ORDER BY date
        """,
        "liq_ps",
    )
    ps["date"] = pd.to_datetime(ps["date"])
    ps["yyyymm"] = (ps["date"].dt.year * 100 + ps["date"].dt.month).astype(np.int64)

    df = ff5.merge(ps[["yyyymm", "ps_level", "ps_innov", "ps_vwf"]], on="yyyymm", how="left")

    try:
        import yfinance as yf
        yld = yf.download(["^TNX", "^IRX"], start="1994-01-01", end="2026-01-05", progress=False, auto_adjust=False)
        close = yld["Close"]
        y_m = close.resample("ME").last()
        y_m["yyyymm"] = (y_m.index.year * 100 + y_m.index.month).astype(np.int64)
        y_m["y10"] = pd.to_numeric(y_m["^TNX"], errors="coerce") / 100.0
        y_m["y3m"] = pd.to_numeric(y_m["^IRX"], errors="coerce") / 100.0
        y_m["term_spread_10y3m"] = y_m["y10"] - y_m["y3m"]
        df = df.merge(y_m[["yyyymm", "y10", "y3m", "term_spread_10y3m"]], on="yyyymm", how="left")
    except Exception as exc:
        print(f"  [warn] Yahoo yield pull failed ({exc}); using 0.0 proxy", flush=True)
        df["y10"] = np.nan
        df["y3m"] = df["rf"] * 12.0
        df["term_spread_10y3m"] = 0.0

    df["term_spread_10y3m"] = df["term_spread_10y3m"].ffill().fillna(0.0)
    df = df.drop_duplicates(subset=["yyyymm"], keep="last").sort_values("yyyymm").reset_index(drop=True)
    df.to_parquet(out, index=False)
    print(f"[done] {out.name}: {len(df):,} rows ({df['yyyymm'].min()}->{df['yyyymm'].max()})", flush=True)
    return out


def pull_crsp_monthly(username: str, permnos: np.ndarray, force: bool = False) -> Path:
    out = DATA_CACHE / "crsp_monthly.parquet"
    if out.exists() and not force:
        print(f"[skip] {out.name} already cached", flush=True)
        return out

    cdir = DATA_CACHE / "crsp_m_chunks"
    cdir.mkdir(parents=True, exist_ok=True)
    pclause = _permno_any_clause(permnos, "permno")
    chunks = [(y, min(y + 3, 2025)) for y in range(1994, 2026, 4)]

    def _work(yr_pair: Tuple[int, int]) -> pd.DataFrame:
        y0, y1 = yr_pair
        cp = cdir / f"msf_{y0}_{y1}.parquet"
        if cp.exists() and not force:
            return pd.read_parquet(cp)
        sql = f"""
            SELECT
                permno,
                yyyymm,
                mthcaldt,
                mthprc::real AS mthprc,
                mthcap::real AS mthcap,
                mthret::real AS mthret,
                mthretx::real AS mthretx,
                mthvol::real AS mthvol,
                mthprcvol::real AS mthprcvol,
                shrout::real AS shrout,
                siccd,
                mthdelflg,
                ticker
            FROM crsp.msf_v2
            WHERE mthcaldt >= '{y0}-01-01'
              AND mthcaldt <= '{y1}-12-31'
              AND {pclause}
              AND {COMMON_FILTER}
        """
        dfc, mb, dt = _copy_sql(username, sql, f"msf_{y0}_{y1}")
        dfc["mthcaldt"] = pd.to_datetime(dfc["mthcaldt"])
        dfc["permno"] = dfc["permno"].astype(np.int64)
        dfc["yyyymm"] = dfc["yyyymm"].astype(np.int64)
        dfc["siccd"] = pd.to_numeric(dfc["siccd"], errors="coerce").fillna(0).astype(np.int64)
        dfc.to_parquet(cp, index=False)
        print(f"  [msf {y0}-{y1}] {len(dfc):,} rows | {mb:.2f} MB | {dt:.1f}s", flush=True)
        return dfc

    print("[pull] crsp.msf_v2 (8 parallel 4-yr chunks)...", flush=True)
    parts = _run_parallel_tasks(chunks, _work)
    df = pd.concat(parts, ignore_index=True).drop_duplicates(["permno", "yyyymm"], keep="last")
    df.to_parquet(out, index=False)
    print(f"[done] {out.name}: {len(df):,} rows, {df['permno'].nunique():,} permnos ({df['yyyymm'].min()}->{df['yyyymm'].max()})", flush=True)
    return out


def pull_firm_ratios(username: str, permnos: np.ndarray, force: bool = False) -> Path:
    out = DATA_CACHE / "firm_ratios.parquet"
    if out.exists() and not force:
        print(f"[skip] {out.name} already cached", flush=True)
        return out

    cdir = DATA_CACHE / "ratios_chunks"
    cdir.mkdir(parents=True, exist_ok=True)
    pclause = _permno_any_clause(permnos, "permno")
    chunks = [(y, min(y + 3, 2025)) for y in range(1994, 2026, 4)]

    def _work(yr_pair: Tuple[int, int]) -> pd.DataFrame:
        y0, y1 = yr_pair
        cp = cdir / f"ratios_{y0}_{y1}.parquet"
        if cp.exists() and not force:
            return pd.read_parquet(cp)
        sql = f"""
            SELECT
                permno,
                public_date,
                bm::real AS bm,
                evm::real AS evm,
                pe_exi::real AS pe_exi,
                pcf::real AS pcf,
                opmad::real AS opmad,
                roa::real AS roa,
                roe::real AS roe,
                gprof::real AS gprof,
                debt_invcap::real AS debt_invcap,
                accrual::real AS accrual,
                ffi12
            FROM wrdsapps.firm_ratio_ccm
            WHERE public_date >= '{y0}-01-01'
              AND public_date <= '{y1}-12-31'
              AND {pclause}
        """
        dfc, mb, dt = _copy_sql(username, sql, f"ratios_{y0}_{y1}")
        dfc["public_date"] = pd.to_datetime(dfc["public_date"])
        dfc["permno"] = dfc["permno"].astype(np.int64)
        dfc["yyyymm"] = (dfc["public_date"].dt.year * 100 + dfc["public_date"].dt.month).astype(np.int64)
        dfc = dfc.sort_values(["permno", "yyyymm", "public_date"]).drop_duplicates(["permno", "yyyymm"], keep="last")
        dfc.to_parquet(cp, index=False)
        print(f"  [ratios {y0}-{y1}] {len(dfc):,} rows | {mb:.2f} MB | {dt:.1f}s", flush=True)
        return dfc

    print("[pull] wrdsapps.firm_ratio_ccm (8 parallel 4-yr chunks)...", flush=True)
    parts = _run_parallel_tasks(chunks, _work)
    df = pd.concat(parts, ignore_index=True).sort_values(["permno", "yyyymm", "public_date"]).drop_duplicates(["permno", "yyyymm"], keep="last")
    df.to_parquet(out, index=False)
    print(f"[done] {out.name}: {len(df):,} rows, {df['permno'].nunique():,} permnos ({df['yyyymm'].min()}->{df['yyyymm'].max()})", flush=True)
    return out


def pull_ibes(username: str, permnos: np.ndarray, force: bool = False) -> Tuple[Path, Path]:
    out_cons = DATA_CACHE / "ibes_consensus.parquet"
    out_act = DATA_CACHE / "ibes_actuals.parquet"
    pclause = _permno_any_clause(permnos, "l.permno")
    chunks = [(1994, 2001), (2002, 2009), (2010, 2017), (2018, 2025)]

    if not out_cons.exists() or force:
        cdir = DATA_CACHE / "ibes_cons_chunks"
        cdir.mkdir(parents=True, exist_ok=True)

        def _work_cons(yr_pair: Tuple[int, int]) -> pd.DataFrame:
            y0, y1 = yr_pair
            cp = cdir / f"ibes_cons_{y0}_{y1}.parquet"
            if cp.exists() and not force:
                return pd.read_parquet(cp)
            sql = f"""
                SELECT
                    l.permno,
                    s.statpers,
                    s.fpi,
                    s.numest::real AS numest,
                    s.numup::real AS numup,
                    s.numdown::real AS numdown,
                    s.meanest::real AS meanest,
                    s.stdev::real AS stdev,
                    s.fpedats
                FROM ibes.statsum_epsus s
                INNER JOIN wrdsapps_link_crsp_ibes.ibcrsphist l
                  ON s.ticker = l.ticker
                 AND l.score <= 2
                 AND {pclause}
                 AND s.statpers BETWEEN l.sdate AND COALESCE(l.edate, '2025-12-31'::date)
                WHERE s.statpers >= '{y0}-01-01'
                  AND s.statpers <= '{y1}-12-31'
                  AND s.measure = 'EPS'
                  AND s.usfirm = 1
                  AND s.fpi IN ('1', '2', '6')
            """
            dfc, mb, dt = _copy_sql(username, sql, f"ibes_cons_{y0}_{y1}")
            dfc["permno"] = dfc["permno"].astype(np.int64)
            dfc["statpers"] = pd.to_datetime(dfc["statpers"])
            dfc["fpedats"] = pd.to_datetime(dfc["fpedats"])
            dfc["yyyymm"] = (dfc["statpers"].dt.year * 100 + dfc["statpers"].dt.month).astype(np.int64)
            dfc.to_parquet(cp, index=False)
            print(f"  [ibes_cons {y0}-{y1}] {len(dfc):,} rows | {mb:.2f} MB | {dt:.1f}s", flush=True)
            return dfc

        print("[pull] ibes.statsum_epsus EX-ANTE (4 parallel 8-yr chunks, NO actual!)...", flush=True)
        parts = _run_parallel_tasks(chunks, _work_cons)
        dfc = pd.concat(parts, ignore_index=True)
        dfc.to_parquet(out_cons, index=False)
        print(f"[done] {out_cons.name}: {len(dfc):,} rows, {dfc['permno'].nunique():,} permnos", flush=True)
    else:
        print(f"[skip] {out_cons.name} already cached", flush=True)

    if not out_act.exists() or force:
        cdir = DATA_CACHE / "ibes_act_chunks"
        cdir.mkdir(parents=True, exist_ok=True)

        def _work_act(yr_pair: Tuple[int, int]) -> pd.DataFrame:
            y0, y1 = yr_pair
            cp = cdir / f"ibes_act_{y0}_{y1}.parquet"
            if cp.exists() and not force:
                return pd.read_parquet(cp)
            sql = f"""
                SELECT
                    l.permno,
                    a.pends,
                    a.anndats,
                    a.value::real AS actual_eps
                FROM ibes.act_epsus a
                INNER JOIN wrdsapps_link_crsp_ibes.ibcrsphist l
                  ON a.ticker = l.ticker
                 AND l.score <= 2
                 AND {pclause}
                 AND a.anndats BETWEEN l.sdate AND COALESCE(l.edate, '2025-12-31'::date)
                WHERE a.anndats >= '{y0}-01-01'
                  AND a.anndats <= '{y1}-12-31'
                  AND a.measure = 'EPS'
                  AND a.usfirm = 1
                  AND a.pdicity = 'QTR'
                  AND a.value IS NOT NULL
            """
            dfa, mb, dt = _copy_sql(username, sql, f"ibes_act_{y0}_{y1}")
            dfa["permno"] = dfa["permno"].astype(np.int64)
            dfa["pends"] = pd.to_datetime(dfa["pends"])
            dfa["anndats"] = pd.to_datetime(dfa["anndats"])
            dfa = dfa.sort_values(["permno", "anndats"]).drop_duplicates(["permno", "pends"], keep="first")
            dfa.to_parquet(cp, index=False)
            print(f"  [ibes_act {y0}-{y1}] {len(dfa):,} rows | {mb:.2f} MB | {dt:.1f}s", flush=True)
            return dfa

        print("[pull] ibes.act_epsus QTR point-in-time (4 parallel 8-yr chunks)...", flush=True)
        parts = _run_parallel_tasks(chunks, _work_act)
        dfa = pd.concat(parts, ignore_index=True).sort_values(["permno", "anndats"]).drop_duplicates(["permno", "pends"], keep="first")
        dfa.to_parquet(out_act, index=False)
        print(f"[done] {out_act.name}: {len(dfa):,} rows, {dfa['permno'].nunique():,} permnos", flush=True)
    else:
        print(f"[skip] {out_act.name} already cached", flush=True)

    return out_cons, out_act


def pull_optionm(username: str, permnos: np.ndarray, force: bool = False) -> Path:
    out = DATA_CACHE / "optionm_monthly.parquet"
    if out.exists() and not force:
        print(f"[skip] {out.name} already cached", flush=True)
        return out

    yr_dir = DATA_CACHE / "optionm_years"
    yr_dir.mkdir(parents=True, exist_ok=True)
    pclause = _permno_any_clause(permnos, "l.permno")
    years = list(range(1996, 2026))

    def _work(yr: int) -> pd.DataFrame:
        yp = yr_dir / f"vsurfd_eom_{yr}.parquet"
        if yp.exists() and not force:
            return pd.read_parquet(yp)
        sql = f"""
            WITH eom_dates AS (
                SELECT
                    v.secid,
                    EXTRACT(MONTH FROM v.date)::int AS mo,
                    MAX(v.date) AS max_dt
                FROM optionm.vsurfd{yr} v
                INNER JOIN wrdsapps_link_crsp_optionm.opcrsphist l
                  ON v.secid = l.secid
                 AND l.score <= 2
                 AND {pclause}
                 AND v.date BETWEEN l.sdate AND COALESCE(l.edate, '2025-12-31'::date)
                WHERE v.days IN (30, 91)
                  AND v.delta IN (25, 50, -50, -25)
                GROUP BY v.secid, EXTRACT(MONTH FROM v.date)::int
            ),
            piv AS (
                SELECT
                    v.secid,
                    e.max_dt AS date,
                    AVG(CASE WHEN v.days = 30 AND v.cp_flag = 'C' AND v.delta = 50  THEN v.impl_volatility END)::real AS iv_30_c50,
                    AVG(CASE WHEN v.days = 30 AND v.cp_flag = 'P' AND v.delta = -50 THEN v.impl_volatility END)::real AS iv_30_p50,
                    AVG(CASE WHEN v.days = 30 AND v.cp_flag = 'C' AND v.delta = 25  THEN v.impl_volatility END)::real AS iv_30_c25,
                    AVG(CASE WHEN v.days = 30 AND v.cp_flag = 'P' AND v.delta = -25 THEN v.impl_volatility END)::real AS iv_30_p25,
                    AVG(CASE WHEN v.days = 91 AND v.cp_flag = 'C' AND v.delta = 50  THEN v.impl_volatility END)::real AS iv_91_c50,
                    AVG(CASE WHEN v.days = 91 AND v.cp_flag = 'P' AND v.delta = -50 THEN v.impl_volatility END)::real AS iv_91_p50
                FROM optionm.vsurfd{yr} v
                INNER JOIN eom_dates e
                  ON v.secid = e.secid AND v.date = e.max_dt
                WHERE v.days IN (30, 91)
                  AND v.delta IN (25, 50, -50, -25)
                  AND v.impl_volatility IS NOT NULL
                  AND v.impl_volatility > 0
                  AND v.impl_volatility < 5.0
                GROUP BY v.secid, e.max_dt
            )
            SELECT
                l.permno,
                p.date,
                p.iv_30_c50, p.iv_30_p50, p.iv_30_c25, p.iv_30_p25, p.iv_91_c50, p.iv_91_p50
            FROM piv p
            INNER JOIN wrdsapps_link_crsp_optionm.opcrsphist l
              ON p.secid = l.secid
             AND l.score <= 2
             AND {pclause}
             AND p.date BETWEEN l.sdate AND COALESCE(l.edate, '2025-12-31'::date)
        """
        dfy, mb, dt = _copy_sql(username, sql, f"opt_{yr}")
        dfy["permno"] = dfy["permno"].astype(np.int64)
        dfy["date"] = pd.to_datetime(dfy["date"])
        dfy["yyyymm"] = (dfy["date"].dt.year * 100 + dfy["date"].dt.month).astype(np.int64)
        num_cols = ["iv_30_c50", "iv_30_p50", "iv_30_c25", "iv_30_p25", "iv_91_c50", "iv_91_p50"]
        dfy = dfy.groupby(["permno", "yyyymm"], as_index=False)[num_cols].mean()
        dfy.to_parquet(yp, index=False)
        print(f"  [opt {yr}] {len(dfy):,} rows | {mb:.2f} MB | {dt:.1f}s", flush=True)
        return dfy

    print("[pull] optionm.vsurfd1996..2025 EOM pivot (4 parallel workers)...", flush=True)
    parts = _run_parallel_tasks(years, _work)
    df = pd.concat(parts, ignore_index=True).drop_duplicates(["permno", "yyyymm"], keep="last")
    df.to_parquet(out, index=False)
    print(f"[done] {out.name}: {len(df):,} rows, {df['permno'].nunique():,} permnos ({df['yyyymm'].min()}->{df['yyyymm'].max()})", flush=True)
    return out


def pull_crsp_daily_agg(username: str, permnos: np.ndarray, force: bool = False) -> Path:
    out = DATA_CACHE / "crsp_daily_agg.parquet"
    if out.exists() and not force:
        print(f"[skip] {out.name} already cached", flush=True)
        return out

    cdir = DATA_CACHE / "daily_chunks"
    cdir.mkdir(parents=True, exist_ok=True)
    pclause = _permno_any_clause(permnos, "d.permno")
    chunks = [(y, min(y + 3, 2025)) for y in range(1994, 2026, 4)]

    def _work(yr_pair: Tuple[int, int]) -> pd.DataFrame:
        y0, y1 = yr_pair
        cp = cdir / f"dsf_agg_{y0}_{y1}.parquet"
        if cp.exists() and not force:
            return pd.read_parquet(cp)
        sql = f"""
            WITH base AS (
                SELECT
                    d.permno,
                    (d.yyyymmdd / 100)::int AS yyyymm,
                    d.dlyprc,
                    d.dlyret,
                    d.dlyprcvol,
                    d.dlybid,
                    d.dlyask,
                    d.dlyhigh,
                    d.dlylow,
                    f.mktrf,
                    ROW_NUMBER() OVER (
                        PARTITION BY d.permno, (d.yyyymmdd / 100)::int
                        ORDER BY d.dlycaldt
                    ) AS rn
                FROM crsp.dsf_v2 d
                LEFT JOIN ff.factors_daily f
                  ON d.dlycaldt = f.date
                WHERE d.dlycaldt >= '{y0}-01-01'
                  AND d.dlycaldt <= '{y1}-12-31'
                  AND {pclause}
                  AND d.sharetype = 'NS'
                  AND d.securitytype = 'EQTY'
                  AND d.securitysubtype = 'COM'
                  AND d.usincflg = 'Y'
                  AND d.issuertype IN ('ACOR', 'CORP')
                  AND d.primaryexch IN ('N', 'A', 'Q')
            )
            SELECT
                permno,
                yyyymm,
                COUNT(dlyret)::int AS n_days,
                (STDDEV_SAMP(dlyret) * SQRT(252.0))::real AS rvol_1m,
                (STDDEV_SAMP(CASE WHEN dlyret < 0 THEN dlyret END) * SQRT(252.0))::real AS down_vol_1m,
                MAX(dlyret)::real AS max_ret_1m,
                AVG(CASE WHEN dlyprcvol > 0 THEN ABS(dlyret) / (dlyprcvol / 1e6) END)::real AS amihud_1m,
                AVG(dlyprcvol)::real AS adv_1m,
                AVG(CASE WHEN dlybid > 0 AND dlyask > dlybid THEN 0.5 * (dlyask - dlybid) / (0.5 * (dlyask + dlybid)) END)::real AS qspread_1m,
                AVG(CASE WHEN dlylow > 0 AND dlyhigh >= dlylow THEN LN(dlyhigh / dlylow) END)::real AS hl_range_1m,
                AVG(CASE WHEN dlyhigh > dlylow THEN (dlyprc - dlylow) / (dlyhigh - dlylow) END)::real AS clv_1m,
                COUNT(CASE WHEN dlyret IS NOT NULL AND mktrf IS NOT NULL THEN 1 END)::int AS n_dm,
                SUM(CASE WHEN dlyret IS NOT NULL AND mktrf IS NOT NULL THEN dlyret END)::real AS sum_r,
                SUM(CASE WHEN dlyret IS NOT NULL AND mktrf IS NOT NULL THEN mktrf END)::real AS sum_m,
                SUM(CASE WHEN dlyret IS NOT NULL AND mktrf IS NOT NULL THEN dlyret * dlyret END)::real AS sum_r2,
                SUM(CASE WHEN dlyret IS NOT NULL AND mktrf IS NOT NULL THEN mktrf * mktrf END)::real AS sum_m2,
                SUM(CASE WHEN dlyret IS NOT NULL AND mktrf IS NOT NULL THEN dlyret * mktrf END)::real AS sum_rm,
                (EXP(SUM(CASE WHEN rn > 1 AND dlyret > -0.99 THEN LN(1.0 + dlyret) ELSE 0.0 END)) - 1.0)::real AS ret_skip1,
                (EXP(SUM(CASE WHEN rn > 2 AND dlyret > -0.99 THEN LN(1.0 + dlyret) ELSE 0.0 END)) - 1.0)::real AS ret_skip2,
                (EXP(SUM(CASE WHEN rn > 5 AND dlyret > -0.99 THEN LN(1.0 + dlyret) ELSE 0.0 END)) - 1.0)::real AS ret_skip5,
                MAX(CASE WHEN rn > 1 THEN 1 ELSE 0 END)::int AS skip1_valid,
                MAX(CASE WHEN rn > 2 THEN 1 ELSE 0 END)::int AS skip2_valid,
                MAX(CASE WHEN rn > 5 THEN 1 ELSE 0 END)::int AS skip5_valid,
                MAX(CASE WHEN dlyret <= -0.99 THEN 1 ELSE 0 END)::int AS has_wipeout
            FROM base
            GROUP BY permno, yyyymm
        """
        dfc, mb, dt = _copy_sql(username, sql, f"dsf_agg_{y0}_{y1}")
        dfc["permno"] = dfc["permno"].astype(np.int64)
        dfc["yyyymm"] = dfc["yyyymm"].astype(np.int64)
        dfc.to_parquet(cp, index=False)
        print(f"  [dsf_agg {y0}-{y1}] {len(dfc):,} rows | {mb:.2f} MB | {dt:.1f}s", flush=True)
        return dfc

    print("[pull] crsp.dsf_v2 server-side agg (4 parallel workers, 8 chunks)...", flush=True)
    parts = _run_parallel_tasks(chunks, _work)
    df = pd.concat(parts, ignore_index=True).drop_duplicates(["permno", "yyyymm"], keep="last")
    df.to_parquet(out, index=False)
    print(f"[done] {out.name}: {len(df):,} rows ({df['yyyymm'].min()}->{df['yyyymm'].max()})", flush=True)
    return out


def pull_all(username: str = DEFAULT_USERNAME, force: bool = False) -> None:
    t0 = time.time()
    DATA_CACHE.mkdir(parents=True, exist_ok=True)
    try:
        permnos = pull_universe_permnos(username, force=force)
        pull_macro_factors(username, force=force)
        pull_crsp_monthly(username, permnos, force=force)
        pull_firm_ratios(username, permnos, force=force)
        pull_ibes(username, permnos, force=force)
        pull_optionm(username, permnos, force=force)
        pull_crsp_daily_agg(username, permnos, force=force)
    finally:
        _close_all_conns()
    print(f"[wrds] All downloads complete in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--username", type=str, default=DEFAULT_USERNAME)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    pull_all(username=args.username, force=args.force)
