# Code written with Claude (Anthropic, claude.ai); see the paper's appendix for what it was asked to produce.
"""Raw data (FRED) for the house-price cycles project.

Series codes, sources and licences: docs/data_sources.md
"""
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

STATES = ("AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS "
          "MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY").split()

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"


# ---- Download (kept so that the files can be rebuilt; not needed to run the analysis) ----

def download_series(series_id, retries=2, pause=3.0):
    """Download one FRED series as a pandas Series indexed by date."""
    last_error = None
    for attempt in range(retries):
        try:
            df = pd.read_csv(FRED_URL.format(series_id), parse_dates=[0],
                             index_col=0, na_values=".")
            return df[series_id]
        except Exception as error:
            last_error = error
            time.sleep(pause)
    raise last_error


def _safe_download(series_id):
    try:
        return series_id, download_series(series_id)
    except Exception as error:
        return series_id, error


def download_many(series_ids, workers=2):
    """Download several series. Returns (DataFrame, list of failed ids)."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_safe_download, series_ids))
    ok = {sid: s for sid, s in results if isinstance(s, pd.Series)}
    failed = [sid for sid, s in results if not isinstance(s, pd.Series)]
    return pd.DataFrame(ok), failed


def download_us_hpi():
    """Download the national house price index (USSTHPI). Returns True if it worked."""
    RAW.mkdir(parents=True, exist_ok=True)
    us, failed = download_many(["USSTHPI"])
    if failed:
        print("Could not download:", failed)
        return False
    us.to_csv(RAW / "hpi_us.csv")
    return True


def download_all():
    """Rebuild every raw file from FRED. Nothing is written if a series fails."""
    RAW.mkdir(parents=True, exist_ok=True)
    hpi, f1 = download_many([f"{s}STHPI" for s in STATES])
    income, f2 = download_many([f"{s}PCPI" for s in STATES])
    us, f3 = download_many(["USSTHPI"])
    cpi, f4 = download_many(["CPIAUCSL"])
    failed = f1 + f2 + f3 + f4
    if failed:
        print("Nothing written. Failed series:", failed)
        return failed
    hpi.columns = [c[:-5] for c in hpi.columns]
    income.columns = [c[:-4] for c in income.columns]
    hpi[STATES].to_csv(RAW / "hpi_states.csv")
    income[STATES].to_csv(RAW / "income_states.csv")
    us.to_csv(RAW / "hpi_us.csv")
    cpi["CPIAUCSL"].resample("QS").mean().to_csv(RAW / "cpi_quarterly.csv")
    return failed


# ---- Reading the raw files ----

def _read(name):
    return pd.read_csv(RAW / name, index_col=0, parse_dates=[0])


def load_raw():
    """Return (hpi_states, income_states, cpi_quarterly, hpi_us).

    hpi_us is None while hpi_us.csv has not been downloaded.
    """
    hpi = _read("hpi_states.csv")
    income = _read("income_states.csv")
    cpi = _read("cpi_quarterly.csv").iloc[:, 0]
    us_path = RAW / "hpi_us.csv"
    hpi_us = _read("hpi_us.csv").iloc[:, 0] if us_path.exists() and us_path.stat().st_size > 0 else None
    return hpi, income, cpi, hpi_us