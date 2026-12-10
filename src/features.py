# Code written with Claude (Anthropic, claude.ai); see the paper's appendix for what it was asked to produce.
"""Construction of the variables for the house-price cycles project."""
import numpy as np
import pandas as pd

START = "1980-01-01"   # start of the sample (the beginning of the series is irregular)


def real_prices(hpi, cpi, start=START):
    """House price index divided by the quarterly CPI (prices after inflation).

    hpi: DataFrame (quarter x state); cpi: Series indexed by quarter start.
    Returns a DataFrame with the same columns, from `start` on.
    """
    cpi_aligned = cpi.reindex(hpi.index)
    if cpi_aligned.isna().any():
        raise ValueError("The CPI does not cover every quarter of the price index.")
    return hpi.div(cpi_aligned, axis=0).loc[start:]

def past_change(real, quarters=20):
    """Change in real prices over the `quarters` quarters BEFORE each date (feature 1)."""
    return real / real.shift(quarters) - 1


def future_change(real, quarters=8):
    """Change in real prices over the `quarters` quarters AFTER each date (target)."""
    return real.shift(-quarters) / real - 1


def known_income(income, dates, lag_years=2):
    """Income known at each quarterly date: the value of year (Y - lag_years).

    income: DataFrame (year x state), indexed by the first day of the year.
    dates: quarterly DatetimeIndex. Returns a DataFrame (dates x states).
    """
    by_year = income.copy()
    by_year.index = by_year.index.year
    years = pd.Index(dates.year - lag_years)
    known = by_year.reindex(years)
    known.index = dates
    return known


def income_change(known, quarters=20):
    """Change in the income known at each date, over the same window as feature 1."""
    return known / known.shift(quarters) - 1


def price_minus_income(past, income_growth):
    """Feature 2: price growth minus income growth over the same 5-year window."""
    return past - income_growth

def real_income(known, cpi):
    """Income known at each date, divided by the quarterly CPI at that date."""
    return known.div(cpi.reindex(known.index), axis=0)

def relative_to_country(past, reference):
    """Feature 3: a state's past change minus the national past change.

    reference: Series (dates) of the past change of the national benchmark.
    """
    return past.sub(reference, axis=0)

def build_table(future, past, gap, relative):
    """One row per (date, state): target and the three features. Rows with a missing value are dropped."""
    frames = {"target": future, "f1_past_change": past,
              "f2_price_minus_income": gap, "f3_relative_to_country": relative}
    long = pd.concat({name: df.stack() for name, df in frames.items()}, axis=1)
    long.index.names = ["date", "state"]
    return long.dropna().reset_index()

def make_table(hpi, income, cpi, past_q=20, future_q=8, real=True, lag_years=2,
               drop_states=(), start=START):
    """Build the (date, state) table for one specification of the project."""
    cols = [c for c in hpi.columns if c not in set(drop_states)]
    hpi, income = hpi[cols], income[cols]
    prices = real_prices(hpi, cpi, start=start) if real else hpi.loc[start:]
    past = past_change(prices, past_q)
    future = future_change(prices, future_q)
    known = known_income(income, prices.index, lag_years)
    if real:
        known = real_income(known, cpi)
    gap = price_minus_income(past, income_change(known, past_q))
    national = prices.mean(axis=1)
    relative = relative_to_country(past, national / national.shift(past_q) - 1)
    return build_table(future, past, gap, relative)

def make_table_us(hpi, income, cpi, us_hpi, past_q=20, future_q=8, lag_years=2, start=START):
    """Same table as make_table, but the benchmark of feature 3 is the national FHFA index (USSTHPI).

    us_hpi: Series (quarter), deflated here by the same CPI as the states.
    """
    prices = real_prices(hpi, cpi, start=start)
    past = past_change(prices, past_q)
    future = future_change(prices, future_q)
    known = real_income(known_income(income, prices.index, lag_years), cpi)
    gap = price_minus_income(past, income_change(known, past_q))

    us_real = (us_hpi.reindex(prices.index) / cpi.reindex(prices.index))
    if us_real.isna().any():
        raise ValueError("The national series does not cover every quarter.")
    relative = relative_to_country(past, us_real / us_real.shift(past_q) - 1)
    return build_table(future, past, gap, relative)

def max_drawdown_ahead(real, quarters=12):
    """Worst peak-to-trough change within the next `quarters` quarters, for each date and state.

    For a date t, look at the path from t to t+quarters and take the lowest value of price / running maximum - 1.
    Zero means the price never fell below an earlier high within the window.
    """
    values = real.values
    out = np.full(values.shape, np.nan)
    for i in range(len(values) - quarters):
        path = values[i:i + quarters + 1]
        running_max = np.maximum.accumulate(path, axis=0)
        out[i] = (path / running_max - 1).min(axis=0)
    return pd.DataFrame(out, index=real.index, columns=real.columns)


def make_table_drawdown(hpi, income, cpi, past_q=20, horizon_q=12, lag_years=2, start=START):
    """Same table as make_table, but the target is the worst peak-to-trough fall within the horizon."""
    prices = real_prices(hpi, cpi, start=start)
    past = past_change(prices, past_q)
    target = max_drawdown_ahead(prices, horizon_q)
    known = real_income(known_income(income, prices.index, lag_years), cpi)
    gap = price_minus_income(past, income_change(known, past_q))
    national = prices.mean(axis=1)
    relative = relative_to_country(past, national / national.shift(past_q) - 1)
    return build_table(target, past, gap, relative)