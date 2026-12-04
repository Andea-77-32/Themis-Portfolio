"""
Themis Portfolio: shared strategy logic.
Target client: a student / young investor (20s, ~40-year horizon).

The SAME functions are used in the Colab notebook and in the Streamlit app,
so both always produce identical numbers for identical settings.

Base case: fixed target weights, rebalanced back to target at the end of every
quarter. A 200-day trend filter was investigated and rejected (see prospectus);
it stays in the code so the comparison can be reproduced.
"""
import time

import numpy as np
import pandas as pd
import statsmodels.api as sm

# ----------------------------------------------------------------------------
# Base-case configuration (quote these verbatim in the prospectus data box)
# ----------------------------------------------------------------------------
DOWNLOAD_START = "2013-11-01"   # ETF history for the 200-day average of the filter variant;
                                # Bitcoin data on Yahoo Finance starts on 17 Sep 2014
BACKTEST_START = "2014-09-30"   # portfolio is formed at the close of this day (end of Q3 2014)
END = "2026-09-30"              # last day of the sample (end of Q3 2026): 12 full years, 48 quarters

TARGET_WEIGHTS = {
    "URTH": 0.55,     # developed-market equity (MSCI World)
    "IEMG": 0.20,     # emerging-market equity
    "GOVT": 0.10,     # US Treasuries, all maturities
    "IAU": 0.10,      # physical gold
    "BTC-USD": 0.05,  # Bitcoin spot price, proxy for a spot Bitcoin ETF
}
CASH = "BIL"          # 1-3 month T-bill ETF (only used by the trend-filter variant)
BENCHMARKS = ["AOA", "VT"]   # AOA = main benchmark (80/20 aggressive allocation), VT = global equity
EXTRA_ASSETS = ["BNDX"]  # international bonds, hedged to USD: weight 0 in the base case, used in a robustness test and the app
RF_TICKER = "^IRX"    # 13-week T-bill yield, annual %, used as risk-free rate

REBAL_FREQ = "Q"      # "M" monthly, "Q" quarterly, "A" annual, "N" never (buy and hold)
USE_FILTER = False    # base case: no trend filter (investigated and rejected)
MA_DAYS = 200         # moving-average length of the (rejected) trend filter, in trading days
SIGNAL_LAG = 1        # filter signal uses prices up to the day BEFORE the trade
COST_BPS = {"URTH": 10, "IEMG": 10, "GOVT": 10, "IAU": 10, "BTC-USD": 25, "BNDX": 10, "BIL": 10}
BTC_ETF_FEE = 0.0025  # yearly fee deducted from the Bitcoin proxy (like a spot ETF)
TRADING_DAYS = 252
LOSS_LIMIT = 0.30     # client's maximum tolerable peak-to-trough loss (prospectus Section 2)

FREQ_MONTHS = {"M": 1, "Q": 3, "A": 12, "N": None}
ALL_TICKERS = list(TARGET_WEIGHTS) + EXTRA_ASSETS + [CASH] + BENCHMARKS


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def _yf_download(tickers, start, end, tries=4):
    """yf.download with retries until EVERY ticker has data.

    threads=False downloads one ticker after the other: parallel downloads can
    fail for single tickers ("database is locked" in yfinance's cache), and
    then one column is silently empty. We retry until all tickers are there.
    """
    import yfinance as yf
    tickers = [tickers] if isinstance(tickers, str) else list(tickers)
    # yfinance treats `end` as exclusive, so add one day to include END itself
    end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    missing = tickers
    for attempt in range(1, tries + 1):
        raw = yf.download(tickers, start=start, end=end_excl, auto_adjust=True,
                          progress=False, threads=False)
        if raw is not None and not raw.empty:
            close = raw["Close"]
            if isinstance(close, pd.Series):
                close = close.to_frame(tickers[0])
            missing = [t for t in tickers if t not in close.columns or close[t].notna().sum() == 0]
            if not missing:
                return close[tickers].copy()
        print(f"Download attempt {attempt}: no data for {missing}, retrying...")
        time.sleep(5 * attempt)
    raise RuntimeError(f"Yahoo Finance returned no data for {missing}. "
                       "Wait a minute and run the cell again.")


def download_prices(tickers=None, start=DOWNLOAD_START, end=END):
    """Daily adjusted closes (dividends and splits included) from Yahoo Finance.

    Returns a DataFrame on the US trading calendar (days on which the ETFs
    trade). Bitcoin, which trades every day, is sampled on those same dates.
    A fund that does not exist yet is NaN until its first price; the other
    funds keep their earlier history.
    """
    tickers = tickers or ALL_TICKERS
    px = _yf_download(tickers, start, end)
    px.index = pd.to_datetime(px.index).tz_localize(None).normalize()
    etfs = [t for t in tickers if t != "BTC-USD"]
    # keep the US trading days (drops weekends and US holidays); a fund that does not
    # exist yet is NaN until its first price, other funds keep their history
    if etfs:
        px = px.loc[px[etfs].notna().any(axis=1)]
    return px


def download_rf(start=DOWNLOAD_START, end=END):
    """13-week T-bill yield (annual %, Yahoo ^IRX) on its daily calendar."""
    s = _yf_download(RF_TICKER, start, end)[RF_TICKER]
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    return s.rename("IRX").dropna()


def monthly_rf(irx_daily, month_index):
    """Monthly risk-free return for each month in `month_index`.

    Uses the T-bill yield observed at the END OF THE PREVIOUS month, which is
    what an investor knew when the month started: rf_m = yield / 100 / 12.
    """
    irx_m = irx_daily.resample("ME").last()
    rf = (irx_m / 100 / 12).shift(1)
    return rf.reindex(month_index).ffill()


def daily_returns(prices, btc_fee=BTC_ETF_FEE):
    """Simple daily returns; the Bitcoin proxy pays an ETF-like fee."""
    r = prices.pct_change()
    if "BTC-USD" in r.columns and btc_fee:
        r["BTC-USD"] = r["BTC-USD"] - btc_fee / TRADING_DAYS
    return r


# ----------------------------------------------------------------------------
# Strategy
# ----------------------------------------------------------------------------
def rebalance_dates(index, start, end, freq=REBAL_FREQ):
    """Formation day plus the later rebalancing days.

    The portfolio is formed on the first trading day on or after `start`.
    It is then rebalanced on the last trading day of every 1, 3 or 12 months
    counted from the formation month (with a quarter-end start: Mar, Jun,
    Sep, Dec for "Q" and every September for "A"). "N" = never rebalanced.
    Every frequency therefore starts on the same day and covers the same sample.
    """
    idx = index[(index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end))]
    t0 = idx[0]
    step = FREQ_MONTHS[freq]
    if step is None:
        return pd.DatetimeIndex([t0])
    month_ends = pd.DatetimeIndex(pd.Series(idx, index=idx).groupby([idx.year, idx.month]).max().values)
    later = [d for d in month_ends
             if d > t0 and ((d.year - t0.year) * 12 + d.month - t0.month) % step == 0]
    return pd.DatetimeIndex([t0] + later)


def trend_signal(prices, ma_days=MA_DAYS, lag=SIGNAL_LAG):
    """True if the price is above its moving average, NaN while the average is not available yet.

    With lag=1 the signal for day t uses closes up to day t-1 only, so the
    trade at the close of day t never uses the price of day t itself.
    """
    ma = prices.rolling(ma_days, min_periods=ma_days).mean()
    above = (prices > ma).where(ma.notna())
    return above.shift(lag)


def target_weights(prices, dates, weights=TARGET_WEIGHTS, cash=CASH,
                   use_filter=USE_FILTER, ma_days=MA_DAYS, lag=SIGNAL_LAG):
    """Target weights on each rebalancing date.

    Every asset gets its fixed weight. Trend-filter variant only: if the asset
    is below its moving average, that weight goes to the cash ETF instead.
    While an asset does not yet have `ma_days` of price history, the filter
    cannot be computed and the asset is simply held (no future data is used).
    """
    assets = list(weights)
    w = pd.DataFrame(np.tile([weights[a] for a in assets], (len(dates), 1)),
                     index=dates, columns=assets)
    if use_filter:
        sig = trend_signal(prices[assets], ma_days, lag).reindex(dates)
        w = w.where(sig.fillna(1.0).astype(bool), 0.0)
    w[cash] = 1.0 - w.sum(axis=1)
    return w


def backtest(returns, weights_on_dates, cost_bps=COST_BPS):
    """Daily holdings simulation with drift between rebalancing dates.

    Day t0 (first rebalancing date): the portfolio is bought at target weights
    at the close (initial purchase cost ignored, as for the benchmark).
    Each later day: holdings earn that day's returns and drift; on a
    rebalancing date the portfolio trades back to the new targets at the
    close, paying cost_bps on the value traded in each asset.

    Returns a DataFrame with daily net return, turnover and cost.
    """
    cols = list(weights_on_dates.columns)
    r = returns[cols].loc[weights_on_dates.index[0]:]
    c = np.array([cost_bps.get(a, 0) / 1e4 for a in cols])
    rebal = set(weights_on_dates.index[1:])
    w = weights_on_dates.iloc[0].values.astype(float)
    out = np.zeros((len(r), 3))   # net return, turnover, cost
    R = r.values
    for i in range(1, len(r)):
        ri = np.nan_to_num(R[i])
        gross = float(w @ ri)
        w = w * (1 + ri) / (1 + gross)            # weights drift with prices
        turnover = cost = 0.0
        if r.index[i] in rebal:
            new = weights_on_dates.loc[r.index[i]].values
            trade = np.abs(new - w)
            turnover = trade.sum()
            cost = float(c @ trade)
            w = new.astype(float)
        out[i] = [(1 + gross) * (1 - cost) - 1, turnover, cost]
    res = pd.DataFrame(out, index=r.index, columns=["ret", "turnover", "cost"])
    return res.iloc[1:]


def run_strategy(prices, start=BACKTEST_START, end=END, use_filter=USE_FILTER,
                 ma_days=MA_DAYS, lag=SIGNAL_LAG, freq=REBAL_FREQ,
                 cost_bps=COST_BPS, weights=TARGET_WEIGHTS, btc_fee=BTC_ETF_FEE, cash=CASH):
    """Convenience wrapper: weights -> backtest. Returns (daily result, weights)."""
    w_sum = sum(weights.values())
    weights = {k: v / w_sum for k, v in weights.items() if v > 0}
    tickers = list(weights) + [cash]
    prices = prices.loc[:end]
    dates = rebalance_dates(prices.index, start, end, freq)
    # no trade on the very last day of the sample: nothing is held afterwards
    dates = dates[(dates < prices.index[-1]) | (dates == dates[0])]
    w = target_weights(prices, dates, weights, cash, use_filter, ma_days, lag)
    rets = daily_returns(prices[tickers], btc_fee)
    res = backtest(rets, w, cost_bps)
    return res, w


def growth_of_one(daily_ret):
    return (1 + daily_ret).cumprod()


def to_monthly(daily_ret):
    """Monthly compounded returns. A month without any daily return stays NaN (never 0)."""
    return (1 + daily_ret).resample("ME").prod(min_count=1) - 1


def benchmark_daily(prices, ticker, start=BACKTEST_START, end=END):
    """Buy-and-hold benchmark ETF, same formation day and calendar as the strategy."""
    p = prices[ticker].loc[start:end]
    return p.pct_change().iloc[1:]


# ----------------------------------------------------------------------------
# Performance measures (monthly data, 12 periods a year)
# ----------------------------------------------------------------------------
def max_drawdown(daily_ret):
    g = growth_of_one(daily_ret)
    peak = np.maximum(g.cummax(), 1.0)   # the starting value 1 counts as a peak
    dd = g / peak - 1
    return dd.min(), dd


def performance(rp_m, rb_m, rf_m, rp_d=None):
    """All prospectus metrics for monthly portfolio returns rp_m vs benchmark rb_m.

    Annualised average return = 12 x mean monthly return (arithmetic)
    Volatility                = sqrt(12) x std of monthly returns
    Sharpe ratio              = 12 x mean(rp - rf) / (sqrt(12) x std(rp - rf))
    Alpha, beta               = OLS of (rp - rf) on (rb - rf); alpha x 12; beta as estimated
    Information ratio         = 12 x mean(rp - rb) / (sqrt(12) x std(rp - rb))
    Appraisal ratio           = annualised alpha / annualised std of the regression residuals
    """
    df = pd.concat([rp_m, rb_m, rf_m], axis=1, keys=["p", "b", "f"], sort=True).dropna()
    ex_p, ex_b, act = df.p - df.f, df.b - df.f, df.p - df.b
    X = sm.add_constant(ex_b.values)
    ols = sm.OLS(ex_p.values, X).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    resid_sd = np.std(ols.resid, ddof=2) * np.sqrt(12)
    n_years = len(df) / 12
    out = {
        "Annualised avg. return": df.p.mean() * 12,
        "Annualised volatility": df.p.std() * np.sqrt(12),
        "Sharpe ratio": ex_p.mean() / ex_p.std() * np.sqrt(12),
        "Alpha (annualised)": ols.params[0] * 12,
        "Alpha t-stat (Newey-West)": ols.tvalues[0],
        "Beta": ols.params[1],
        "R-squared": ols.rsquared,
        "Tracking error": act.std() * np.sqrt(12),
        "Information ratio": (act.mean() / act.std() * np.sqrt(12)) if act.std() > 0 else np.nan,
        "Appraisal ratio": (ols.params[0] * 12 / resid_sd) if resid_sd > 1e-12 else np.nan,
        "CAGR": (1 + df.p).prod() ** (1 / n_years) - 1,
        "Max drawdown": max_drawdown(rp_d)[0] if rp_d is not None
                        else ((1 + df.p).cumprod() / (1 + df.p).cumprod().cummax() - 1).min(),
        "Months": len(df),
    }
    return pd.Series(out)


def benchmark_own_stats(rb_m, rf_m, rb_d=None):
    """Return, volatility, Sharpe, CAGR and max drawdown of a benchmark itself."""
    s = performance(rb_m, rb_m, rf_m, rb_d)
    for k in ["Alpha (annualised)", "Alpha t-stat (Newey-West)", "R-squared", "Tracking error",
              "Information ratio", "Appraisal ratio"]:
        s[k] = np.nan
    s["Beta"] = 1.0
    return s
