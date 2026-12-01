"""Streamlit app for the Themis Portfolio.

All calculations come from strategy.py, the same code as the Colab notebook,
so the default settings reproduce Table 2 of the prospectus exactly.
"""
import pandas as pd
import streamlit as st

import strategy as S

NAVY, NAVY_LIGHT, BURGUNDY = "#243F78", "#6A8FD4", "#9B1B3A"   # same colours as the notebook

st.set_page_config(page_title="Themis Portfolio", layout="wide")


@st.cache_data(ttl=24 * 3600, show_spinner="Downloading prices from Yahoo Finance...")
def load_data():
    return S.download_prices(), S.download_rf()


try:
    prices, irx = load_data()
except Exception as e:   # Yahoo sometimes refuses requests from cloud servers
    st.error(f"Could not download prices from Yahoo Finance ({e}). Please reload the page in a minute.")
    st.stop()

# ---------------- sidebar: assumptions the user can change ----------------
st.sidebar.header("Assumptions")
st.sidebar.caption("Defaults = prospectus base case.")
freq_label = st.sidebar.radio("Rebalance back to target weights",
                              ["Quarterly", "Monthly", "Annually", "Never (buy and hold)"],
                              help="How often the portfolio is traded back to its target weights.")
freq = {"Quarterly": "Q", "Monthly": "M", "Annually": "A", "Never (buy and hold)": "N"}[freq_label]
use_filter = st.sidebar.toggle("Trend filter (tested and rejected)", value=S.USE_FILTER,
                               disabled=(freq == "N"),
                               help="At each rebalancing date, a holding below its moving average is "
                                    "moved into 1-3 month T-bills until the next date.")
ma_days = st.sidebar.select_slider("Moving-average length (trading days)",
                                   options=[50, 100, 150, 200], value=S.MA_DAYS,
                                   disabled=not use_filter or freq == "N")
etf_bps = st.sidebar.slider("Transaction cost, ETFs (bps per trade)", 0, 50, 10)
btc_bps = st.sidebar.slider("Transaction cost, Bitcoin (bps per trade)", 0, 100, 25)
st.sidebar.subheader("Target weights (%)")
w_in = {
    "URTH": st.sidebar.number_input("Developed equity (URTH)", 0, 100, 55),
    "IEMG": st.sidebar.number_input("Emerging equity (IEMG)", 0, 100, 20),
    "GOVT": st.sidebar.number_input("US Treasuries (GOVT)", 0, 100, 10),
    "IAU": st.sidebar.number_input("Gold (IAU)", 0, 100, 10),
    "BTC-USD": st.sidebar.number_input("Bitcoin (BTC-USD)", 0, 100, 5),
    "BNDX": st.sidebar.number_input("International bonds, USD-hedged (BNDX)", 0, 100, 0,
                                    help="Not in the base case. Try e.g. 5% here and 5% in US Treasuries."),
}
total = sum(w_in.values())
if total == 0:
    st.error("At least one weight must be above zero.")
    st.stop()
if total != 100:
    st.sidebar.warning(f"Weights sum to {total}%. They are rescaled to 100%.")
bench_label = st.sidebar.radio("Benchmark", ["AOA (80/20)", "VT (global equity)"])
bench = bench_label.split()[0]

costs = {k: etf_bps for k in S.COST_BPS} | {"BTC-USD": btc_bps}
weights = {k: v / 100 for k, v in w_in.items()}

# ---------------- calculations (identical to the notebook) ----------------
strat_d, strat_w = S.run_strategy(prices, use_filter=use_filter and freq != "N", ma_days=ma_days,
                                  freq=freq, cost_bps=costs, weights=weights)
base_d, _ = S.run_strategy(prices)                      # prospectus base case, for comparison
bench_d = S.benchmark_daily(prices, bench)
daily = pd.DataFrame({"Your settings": strat_d.ret, bench_label: bench_d, "Prospectus base case": base_d.ret})
monthly = S.to_monthly(daily)
rf_m = S.monthly_rf(irx, monthly.index)
perf = pd.DataFrame({
    "Your settings": S.performance(monthly["Your settings"], monthly[bench_label], rf_m, daily["Your settings"]),
    "Prospectus base case": S.performance(monthly["Prospectus base case"], monthly[bench_label], rf_m,
                                          daily["Prospectus base case"]),
    bench_label: S.benchmark_own_stats(monthly[bench_label], rf_m, daily[bench_label]),
})

# ---------------- main panel ----------------
st.title("Themis Portfolio")
st.caption(f"Backtest {strat_w.index[0]:%d %b %Y} to {daily.index[-1]:%d %b %Y} "
           f"({len(monthly)} months). Data: Yahoo Finance (adjusted closes). Not investment advice.")

P = perf["Your settings"]
d_sharpe = P["Sharpe ratio"] - perf.loc["Sharpe ratio", bench_label]
d_dd = P["Max drawdown"] - perf.loc["Max drawdown", bench_label]
st.markdown(f"With these settings the portfolio's Sharpe ratio is **{d_sharpe:+.2f}** "
            f"{'above' if d_sharpe >= 0 else 'below'} the benchmark's, and its worst loss is "
            f"**{abs(d_dd) * 100:.1f} percentage points {'smaller' if d_dd >= 0 else 'larger'}**.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Annualised return", f"{P['Annualised avg. return']:.2%}",
          f"{P['Annualised avg. return'] - perf.loc['Annualised avg. return', bench_label]:+.2%} vs benchmark",
          help="12 x average monthly return.")
c2.metric("Volatility", f"{P['Annualised volatility']:.2%}",
          help="How much the return swings in a typical year (sqrt(12) x std of monthly returns).")
c3.metric("Sharpe ratio", f"{P['Sharpe ratio']:.2f}",
          help="Return above T-bills per unit of risk. Higher is better.")
c4.metric("Max drawdown", f"{P['Max drawdown']:.1%}",
          help="Worst loss from a previous peak, daily values.")

st.subheader("Growth of 1 USD")
# the base-case line is only shown when the settings differ from it (otherwise it hides "Your settings")
is_base = (freq == "Q" and not use_filter and etf_bps == 10 and btc_bps == 25
           and w_in == {"URTH": 55, "IEMG": 20, "GOVT": 10, "IAU": 10, "BTC-USD": 5, "BNDX": 0})
cols = ["Your settings", bench_label] + ([] if is_base else ["Prospectus base case"])
g = S.growth_of_one(daily[cols])
g = pd.concat([pd.DataFrame(1.0, index=[strat_w.index[0]], columns=g.columns), g])
st.line_chart(g, color=[NAVY, BURGUNDY, NAVY_LIGHT][:len(cols)])
if is_base:
    st.caption("Your settings are the prospectus base case.")

left, right = st.columns(2)
with left:
    st.subheader("Performance measures")
    pct = ["Annualised avg. return", "Annualised volatility", "Alpha (annualised)",
           "Tracking error", "CAGR", "Max drawdown"]
    show = perf.copy().astype(object)
    for r in perf.index:
        show.loc[r] = [("" if pd.isna(v) else f"{v:.2%}" if r in pct else
                        f"{v:.0f}" if r == "Months" else f"{v:.2f}") for v in perf.loc[r]]
    st.table(show)
    st.caption("Monthly data. Alpha and beta from OLS of excess returns on the benchmark's "
               "excess returns; alpha x 12, beta not annualised. IR = annualised active return / "
               "tracking error; appraisal ratio = alpha / residual risk. Risk-free: 13-week T-bill yield.")
with right:
    st.subheader("Drawdown")
    dd = pd.DataFrame({c: S.max_drawdown(daily[c])[1] for c in ["Your settings", bench_label]})
    st.line_chart(dd, color=[NAVY, BURGUNDY])
    st.caption(f"Client loss limit: -{S.LOSS_LIMIT:.0%}. Worst loss with these settings: {P['Max drawdown']:.1%}.")
    if use_filter and freq != "N":
        st.subheader("Share held in T-bills")
        st.area_chart(strat_w[S.CASH], color=NAVY_LIGHT)

years = len(monthly) / 12
st.caption(f"Traded per year (buys + sells): {strat_d.turnover.sum() / years:.0%} of the portfolio; "
           f"cost drag {strat_d.cost.sum() / years * 1e4:.1f} bps per year.")

with st.expander("About this strategy"):
    st.markdown("""
Fixed target weights in five holdings (Bitcoin through its spot price as a proxy for a spot ETF),
traded back to target at the end of every quarter. Weights drift with prices in between.
We also tested a 200-day trend filter (switch on the toggle to see it): with quarterly checks it
lowered both return and Sharpe ratio, so the prospectus base case does not use it.

Source code and run instructions: https://github.com/Andea-77-32/themis-portfolio. Prospectus and Colab notebook: see the repository.
""")

