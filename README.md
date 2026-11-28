# Themis Portfolio: Streamlit app

Interactive companion to our 2270 Financial Modeling prospectus (Nova SBE, Group U): a growth portfolio for a student investor with a ~40-year horizon.

**Live app:** https://themis-portfolio-czep8vvpmyxchj2zvv9kdw.streamlit.app/

The app backtests a fixed-weight portfolio (55% developed equity URTH, 20% emerging equity IEMG,
10% US Treasuries GOVT, 10% gold IAU, 5% Bitcoin BTC-USD), rebalanced back to target at the end of
every quarter, from 30 Sep 2014 to 30 Sep 2026. Users can change the rebalancing rhythm (quarterly,
monthly, annually, never), switch on the 200-day trend filter we tested and rejected, change its
moving-average length, the transaction costs, the target weights and the benchmark (AOA 80/20 or VT
global equity), and see the growth-of-1 chart, drawdowns and all performance measures update.

`strategy.py` contains exactly the same functions and settings as the Colab notebook, so the default
settings reproduce Table 2 of the prospectus (Sharpe 0.90, max drawdown −27.2%).

## Files
- `app.py`: the Streamlit interface
- `strategy.py`: data, strategy and metric functions (identical to the notebook)
- `requirements.txt`: package versions
- `.streamlit/config.toml`: colour theme (navy and burgundy)

## Run locally (Python 3.11 or 3.12)
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy
share.streamlit.io > New app > this repository, branch `main`, file `app.py`.
If the app has been asleep, click "Yes, get this app back up" and wait about a minute.

Data: Yahoo Finance through `yfinance` (downloaded at run time, cached for 24 hours). Not investment advice.
