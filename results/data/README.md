# Data Directory

Raw input data are not stored in this repository. The analysis script downloads them from Yahoo Finance through the `yfinance` package when it is run.

The source tickers are:

| Ticker | Series |
|---|---|
| `^GSPC` | S&P 500 index |
| `^VIX` | CBOE VIX index |
| `^TNX` | 10-year Treasury yield |
| `^IRX` | 13-week Treasury bill yield |

Run from the repository root:

```bash
python -u src/market_risk_es_analysis.py --refresh
```

This creates the following generated files:

| File | Description |
|---|---|
| `raw_yfinance_prices.csv` | downloaded adjusted-close market data |
| `model_dataset.csv` | cleaned modelling dataset with returns and lagged predictors |
| `es_forecasts.csv` | out-of-sample VaR/ES forecasts and realised returns |
| `run_metadata.json` | run parameters, sample dates, package versions, and tickers |

These generated files are ignored by git because they can be reproduced from the script and because raw Yahoo Finance downloads should not be redistributed as committed source data.
