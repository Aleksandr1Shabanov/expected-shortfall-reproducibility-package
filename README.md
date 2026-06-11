# Expected Shortfall Forecasting

This repository contains the replication package for a seminar paper on one-day-ahead Expected Shortfall forecasting for U.S. equity returns. The analysis compares historical simulation with conditional models that use realised volatility, VIX, lagged weekly VIX, and the Treasury yield-curve slope.

The repository is designed for reproducibility. The raw market data are not stored in the repository. Instead, the analysis script downloads the required public Yahoo Finance series through `yfinance`, constructs the modelling dataset, estimates the forecasts, and writes the output tables and figures.

## Structure

```text
.
|-- paper/
|   |-- manuscript.md
|   `-- figures/
|-- results/
|   |-- data/
|   |-- figures/
|   `-- tables/
|-- src/
|   `-- market_risk_es_analysis.py
|-- requirements.txt
|-- README.md
|-- LICENSE
`-- .gitignore
```

`paper/manuscript.md` contains the current paper draft. The `results/figures` and `results/tables` folders contain reference outputs from the latest run. The `results/data` folder is used for generated data files, but those files are excluded from version control because they can be reproduced by running the script.

## Data

The empirical analysis uses four Yahoo Finance series:

| Ticker | Description | Role |
|---|---|---|
| `^GSPC` | S&P 500 index | Daily return target |
| `^VIX` | CBOE VIX index | Daily and weekly volatility state |
| `^TNX` | 10-year Treasury yield | Yield-curve slope |
| `^IRX` | 13-week Treasury bill yield | Yield-curve slope |

The reference sample starts in January 2000 and ends in June 2026. The out-of-sample forecast period begins in February 2005 after the initial 1,250-day rolling estimation window.

## Reproduction

From the repository root, create a virtual environment and install the required packages:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux, activate the environment with:

```bash
source .venv/bin/activate
```

Then run the analysis:

```bash
python -u src/market_risk_es_analysis.py --refresh
```

The script writes:

| Path | Contents |
|---|---|
| `results/data/` | downloaded prices, modelling dataset, forecasts, run metadata |
| `results/tables/` | summary statistics, backtests, Diebold-Mariano tests, robustness tables |
| `results/figures/` | Expected Shortfall forecasts, cumulative score advantage, VaR exceptions |

## Main Specification

The forecast target is the 2.5% left tail of daily S&P 500 log returns. The main low-frequency-state model includes lagged return, 21-day realised volatility, lagged daily VIX, lagged weekly VIX, and lagged monthly Treasury slope. Forecast accuracy is evaluated with the joint VaR/ES Fissler-Ziegel score, Diebold-Mariano tests with Newey-West standard errors, and VaR coverage tests.

## Reference Run

The reference outputs in this repository were produced on 11 June 2026 with Python 3.13.7, numpy 2.3.3, pandas 2.3.2, statsmodels 0.14.6, and yfinance 1.3.0.
