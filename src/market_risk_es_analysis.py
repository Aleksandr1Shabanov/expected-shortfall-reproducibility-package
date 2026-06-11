"""
Mixed-frequency Expected Shortfall forecasting experiment.

The script downloads freely available market data through yfinance, constructs a
daily S&P 500 return sample, estimates one-day-ahead 2.5% VaR and ES forecasts,
and compares:

1. Historical simulation (single-frequency benchmark).
2. Daily quantile/ES regression.
3. Mixed-frequency quantile/ES regression with lagged weekly VIX and lagged
   monthly yield-curve slope.

Outputs are written under results/data, results/tables, and results/figures.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels
import yfinance as yf
from scipy.stats import chi2, norm


ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "results"
DATA_DIR = OUT_ROOT / "data"
TABLE_DIR = OUT_ROOT / "tables"
FIGURE_DIR = OUT_ROOT / "figures"

TICKERS = ["^GSPC", "^VIX", "^TNX", "^IRX"]
TICKER_MAP = {
    "^GSPC": "sp500",
    "^VIX": "vix",
    "^TNX": "tnx",
    "^IRX": "irx",
}

MODEL_LABELS = {
    "hs": "Historical simulation",
    "ewma": "EWMA normal",
    "daily_no_vix": "Daily QR without VIX",
    "dailyqr": "Daily QR with VIX",
    "weekly": "Daily QR + weekly VIX",
    "slope": "Daily QR + monthly slope",
    "mixed": "Full low-frequency-state model",
}


def ensure_dirs() -> None:
    for path in [DATA_DIR, TABLE_DIR, FIGURE_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def download_prices(start: str, end: str, refresh: bool = False) -> pd.DataFrame:
    """Download or load adjusted-close data."""
    raw_path = DATA_DIR / "raw_yfinance_prices.csv"
    if raw_path.exists() and not refresh:
        prices = pd.read_csv(raw_path, parse_dates=["date"]).set_index("date")
        return prices

    raw = yf.download(
        TICKERS,
        start=start,
        end=end,
        progress=False,
        auto_adjust=False,
        threads=False,
        timeout=30,
    )
    if raw.empty:
        raise RuntimeError("No data returned by yfinance.")

    if isinstance(raw.columns, pd.MultiIndex):
        if "Adj Close" in raw.columns.get_level_values(0):
            prices = raw["Adj Close"].copy()
        else:
            prices = raw["Close"].copy()
    else:
        prices = raw[["Adj Close"]].copy()

    prices = prices.rename(columns=TICKER_MAP).sort_index()
    prices.index.name = "date"
    prices.to_csv(raw_path)
    return prices


def build_model_dataset(prices: pd.DataFrame) -> pd.DataFrame:
    """Construct daily and mixed-frequency predictors without look-ahead."""
    sp = prices[["sp500"]].dropna().copy()
    sp["ret"] = 100 * np.log(sp["sp500"]).diff()
    idx = sp.dropna().index

    vix_daily = prices["vix"].reindex(idx).ffill()
    tnx = prices["tnx"].reindex(idx).ffill()
    irx = prices["irx"].reindex(idx).ffill()
    slope = tnx - irx

    # Weekly/monthly features are shifted by one full period. They are then
    # shifted one additional trading day below, so the forecast for t only uses
    # information available at t-1.
    weekly_vix = vix_daily.resample("W-FRI").mean().shift(1).reindex(idx).ffill()
    monthly_slope = slope.resample("ME").mean().shift(1).reindex(idx).ffill()

    model = pd.DataFrame(index=idx)
    model["ret"] = sp["ret"].reindex(idx)
    model["ret_lag1"] = model["ret"].shift(1)
    model["rv_21"] = model["ret"].rolling(21).std().shift(1)
    model["vix_lag1"] = vix_daily.shift(1)
    model["vix_week_lag"] = weekly_vix.shift(1)
    model["slope_month_lag"] = monthly_slope.shift(1)
    model = model.dropna()
    model.index.name = "date"
    model.to_csv(DATA_DIR / "model_dataset.csv")
    return model


def train_qr_es(y: pd.Series, x: pd.DataFrame, alpha: float) -> dict:
    """Estimate quantile regression and an ES tail equation on the same window."""
    mu = x.mean()
    sd = x.std().replace(0, 1)
    xs = (x - mu) / sd
    xc = sm.add_constant(xs, has_constant="add")

    try:
        qr = sm.QuantReg(y, xc).fit(
            q=alpha,
            max_iter=1500,
            p_tol=1e-5,
            disp=False,
        )
        q_fit = qr.predict(xc)
    except Exception:
        q = float(np.quantile(y, alpha))
        tail = y <= q
        return {
            "fallback": True,
            "q": q,
            "es": float(y[tail].mean()),
            "cols": list(x.columns),
        }

    tail = y <= q_fit
    gap = float((y[tail] - q_fit[tail]).mean()) if tail.sum() > 0 else -0.2
    ols_params = None
    min_tail = max(25, 4 * xc.shape[1])
    if tail.sum() >= min_tail:
        try:
            ols_params = sm.OLS(y[tail], xc.loc[tail]).fit().params
        except Exception:
            ols_params = None

    return {
        "fallback": False,
        "mu": mu,
        "sd": sd,
        "q_params": qr.params,
        "ols_params": ols_params,
        "gap": gap,
        "cols": list(x.columns),
    }


def predict_qr_es(model: dict, x_next: pd.Series) -> tuple[float, float]:
    """Produce VaR and ES forecasts from a fitted rolling-window object."""
    if model["fallback"]:
        return model["q"], model["es"]

    cols = model["cols"]
    xs = (x_next[cols] - model["mu"]) / model["sd"]
    vec = pd.concat([pd.Series({"const": 1.0}), xs])

    q_params = model["q_params"]
    q_pred = float(np.dot(vec[q_params.index], q_params))

    es_pred = q_pred + model["gap"]
    ols_params = model["ols_params"]
    if ols_params is not None:
        candidate = float(np.dot(vec[ols_params.index], ols_params))
        if np.isfinite(candidate) and candidate <= q_pred:
            es_pred = candidate

    if not np.isfinite(es_pred) or es_pred > q_pred:
        es_pred = q_pred + model["gap"] if np.isfinite(model["gap"]) else q_pred - 0.05
    return q_pred, es_pred


def ewma_normal_var_es(y: pd.Series, alpha: float, lam: float = 0.94) -> tuple[float, float]:
    """Parametric EWMA-normal VaR/ES forecast for return data."""
    values = np.asarray(y.dropna())
    n = len(values)
    powers = np.arange(n - 1, -1, -1)
    weights = (1 - lam) * (lam**powers)
    weights = weights / weights.sum()
    mu = float(np.sum(weights * values))
    variance = float(np.sum(weights * (values - mu) ** 2))
    sigma = np.sqrt(max(variance, 1e-10))
    z = norm.ppf(alpha)
    var = mu + sigma * z
    es = mu - sigma * norm.pdf(z) / alpha
    return float(var), float(es)


def generate_forecasts(
    model_data: pd.DataFrame,
    alpha: float,
    window: int,
    refit_every: int,
) -> pd.DataFrame:
    """Generate historical simulation, daily QR, and mixed-frequency forecasts."""
    model_specs = {
        "daily_no_vix": ["ret_lag1", "rv_21"],
        "dailyqr": ["ret_lag1", "rv_21", "vix_lag1"],
        "weekly": ["ret_lag1", "rv_21", "vix_lag1", "vix_week_lag"],
        "slope": ["ret_lag1", "rv_21", "vix_lag1", "slope_month_lag"],
        "mixed": ["ret_lag1", "rv_21", "vix_lag1", "vix_week_lag", "slope_month_lag"],
    }

    rows = []
    fitted: dict[str, dict] = {}
    warnings.filterwarnings("ignore")

    for i in range(window, len(model_data)):
        if (i - window) % refit_every == 0 or not fitted:
            train = model_data.iloc[i - window : i]
            y = train["ret"]
            for name, cols in model_specs.items():
                fitted[name] = train_qr_es(y, train[cols], alpha)

        train_y = model_data.iloc[i - window : i]["ret"]
        q_hs = float(np.quantile(train_y, alpha))
        es_hs = float(train_y[train_y <= q_hs].mean())
        q_ewma, es_ewma = ewma_normal_var_es(train_y, alpha)

        row = {
            "date": model_data.index[i],
            "ret": float(model_data.iloc[i]["ret"]),
            "var_hs": q_hs,
            "es_hs": es_hs,
            "var_ewma": q_ewma,
            "es_ewma": es_ewma,
        }
        for name in model_specs:
            q_pred, es_pred = predict_qr_es(fitted[name], model_data.iloc[i])
            row[f"var_{name}"] = q_pred
            row[f"es_{name}"] = es_pred
        rows.append(row)

    forecasts = pd.DataFrame(rows).set_index("date")
    forecasts.index.name = "date"
    return forecasts


def fz0_score(y: pd.Series, q: pd.Series, es: pd.Series, alpha: float) -> np.ndarray:
    """Fissler-Ziegel zero-degree homogeneous joint VaR/ES score.

    Returns use the left-tail sign convention: VaR and ES are negative.
    Lower values indicate more accurate joint VaR/ES forecasts.
    """
    y_arr = np.asarray(y)
    q_arr = np.asarray(q)
    es_arr = np.minimum(np.asarray(es), -1e-8)
    return -((q_arr - y_arr) * (y_arr <= q_arr)) / (alpha * es_arr) + q_arr / es_arr + np.log(-es_arr) - 1


def kupiec_test(exceptions: pd.Series, alpha: float) -> dict:
    exc = np.asarray(exceptions).astype(bool)
    n = len(exc)
    x = int(exc.sum())
    rate = x / n
    if x in [0, n]:
        return {"exceptions": x, "exception_rate": rate, "lr_uc": np.nan, "p_value": np.nan}
    ll0 = (n - x) * np.log(1 - alpha) + x * np.log(alpha)
    ll1 = (n - x) * np.log(1 - rate) + x * np.log(rate)
    lr_uc = -2 * (ll0 - ll1)
    return {
        "exceptions": x,
        "exception_rate": rate,
        "lr_uc": lr_uc,
        "p_value": 1 - chi2.cdf(lr_uc, 1),
    }


def christoffersen_test(exceptions: pd.Series, alpha: float) -> dict:
    """Christoffersen independence and conditional coverage tests."""
    exc = np.asarray(exceptions).astype(int)
    if len(exc) < 2:
        return {
            "lr_ind": np.nan,
            "p_ind": np.nan,
            "lr_cc": np.nan,
            "p_cc": np.nan,
        }
    prev = exc[:-1]
    curr = exc[1:]
    n00 = int(np.sum((prev == 0) & (curr == 0)))
    n01 = int(np.sum((prev == 0) & (curr == 1)))
    n10 = int(np.sum((prev == 1) & (curr == 0)))
    n11 = int(np.sum((prev == 1) & (curr == 1)))

    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    pi0 = n01 / max(n00 + n01, 1)
    pi1 = n11 / max(n10 + n11, 1)

    def xlogp(x: int, p: float) -> float:
        if x == 0:
            return 0.0
        p = min(max(p, 1e-12), 1 - 1e-12)
        return x * np.log(p)

    ll_independent = (
        xlogp(n00 + n10, 1 - pi)
        + xlogp(n01 + n11, pi)
    )
    ll_markov = (
        xlogp(n00, 1 - pi0)
        + xlogp(n01, pi0)
        + xlogp(n10, 1 - pi1)
        + xlogp(n11, pi1)
    )
    lr_ind = -2 * (ll_independent - ll_markov)
    uc = kupiec_test(exceptions, alpha)
    lr_uc = uc["lr_uc"]
    lr_cc = lr_uc + lr_ind if np.isfinite(lr_uc) else np.nan
    return {
        "lr_ind": lr_ind,
        "p_ind": 1 - chi2.cdf(lr_ind, 1),
        "lr_cc": lr_cc,
        "p_cc": 1 - chi2.cdf(lr_cc, 2) if np.isfinite(lr_cc) else np.nan,
    }


def newey_west_dm(loss_diff: pd.Series, lag: int = 5) -> dict:
    """One-sided DM test on score_benchmark - score_model."""
    d = np.asarray(loss_diff)
    d = d[np.isfinite(d)]
    n = len(d)
    mean = float(d.mean())
    centered = d - mean
    var = float(np.dot(centered, centered) / n)
    for h in range(1, lag + 1):
        cov = float(np.dot(centered[h:], centered[:-h]) / n)
        var += 2 * (1 - h / (lag + 1)) * cov
    se = float(np.sqrt(var / n))
    statistic = mean / se if se > 0 else np.nan
    p_value = 1 - norm.cdf(statistic) if np.isfinite(statistic) else np.nan
    return {
        "mean_loss_difference": mean,
        "newey_west_se": se,
        "dm_statistic": statistic,
        "one_sided_p_value": p_value,
        "two_sided_p_value": 2 * (1 - norm.cdf(abs(statistic))) if np.isfinite(statistic) else np.nan,
        "lag": lag,
    }


def evaluate_forecasts(forecasts: pd.DataFrame, alpha: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    model_names = list(MODEL_LABELS)
    for model in model_names:
        forecasts[f"score_{model}"] = fz0_score(
            forecasts["ret"],
            forecasts[f"var_{model}"],
            forecasts[f"es_{model}"],
            alpha,
        )

    rows = []
    for model in model_names:
        exceptions = forecasts["ret"] <= forecasts[f"var_{model}"]
        coverage = kupiec_test(exceptions, alpha)
        christoffersen = christoffersen_test(exceptions, alpha)
        rows.append(
            {
                "model": model,
                "label": MODEL_LABELS[model],
                "mean_fz_score": forecasts[f"score_{model}"].mean(),
                "mean_var": forecasts[f"var_{model}"].mean(),
                "mean_es": forecasts[f"es_{model}"].mean(),
                **coverage,
                **christoffersen,
            }
        )
    backtests = pd.DataFrame(rows)

    dm_rows = []
    for benchmark in ["hs", "ewma", "daily_no_vix", "dailyqr", "weekly", "slope"]:
        result = newey_west_dm(forecasts[f"score_{benchmark}"] - forecasts["score_mixed"])
        dm_rows.append({"comparison": f"mixed_vs_{benchmark}", **result})
    dm_tests = pd.DataFrame(dm_rows)

    sensitivity_rows = []
    for lag in [5, 10, 21]:
        for benchmark in ["hs", "ewma", "dailyqr"]:
            result = newey_west_dm(forecasts[f"score_{benchmark}"] - forecasts["score_mixed"], lag=lag)
            sensitivity_rows.append({"comparison": f"mixed_vs_{benchmark}", **result})
    nw_sensitivity = pd.DataFrame(sensitivity_rows)

    subperiod_rows = []
    periods = {
        "2005-2009": ("2005-02-22", "2009-12-31"),
        "2010-2019": ("2010-01-01", "2019-12-31"),
        "2020-2026": ("2020-01-01", "2026-06-09"),
    }
    for period, (start, end) in periods.items():
        sub = forecasts.loc[start:end]
        if sub.empty:
            continue
        row = {"period": period, "n": len(sub)}
        for model in ["hs", "ewma", "dailyqr", "mixed"]:
            row[f"score_{model}"] = sub[f"score_{model}"].mean()
        row["dm_mixed_vs_hs_p1"] = newey_west_dm(sub["score_hs"] - sub["score_mixed"])["one_sided_p_value"]
        row["dm_mixed_vs_dailyqr_p1"] = newey_west_dm(sub["score_dailyqr"] - sub["score_mixed"])["one_sided_p_value"]
        subperiod_rows.append(row)
    subperiods = pd.DataFrame(subperiod_rows)

    no_march_2020 = forecasts.loc[~((forecasts.index >= "2020-03-01") & (forecasts.index <= "2020-03-31"))]
    exclusion_rows = []
    for benchmark in ["hs", "dailyqr"]:
        result = newey_west_dm(no_march_2020[f"score_{benchmark}"] - no_march_2020["score_mixed"])
        exclusion_rows.append({"sample": "excluding_march_2020", "comparison": f"mixed_vs_{benchmark}", **result})
    exclusion_tests = pd.DataFrame(exclusion_rows)

    backtests.to_csv(TABLE_DIR / "backtesting_results.csv", index=False)
    dm_tests.to_csv(TABLE_DIR / "dm_tests.csv", index=False)
    nw_sensitivity.to_csv(TABLE_DIR / "nw_lag_sensitivity.csv", index=False)
    subperiods.to_csv(TABLE_DIR / "subperiod_results.csv", index=False)
    exclusion_tests.to_csv(TABLE_DIR / "excluding_march_2020.csv", index=False)
    forecasts.to_csv(DATA_DIR / "es_forecasts.csv")
    return backtests, dm_tests


def write_summary_tables(model_data: pd.DataFrame, forecasts: pd.DataFrame) -> None:
    summary = model_data.describe().T
    summary.to_csv(TABLE_DIR / "summary_statistics.csv")
    largest_losses = forecasts.sort_values("ret").head(12)[
        ["ret", "var_hs", "es_hs", "var_dailyqr", "es_dailyqr", "var_mixed", "es_mixed"]
    ]
    largest_losses.to_csv(TABLE_DIR / "largest_losses.csv")
    ablation = forecasts[
        [
            "score_daily_no_vix",
            "score_dailyqr",
            "score_weekly",
            "score_slope",
            "score_mixed",
        ]
    ].mean().rename("mean_fz_score").reset_index()
    ablation["model"] = ablation["index"].str.replace("score_", "", regex=False)
    ablation["label"] = ablation["model"].map(MODEL_LABELS)
    ablation[["model", "label", "mean_fz_score"]].to_csv(TABLE_DIR / "ablation_scores.csv", index=False)


def make_figures(model_data: pd.DataFrame, forecasts: pd.DataFrame) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, ax = plt.subplots(figsize=(10, 5.6))
    sample = forecasts.loc["2007-01-01":]
    ax.plot(sample.index, sample["ret"], color="#9aa0a6", linewidth=0.7, label="Daily return")
    ax.plot(sample.index, sample["es_hs"], color="#b23a48", linewidth=1.0, label="ES historical simulation")
    ax.plot(sample.index, sample["es_dailyqr"], color="#6f6f6f", linewidth=0.9, linestyle="--", label="ES daily QR with VIX")
    ax.plot(sample.index, sample["es_mixed"], color="#1f6f8b", linewidth=1.0, label="ES mixed-frequency")
    ax.axhline(0, color="#333333", linewidth=0.6)
    ax.set_title("One-day 97.5% Expected Shortfall forecasts for S&P 500 returns")
    ax.set_ylabel("Percent log return")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "es_forecasts_sp500.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.6))
    cumulative = pd.DataFrame(
        {
            "Mixed vs HS": (forecasts["score_hs"] - forecasts["score_mixed"]).cumsum(),
            "Mixed vs daily QR": (forecasts["score_dailyqr"] - forecasts["score_mixed"]).cumsum(),
        }
    )
    cumulative.plot(ax=ax, linewidth=1.4, color=["#1f6f8b", "#6f6f6f"])
    ax.axhline(0, color="#333333", linewidth=0.7)
    ax.set_title("Cumulative FZ score advantage of the mixed-frequency model")
    ax.set_ylabel("Cumulative score difference")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "cumulative_fz_advantage.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True)
    model_data["vix_week_lag"].plot(ax=axes[0], color="#7b2cbf", linewidth=0.9)
    axes[0].set_title("Lagged weekly VIX")
    axes[0].set_ylabel("Index")
    model_data["slope_month_lag"].plot(ax=axes[1], color="#2a9d8f", linewidth=0.9)
    axes[1].set_title("Lagged monthly Treasury slope: 10-year minus 13-week yield")
    axes[1].set_ylabel("Percentage points")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "mixed_frequency_predictors.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.6))
    exc = forecasts[forecasts["ret"] <= forecasts["var_mixed"]]
    ax.scatter(forecasts.index, forecasts["ret"], color="#c9ced6", s=7, alpha=0.55, label="Non-exception return")
    ax.scatter(exc.index, exc["ret"], color="#b23a48", s=18, label="Mixed-model VaR exception")
    ax.plot(forecasts.index, forecasts["var_mixed"], color="#1f6f8b", linewidth=1.0, label="Mixed-model VaR")
    ax.set_title("VaR exceptions under the mixed-frequency model")
    ax.set_ylabel("Percent log return")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "mixed_var_exceptions.png", dpi=220)
    plt.close(fig)


def write_metadata(args: argparse.Namespace, model_data: pd.DataFrame, forecasts: pd.DataFrame) -> None:
    metadata = {
        "run_parameters": vars(args),
        "model_sample_start": str(model_data.index.min().date()),
        "model_sample_end": str(model_data.index.max().date()),
        "forecast_sample_start": str(forecasts.index.min().date()),
        "forecast_sample_end": str(forecasts.index.max().date()),
        "n_model_observations": int(len(model_data)),
        "n_forecasts": int(len(forecasts)),
        "data_source": "Yahoo Finance via yfinance",
        "download_date": "2026-06-11",
        "tickers": TICKER_MAP,
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "statsmodels": statsmodels.__version__,
            "yfinance": getattr(yf, "__version__", "unknown"),
        },
    }
    (DATA_DIR / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2000-01-01")
    parser.add_argument("--end", default="2026-06-11")
    parser.add_argument("--alpha", type=float, default=0.025)
    parser.add_argument("--window", type=int, default=1250)
    parser.add_argument("--refit-every", type=int, default=21)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    prices = download_prices(args.start, args.end, refresh=args.refresh)
    model_data = build_model_dataset(prices)
    forecasts = generate_forecasts(model_data, args.alpha, args.window, args.refit_every)
    backtests, dm_tests = evaluate_forecasts(forecasts, args.alpha)
    write_summary_tables(model_data, forecasts)
    make_figures(model_data, forecasts)
    write_metadata(args, model_data, forecasts)

    print("Backtesting results")
    print(backtests.round(6).to_string(index=False))
    print("\nDM tests")
    print(dm_tests.round(6).to_string(index=False))
    print("\nOutputs written under results/")


if __name__ == "__main__":
    main()
