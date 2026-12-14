

import sys
import urllib.request
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from scipy import stats
from scipy.optimize import minimize


# Settings

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "code" else HERE
RAW_DIR = ROOT / "data" / "raw"
DATA_DIR = ROOT / "data"
TABLE_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "figures"

ASSETS = ["MSFT", "CL", "XOM", "ISP", "NVO", "TM", "IEF"]
BENCHMARKS = ["ACWI", "SPY"]
ALL_TICKERS = ASSETS + BENCHMARKS
US_TICKERS = [t for t in ALL_TICKERS if t != "ISP"]   # ISP is downloaded as ISP.MI (in EUR)

START, END = "2016-08-01", "2026-10-01"   # download window (end is exclusive)
LAST_MONTH = "2026-09"                    # sample: 2016-10 to 2026-09 (120 months)
N_YEARS = 10
MRP_FWD = 0.05      # forward-looking market risk premium
CAP = 0.25          # maximum weight in the capped portfolios
LAMBDA = 0.94       # EWMA decay factor
PERIODS = {"FULL": (None, None), "H1": ("2016-10", "2021-09"), "H2": ("2021-10", "2026-09")}

COLOURS = {"MSFT": "#0072B2", "CL": "#009E73", "XOM": "#D55E00", "NVO": "#CC79A7",
           "ISP": "#E69F00", "TM": "#56B4E9", "IEF": "#6A3D9A",
           "ACWI": "black", "SPY": "grey", "EW": "black"}


def main():
    refresh = "--refresh" in sys.argv
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    data = load_data(refresh)
    rf_ann = 12 * data["rf_m"].mean()
    rf10_now = read_fred("GS10")[LAST_MONTH] / 100        # 10-year yield, Sep 2026

    task2_risk_return(data, rf_ann)
    capm = task3_capm(data, rf_ann, rf10_now)
    opt = task4_optimisation(data, capm, rf_ann)

    sens_input_shocks(data)
    oos = sens_subperiods(data)
    sens_ewma(data, opt, oos)

    task5_diversification(data, capm, opt)
    extra_evidence(data)
    print("Done.")


def save_fig(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=200)
    plt.close(fig)



# 1. Data loading and cleaning

def download_raw_data():
    import yfinance as yf

    us = yf.download(US_TICKERS, start=START, end=END, auto_adjust=False, progress=False)
    us["Adj Close"][US_TICKERS].to_csv(RAW_DIR / "yahoo_adjclose_daily.csv")
    us["Close"][US_TICKERS].to_csv(RAW_DIR / "yahoo_close_daily.csv")

    isp = yf.download("ISP.MI", start=START, end=END, auto_adjust=False, progress=False)
    isp.columns = isp.columns.get_level_values(0)
    isp = isp[["Adj Close", "Close"]]
    isp.columns = ["adj_close_eur", "close_eur"]
    isp.to_csv(RAW_DIR / "isp_mi_daily.csv")

    fx = yf.download("EURUSD=X", start=START, end=END, auto_adjust=False, progress=False)
    fx.columns = fx.columns.get_level_values(0)
    fx = fx[["Close"]]
    fx.columns = ["eurusd"]
    fx.to_csv(RAW_DIR / "eurusd_daily.csv")

    # dividends are only saved as a record of the raw data
    for ticker, file, column in [("CL", "cl_dividends.csv", "dividend_usd"),
                                 ("IEF", "ief_dividends.csv", "dividend_usd"),
                                 ("ISP.MI", "isp_mi_dividends.csv", "dividend_eur")]:
        div = yf.Ticker(ticker).dividends
        div.index = div.index.tz_localize(None).normalize()
        div = div.loc[START:END].rename(column).to_frame()
        div.index.name = "date"
        div.to_csv(RAW_DIR / file)

    for series in ["TB3MS", "GS10"]:
        url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=" + series
        text = urllib.request.urlopen(url, timeout=60).read().decode("utf-8")
        (RAW_DIR / ("fred_" + series + ".csv")).write_text(text, encoding="utf-8")

    stamp = f"{pd.Timestamp.now():%Y-%m-%d %H:%M}"
    lines = ""
    for f in sorted(RAW_DIR.glob("*.csv")):
        lines = lines + f.name + "," + stamp + "\n"
    (RAW_DIR / "download_info.txt").write_text(lines, encoding="utf-8")


def read_fred(series):
    # FRED csv -> Series (% per year) indexed by "YYYY-MM"
    fred = pd.read_csv(RAW_DIR / ("fred_" + series + ".csv"))
    fred.columns = ["date", "value"]
    months = pd.to_datetime(fred["date"]).dt.strftime("%Y-%m")
    return pd.Series(pd.to_numeric(fred["value"], errors="coerce").values, index=months)


def month_end(daily):
    # last trading day of each month, index becomes "YYYY-MM"
    last = daily.groupby(daily.index.to_period("M")).tail(1)
    last.index = last.index.to_period("M").strftime("%Y-%m")
    last.index.name = "month"
    return last


def load_data(refresh):
    if refresh:
        download_raw_data()
    adj = pd.read_csv(RAW_DIR / "yahoo_adjclose_daily.csv", index_col=0, parse_dates=True)[US_TICKERS]
    close = pd.read_csv(RAW_DIR / "yahoo_close_daily.csv", index_col=0, parse_dates=True)[US_TICKERS]
    isp = pd.read_csv(RAW_DIR / "isp_mi_daily.csv", index_col=0, parse_dates=True)
    fx = pd.read_csv(RAW_DIR / "eurusd_daily.csv", index_col=0, parse_dates=True)

    # month-end prices; ISP in USD = ISP.MI adjusted close (EUR) x EURUSD
    prices = month_end(adj).copy()
    isp_eur = month_end(isp["adj_close_eur"])
    eurusd = month_end(fx["eurusd"])
    prices["ISP"] = isp_eur * eurusd
    prices = prices[ALL_TICKERS].loc["2016-09":LAST_MONTH].copy()
    prices["ISP_EUR_adj"] = isp_eur
    prices["EURUSD"] = eurusd
    prices.to_csv(DATA_DIR / "monthly_adjclose.csv")

    # simple returns and the monthly risk-free rate
    final = prices[ALL_TICKERS].pct_change().dropna()
    final["tb3ms_pct"] = read_fred("TB3MS").reindex(final.index)
    final["rf_m"] = final["tb3ms_pct"] / 100 / 12
    final.to_csv(DATA_DIR / "final_dataset_monthly.csv")
    assert len(final) == 120
    assert not final.isna().any().any()

    # data checks, one row per ticker
    checks = dividend_and_split_checks(adj, close, isp)
    ratio = adj.iloc[0] / close.iloc[0]
    ratio["ISP"] = isp["adj_close_eur"].iloc[0] / isp["close_eur"].iloc[0]
    rows = []
    for t in ALL_TICKERS:
        r = final[t]
        extreme = r[r.abs() > 0.40]
        rows.append({"ticker": t, "first_month": r.index[0], "last_month": r.index[-1],
                     "n_returns": int(r.notna().sum()), "n_missing": int(r.isna().sum()),
                     "min_ret": r.min(), "max_ret": r.max(),
                     "months_abs_gt_40pct": ";".join(extreme.index),
                     "adj_to_close_ratio_start": ratio[t]})
        rows[-1].update(checks[t])
    pd.DataFrame(rows).to_csv(TABLE_DIR / "data_checks.csv", index=False)

    data = final.copy()
    data["EW"] = data[ASSETS].mean(axis=1)               # equal weights, rebalanced monthly
    return data


def dividend_and_split_checks(adj, close, isp):
    # Dividends: on each ex-dividend day the adjusted price should step down, relative to the
    # unadjusted close, by dividend / previous close. Splits: an unadjusted split would show up
    # as a very large one-day move in the close price.
    series = {t: (adj[t], close[t]) for t in US_TICKERS}
    series["ISP"] = (isp["adj_close_eur"], isp["close_eur"])
    dividend_files = {"CL": ("cl_dividends.csv", "dividend_usd"),
                      "IEF": ("ief_dividends.csv", "dividend_usd"),
                      "ISP": ("isp_mi_dividends.csv", "dividend_eur")}
    checks = {}
    for t, (adj_t, close_t) in series.items():
        row = {"max_abs_daily_close_move": close_t.pct_change().abs().max()}
        if t in dividend_files:
            file, column = dividend_files[t]
            dividends = pd.read_csv(RAW_DIR / file, index_col=0, parse_dates=True)[column]
            factor = adj_t / close_t                       # cumulative dividend adjustment
            gaps = []
            for day, dividend in dividends.items():
                pos = close_t.index.get_indexer([day])[0]
                if pos <= 0:                               # no previous close in the download
                    continue
                expected_step = dividend / close_t.iloc[pos - 1]
                actual_step = 1 - factor.iloc[pos - 1] / factor.iloc[pos]
                gaps.append(abs(actual_step - expected_step))
            row["n_dividends"] = len(dividends)
            row["n_dividends_checked"] = len(gaps)
            row["max_dividend_gap_pp"] = 100 * max(gaps)
        checks[t] = row
    return checks


# 2.risk and return

def task2_risk_return(data, rf_ann):
    rows = []
    for t in ASSETS + ["EW", "ACWI", "SPY"]:
        r = data[t]
        mean_ann = 12 * r.mean()
        sd_ann = r.std(ddof=1) * np.sqrt(12)
        se = sd_ann / np.sqrt(N_YEARS)
        rows.append({"ticker": t, "n_obs": len(r), "mean_m": r.mean(), "sd_m": r.std(ddof=1),
                     "mean_ann": mean_ann, "sd_ann": sd_ann, "se_mean_ann": se,
                     "ci95_low": mean_ann - 2 * se, "ci95_high": mean_ann + 2 * se,
                     "cagr": (1 + r).prod() ** (12 / len(r)) - 1,
                     "sharpe_ann": (mean_ann - rf_ann) / sd_ann,
                     "min_m": r.min(), "max_m": r.max()})
    desc = pd.DataFrame(rows)
    desc.to_csv(TABLE_DIR / "descriptive_stats.csv", index=False)
    print(desc.set_index("ticker")[["mean_ann", "sd_ann", "cagr", "sharpe_ann"]].round(4))

    fig02_risk_return(desc, rf_ann)


def fig02_risk_return(desc, rf_ann):
    t = desc.set_index("ticker")
    offsets = {"ACWI": (-30, -12), "EW": (-24, 6)}

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.axhline(rf_ann, color="grey", ls="--", lw=1)
    ax.text(0.005, rf_ann + 0.004, f"risk-free rate {rf_ann:.1%}", color="grey", fontsize=8)
    for name in t.index:
        x, y = t.loc[name, "sd_ann"], t.loc[name, "mean_ann"]
        if name == "EW":
            ax.scatter(x, y, s=70, facecolors="none", edgecolors="black", marker="o", lw=1.6, zorder=3)
        elif name in BENCHMARKS:
            ax.scatter(x, y, s=60, color=COLOURS[name], marker="D", zorder=3)
        else:
            ax.scatter(x, y, s=60, color=COLOURS[name], zorder=3)
        ax.annotate(name, (x, y), xytext=offsets.get(name, (5, 4)), textcoords="offset points", fontsize=8)
    ax.set_xlim(0, t["sd_ann"].max() * 1.12)
    ax.set_ylim(0, t["mean_ann"].max() * 1.15)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Annualised standard deviation")
    ax.set_ylabel("Annualised mean return")
    ax.set_title("Risk and return, Oct 2016 - Sep 2026")
    ax.grid(alpha=0.3)
    save_fig(fig, "fig02_risk_return.png")

# 3. CAPM

def capm_fit(excess_asset, excess_market):
    # OLS: R_i - rf = alpha + beta (R_m - rf) + error
    return sm.OLS(excess_asset.values, sm.add_constant(excess_market.values)).fit()


def task3_capm(data, rf_ann, rf10_now):
    rf_m = data["rf_m"]
    n = len(data)
    t_crit = stats.t.ppf(0.975, n - 2)
    excess_acwi = data["ACWI"] - rf_m
    excess_spy = data["SPY"] - rf_m
    mkt_mean_ann = 12 * data["ACWI"].mean()
    mrp_ann = mkt_mean_ann - rf_ann                        # sample market risk premium

    rows = []
    for t in ASSETS + ["EW"]:
        excess = data[t] - rf_m
        fit = capm_fit(excess, excess_acwi)
        alpha_m, beta = fit.params
        alpha_se_m, beta_se = fit.bse
        fit_spy = capm_fit(excess, excess_spy)             # robustness: S&P 500 as the market
        beta_spy, beta_spy_se = fit_spy.params[1], fit_spy.bse[1]
        rows.append({
            "ticker": t, "n_obs": n,
            "alpha_m": alpha_m, "alpha_ann": 12 * alpha_m, "alpha_se_m": alpha_se_m,
            "alpha_t": fit.tvalues[0], "alpha_p": fit.pvalues[0],
            "beta": beta, "beta_se": beta_se, "t_crit": t_crit,
            "beta_ci_low": beta - t_crit * beta_se, "beta_ci_high": beta + t_crit * beta_se,
            "r2": fit.rsquared,
            "resid_sd_ann": np.sqrt(fit.scale) * np.sqrt(12),
            "hist_mean_ann": 12 * data[t].mean(),
            "rf_ann": rf_ann, "mkt_mean_ann": mkt_mean_ann, "mrp_ann": mrp_ann,
            "capm_er_insample": rf_ann + beta * mrp_ann,
            "rf10_now": rf10_now, "mrp_fwd": MRP_FWD,
            "capm_required_return": rf10_now + beta * MRP_FWD,   # 10-year yield + beta x 5%
            "beta_spy": beta_spy,
            "beta_spy_ci_low": beta_spy - t_crit * beta_spy_se,
            "beta_spy_ci_high": beta_spy + t_crit * beta_spy_se})
    capm = pd.DataFrame(rows)
    capm.to_csv(TABLE_DIR / "capm_table.csv", index=False)
    print(capm.set_index("ticker")[["beta", "alpha_ann", "alpha_p", "r2", "capm_required_return"]].round(4))

    return capm


# 4.  optimisation

PORTFOLIOS = ["EW", "GMV_long", "TAN_long", "GMV_short", "TAN_short", "GMV_cap25", "TAN_cap25"]


def get_inputs(df):
    # annual mean vector, annual covariance matrix and annual risk-free rate
    return 12 * df[ASSETS].mean().values, 12 * df[ASSETS].cov().values, 12 * df["rf_m"].mean()


def variance(w, cov):
    return w @ cov @ w


def sharpe(w, mu, cov, rf):
    return (w @ mu - rf) / np.sqrt(w @ cov @ w)


def neg_sharpe(w, mu, cov, rf):
    return -sharpe(w, mu, cov, rf)


def weights_sum_to_one(w):
    return np.sum(w) - 1


def solve(objective, args, start, upper, extra=()):
    # minimise with weights summing to 1 and 0 <= w <= upper (None if it fails)
    constraints = [{"type": "eq", "fun": weights_sum_to_one}] + list(extra)
    res = minimize(objective, start, args=args, method="SLSQP", bounds=[(0, upper)] * len(start),
                   constraints=constraints, options={"ftol": 1e-12, "maxiter": 1000})
    if res.success:
        return np.clip(res.x, 0, upper)
    return None


def min_variance(cov, upper=1.0):
    start = np.full(len(cov), 1 / len(cov))
    return solve(variance, (cov,), start, upper)


def max_sharpe(mu, cov, rf, upper=1.0):
    # the problem is not convex, so try several starting points and keep the best one
    n = len(mu)
    starts = [np.full(n, 1 / n)]                           # equal weights
    positive = np.clip(np.linalg.solve(cov, mu - rf), 0, None)
    if positive.sum() > 0:
        starts.append(positive / positive.sum())
    best_two = np.argsort(-(mu - rf) / np.sqrt(np.diag(cov)))[:2]
    for i in best_two:                                     # one good asset at 50%, the rest equal
        tilted = np.full(n, 0.5 / (n - 1))
        tilted[i] = 0.5
        starts.append(tilted)

    best_w = None
    best_value = -np.inf
    for start in starts:
        w = solve(neg_sharpe, (mu, cov, rf), start, upper)
        if w is not None and sharpe(w, mu, cov, rf) > best_value:
            best_w = w
            best_value = sharpe(w, mu, cov, rf)
    return best_w


def weight_columns(w):
    row = {}
    for i, t in enumerate(ASSETS):
        row["w_" + t] = w[i]
    return row


def portfolio_row(w, mu, cov, rf):
    # weights, expected return, SD and Sharpe ratio of one portfolio
    row = weight_columns(w)
    row["exp_ret_ann"] = float(w @ mu)
    row["sd_ann"] = float(np.sqrt(w @ cov @ w))
    row["sharpe_ann"] = (row["exp_ret_ann"] - rf) / row["sd_ann"]
    return row


def task4_optimisation(data, capm, rf_ann):
    mu, cov, _ = get_inputs(data)
    betas = capm.set_index("ticker").loc[ASSETS, "beta"].values
    n = len(ASSETS)

    # closed forms with short sales: GMV = S^-1 1 / (1' S^-1 1), TAN = S^-1 (mu - rf) / (1' S^-1 (mu - rf))
    x = np.linalg.solve(cov, np.ones(n))
    gmv_short = x / x.sum()
    x = np.linalg.solve(cov, mu - rf_ann)
    if x.sum() > 0:
        tan_short = x / x.sum()
    else:
        tan_short = np.full(n, np.nan)                     

    weights = {"EW": np.full(n, 1 / n),
               "GMV_long": min_variance(cov),
               "TAN_long": max_sharpe(mu, cov, rf_ann),
               "GMV_short": gmv_short,
               "TAN_short": tan_short,
               "GMV_cap25": min_variance(cov, CAP),
               "TAN_cap25": max_sharpe(mu, cov, rf_ann, CAP)}

    rows = []
    for name in PORTFOLIOS:
        w = weights[name]
        row = {"portfolio": name}
        row.update(portfolio_row(w, mu, cov, rf_ann))
        row["beta_acwi"] = float(w @ betas)
        # diversification ratio = weighted average asset SD / portfolio SD (long-only portfolios only)
        if w.min() >= -1e-8:
            row["div_ratio"] = float(w @ np.sqrt(np.diag(cov))) / row["sd_ann"]
        else:
            row["div_ratio"] = np.nan
        rows.append(row)
    opt = pd.DataFrame(rows)
    opt.to_csv(TABLE_DIR / "optimal_weights.csv", index=False)
    print((opt.set_index("portfolio") * 100).round(2))
    return opt


# 5. Sensitivity analysis

def shrink_correlations(cov, delta):
    # each correlation becomes (1 - delta) * rho + delta * average rho; variances stay the same
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    rho_avg = corr[~np.eye(len(sd), dtype=bool)].mean()
    new_corr = (1 - delta) * corr + delta * rho_avg
    np.fill_diagonal(new_corr, 1.0)
    return new_corr * np.outer(sd, sd)


def sens_input_shocks(data):
    mu, cov, rf_ann = get_inputs(data)
    se = np.sqrt(np.diag(cov)) / np.sqrt(N_YEARS)          # SE of each annual mean
    base_tan = max_sharpe(mu, cov, rf_ann)
    rows = []

    # base case
    for name, w in [("GMV_long", min_variance(cov)), ("TAN_long", base_tan)]:
        row = {"scenario": "base", "shock_type": "base", "perturbed_ticker": "none", "shift": 0.0, "portfolio": name}
        row.update(portfolio_row(w, mu, cov, rf_ann))
        rows.append(row)

    # shift one mean by -1 SE and +1 SE, re-solve TAN_long
    for i, t in enumerate(ASSETS):
        for sign, label in [(-1, "minus1se"), (+1, "plus1se")]:
            mu_shocked = mu.copy()
            mu_shocked[i] = mu_shocked[i] + sign * se[i]
            w = max_sharpe(mu_shocked, cov, rf_ann)
            row = {"scenario": "mean_" + t + "_" + label, "shock_type": "mean", "perturbed_ticker": t,
                   "shift": sign * se[i], "portfolio": "TAN_long"}
            row.update(portfolio_row(w, mu_shocked, cov, rf_ann))
            rows.append(row)

    # shrink the correlations towards their average
    for delta in (0.5, 1.0):
        cov_shrunk = shrink_correlations(cov, delta)
        for name, w in [("GMV_long", min_variance(cov_shrunk)), ("TAN_long", max_sharpe(mu, cov_shrunk, rf_ann))]:
            row = {"scenario": f"corr_delta{delta}", "shock_type": "corr", "perturbed_ticker": "ALL",
                   "shift": delta, "portfolio": name}
            row.update(portfolio_row(w, mu, cov_shrunk, rf_ann))
            rows.append(row)
    pd.DataFrame(rows).to_csv(TABLE_DIR / "sens_input_shocks.csv", index=False)


def performance(monthly, rf_ann):
    # annual mean, SD and Sharpe ratio of a series of monthly returns
    mean_ann = 12 * monthly.mean()
    sd_ann = monthly.std(ddof=1) * np.sqrt(12)
    return mean_ann, sd_ann, (mean_ann - rf_ann) / sd_ann


def sens_subperiods(data):
    # estimates in the full sample, H1 and H2; then H1 weights are held through H2 (out-of-sample test)
    n_assets = len(ASSETS)
    asset_rows = []
    portfolio_rows = []
    for period, (start, end) in PERIODS.items():
        part = data.loc[start:end]
        n = len(part)
        t_crit = stats.t.ppf(0.975, n - 2)
        excess_market = part["ACWI"] - part["rf_m"]
        for t in ASSETS + ["EW"]:
            r = part[t]
            fit = capm_fit(r - part["rf_m"], excess_market)
            beta, beta_se = fit.params[1], fit.bse[1]
            asset_rows.append({"period": period, "ticker": t, "n_obs": n,
                               "mean_ann": 12 * r.mean(), "sd_ann": r.std(ddof=1) * np.sqrt(12),
                               "beta": beta, "beta_ci_low": beta - t_crit * beta_se,
                               "beta_ci_high": beta + t_crit * beta_se})

        mu, cov, rf_ann = get_inputs(part)
        corr = np.corrcoef(part[ASSETS].values, rowvar=False)
        avg_pairwise_corr = corr[np.triu_indices(n_assets, 1)].mean()   # the 21 pairs
        w_gmv = min_variance(cov)
        w_tan = max_sharpe(mu, cov, rf_ann)
        for name, w in [("GMV_long", w_gmv), ("TAN_long", w_tan)]:
            row = {"period": period, "portfolio": name}
            row.update(portfolio_row(w, mu, cov, rf_ann))
            row["rf_ann"] = rf_ann
            row["mkt_mean_ann"] = 12 * part["ACWI"].mean()
            row["avg_pairwise_corr"] = avg_pairwise_corr
            portfolio_rows.append(row)
        if period == "H1":
            h1_weights = {"EW": np.full(n_assets, 1 / n_assets), "GMV_long": w_gmv, "TAN_long": w_tan,
                          "TAN_cap25": max_sharpe(mu, cov, rf_ann, CAP)}
    pd.DataFrame(asset_rows).to_csv(TABLE_DIR / "sens_subperiod_assets.csv", index=False)
    pd.DataFrame(portfolio_rows).to_csv(TABLE_DIR / "sens_subperiod_portfolios.csv", index=False)

    # out-of-sample test: H1 weights, rebalanced monthly, realised in H2
    h2 = data.loc[PERIODS["H2"][0]:PERIODS["H2"][1]]
    rf_h2 = 12 * h2["rf_m"].mean()
    rows = []
    for name, w in h1_weights.items():
        mean_ann, sd_ann, sharpe_ann = performance(h2[ASSETS].values @ w, rf_h2)
        row = {"portfolio": name}
        row.update(weight_columns(w))
        row["h2_mean_ann"] = mean_ann
        row["h2_sd_ann"] = sd_ann
        row["h2_sharpe_ann"] = sharpe_ann
        rows.append(row)
    mean_ann, sd_ann, sharpe_ann = performance(h2["ACWI"], rf_h2)      # ACWI as a reference row
    row = {"portfolio": "ACWI"}
    row.update(weight_columns(np.full(n_assets, np.nan)))
    row["h2_mean_ann"] = mean_ann
    row["h2_sd_ann"] = sd_ann
    row["h2_sharpe_ann"] = sharpe_ann
    rows.append(row)
    oos = pd.DataFrame(rows)
    oos.to_csv(TABLE_DIR / "out_of_sample_h1_h2.csv", index=False)
    print(oos.set_index("portfolio")[["h2_mean_ann", "h2_sd_ann", "h2_sharpe_ann"]].round(3))
    return oos


def ewma_inputs(df):
    # EWMA mean, covariance and rf (annualised); an observation k months old has weight ~ LAMBDA^k
    r = df[ASSETS].values
    raw = LAMBDA ** np.arange(len(r) - 1, -1, -1)
    w = raw / raw.sum()
    mean_m = w @ r
    dev = r - mean_m
    cov_m = (dev * w[:, None]).T @ dev                     # weights sum to 1, so no (n - 1) correction
    rf_ann = 12 * float(w @ df["rf_m"].values)
    n_eff = 1 / np.sum(w ** 2)                             # effective sample size
    return 12 * mean_m, 12 * cov_m, rf_ann, n_eff


def three_portfolios(mu, cov, rf_ann):
    return {"GMV_long": min_variance(cov),
            "TAN_long": max_sharpe(mu, cov, rf_ann),
            "TAN_cap25": max_sharpe(mu, cov, rf_ann, CAP)}


def sens_ewma(data, opt, oos):
    # EWMA inputs on the full sample, and EWMA estimated on H1 and held through H2
    names = ["GMV_long", "TAN_long", "TAN_cap25"]
    weight_cols = ["w_" + t for t in ASSETS]
    value_cols = weight_cols + ["exp_ret_ann", "sd_ann", "sharpe_ann"]
    rows = []

    mu, cov, rf_ann, n_eff = ewma_inputs(data)
    print(f"EWMA effective sample size (full): {n_eff:.2f} months")
    for name, w in three_portfolios(mu, cov, rf_ann).items():
        row = {"scenario": "FULL_EWMA", "portfolio": name}
        row.update(portfolio_row(w, mu, cov, rf_ann))
        row["note"] = f"EWMA inputs, lambda={LAMBDA}, effective sample size {n_eff:.2f}; sharpe uses EWMA rf"
        rows.append(row)

    ref = opt.set_index("portfolio")
    for name in names:
        row = {"scenario": "FULL_sample_estimates", "portfolio": name}
        for col in value_cols:
            row[col] = ref.loc[name, col]
        row["note"] = "ordinary sample estimates (optimal_weights.csv)"
        rows.append(row)

    h1 = data.loc[PERIODS["H1"][0]:PERIODS["H1"][1]]
    h2 = data.loc[PERIODS["H2"][0]:PERIODS["H2"][1]]
    rf_h2 = 12 * h2["rf_m"].mean()
    mu, cov, rf_ann, n_eff_h1 = ewma_inputs(h1)
    for name, w in three_portfolios(mu, cov, rf_ann).items():
        mean_ann, sd_ann, sharpe_ann = performance(h2[ASSETS].values @ w, rf_h2)
        row = {"scenario": "H1_EWMA_oos", "portfolio": name}
        row.update(weight_columns(w))
        row["exp_ret_ann"] = mean_ann
        row["sd_ann"] = sd_ann
        row["sharpe_ann"] = sharpe_ann
        row["note"] = f"H2 realised, H1 EWMA weights, H1 effective sample size {n_eff_h1:.2f}; sharpe uses H2 rf"
        rows.append(row)

    old = oos.set_index("portfolio")
    for name in names:
        row = {"scenario": "H1_sample_oos", "portfolio": name}
        for col in weight_cols:
            row[col] = old.loc[name, col]
        row["exp_ret_ann"] = old.loc[name, "h2_mean_ann"]
        row["sd_ann"] = old.loc[name, "h2_sd_ann"]
        row["sharpe_ann"] = old.loc[name, "h2_sharpe_ann"]
        row["note"] = "ordinary H1 sample estimates, H2 realised"
        rows.append(row)

    columns = ["scenario", "portfolio"] + value_cols + ["note"]
    pd.DataFrame(rows)[columns].to_csv(TABLE_DIR / "sens_ewma.csv", index=False)



# 6. diversification

def avg_corr(corr, names):
    # average correlation over the distinct pairs in names
    c = corr.loc[names, names].values
    return c[np.triu_indices(len(names), 1)].mean()


def task5_diversification(data, capm, opt):
    n = len(ASSETS)
    cov = 12 * data[ASSETS].cov().values
    sd_assets = np.sqrt(np.diag(cov))
    corr = data[ASSETS + ["ACWI"]].corr()
    equity = [t for t in ASSETS if t != "IEF"]
    capm = capm.set_index("ticker")
    opt = opt.set_index("portfolio")
    m = {}                                                 # metric name -> value

    # equal weights against the single assets
    ew_sd = data["EW"].std(ddof=1) * np.sqrt(12)
    m["avg_sd_ann"] = sd_assets.mean()
    m["ew_sd_ann"] = ew_sd
    m["ew_to_avg_sd_ratio"] = ew_sd / sd_assets.mean()

    # Var_EW = (1/N) * average variance + (1 - 1/N) * average covariance
    avg_var = np.diag(cov).mean()
    avg_cov = cov[~np.eye(n, dtype=bool)].mean()
    var_term = avg_var / n
    cov_term = (1 - 1 / n) * avg_cov
    assert abs(var_term + cov_term - ew_sd ** 2) < 1e-12
    m["avg_var_ann"] = avg_var
    m["avg_cov_ann"] = avg_cov
    m["ew_var_var_term"] = var_term
    m["ew_var_cov_term"] = cov_term
    m["cov_term_share"] = cov_term / (var_term + cov_term)
    m["large_n_sd_floor"] = np.sqrt(avg_cov)               # SD of an EW portfolio as N grows

    m["avg_corr_all"] = avg_corr(corr, ASSETS)
    m["avg_corr_equity"] = avg_corr(corr, equity)
    m["avg_corr_ief_equity"] = corr.loc["IEF", equity].mean()

    # systematic and idiosyncratic risk
    m["mean_r2_assets"] = capm.loc[ASSETS, "r2"].mean()
    m["ew_r2"] = capm.loc["EW", "r2"]
    m["ew_beta_regression"] = capm.loc["EW", "beta"]
    m["ew_beta_mean_of_betas"] = capm.loc[ASSETS, "beta"].mean()
    m["div_ratio_ew"] = opt.loc["EW", "div_ratio"]
    m["div_ratio_gmv_long"] = opt.loc["GMV_long", "div_ratio"]
    m["div_ratio_tan_long"] = opt.loc["TAN_long", "div_ratio"]
    m["acwi_sd_ann"] = data["ACWI"].std(ddof=1) * np.sqrt(12)

    # stock-bond correlation in H1 and H2
    for period in ["H1", "H2"]:
        part_corr = data.loc[PERIODS[period][0]:PERIODS[period][1], ASSETS + ["ACWI"]].corr()
        m["avg_corr_ief_equity_" + period.lower()] = part_corr.loc["IEF", equity].mean()
        m["corr_ief_acwi_" + period.lower()] = part_corr.loc["IEF", "ACWI"]
    m["corr_ief_acwi_full"] = corr.loc["IEF", "ACWI"]
    m["ew_resid_sd_ann"] = capm.loc["EW", "resid_sd_ann"]
    m["mean_resid_sd_ann_assets"] = capm.loc[ASSETS, "resid_sd_ann"].mean()
    summary = pd.DataFrame({"metric": list(m.keys()), "value": list(m.values())})
    summary.to_csv(TABLE_DIR / "diversification_summary.csv", index=False)

    # risk contributions: SD_P = sum of w_i * SD_i * Corr(R_i, R_P)
    rows = []
    for name in ["EW", "GMV_long", "TAN_long"]:
        w = opt.loc[name, ["w_" + t for t in ASSETS]].values.astype(float)
        monthly_p = data[ASSETS].values @ w
        sd_p = monthly_p.std(ddof=1) * np.sqrt(12)
        for i, t in enumerate(ASSETS):
            corr_ip = np.corrcoef(data[t].values, monthly_p)[0, 1]
            contribution = w[i] * sd_assets[i] * corr_ip
            rows.append({"portfolio": name, "ticker": t, "weight": w[i], "sd_ann": sd_assets[i],
                         "corr_with_portfolio": corr_ip, "contrib_sd_ann": contribution,
                         "contrib_pct": contribution / sd_p})
    pd.DataFrame(rows).to_csv(TABLE_DIR / "risk_contributions.csv", index=False)

    # diversification curve: SD of every equal-weight portfolio of k assets (127 in total)
    rows = []
    for k in range(1, n + 1):
        sds = []
        for subset in combinations(range(n), k):
            w = np.zeros(n)
            w[list(subset)] = 1 / k
            sds.append(np.sqrt(w @ cov @ w))
        rows.append({"k": k, "n_portfolios": len(sds), "sd_mean": np.mean(sds),
                     "sd_min": np.min(sds), "sd_max": np.max(sds)})
    curve = pd.DataFrame(rows)
    curve.to_csv(TABLE_DIR / "diversification_curve.csv", index=False)
    assert curve["n_portfolios"].sum() == 127
    print(curve.round(4).to_string(index=False))


# 7. Extra evidence (extra_evidence.csv and calendar_year_returns.csv)

def last_trading_days(index):
    # last trading date of each calendar month
    return pd.Series(index, index=index).groupby(index.to_period("M").strftime("%Y-%m")).max()


def extra_evidence(data):
    rf_m = data["rf_m"]
    rf_ann = 12 * rf_m.mean()
    ew, acwi, ief = data["EW"], data["ACWI"], data["IEF"]
    ev = []                                                # rows of (metric, value, note)

    # calendar-year returns (2016 = Oct-Dec, 2026 = Jan-Sep): in how many years did EW beat ACWI?
    year = pd.Series(data.index.str[:4].astype(int), index=data.index)
    calendar = (1 + data[["EW", "ACWI", "SPY", "XOM", "MSFT", "IEF"]]).groupby(year).prod() - 1
    calendar.index.name = "year"
    calendar.to_csv(TABLE_DIR / "calendar_year_returns.csv")
    wins = [int(y) for y in calendar.index if calendar.loc[y, "EW"] > calendar.loc[y, "ACWI"]]
    ev.append(("calendar_years_ew_beats_acwi", len(wins), f"of {len(calendar)} years: {wins}"))

    # IEF excess return over T-bills
    for name, period in [("full", "FULL"), ("h1", "H1"), ("h2", "H2")]:
        start, end = PERIODS[period]
        ev.append(("ief_excess_over_tbills_" + name, 12 * (ief - rf_m).loc[start:end].mean(),
                   "annualised mean of IEF - rf_m"))

    # ISP in euros (ISP.MI alone)
    prices = pd.read_csv(DATA_DIR / "monthly_adjclose.csv", index_col=0)
    isp_eur = prices["ISP_EUR_adj"].pct_change().dropna()
    ev.append(("isp_eur_sd_ann", isp_eur.std(ddof=1) * np.sqrt(12), "ISP.MI return in EUR"))
    isp_beta = np.cov((isp_eur - rf_m).values, (acwi - rf_m).values, ddof=1)[0, 1] / np.var((acwi - rf_m).values, ddof=1)
    ev.append(("isp_eur_beta_acwi", float(isp_beta), "excess return in EUR (USD rf) on ACWI excess return"))

    # 50% EW + 50% T-bills
    mu_ew = 12 * ew.mean()
    sd_ew = ew.std(ddof=1) * np.sqrt(12)
    ev.append(("ew_tbill_5050_mean", 0.5 * mu_ew + 0.5 * rf_ann, "half in EW, half at rf_ann"))
    ev.append(("ew_tbill_5050_sd", 0.5 * sd_ew, "T-bills have no risk, so SD = 0.5 x SD_EW"))
    ev.append(("ew_tbill_5050_sharpe", (0.5 * (mu_ew - rf_ann)) / (0.5 * sd_ew), "same Sharpe as EW (same line)"))

    # month-ends where the three trading calendars differ
    us_days = last_trading_days(pd.read_csv(RAW_DIR / "yahoo_adjclose_daily.csv", index_col=0, parse_dates=True).index)
    milan_days = last_trading_days(pd.read_csv(RAW_DIR / "isp_mi_daily.csv", index_col=0, parse_dates=True).index)
    fx_days = last_trading_days(pd.read_csv(RAW_DIR / "eurusd_daily.csv", index_col=0, parse_dates=True).index)
    months = list(prices.index)
    differ = [m for m in months if len({us_days[m], milan_days[m], fx_days[m]}) > 1]
    detail = "; ".join(f"{m}: US {us_days[m]:%d}, Milan {milan_days[m]:%d}, FX {fx_days[m]:%d}" for m in differ)
    ev.append(("month_ends_calendars_differ", len(differ), f"of {len(months)}: {detail}"))

    # IEF-ACWI correlation by window
    for name, a, b in [("oct2016_dec2021", "2016-10", "2021-12"), ("cal2022", "2022-01", "2022-12"),
                       ("jan2023_sep2026", "2023-01", "2026-09")]:
        ev.append(("corr_ief_acwi_" + name, np.corrcoef(ief.loc[a:b].values, acwi.loc[a:b].values)[0, 1],
                   f"{a} to {b}"))

    pd.DataFrame(ev, columns=["metric", "value", "note"]).to_csv(TABLE_DIR / "extra_evidence.csv", index=False)


if __name__ == "__main__":
    main()
