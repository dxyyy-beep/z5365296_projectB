"""Reproduce your Part B results. Run from the project root:

    python scripts/run_part_b.py
"""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import numpy as np                     # add near the top with the other imports
from scipy.optimize import minimize

from src import data_access  # noqa: E402

# --------------------------------------------------------------------------
# paths / constants
# --------------------------------------------------------------------------
ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "results" / "data"
RAW_XLSX = DATA_DIR / "raw_data.xlsx"
CLEAN_XLSX = DATA_DIR / "clean_data.xlsx"
TABLE_DIR = ROOT / "results" / "tables"
FUND_RETURNS_CSV = DATA_DIR / "fund_returns.csv"
FUND_WEIGHTS_CSV = DATA_DIR / "fund_weights.csv"
SECTOR_INDEX_CSV = DATA_DIR / "sector_sentiment_index.csv"
PERF_METRICS_CSV = TABLE_DIR / "performance_metrics.csv"

# columns C..H in the [equities] / [crypto] sheets
PRICE_COLS = ["open", "high", "low", "close", "adjClose", "volume"]
# columns A, B, D used for duplicate checking in [headlines]
HEADLINE_KEYS = ["date", "ticker", "title"]


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def col(df, name):
    """Find a column case-insensitively, ignoring stray spaces."""
    for c in df.columns:
        if str(c).strip().lower() == name.lower():
            return c
    raise KeyError(f"column '{name}' not found in {list(df.columns)}")


def drop_timezones(df):
    """Excel cannot store tz-aware datetimes -> make everything tz-naive."""
    df = df.copy()
    if isinstance(df.index, pd.DatetimeIndex) and df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    for c in df.columns:
        if isinstance(df[c].dtype, pd.DatetimeTZDtype):
            df[c] = df[c].dt.tz_localize(None)
    return df


def flatten_index(df):
    """If the date sits in the index, bring it back as a normal column."""
    if isinstance(df.index, pd.DatetimeIndex):
        df = df.reset_index()
        df = df.rename(columns={df.columns[0]: "date"})
    return df


def write_excel(sheets, path):
    """sheets = {'equities': df, ...}"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as xl:
        for name, df in sheets.items():
            drop_timezones(df).to_excel(xl, sheet_name=name, index=False)
    print(f"saved -> {path}")


# --------------------------------------------------------------------------
# cleaning
# --------------------------------------------------------------------------
def clean_prices(df, name):
    """Date-only dates, no duplicate ticker/date rows, no missing OHLCV."""
    df = flatten_index(df).copy()
    n0 = len(df)

    # 1) date: parse, strip the time part, keep it timezone unaware
    d = col(df, "date")
    df[d] = pd.to_datetime(df[d], errors="coerce", utc=True)
    df[d] = df[d].dt.tz_localize(None).dt.normalize().dt.date

    # 2) numeric columns C..H
    for c in PRICE_COLS:
        df[col(df, c)] = pd.to_numeric(df[col(df, c)], errors="coerce")

    # 3) duplicates on ticker + date
    keys = [col(df, "ticker"), d]
    n_dupes = int(df.duplicated(subset=keys).sum())
    df = df.drop_duplicates(subset=keys, keep="first")

    # 4) missing values in C..H (and unparseable dates)
    value_cols = [col(df, c) for c in PRICE_COLS]
    missing = df[value_cols].isna().sum()
    n_missing_rows = int(df[value_cols].isna().any(axis=1).sum() + df[d].isna().sum())
    df = df.dropna(subset=[d] + value_cols)

    df = df.sort_values(keys).reset_index(drop=True)

    print(f"[{name}] {n0} -> {len(df)} rows | duplicates: {n_dupes} | "
          f"rows with missing C:H: {n_missing_rows}")
    report = {
        "sheet": name, "rows_in": n0, "rows_out": len(df),
        "duplicates_removed": n_dupes, "rows_missing_removed": n_missing_rows,
        **{f"missing_{c}": int(missing[col(df, c)]) for c in PRICE_COLS},
    }
    return df, report


def clean_headlines(df):
    """All text; duplicates judged on date + ticker + title (cols A, B, D)."""
    df = flatten_index(df).copy()
    n0 = len(df)

    # everything is text -> normalise whitespace so near-identical rows match
    for c in df.columns:
        df[c] = df[c].astype("string").str.strip()

    keys = [col(df, k) for k in HEADLINE_KEYS]
    n_dupes = int(df.duplicated(subset=keys).sum())
    df = df.drop_duplicates(subset=keys, keep="first")
    df = df.dropna(subset=keys).reset_index(drop=True)

    print(f"[headlines] {n0} -> {len(df)} rows | duplicates: {n_dupes}")
    return df, {"sheet": "headlines", "rows_in": n0, "rows_out": len(df),
                "duplicates_removed": n_dupes}

# --------------------------------------------------------------------------
# Station 3a: daily returns workbook
# --------------------------------------------------------------------------
PANEL_XLSX = DATA_DIR / "returns_panel.xlsx"


def load_returns(sheet_candidates, label):
    """adjClose -> wide daily simple returns. Rows = date, cols = ticker."""
    book = pd.read_excel(CLEAN_XLSX, sheet_name=None)
    df = next((book[s] for s in sheet_candidates if s in book), None)
    if df is None:
        raise KeyError(f"no sheet for '{label}'; found {list(book)}")

    d, t, a = col(df, "date"), col(df, "ticker"), col(df, "adjClose")
    df[d] = pd.to_datetime(df[d]).dt.tz_localize(None).dt.normalize()

    wide = df.pivot_table(index=d, columns=t, values=a, aggfunc="last").sort_index()
    rets = wide.pct_change().iloc[1:]      # drop the first all-NaN row
    rets.index.name = "date"
    rets.columns.name = None

    yrs = (rets.index.max() - rets.index.min()).days / 365.25
    print(f"[{label}] {rets.shape[0]} days x {rets.shape[1]} assets "
          f"(~{rets.shape[0] / yrs:.0f} days/yr, "
          f"{rets.index.min().date()} -> {rets.index.max().date()})")
    return rets


def build_returns_workbook():
    """Write equity, crypto and the calendar-aligned combined panel."""
    eq = load_returns(["equities_clean", "equities"], "equities")
    cr = load_returns(["crypto_clean", "crypto"], "crypto")

    # left-merge crypto ONTO the equity trading calendar (~252 d/yr).
    # crypto-only dates (weekends/market holidays) are dropped by design.
    panel = eq.join(cr, how="left")

    weekend_only = cr.index.difference(eq.index)
    print(f"[panel] {panel.shape[0]} rows x {panel.shape[1]} assets "
          f"({eq.shape[1]} equities + {cr.shape[1]} crypto) | "
          f"{len(weekend_only)} crypto-only days excluded")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(PANEL_XLSX, engine="openpyxl",
                        datetime_format="yyyy-mm-dd") as xl:
        for name, frame in [("equity_returns", eq),
                            ("crypto_returns", cr),
                            ("combined_panel", panel)]:
            drop_timezones(frame).to_excel(xl, sheet_name=name,
                                           index=True, index_label="date")
    print(f"saved -> {PANEL_XLSX}")
    return eq, cr, panel

# --------------------------------------------------------------------------
# Station 3b: full-sample fund construction
# --------------------------------------------------------------------------
FUNDS_XLSX = DATA_DIR / "funds.xlsx"

TRADING_DAYS = 252        # combined panel sits on the equity calendar
RF_ANNUAL = 0.0           # excess returns measured over this
SHRINKAGE = 0.10          # 0 = raw sample covariance, 1 = pure diagonal
MIN_COVERAGE = 0.90       # drop assets observed on <90% of panel days
CRYPTO_NATIVE = True      # also build a crypto sleeve on its own 365-day calendar
CRYPTO_DAYS = 365



def portfolio_moments(panel, periods=TRADING_DAYS, verbose=True):
    """Annualised mean vector and covariance matrix from the daily panel."""
    keep = panel.columns[panel.notna().mean() >= MIN_COVERAGE]
    rets = panel[keep].dropna()

    mu = rets.mean() * periods
    cov = rets.cov() * periods

    # light shrinkage toward the diagonal: stabilises the inverse
    if SHRINKAGE > 0:
        diag = pd.DataFrame(np.diag(np.diag(cov)), index=cov.index, columns=cov.columns)
        cov = (1 - SHRINKAGE) * cov + SHRINKAGE * diag

    dropped = len(panel.columns) - len(keep)
    print(f"[moments] {rets.shape[0]} days x {rets.shape[1]} assets "
          f"({dropped} dropped on coverage, {len(panel) - len(rets)} rows lost)")
    if verbose:
        print(f"[moments] {rets.shape[0]} days x {rets.shape[1]} assets ...")
    return rets, mu, cov


def _solve(objective, n, bounds):
    """Fully-invested SLSQP solve with the given box bounds."""
    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1.0},)
    res = minimize(objective, np.repeat(1 / n, n), method="SLSQP",
                   bounds=[bounds] * n, constraints=cons,
                   options={"maxiter": 2000, "ftol": 1e-12})
    if not res.success:
        print(f"  ! optimiser warning: {res.message}")
    return res.x


def gmv_portfolio(cov, long_only):
    """Global minimum variance, weights sum to 1."""
    S, n = cov.values, len(cov)
    if long_only:
        w = _solve(lambda w: w @ S @ w, n, (0.0, 1.0))
    else:
        w = np.linalg.pinv(S) @ np.ones(n)
        w = w / w.sum()
    return pd.Series(w, index=cov.index)


def max_sharpe_portfolio(mu, cov, long_only, rf=RF_ANNUAL):
    """Tangency portfolio, weights sum to 1."""
    S, m, n = cov.values, (mu - rf).values, len(mu)
    if long_only:
        w = _solve(lambda w: -(w @ m) / np.sqrt(w @ S @ w), n, (0.0, 1.0))
    else:
        raw = np.linalg.pinv(S) @ m
        if raw.sum() <= 0:
            print("  ! tangency denominator <= 0; sign-flipping the solution")
        w = raw / raw.sum()
    return pd.Series(w, index=mu.index)


def fund_stats(name, w, rets, crypto_cols, rf=RF_ANNUAL, periods=TRADING_DAYS):
    """Realised full-sample statistics for one weight vector."""
    r = rets @ w
    nav = (1 + r).cumprod()
    ann_ret = r.mean() * periods
    ann_vol = r.std(ddof=1) * np.sqrt(periods)
    mdd = (nav / nav.cummax() - 1).min()
    in_crypto = [c for c in w.index if c in crypto_cols]

    return {
        "fund": name,
        "ann_return": round(ann_ret, 4),
        "ann_vol": round(ann_vol, 4),
        "sharpe": round((ann_ret - rf) / ann_vol, 3),
        "max_drawdown": round(mdd, 4),
        "total_growth": round(nav.iloc[-1] - 1, 4),
        "gross_leverage": round(w.abs().sum(), 3),
        "short_exposure": round(-w[w < 0].sum(), 3),
        "n_long": int((w > 1e-6).sum()),
        "n_short": int((w < -1e-6).sum()),
        "wt_equity": round(w.drop(in_crypto).sum(), 4),
        "wt_crypto": round(w[in_crypto].sum(), 4),
    }, r.rename(name)


def build_all_funds(panel, equity_cols, crypto_cols):
    """Combined, equity-only and crypto-only sleeves -> one workbook."""
    crypto_cols = set(crypto_cols)
    sleeves = {
        "combined": sorted(panel.columns),
        "equity":   sorted(equity_cols),
        "crypto":   sorted(crypto_cols),
    }

    all_w, all_s, all_r = {}, [], []
    for sleeve, universe in sleeves.items():
        w, s, r = build_sleeve(panel, universe, sleeve, crypto_cols)
        all_w[sleeve] = w
        all_s.append(s)
        all_r.append(r)

    summary = pd.concat(all_s, ignore_index=True)
    daily = pd.concat(all_r, axis=1)
    nav = (1 + daily).cumprod()

    # optional: crypto on its own 7-day calendar (not calendar-aligned, so it
    # is kept out of `daily` and compared only via the summary sheet)
    native = None
    if CRYPTO_NATIVE:
        cr_raw = pd.read_excel(PANEL_XLSX, sheet_name="crypto_returns",
                               index_col=0, parse_dates=True)
        w_n, s_n, _ = build_sleeve(cr_raw, sorted(crypto_cols), "crypto365",
                                   crypto_cols, periods=CRYPTO_DAYS)
        native, summary = w_n, pd.concat([summary, s_n], ignore_index=True)

    with pd.ExcelWriter(FUNDS_XLSX, engine="openpyxl",
                        datetime_format="yyyy-mm-dd") as xl:
        summary.to_excel(xl, sheet_name="summary", index=False)
        for sleeve, w in all_w.items():
            w.round(6).to_excel(xl, sheet_name=f"weights_{sleeve}", index_label="asset")
        if native is not None:
            native.round(6).to_excel(xl, sheet_name="weights_crypto365",
                                     index_label="asset")
        drop_timezones(daily).to_excel(xl, sheet_name="fund_returns", index_label="date")
        drop_timezones(nav).to_excel(xl, sheet_name="fund_nav", index_label="date")

    print(f"\nsaved -> {FUNDS_XLSX}")
    print(summary[["sleeve", "strategy", "ann_return", "ann_vol",
                   "sharpe", "max_drawdown"]].to_string(index=False))
    return all_w, summary, daily

def build_sleeve(rets_src, universe, sleeve, crypto_cols, periods=TRADING_DAYS):
    """Run the four optimisers over one universe."""
    cols = [c for c in universe if c in rets_src.columns]
    if len(cols) < 2:
        raise ValueError(f"sleeve '{sleeve}' needs >=2 assets, got {len(cols)}")

    print(f"\n[{sleeve}] universe = {len(cols)} assets")
    rets, mu, cov = portfolio_moments(rets_src[cols], periods)

    specs = {
        "max_sharpe_short":    lambda: max_sharpe_portfolio(mu, cov, long_only=False),
        "max_sharpe_longonly": lambda: max_sharpe_portfolio(mu, cov, long_only=True),
        "gmv_short":           lambda: gmv_portfolio(cov, long_only=False),
        "gmv_longonly":        lambda: gmv_portfolio(cov, long_only=True),
        "equal_weight":        lambda: pd.Series(1 / len(mu), index=mu.index),
    }

    weights, stats, series = {}, [], []
    for key, make in specs.items():
        w = make()
        name = f"{sleeve}_{key}"
        s, r = fund_stats(name, w, rets, crypto_cols, periods=periods)
        s = {"sleeve": sleeve, "strategy": key, **s}
        weights[name] = w
        stats.append(s)
        series.append(r)
        print(f"  {key:22s} Sharpe {s['sharpe']:6.3f}  ret {s['ann_return']:+7.3f}  "
              f"vol {s['ann_vol']:6.3f}  gross {s['gross_leverage']:5.2f}")

    return pd.DataFrame(weights), pd.DataFrame(stats), pd.concat(series, axis=1)


# --------------------------------------------------------------------------
# Station 3c: walk-forward out-of-sample backtest
# --------------------------------------------------------------------------
BACKTEST_XLSX = DATA_DIR / "backtest.xlsx"
FIG_DIR = ROOT / "results" / "figures"

LOOKBACK = 504                                  # ~2 years of trading days
COSTS = {"tc0bp": 0.0, "tc10bp": 0.001}         # 0.1% of one-way traded notional

STRATEGIES = ["max_sharpe_short", "max_sharpe_longonly",
              "gmv_short", "gmv_longonly", "equal_weight"]


def estimate_weights(window, strategy):
    """Weights from ONE estimation window. Sees nothing after its last row."""
    keep = window.columns[window.notna().mean() >= MIN_COVERAGE]
    win = window[keep].dropna()
    if strategy == "equal_weight":
        return pd.Series(1 / len(keep), index=keep)

    _, mu, cov = portfolio_moments(win, verbose=False)
    if strategy == "max_sharpe_short":
        return max_sharpe_portfolio(mu, cov, long_only=False)
    if strategy == "max_sharpe_longonly":
        return max_sharpe_portfolio(mu, cov, long_only=True)
    if strategy == "gmv_short":
        return gmv_portfolio(cov, long_only=False)
    return gmv_portfolio(cov, long_only=True)


def rebalance_dates(index, lookback):
    """Last trading day of each month with a full lookback behind it."""
    ends = pd.Series(index, index=index).groupby([index.year, index.month]).max()
    return [d for d in ends if index.get_loc(d) >= lookback - 1]


def walk_forward(panel, universe, strategy, cost, lookback=LOOKBACK):
    """Rolling-window backtest. Trade at the close of each rebalance date."""
    rets = panel[[c for c in universe if c in panel.columns]]
    dates = rets.index
    rebals = rebalance_dates(dates, lookback)
    if not rebals:
        raise ValueError("lookback longer than the sample")
    rset = set(rebals)

    # first rebalance: form the book and pay the entry cost
    t0 = rebals[0]
    i0 = dates.get_loc(t0)
    target = estimate_weights(rets.iloc[i0 - lookback + 1:i0 + 1], strategy)
    w = target.reindex(rets.columns).fillna(0.0)
    entry_cost = cost * w.abs().sum()

    rows, w_log, turn = [], {t0: w.copy()}, []
    for i in range(i0 + 1, len(dates)):
        d = dates[i]
        r = rets.iloc[i].fillna(0.0)

        gross = float(w @ r)                      # earned on yesterday's book
        w = w * (1 + r) / (1 + gross)             # weights drift with prices

        tc = 0.0
        if d in rset:                             # rebalance at today's close
            tgt = estimate_weights(rets.iloc[i - lookback + 1:i + 1], strategy)
            tgt = tgt.reindex(rets.columns).fillna(0.0)
            to = float((tgt - w).abs().sum())
            tc = cost * to
            turn.append(to)
            w, target = tgt, tgt
            w_log[d] = tgt.copy()

        rows.append({"date": d, "gross": gross, "net": gross - tc, "cost": tc})

    out = pd.DataFrame(rows).set_index("date")
    out.loc[out.index[0], "net"] -= entry_cost
    return out["net"], target, pd.DataFrame(w_log).T, float(np.mean(turn or [0]))


def factsheet(name, r, target, turnover, n_rebal, top=10):
    """Growth of $1, annualised stats, drawdown and current holdings."""
    nav = (1 + r).cumprod()
    n = len(r)
    cagr = nav.iloc[-1] ** (TRADING_DAYS / n) - 1
    vol = r.std(ddof=1) * np.sqrt(TRADING_DAYS)
    mdd = (nav / nav.cummax() - 1).min()

    stats = {
        "fund": name,
        "oos_start": str(r.index[0].date()),
        "oos_end": str(r.index[-1].date()),
        "n_days": n,
        "n_rebalances": n_rebal,
        "growth_of_1": round(nav.iloc[-1], 4),
        "cum_return": round(nav.iloc[-1] - 1, 4),
        "ann_return_cagr": round(cagr, 4),
        "ann_return_arith": round(r.mean() * TRADING_DAYS, 4),
        "ann_vol": round(vol, 4),
        "sharpe": round(r.mean() * TRADING_DAYS / vol, 3),   # rf = 0
        "max_drawdown": round(mdd, 4),
        "hit_rate": round((r > 0).mean(), 3),
        "avg_turnover": round(turnover, 3),
        "gross_leverage": round(target.abs().sum(), 3),
        "n_positions": int((target.abs() > 1e-6).sum()),
    }

    held = target[target.abs() > 1e-6].sort_values(key=abs, ascending=False)
    block = pd.DataFrame({"metric": list(stats), "value": list(stats.values())})
    hold = pd.DataFrame({"metric": [f"holding: {k}" for k in held.head(top).index],
                         "value": held.head(top).round(4).values})
    return stats, pd.concat([block, hold], ignore_index=True), held


def run_backtests(panel, equity_cols, crypto_cols):
    sleeves = {"combined": sorted(panel.columns),
               "equity": sorted(equity_cols),
               "crypto": sorted(crypto_cols)}

    summary, navs, sheets, holdings = [], {}, [], {}
    weight_hist, return_hist = {}, {}                          # <-- new
    for sleeve, universe in sleeves.items():
        for strat in STRATEGIES:
            for ctag, cost in COSTS.items():
                name = f"{sleeve}_{strat}_{ctag}"
                r, target, wlog, turn = walk_forward(panel, universe, strat, cost)
                weight_hist[name] = wlog
                return_hist[name] = r  # <-- new
                s, sheet, held = factsheet(name, r, target, turn, len(wlog))
                s.update(sleeve=sleeve, strategy=strat, cost=ctag)
                summary.append(s)
                navs[name] = (1 + r).cumprod()
                holdings[name] = target[target.abs() > 1e-6]
                sheets.append(sheet.assign(fund=name))
                print(f"  {name:42s} $1 -> {s['growth_of_1']:.3f}  "
                      f"Sharpe {s['sharpe']:6.3f}  MDD {s['max_drawdown']:.3f}")

    summ = pd.DataFrame(summary)
    nav_df = pd.DataFrame(navs)
    front = ["fund", "sleeve", "strategy", "cost", "growth_of_1",
             "ann_return_cagr", "ann_vol", "sharpe", "max_drawdown", "avg_turnover"]
    summ = summ[front + [c for c in summ.columns if c not in front]]

    with pd.ExcelWriter(BACKTEST_XLSX, engine="openpyxl",
                        datetime_format="yyyy-mm-dd") as xl:
        summ.to_excel(xl, sheet_name="summary", index=False)
        drop_timezones(nav_df).to_excel(xl, sheet_name="nav", index_label="date")
        pd.concat(sheets, ignore_index=True).to_excel(xl, sheet_name="factsheets",
                                                      index=False)
        pd.DataFrame(holdings).round(6).to_excel(xl, sheet_name="current_holdings",
                                                 index_label="asset")
    print(f"saved -> {BACKTEST_XLSX}")
    plot_navs(nav_df)
    return summ, nav_df, weight_hist, return_hist              # <-- new


def plot_navs(nav_df):
    """Growth of $1, one panel per sleeve, net of 10bp only."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for sleeve in ["combined", "equity", "crypto"]:
        cols = [c for c in nav_df.columns if c.startswith(sleeve) and "tc10bp" in c]
        if not cols:
            continue
        ax = nav_df[cols].plot(figsize=(9, 5), linewidth=1.2)
        ax.set_title(f"{sleeve}: growth of $1, out-of-sample, net of 10bp")
        ax.set_ylabel("NAV")
        ax.axhline(1.0, color="grey", linewidth=0.8, linestyle="--")
        ax.legend([c.replace(f"{sleeve}_", "").replace("_tc10bp", "")
                   for c in cols], fontsize=8)
        ax.figure.tight_layout()
        ax.figure.savefig(FIG_DIR / f"nav_{sleeve}.png", dpi=150)
        plt.close(ax.figure)
    print(f"figures -> {FIG_DIR}")


# --------------------------------------------------------------------------
# Station 3d: report figures
# --------------------------------------------------------------------------
import matplotlib                                     # top of file with imports
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PALETTE = plt.get_cmap("tab20").colors
NICE = {"max_sharpe_short": "Max Sharpe (short)",
        "max_sharpe_longonly": "Max Sharpe (long only)",
        "gmv_short": "GMV (short)",
        "gmv_longonly": "GMV (long only)",
        "equal_weight": "Equal weight"}


def _save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=150)
    plt.close(fig)
    print(f"  figure -> {FIG_DIR / name}")


# --- 1. drawdown -----------------------------------------------------------
def plot_drawdown(nav_df, sleeve="combined", cost="tc10bp"):
    """Underwater curve for every method in one sleeve."""
    cols = [c for c in nav_df.columns if c.startswith(sleeve + "_") and cost in c]
    nav = nav_df[cols]
    dd = nav / nav.cummax() - 1

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 3]})

    for i, c in enumerate(cols):
        lab = NICE.get(c.replace(f"{sleeve}_", "").replace(f"_{cost}", ""), c)
        ax1.plot(nav.index, nav[c], lw=1.3, color=PALETTE[i * 2], label=lab)
        ax2.plot(dd.index, dd[c] * 100, lw=1.1, color=PALETTE[i * 2])

    worst = dd.min().idxmin()
    ax2.fill_between(dd.index, dd[worst] * 100, 0, color="firebrick", alpha=0.15)

    ax1.axhline(1, color="grey", ls="--", lw=0.8)
    ax1.set_ylabel("Growth of $1")
    ax1.set_title(f"{sleeve}: out-of-sample NAV and drawdown (net of 10bp)")
    ax1.legend(fontsize=8, ncol=2)
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_ylabel("Drawdown (%)")
    ax2.annotate(f"worst: {dd[worst].min() * 100:.1f}%  ({NICE.get(worst.split(cost)[0].strip('_').replace(sleeve + '_', ''), '')})",
                 xy=(dd[worst].idxmin(), dd[worst].min() * 100),
                 xytext=(10, 12), textcoords="offset points", fontsize=8,
                 arrowprops=dict(arrowstyle="->", lw=0.8))
    _save(fig, f"drawdown_{sleeve}.png")


# --- 2. weights over time --------------------------------------------------
def _group_small(wlog, top=8):
    """Keep the largest average positions, collapse the tail into 'other'."""
    rank = wlog.abs().mean().sort_values(ascending=False)
    keep = list(rank.head(top).index)
    out = wlog[keep].copy()
    rest = wlog.drop(columns=keep)
    if rest.shape[1]:
        out["other"] = rest.sum(axis=1)
    return out


def plot_weights(weight_hist, sleeve="combined", cost="tc10bp", top=8):
    """Target weights at each rebalance, one panel per method."""
    methods = [m for m in STRATEGIES if m != "equal_weight"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)

    for ax, m in zip(axes.ravel(), methods):
        w = _group_small(weight_hist[f"{sleeve}_{m}_{cost}"], top)
        if (w.values >= -1e-9).all():                      # long only -> stacked
            ax.stackplot(w.index, w.T.values, labels=w.columns,
                         colors=PALETTE[:w.shape[1]], alpha=0.9)
        else:                                              # shorts -> step lines
            for i, c in enumerate(w.columns):
                ax.plot(w.index, w[c], drawstyle="steps-post",
                        lw=1.1, color=PALETTE[i], label=c)
            ax.axhline(0, color="black", lw=0.8)
        ax.set_title(NICE[m], fontsize=10)
        ax.set_ylabel("weight")
        ax.legend(fontsize=6, ncol=3, loc="upper left")
        ax.tick_params(axis="x", labelrotation=30, labelsize=8)

    fig.suptitle(f"{sleeve}: target weights at each monthly rebalance "
                 f"(top {top} by average |weight|)", fontsize=11)
    _save(fig, f"weights_{sleeve}.png")


# --- 3. Sharpe / return-vs-risk -------------------------------------------
def plot_sharpe(summ):
    """Grouped Sharpe bars plus a return-vs-risk scatter."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    d = summ[summ["cost"] == "tc10bp"]
    piv = d.pivot(index="strategy", columns="sleeve",
                  values="sharpe").reindex(STRATEGIES)
    x = np.arange(len(piv))
    width = 0.8 / piv.shape[1]

    for i, sl in enumerate(piv.columns):
        pos = x + (i - (piv.shape[1] - 1) / 2) * width
        bars = ax1.bar(pos, piv[sl], width, label=sl, color=PALETTE[i * 4])
        ax1.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)

    ax1.axhline(0, color="black", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([NICE[s] for s in piv.index], rotation=20,
                        ha="right", fontsize=8)
    ax1.set_ylabel("Sharpe ratio (rf = 0)")
    ax1.set_title("Out-of-sample Sharpe, net of 10bp")
    ax1.legend(title="sleeve", fontsize=8)

    marks = {"combined": "o", "equity": "s", "crypto": "^"}
    for _, row in summ.iterrows():
        filled = row["cost"] == "tc10bp"
        ax2.scatter(row["ann_vol"] * 100, row["ann_return_cagr"] * 100,
                    marker=marks.get(row["sleeve"], "o"), s=55,
                    facecolor=PALETTE[STRATEGIES.index(row["strategy"]) * 3] if filled else "none",
                    edgecolor=PALETTE[STRATEGIES.index(row["strategy"]) * 3], lw=1.2)

    ax2.axhline(0, color="grey", lw=0.8, ls="--")
    ax2.set_xlabel("Annualised volatility (%)")
    ax2.set_ylabel("Annualised return, CAGR (%)")
    ax2.set_title("Return vs risk (filled = 10bp, hollow = 0bp)")
    handles = [plt.Line2D([], [], marker=m, ls="", color="grey", label=s)
               for s, m in marks.items()]
    handles += [plt.Line2D([], [], marker="o", ls="",
                           color=PALETTE[i * 3], label=NICE[s])
                for i, s in enumerate(STRATEGIES)]
    ax2.legend(handles=handles, fontsize=7, ncol=2)

    _save(fig, "sharpe_and_risk_return.png")


def make_figures(summ, nav_df, weight_hist):
    print("\n[figures]")
    plot_drawdown(nav_df, "combined")
    plot_drawdown(nav_df, "crypto")
    plot_weights(weight_hist, "combined")
    plot_sharpe(summ)


# --------------------------------------------------------------------------
# Station 3e: headline sentiment panel
# --------------------------------------------------------------------------
SENTIMENT_XLSX = DATA_DIR / "sentiment.xlsx"

SIG_LAG = 1          # trading days between "news known" and "signal usable"
EWMA_HALFLIFE = 5    # smoothing for the carried signal
POS_CUT, NEG_CUT = 0.05, -0.05   # VADER's conventional compound thresholds


NLTK_DIR = ROOT / ".nltk_data"          # project-local, avoids permission issues
LEX_URL = ("https://raw.githubusercontent.com/cjhutto/vaderSentiment/"
           "master/vaderSentiment/vader_lexicon.txt")


def get_vader():
    """Lexicon ships inside the package - no network access at runtime."""
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    return SentimentIntensityAnalyzer()




def get_sector_map(headlines, tickers):
    """ticker -> sector, from whichever source is available."""
    # 1) a sector column already in the headlines sheet
    try:
        s, t = col(headlines, "sector"), col(headlines, "ticker")
        m = headlines.dropna(subset=[s]).drop_duplicates(t).set_index(t)[s]
        if len(m):
            print(f"[sectors] {m.nunique()} sectors from the headlines sheet")
            return m.astype(str).to_dict()
    except KeyError:
        pass
    # 2) a loader in data_access
    for fn in ("load_equity_meta", "load_sector_map", "load_tickers"):
        if hasattr(data_access, fn):
            meta = getattr(data_access, fn)()
            if isinstance(meta, pd.DataFrame):
                m = meta.set_index(col(meta, "ticker"))[col(meta, "sector")]
                print(f"[sectors] {m.nunique()} sectors from data_access.{fn}()")
                return m.astype(str).to_dict()
    print("[sectors] ! none found - all tickers mapped to UNKNOWN")
    return {t: "UNKNOWN" for t in tickers}


def snap_to_trading_day(dates, calendar):
    """Same day if it trades, else the NEXT trading day. Never backwards."""
    pos = calendar.searchsorted(dates.values, side="left")
    out = pd.Series(pd.NaT, index=dates.index, dtype="datetime64[ns]")
    ok = pos < len(calendar)
    out[ok] = calendar[pos[ok]]
    return out


def score_headlines(calendar, equity_cols):
    """Load, snap to the calendar, score with VADER. Raw text preserved."""
    book = pd.read_excel(CLEAN_XLSX, sheet_name=None)
    hl = next((book[s] for s in ["headlines_clean", "headlines"] if s in book), None)
    if hl is None:
        raise KeyError(f"no headlines sheet; found {list(book)}")
    hl = hl.copy()
    n0 = len(hl)

    d, t, ti = col(hl, "date"), col(hl, "ticker"), col(hl, "title")
    hl = hl.rename(columns={d: "pub_date", t: "ticker", ti: "title"})
    hl["pub_date"] = pd.to_datetime(hl["pub_date"], errors="coerce",
                                    utc=True).dt.tz_localize(None).dt.normalize()
    hl["title"] = hl["title"].astype(str).str.strip()
    hl = hl[hl["pub_date"].notna() & (hl["title"].str.len() > 0)]

    # keep only tickers we can actually trade
    known = set(equity_cols)
    off = sorted(set(hl["ticker"]) - known)
    if off:
        print(f"[headlines] {len(off)} tickers not in the equity panel: {off[:8]}...")
    hl = hl[hl["ticker"].isin(known)]

    hl["trading_day"] = snap_to_trading_day(hl["pub_date"], calendar)
    n_after = int(hl["trading_day"].isna().sum())
    hl = hl.dropna(subset=["trading_day"])
    hl["snapped"] = hl["trading_day"].ne(hl["pub_date"])

    # --- VADER on the untouched headline: no stopword removal, no lowercasing,
    #     no lemmatising. Negation, punctuation and caps carry meaning here.
    sia = get_vader()
    sc = hl["title"].map(sia.polarity_scores).apply(pd.Series)
    hl = pd.concat([hl.reset_index(drop=True), sc.reset_index(drop=True)], axis=1)
    hl["label"] = np.select([hl["compound"] >= POS_CUT, hl["compound"] <= NEG_CUT],
                            ["positive", "negative"], "neutral")

    print(f"[headlines] {n0} -> {len(hl)} scored | {hl['snapped'].sum()} snapped "
          f"forward (weekend/holiday) | {n_after} after calendar end, dropped")
    print(f"[vader] mean compound {hl['compound'].mean():+.4f} | "
          + " ".join(f"{k} {v:.1%}" for k, v in
                     hl['label'].value_counts(normalize=True).items()))
    return hl


def build_sentiment_panels(scored, calendar, sector_map):
    """Daily ticker and sector panels, raw then lagged."""
    scored = scored.assign(sector=scored["ticker"].map(sector_map).fillna("UNKNOWN"))

    def panel(keys, level):
        g = scored.groupby(keys)
        mean = g["compound"].mean().unstack(level).reindex(calendar)
        cnt = g["compound"].size().unstack(level).reindex(calendar).fillna(0)
        pos = g["label"].apply(lambda s: (s == "positive").sum()).unstack(level)
        neg = g["label"].apply(lambda s: (s == "negative").sum()).unstack(level)
        # net tone: (#pos - #neg) / #headlines, bounded [-1, 1]
        net = ((pos - neg).reindex(calendar).fillna(0) / cnt.replace(0, np.nan))
        for x in (mean, cnt, net):
            x.index.name, x.columns.name = "date", None
        return mean, cnt, net

    tk_mean, tk_cnt, tk_net = panel(["trading_day", "ticker"], "ticker")
    sc_mean, sc_cnt, sc_net = panel(["trading_day", "sector"], "sector")

    def to_signal(mean):
        """NaN = no news that day. EWMA carries the last tone, then lag."""
        sm = mean.ewm(halflife=EWMA_HALFLIFE, ignore_na=True).mean()
        return sm.shift(SIG_LAG)          # <- known only from the NEXT session

    tk_sig, sc_sig = to_signal(tk_mean), to_signal(sc_mean)

    cov = pd.DataFrame({
        "ticker": tk_cnt.columns,
        "n_headlines": tk_cnt.sum().astype(int).values,
        "days_with_news": (tk_cnt > 0).sum().values,
        "pct_days_covered": (100 * (tk_cnt > 0).mean()).round(1).values,
        "mean_compound": tk_mean.mean().round(4).values,
        "sector": [sector_map.get(t, "UNKNOWN") for t in tk_cnt.columns],
    }).sort_values("n_headlines", ascending=False)

    print(f"[panel] tickers {tk_mean.shape} | sectors {sc_mean.shape} | "
          f"median coverage {cov['pct_days_covered'].median():.1f}% of trading days")

    with pd.ExcelWriter(SENTIMENT_XLSX, engine="openpyxl",
                        datetime_format="yyyy-mm-dd") as xl:
        keep = ["pub_date", "trading_day", "snapped", "ticker", "sector", "title",
                "compound", "pos", "neu", "neg", "label"]
        drop_timezones(scored[keep]).to_excel(xl, "headline_scores", index=False)
        for name, df in [("ticker_mean", tk_mean), ("ticker_count", tk_cnt),
                         ("ticker_net", tk_net), ("ticker_signal_lagged", tk_sig),
                         ("sector_mean", sc_mean), ("sector_count", sc_cnt),
                         ("sector_net", sc_net), ("sector_signal_lagged", sc_sig)]:
            drop_timezones(df).to_excel(xl, name, index_label="date")
        cov.to_excel(xl, "coverage", index=False)
    print(f"saved -> {SENTIMENT_XLSX}")
    return {"ticker_mean": tk_mean, "ticker_count": tk_cnt, "ticker_signal": tk_sig,
            "sector_mean": sc_mean, "sector_signal": sc_sig, "coverage": cov,
            "scored": scored}


def run_sentiment(panel, equity_cols):
    calendar = panel.index
    book = pd.read_excel(CLEAN_XLSX, sheet_name=None)
    hl_raw = next(book[s] for s in ["headlines_clean", "headlines"] if s in book)
    sector_map = get_sector_map(hl_raw, list(equity_cols))
    scored = score_headlines(calendar, equity_cols)
    return build_sentiment_panels(scored, calendar, sector_map)

# --------------------------------------------------------------------------
# Station 3f: standalone sector sentiment index
# --------------------------------------------------------------------------
SECTOR_INDEX_XLSX = DATA_DIR / "sentiment_index.xlsx"

CARRY_LIMIT = None    # trading days a stale score may be carried; None = forever
SMOOTH_WIN = 21       # display smoothing only, never fed to the signal
MIN_LIVE = 0.0        # blank the sector-day if fewer than this share of tickers live


def load_scored():
    """Read back the scored headlines so this station can run on its own."""
    df = pd.read_excel(SENTIMENT_XLSX, sheet_name="headline_scores")
    df["trading_day"] = pd.to_datetime(df["trading_day"])
    return df


def build_sector_index(scored, calendar, sector_map=None,
                       carry_limit=CARRY_LIMIT, lag=SIG_LAG):
    """Ticker-day mean -> carry forward -> equal-weight within sector -> lag."""
    if sector_map is not None:
        scored = scored.assign(sector=scored["ticker"].map(sector_map).fillna("UNKNOWN"))
    sec_of = scored.drop_duplicates("ticker").set_index("ticker")["sector"].to_dict()

    # 1) one score per ticker per trading day; NaN where there was no news
    tk = (scored.groupby(["trading_day", "ticker"])["compound"]
          .mean().unstack("ticker").reindex(calendar))
    tk.index.name, tk.columns.name = "date", None
    fresh = tk.notna()

    # 2) carry the last known tone forward across newsless days
    tk_filled = tk.ffill(limit=carry_limit)

    # 3) staleness: trading days since that ticker last had a real headline
    pos = pd.Series(np.arange(len(calendar)), index=calendar, dtype=float)
    last = fresh.apply(lambda c: pos.where(c).ffill())
    stale = pd.DataFrame(pos.values[:, None] - last.values,
                         index=calendar, columns=tk.columns)

    # 4) equal-weight the tickers inside each sector
    sectors = sorted(set(sec_of.values()))
    raw, breadth, live, staleness = {}, {}, {}, {}
    for s in sectors:
        cols = [t for t in tk.columns if sec_of.get(t) == s]
        if not cols:
            continue
        sub = tk_filled[cols]
        n_live = sub.notna().sum(axis=1)
        idx = sub.mean(axis=1, skipna=True)               # equal weight, not pooled
        if MIN_LIVE > 0:
            idx = idx.where(n_live >= MIN_LIVE * len(cols))
        raw[s] = idx
        breadth[s] = fresh[cols].mean(axis=1)             # share with fresh news
        live[s] = n_live
        staleness[s] = stale[cols].mean(axis=1)

    raw = pd.DataFrame(raw).reindex(columns=sectors)
    breadth, live = pd.DataFrame(breadth), pd.DataFrame(live)
    staleness = pd.DataFrame(staleness)
    for d in (raw, breadth, live, staleness):
        d.index.name = "date"

    # 5) lag: day t may only use news aligned to t-1 or earlier
    lagged = raw.shift(lag)
    market = raw.mean(axis=1).rename("market")
    market_lagged = market.shift(lag).rename("market")

    # expanding z-score - standardised without peeking at the future
    mu = lagged.expanding(min_periods=60).mean()
    sd = lagged.expanding(min_periods=60).std(ddof=1)
    z_lagged = ((lagged - mu) / sd.replace(0, np.nan)).clip(-4, 4)

    summary = pd.DataFrame({
        "sector": raw.columns,
        "n_tickers": [sum(1 for t in tk.columns if sec_of.get(t) == s) for s in raw.columns],
        "mean": raw.mean().round(4).values,
        "std": raw.std().round(4).values,
        "min": raw.min().round(4).values,
        "max": raw.max().round(4).values,
        "pct_days_fresh": (100 * breadth.mean()).round(1).values,
        "avg_staleness_days": staleness.mean().round(1).values,
        "pct_positive_days": (100 * (raw > 0).mean()).round(1).values,
    }).sort_values("mean", ascending=False)

    print(f"[index] {raw.shape[1]} sectors x {raw.shape[0]} trading days | "
          f"lag {lag}d | carry {'unlimited' if carry_limit is None else carry_limit}")
    print(summary.to_string(index=False))

    with pd.ExcelWriter(SECTOR_INDEX_XLSX, engine="openpyxl",
                        datetime_format="yyyy-mm-dd") as xl:
        summary.to_excel(xl, "summary", index=False)
        for name, df in [("sector_index_raw", raw),
                         ("sector_index_lagged", lagged),
                         ("sector_index_z_lagged", z_lagged),
                         ("market_index", pd.concat([market, market_lagged.rename("market_lagged")], axis=1)),
                         ("breadth", breadth), ("n_live_tickers", live),
                         ("staleness_days", staleness),
                         ("ticker_scores_filled", tk_filled)]:
            drop_timezones(df).to_excel(xl, name, index_label="date")
    print(f"saved -> {SECTOR_INDEX_XLSX}")

    return {"raw": raw, "lagged": lagged, "z": z_lagged, "market": market,
            "breadth": breadth, "staleness": staleness, "summary": summary}


# --- figures ---------------------------------------------------------------
def plot_sector_index(res, smooth=SMOOTH_WIN):
    raw, market, breadth = res["raw"], res["market"], res["breadth"]
    sm = raw.rolling(smooth, min_periods=5).mean()

    # (a) all sectors on one axis, market index in bold
    fig, (ax, axb) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1]})
    for i, s in enumerate(sm.columns):
        ax.plot(sm.index, sm[s], lw=1.0, color=PALETTE[i % len(PALETTE)],
                alpha=0.85, label=s)
    ax.plot(market.index, market.rolling(smooth, min_periods=5).mean(),
            lw=2.4, color="black", label="all sectors")
    ax.axhline(0, color="grey", ls="--", lw=0.8)
    ax.set_ylabel(f"VADER compound ({smooth}d mean)")
    ax.set_title("News sentiment index by sector, equal-weighted within sector")
    ax.legend(fontsize=7, ncol=4)

    axb.fill_between(breadth.index, breadth.mean(axis=1).rolling(smooth, min_periods=5).mean(),
                     color="steelblue", alpha=0.5)
    axb.set_ylabel("news breadth")
    axb.set_xlabel("date")
    _save(fig, "sentiment_index_sectors.png")

    # (b) small multiples, one panel per sector
    n = raw.shape[1]
    rows = int(np.ceil(n / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(12, 2.0 * rows), sharex=True)
    lo, hi = np.nanpercentile(sm.values, [1, 99])
    for ax, s in zip(axes.ravel(), sm.columns):
        ax.axhline(0, color="grey", lw=0.7, ls="--")
        ax.plot(sm.index, sm[s], lw=1.1, color="steelblue")
        ax.fill_between(sm.index, sm[s], 0, where=sm[s] >= 0, color="seagreen", alpha=.35)
        ax.fill_between(sm.index, sm[s], 0, where=sm[s] < 0, color="firebrick", alpha=.35)
        ax.set_title(f"{s}  (mean {raw[s].mean():+.3f})", fontsize=9)
        ax.set_ylim(lo, hi)
        ax.tick_params(labelsize=7)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(f"Sector sentiment, {smooth}-day rolling mean", fontsize=11)
    _save(fig, "sentiment_index_panels.png")

    # (c) month x sector heatmap
    m = raw.resample("ME").mean()
    fig, ax = plt.subplots(figsize=(12, 4.5))
    v = np.nanmax(np.abs(m.values))
    im = ax.imshow(m.T.values, aspect="auto", cmap="RdYlGn",
                   vmin=-v, vmax=v, interpolation="nearest")
    ax.set_yticks(range(m.shape[1]))
    ax.set_yticklabels(m.columns, fontsize=8)
    step = max(1, len(m) // 24)
    ax.set_xticks(range(0, len(m), step))
    ax.set_xticklabels([d.strftime("%Y-%m") for d in m.index[::step]],
                       rotation=90, fontsize=7)
    ax.set_title("Monthly mean sentiment by sector")
    fig.colorbar(im, ax=ax, label="compound", pad=0.01)
    _save(fig, "sentiment_index_heatmap.png")


def run_sector_index(panel, sector_map=None):
    scored = load_scored()
    res = build_sector_index(scored, panel.index, sector_map)
    plot_sector_index(res)
    return res

# --------------------------------------------------------------------------
# Station 3g: sentiment fusion
# --------------------------------------------------------------------------
FUSION_XLSX = DATA_DIR / "fusion.xlsx"

TILT = 0.50          # tilt strength; 0 = base fund, 1 = aggressive
SENT_WINDOW = 21     # trading days of lagged index averaged at each rebalance
SENT_CLIP = 2.5      # cap on the cross-sectional z-score
MAX_GROSS = 3.0      # refuse tilts that blow up gross leverage
SENT_SLEEVES = ["combined", "equity"]   # crypto has no headline coverage


def load_sentiment_signal():
    """Lagged sector index + ticker->sector map, written by Station 3f/3e."""
    sig = pd.read_excel(SECTOR_INDEX_XLSX, sheet_name="sector_index_lagged",
                        index_col=0, parse_dates=True)
    cov = pd.read_excel(SENTIMENT_XLSX, sheet_name="coverage")
    smap = dict(zip(cov["ticker"], cov["sector"]))
    print(f"[fusion] signal {sig.shape[0]}d x {sig.shape[1]} sectors | "
          f"{len(smap)} tickers mapped")
    return sig, smap


def sentiment_z(sig, smap, assets, t, window=SENT_WINDOW):
    """Cross-sectional z at rebalance date t. Uses only rows <= t (already lagged)."""
    hist = sig.loc[:t].tail(window)
    if hist.empty:
        return pd.Series(0.0, index=assets)
    lvl = hist.mean()                                   # sector level, smoothed
    raw = pd.Series({a: lvl.get(smap.get(a), np.nan) for a in assets})
    if raw.notna().sum() < 2:
        return pd.Series(0.0, index=assets)
    # demean across COVERED assets only: uncovered names (crypto) stay neutral
    z = (raw - raw.mean()) / raw.std(ddof=0)
    return z.clip(-SENT_CLIP, SENT_CLIP).fillna(0.0)


def apply_tilt(w_base, z, long_only, strength=TILT):
    """w_base + strength * z, scaled to the book, renormalised to sum 1."""
    n = max(int((z != 0).sum()), 1)
    step = strength * w_base.abs().sum() / n
    w = w_base + step * z
    if long_only:
        w = w.clip(lower=0.0)
    if w.sum() <= 1e-8:
        return w_base
    w = w / w.sum()
    # blend back toward base if the tilt over-levers the book
    for a in (1.0, 0.75, 0.5, 0.25):
        cand = a * w + (1 - a) * w_base
        cand = cand / cand.sum()
        if cand.abs().sum() <= MAX_GROSS:
            return cand
    return w_base


def walk_forward_fused(panel, universe, strategy, cost, sig=None, smap=None,
                       strength=TILT, lookback=LOOKBACK):
    """Identical to walk_forward, plus an optional sentiment tilt at each rebalance."""
    rets = panel[[c for c in universe if c in panel.columns]]
    dates = rets.index
    rebals = rebalance_dates(dates, lookback)
    rset = set(rebals)
    long_only = strategy.endswith("longonly") or strategy == "equal_weight"

    def weights_at(i, d):
        w = estimate_weights(rets.iloc[i - lookback + 1:i + 1], strategy)
        w = w.reindex(rets.columns).fillna(0.0)
        if sig is not None and strength > 0:
            w = apply_tilt(w, sentiment_z(sig, smap, rets.columns, d), long_only, strength)
        return w

    i0 = dates.get_loc(rebals[0])
    w = target = weights_at(i0, rebals[0])
    entry = cost * w.abs().sum()

    rows, wlog, turn, zlog = [], {rebals[0]: w.copy()}, [], {}
    for i in range(i0 + 1, len(dates)):
        d = dates[i]
        r = rets.iloc[i].fillna(0.0)
        gross = float(w @ r)
        w = w * (1 + r) / (1 + gross)

        tc = 0.0
        if d in rset:
            tgt = weights_at(i, d)
            to = float((tgt - w).abs().sum())
            tc = cost * to
            turn.append(to)
            w = target = tgt
            wlog[d] = tgt.copy()
            if sig is not None:
                zlog[d] = sentiment_z(sig, smap, rets.columns, d)

        rows.append({"date": d, "net": gross - tc})

    out = pd.DataFrame(rows).set_index("date")["net"]
    out.iloc[0] -= entry
    return out, target, pd.DataFrame(wlog).T, float(np.mean(turn or [0])), pd.DataFrame(zlog).T


def signal_ic(panel, sig, smap, lookback=LOOKBACK):
    """Rank IC: sector z at rebalance t vs each asset's return to the next rebalance."""
    dates = panel.index
    rebals = rebalance_dates(dates, lookback)
    rows = []
    for t, nxt in zip(rebals[:-1], rebals[1:]):
        z = sentiment_z(sig, smap, panel.columns, t)
        z = z[z != 0]
        fwd = (1 + panel.loc[t:nxt, z.index].iloc[1:]).prod() - 1
        pair = pd.concat([z, fwd], axis=1).dropna()
        if len(pair) > 5:
            rows.append({"date": t, "ic": pair.iloc[:, 0].corr(pair.iloc[:, 1],
                                                               method="spearman")})
    ic = pd.DataFrame(rows).set_index("date")["ic"]
    m, s, n = ic.mean(), ic.std(ddof=1), len(ic)
    stats = {"mean_ic": round(m, 4), "std_ic": round(s, 4), "n_periods": n,
             "t_stat": round(m / (s / np.sqrt(n)), 2),
             "hit_rate": round((ic > 0).mean(), 3)}
    print(f"[IC] mean {stats['mean_ic']:+.4f}  t {stats['t_stat']:+.2f}  "
          f"positive in {stats['hit_rate']:.0%} of {n} periods")
    return ic, stats


def run_fusion(panel, equity_cols, crypto_cols, strength=TILT):
    sig, smap = load_sentiment_signal()
    sleeves = {"combined": sorted(panel.columns), "equity": sorted(equity_cols)}

    rows, navs, zs = [], {}, {}
    fus_rets, fus_wts = {}, {}  # <-- new
    for sleeve, universe in sleeves.items():
        for strat in STRATEGIES:
            for ctag, cost in COSTS.items():
                base = walk_forward_fused(panel, universe, strat, cost)
                aug = walk_forward_fused(panel, universe, strat, cost,
                                         sig=sig, smap=smap, strength=strength)
                tag = f"{sleeve}_{strat}_{ctag}"
                sb, _, _ = factsheet(tag, base[0], base[1], base[3], len(base[2]))
                sa, _, _ = factsheet(tag, aug[0], aug[1], aug[3], len(aug[2]))
                navs[f"{tag}|base"] = (1 + base[0]).cumprod()
                navs[f"{tag}|sent"] = (1 + aug[0]).cumprod()
                fus_rets[f"{tag}|base"], fus_rets[f"{tag}|sent"] = base[0], aug[0]  # <-- new
                fus_wts[f"{tag}|base"], fus_wts[f"{tag}|sent"] = base[2], aug[2]  # <-- new
                zs[tag] = aug[4]

                rows.append({
                    "sleeve": sleeve, "strategy": strat, "cost": ctag,
                    "growth_base": sb["growth_of_1"], "growth_sent": sa["growth_of_1"],
                    "cagr_base": sb["ann_return_cagr"], "cagr_sent": sa["ann_return_cagr"],
                    "vol_base": sb["ann_vol"], "vol_sent": sa["ann_vol"],
                    "sharpe_base": sb["sharpe"], "sharpe_sent": sa["sharpe"],
                    "mdd_base": sb["max_drawdown"], "mdd_sent": sa["max_drawdown"],
                    "turnover_base": sb["avg_turnover"], "turnover_sent": sa["avg_turnover"],
                    "d_sharpe": round(sa["sharpe"] - sb["sharpe"], 3),
                    "d_cagr": round(sa["ann_return_cagr"] - sb["ann_return_cagr"], 4),
                    "d_vol": round(sa["ann_vol"] - sb["ann_vol"], 4),
                    "d_mdd": round(sa["max_drawdown"] - sb["max_drawdown"], 4),
                    "d_turnover": round(sa["avg_turnover"] - sb["avg_turnover"], 3),
                })
                print(f"  {tag:40s} Sharpe {sb['sharpe']:6.3f} -> {sa['sharpe']:6.3f} "
                      f"({sa['sharpe'] - sb['sharpe']:+.3f})")

    tbl = pd.DataFrame(rows)
    nav = pd.DataFrame(navs)
    ic, ic_stats = signal_ic(panel, sig, smap)

    win = (tbl["d_sharpe"] > 0).mean()
    print(f"\n[fusion] tilt={strength} improved Sharpe in {win:.0%} of "
          f"{len(tbl)} fund/cost combinations | median delta {tbl['d_sharpe'].median():+.3f}")

    with pd.ExcelWriter(FUSION_XLSX, engine="openpyxl",
                        datetime_format="yyyy-mm-dd") as xl:
        tbl.to_excel(xl, "comparison", index=False)
        pd.DataFrame([{**ic_stats, "tilt": strength}]).to_excel(xl, "ic_summary", index=False)
        ic.to_frame("rank_ic").to_excel(xl, "ic_by_period", index_label="date")
        drop_timezones(nav).to_excel(xl, "nav_base_vs_sent", index_label="date")
        for k, v in list(zs.items())[:3]:
            drop_timezones(v).round(3).to_excel(xl, f"z_{k[:24]}", index_label="date")
    print(f"saved -> {FUSION_XLSX}")

    plot_fusion(tbl, nav, ic)
    return tbl, nav, fus_rets, fus_wts                         # <-- new


def plot_fusion(tbl, nav, ic, sleeve="combined", cost="tc10bp"):
    # (a) NAV overlays, one panel per method
    methods = STRATEGIES
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
    for ax, m in zip(axes.ravel(), methods):
        tag = f"{sleeve}_{m}_{cost}"
        if f"{tag}|base" not in nav:
            continue
        ax.plot(nav.index, nav[f"{tag}|base"], lw=1.4, color="grey", label="base")
        ax.plot(nav.index, nav[f"{tag}|sent"], lw=1.6, color="darkgreen",
                label="+ sentiment")
        ax.fill_between(nav.index, nav[f"{tag}|base"], nav[f"{tag}|sent"],
                        where=nav[f"{tag}|sent"] >= nav[f"{tag}|base"],
                        color="seagreen", alpha=.20)
        ax.fill_between(nav.index, nav[f"{tag}|base"], nav[f"{tag}|sent"],
                        where=nav[f"{tag}|sent"] < nav[f"{tag}|base"],
                        color="firebrick", alpha=.20)
        ax.axhline(1, color="black", lw=.7, ls="--")
        ax.set_title(NICE.get(m, m), fontsize=9)
        ax.tick_params(labelsize=7, axis="x", labelrotation=30)
        ax.legend(fontsize=7)
    axes.ravel()[-1].axis("off")
    fig.suptitle(f"{sleeve} sleeve, net of 10bp: base vs sentiment-augmented "
                 f"(growth of $1)", fontsize=11)
    _save(fig, f"fusion_nav_{sleeve}.png")

    # (b) paired Sharpe bars + IC through time
    d = tbl[tbl["cost"] == cost]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5),
                                   gridspec_kw={"width_ratios": [3, 2]})
    x = np.arange(len(d))
    ax1.bar(x - .2, d["sharpe_base"], .4, label="base", color="grey")
    ax1.bar(x + .2, d["sharpe_sent"], .4, label="+ sentiment", color="darkgreen")
    for xi, (b, s) in enumerate(zip(d["sharpe_base"], d["sharpe_sent"])):
        ax1.annotate(f"{s - b:+.2f}", (xi, max(b, s)), ha="center",
                     va="bottom", fontsize=7,
                     color="darkgreen" if s > b else "firebrick")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{r.sleeve}\n{NICE.get(r.strategy, r.strategy)}"
                         for r in d.itertuples()], fontsize=7, rotation=30, ha="right")
    ax1.axhline(0, color="black", lw=.8)
    ax1.set_ylabel("Sharpe (rf = 0)")
    ax1.set_title(f"Out-of-sample Sharpe, net of 10bp (tilt = {TILT})")
    ax1.legend(fontsize=8)

    ax2.bar(ic.index, ic.values, width=20,
            color=["seagreen" if v > 0 else "firebrick" for v in ic.values])
    ax2.axhline(ic.mean(), color="black", ls="--", lw=1,
                label=f"mean {ic.mean():+.3f}")
    ax2.axhline(0, color="black", lw=.8)
    ax2.set_title("Rank IC: sentiment z vs next-month return")
    ax2.tick_params(labelsize=7, axis="x", labelrotation=45)
    ax2.legend(fontsize=8)
    _save(fig, "fusion_sharpe_and_ic.png")

# --------------------------------------------------------------------------
# Station 3h: canonical CSV exports
# --------------------------------------------------------------------------
def _parse_fund(name):
    """'combined_gmv_short_tc10bp|sent' -> its component fields."""
    tag, _, variant = name.partition("|")
    variant = {"sent": "sentiment", "": "base"}.get(variant, variant)
    parts = tag.split("_")
    sleeve, cost = parts[0], parts[-1]
    return {"fund": f"{tag}_{variant}", "sleeve": sleeve,
            "strategy": "_".join(parts[1:-1]), "cost": cost, "variant": variant}


def save_fund_returns(*sources):
    """Wide daily OOS net returns: date in column A, one column per fund."""
    merged = {}
    for src in sources:
        for k, v in src.items():
            merged[_parse_fund(k)["fund"]] = v
    df = pd.DataFrame(merged).sort_index()
    df = df[sorted(df.columns)]
    df.index.name = "date"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    drop_timezones(df).to_csv(FUND_RETURNS_CSV, date_format="%Y-%m-%d",
                              float_format="%.8f")
    print(f"  {FUND_RETURNS_CSV.relative_to(ROOT)}  ({df.shape[0]}d x {df.shape[1]} funds)")
    return df


def save_fund_weights(*sources, tol=1e-6):
    """Long/tidy target weights: one row per fund x rebalance x asset."""
    rows = []
    for src in sources:
        for name, wlog in src.items():
            meta = _parse_fund(name)
            w = wlog.stack().rename("weight").reset_index()
            w.columns = ["rebalance_date", "asset", "weight"]
            w = w[w["weight"].abs() > tol]
            for k, v in meta.items():
                w[k] = v
            rows.append(w)

    df = pd.concat(rows, ignore_index=True)
    df["rebalance_date"] = pd.to_datetime(df["rebalance_date"]).dt.tz_localize(None)
    df = df[["fund", "sleeve", "strategy", "cost", "variant",
             "rebalance_date", "asset", "weight"]]
    df = df.sort_values(["fund", "rebalance_date", "asset"])

    # flag the most recent rebalance -> the "current holdings" in each fact sheet
    latest = df.groupby("fund")["rebalance_date"].transform("max")
    df["is_current"] = df["rebalance_date"].eq(latest)

    df.to_csv(FUND_WEIGHTS_CSV, index=False, date_format="%Y-%m-%d",
              float_format="%.6f")
    print(f"  {FUND_WEIGHTS_CSV.relative_to(ROOT)}  ({len(df):,} rows, "
          f"{df['fund'].nunique()} funds, {df['rebalance_date'].nunique()} rebalances)")
    return df


def save_sector_index(res):
    """Long/tidy sector sentiment: raw, lagged signal, z-score and breadth."""
    def melt(df, col):
        out = df.stack(dropna=False).rename(col).reset_index()
        out.columns = ["date", "sector", col]
        return out.set_index(["date", "sector"])

    df = pd.concat([melt(res["raw"], "index_raw"),
                    melt(res["lagged"], "index_lagged"),
                    melt(res["z"], "index_z_lagged"),
                    melt(res["breadth"], "news_breadth"),
                    melt(res["staleness"], "staleness_days")], axis=1).reset_index()
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    df = df.sort_values(["sector", "date"])
    df.to_csv(SECTOR_INDEX_CSV, index=False, date_format="%Y-%m-%d",
              float_format="%.6f")
    print(f"  {SECTOR_INDEX_CSV.relative_to(ROOT)}  ({len(df):,} rows, "
          f"{df['sector'].nunique()} sectors)")
    return df


def save_performance_metrics(bt_summary, fusion_tbl=None):
    """One row per fund x method x cost x variant."""
    keep = ["growth_of_1", "cum_return", "ann_return_cagr", "ann_return_arith",
            "ann_vol", "sharpe", "max_drawdown", "hit_rate", "avg_turnover",
            "gross_leverage", "n_positions", "n_rebalances", "n_days",
            "oos_start", "oos_end"]

    base = bt_summary.copy()
    base["variant"] = "base"
    base["fund"] = base["fund"] + "_base"
    rows = [base[["fund", "sleeve", "strategy", "cost", "variant"] +
                 [c for c in keep if c in base.columns]]]

    if fusion_tbl is not None:                     # sentiment-augmented rows
        f = fusion_tbl.copy()
        f["variant"] = "sentiment"
        f["fund"] = (f["sleeve"] + "_" + f["strategy"] + "_" + f["cost"] + "_sentiment")
        f = f.rename(columns={"growth_sent": "growth_of_1", "cagr_sent": "ann_return_cagr",
                              "vol_sent": "ann_vol", "sharpe_sent": "sharpe",
                              "mdd_sent": "max_drawdown", "turnover_sent": "avg_turnover"})
        f["cum_return"] = (f["growth_of_1"] - 1).round(4)
        rows.append(f[["fund", "sleeve", "strategy", "cost", "variant"] +
                      [c for c in keep if c in f.columns]])

    df = pd.concat(rows, ignore_index=True)
    df = df.sort_values(["sleeve", "strategy", "cost", "variant"])
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PERF_METRICS_CSV, index=False, float_format="%.6f")
    print(f"  {PERF_METRICS_CSV.relative_to(ROOT)}  ({len(df)} funds)")
    return df


def save_all_outputs(bt_summary, bt_returns, bt_weights,
                     sector_res, fusion_tbl=None, fus_rets=None, fus_wts=None):
    print("\n[exports]")
    save_fund_returns(bt_returns, *( [fus_rets] if fus_rets else [] ))
    save_fund_weights(bt_weights, *( [fus_wts] if fus_wts else [] ))
    save_sector_index(sector_res)
    save_performance_metrics(bt_summary, fusion_tbl)

def main():
    eq = data_access.load_equity_prices()
    cr = data_access.load_crypto_prices()
    print("equities:", eq.shape, "crypto:", cr.shape)

    # --- Station 1: export the raw pulls to results/data/ -----------------
    hl = data_access.load_news_headlines()
    print("headlines:", hl.shape)

    write_excel({"equities": flatten_index(eq),
                 "crypto": flatten_index(cr),
                 "headlines": flatten_index(hl)}, RAW_XLSX)

    # --- Station 2: clean and export again --------------------------------
    eq_c, rep_eq = clean_prices(eq, "equities")
    cr_c, rep_cr = clean_prices(cr, "crypto")
    hl_c, rep_hl = clean_headlines(hl)

    write_excel({"equities": eq_c,
                 "crypto": cr_c,
                 "headlines": hl_c,
                 "cleaning_report": pd.DataFrame([rep_eq, rep_cr, rep_hl])},
                CLEAN_XLSX)

    # TODO: returns -> out-of-sample funds + fact sheets (Station 3)
    # TODO: sentiment index + fusion extension (Station 3)
    # TODO: save figures/tables under results/ for the app and the report

    # --- Station 3a: daily returns ----------------------------------------
    eq_rets, cr_rets, panel = build_returns_workbook()

    # --- Station 3b: full-sample funds -------------------------------------
    all_weights, summary, fund_daily = build_all_funds(
        panel, equity_cols=eq_rets.columns, crypto_cols=cr_rets.columns)

    # --- Station 3c: walk-forward OOS backtest ------------------------------
    bt_summary, bt_nav, bt_weights, bt_returns = run_backtests(
        panel, equity_cols=eq_rets.columns, crypto_cols=cr_rets.columns)
    make_figures(bt_summary, bt_nav, bt_weights)

    # --- Station 3d: make figures ------------------------------
    make_figures(bt_summary, bt_nav, bt_weights)

    # --- Station 3e: sentiment panel ---------------------------------------
    sent = run_sentiment(panel, eq_rets.columns)

    # --- Station 3f: standalone sector sentiment index ---------------------
    sector_idx = run_sector_index(panel)

    # --- Station 3g: sentiment fusion --------------------------------------
    fusion_tbl, fusion_nav, fus_rets, fus_wts = run_fusion(
        panel, eq_rets.columns, cr_rets.columns)

    # --- Station 3h: canonical CSVs ----------------------------------------
    save_all_outputs(bt_summary, bt_returns, bt_weights, sector_idx,
                     fusion_tbl, fus_rets, fus_wts)


if __name__ == "__main__":
    main()
