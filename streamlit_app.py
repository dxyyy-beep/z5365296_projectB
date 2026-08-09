"""FinTech Project - your investment app.

Investor journey: compare funds -> open a fact sheet -> set an allocation ->
read the sentiment analytics.

Run locally:   streamlit run streamlit_app.py
Deploy:        push this folder to a public GitHub repo, then connect it on
               share.streamlit.io with entrypoint streamlit_app.py.
"""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np      # noqa: E402
import pandas as pd     # noqa: E402
import altair as alt    # noqa: E402
import streamlit as st  # noqa: E402

from src import data_access  # noqa: E402

st.set_page_config(page_title="Systematic Funds", layout="wide")

# --------------------------------------------------------------------------
# paths / constants
# --------------------------------------------------------------------------
ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "results" / "data"
TABLE_DIR = ROOT / "results" / "tables"

FUND_RETURNS = DATA_DIR / "fund_returns.csv"
FUND_WEIGHTS = DATA_DIR / "fund_weights.csv"
SECTOR_INDEX = DATA_DIR / "sector_sentiment_index.csv"
PERF_METRICS = TABLE_DIR / "performance_metrics.csv"

TRADING_DAYS = 252
NICE = {"max_sharpe_short": "Max Sharpe (short)",
        "max_sharpe_longonly": "Max Sharpe (long only)",
        "gmv_short": "GMV (short)",
        "gmv_longonly": "GMV (long only)",
        "equal_weight": "Equal weight"}
COST_LABEL = {"tc0bp": "0 bp (frictionless)", "tc10bp": "10 bp per trade"}


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _read(path_str, _mtime, **kw):
    return pd.read_csv(path_str, **kw)


def load_csv(path, **kw):
    """Cached read that invalidates when the file changes on disk."""
    if not path.exists():
        return None
    return _read(str(path), path.stat().st_mtime, **kw)


@st.cache_data(ttl=86_400, show_spinner="Loading data...")
def _equities():
    return data_access.load_equity_prices()


def parse_fund(name):
    """'combined_gmv_longonly_tc10bp_sentiment' -> its parts."""
    p = name.split("_")
    return {"sleeve": p[0], "strategy": "_".join(p[1:-2]),
            "cost": p[-2], "variant": p[-1]}


def label(name):
    f = parse_fund(name)
    v = " + sentiment" if f["variant"] == "sentiment" else ""
    return f"{f['sleeve'].title()} · {NICE.get(f['strategy'], f['strategy'])}{v}"


def perf_stats(r, periods=TRADING_DAYS):
    """Growth of $1, CAGR, vol, Sharpe (rf = 0), max drawdown, hit rate."""
    if isinstance(r, pd.DataFrame):           # tolerate a 1-column frame
        if r.shape[1] != 1:
            raise ValueError(f"perf_stats expects one series, got {r.shape[1]} columns")
        r = r.iloc[:, 0]
    r = pd.Series(r).dropna()
    if len(r) < 2:
        return {}
    nav = (1 + r).cumprod()
    vol = r.std(ddof=1) * np.sqrt(periods)
    return {"growth_of_1": nav.iloc[-1],
            "cum_return": nav.iloc[-1] - 1,
            "ann_return_cagr": nav.iloc[-1] ** (periods / len(r)) - 1,
            "ann_vol": vol,
            "sharpe": r.mean() * periods / vol if vol else np.nan,
            "max_drawdown": (nav / nav.cummax() - 1).min(),
            "hit_rate": (r > 0).mean(),
            "n_days": len(r)}


def nav_of(x):
    """Growth of $1. Accepts a Series or a DataFrame of daily returns."""
    if isinstance(x, pd.DataFrame):
        r = x.dropna(how="all").fillna(0.0)   # a gap = flat, not a broken NAV
    else:
        r = pd.Series(x).dropna()
    return (1 + r).cumprod()


# --------------------------------------------------------------------------
# charts
# --------------------------------------------------------------------------
def chart_nav(nav_df, title="Growth of $1"):
    d = nav_df.rename_axis("date").reset_index().melt(
        "date", var_name="fund", value_name="nav")
    return (alt.Chart(d, height=340).mark_line(strokeWidth=1.8)
            .encode(x=alt.X("date:T", title=None),
                    y=alt.Y("nav:Q", title="NAV ($)",
                            scale=alt.Scale(zero=False)),
                    color=alt.Color("fund:N", title=None,
                                    legend=alt.Legend(orient="bottom", columns=2)),
                    tooltip=["date:T", "fund:N", alt.Tooltip("nav:Q", format=".3f")])
            .properties(title=title).interactive(bind_y=False))


def chart_drawdown(nav_df):
    dd = (nav_df / nav_df.cummax() - 1) * 100
    d = dd.rename_axis("date").reset_index().melt(
        "date", var_name="fund", value_name="dd")
    return (alt.Chart(d, height=220).mark_area(opacity=0.35)
            .encode(x=alt.X("date:T", title=None),
                    y=alt.Y("dd:Q", title="Drawdown (%)"),
                    color=alt.Color("fund:N", legend=None),
                    tooltip=["date:T", "fund:N", alt.Tooltip("dd:Q", format=".2f")])
            .properties(title="Underwater curve"))


def chart_scatter(df):
    return (alt.Chart(df, height=380).mark_circle(size=140, opacity=0.85)
            .encode(x=alt.X("ann_vol:Q", title="Annualised volatility",
                            axis=alt.Axis(format="%")),
                    y=alt.Y("ann_return_cagr:Q", title="Annualised return (CAGR)",
                            axis=alt.Axis(format="%")),
                    color=alt.Color("sleeve:N", title="Sleeve"),
                    shape=alt.Shape("variant:N", title="Variant"),
                    tooltip=["fund:N", alt.Tooltip("sharpe:Q", format=".3f"),
                             alt.Tooltip("ann_return_cagr:Q", format=".2%"),
                             alt.Tooltip("ann_vol:Q", format=".2%"),
                             alt.Tooltip("max_drawdown:Q", format=".2%")])
            .properties(title="Return vs risk").interactive())


def chart_sharpe_bars(df):
    return (alt.Chart(df, height=380).mark_bar()
            .encode(y=alt.Y("fund:N", sort="-x", title=None,
                            axis=alt.Axis(labelLimit=260)),
                    x=alt.X("sharpe:Q", title="Sharpe ratio (rf = 0)"),
                    color=alt.condition(alt.datum.sharpe > 0,
                                        alt.value("#2e7d5b"), alt.value("#b3403b")),
                    tooltip=["fund:N", alt.Tooltip("sharpe:Q", format=".3f")])
            .properties(title="Out-of-sample Sharpe"))


def chart_monthly(r):
    m = (1 + r).resample("ME").prod() - 1
    d = pd.DataFrame({"year": m.index.year.astype(str),
                      "month": m.index.strftime("%b"), "ret": m.values})
    order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
             "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    return (alt.Chart(d, height=140).mark_rect()
            .encode(x=alt.X("month:N", sort=order, title=None),
                    y=alt.Y("year:N", title=None),
                    color=alt.Color("ret:Q", title="Return",
                                    scale=alt.Scale(scheme="redyellowgreen",
                                                    domainMid=0)),
                    tooltip=["year:N", "month:N", alt.Tooltip("ret:Q", format=".2%")])
            .properties(title="Monthly returns"))


# --------------------------------------------------------------------------
# header + data check
# --------------------------------------------------------------------------
st.title("Systematic Multi-Asset Funds")
st.caption("Walk-forward out-of-sample funds across US large-cap equities and "
           "major cryptocurrencies, with a news-sentiment overlay.")

perf = load_csv(PERF_METRICS)
rets = load_csv(FUND_RETURNS, index_col=0, parse_dates=True)
wts = load_csv(FUND_WEIGHTS, parse_dates=["rebalance_date"])
sent = load_csv(SECTOR_INDEX, parse_dates=["date"])

missing = [p.name for p, d in
           [(PERF_METRICS, perf), (FUND_RETURNS, rets),
            (FUND_WEIGHTS, wts), (SECTOR_INDEX, sent)] if d is None]

with st.sidebar:
    st.header("Data")
    for p, d in [(PERF_METRICS, perf), (FUND_RETURNS, rets),
                 (FUND_WEIGHTS, wts), (SECTOR_INDEX, sent)]:
        st.write(("✅ " if d is not None else "❌ ") + p.name)
    if missing:
        st.error("Run the pipeline first:\n\n`python scripts/run_pipeline.py`")

    st.divider()
    st.header("View")
    if perf is not None:
        cost_pick = st.radio("Transaction costs", sorted(perf["cost"].unique()),
                             format_func=lambda c: COST_LABEL.get(c, c),
                             index=len(perf["cost"].unique()) - 1)
        var_pick = st.multiselect("Variant", sorted(perf["variant"].unique()),
                                  default=sorted(perf["variant"].unique()))
        sleeve_pick = st.multiselect("Sleeve", sorted(perf["sleeve"].unique()),
                                     default=sorted(perf["sleeve"].unique()))
    st.divider()
    st.caption("Sharpe uses rf = 0. All figures are out-of-sample: weights come "
               "from a rolling 2-year window, rebalanced monthly.")

tab_funds, tab_sheet, tab_alloc, tab_sentiment, tab_data = st.tabs(
    ["Compare", "Fact sheet", "Allocate", "Sentiment", "Data"])


# --------------------------------------------------------------------------
# 1. Compare
# --------------------------------------------------------------------------
with tab_funds:
    if perf is None:
        st.info("Fund metrics not found — run the pipeline to populate this tab.")
    else:
        view = perf[perf["cost"].eq(cost_pick)
                    & perf["variant"].isin(var_pick)
                    & perf["sleeve"].isin(sleeve_pick)].copy()
        view["label"] = view["fund"].map(label)

        st.subheader(f"{len(view)} funds · {COST_LABEL.get(cost_pick, cost_pick)}")

        if not view.empty:
            best = view.loc[view["sharpe"].idxmax()]
            c = st.columns(4)
            c[0].metric("Best Sharpe", f"{best['sharpe']:.3f}", label(best["fund"]))
            c[1].metric("Best growth of $1", f"${view['growth_of_1'].max():.2f}")
            c[2].metric("Smallest drawdown", f"{view['max_drawdown'].max():.1%}")
            c[3].metric("OOS window",
                        f"{view['n_days'].iloc[0]:.0f} days",
                        f"{view['oos_start'].iloc[0]} → {view['oos_end'].iloc[0]}")

        cols = ["label", "sleeve", "strategy", "variant", "growth_of_1",
                "ann_return_cagr", "ann_vol", "sharpe", "max_drawdown",
                "hit_rate", "avg_turnover"]
        cols = [c for c in cols if c in view.columns]
        st.dataframe(
            view[cols].sort_values("sharpe", ascending=False),
            hide_index=True, width="stretch",
            column_config={
                "label": st.column_config.TextColumn("Fund", width="large"),
                "growth_of_1": st.column_config.NumberColumn("$1 →", format="$%.3f"),
                "ann_return_cagr": st.column_config.NumberColumn("CAGR", format="%.2f%%"),
                "ann_vol": st.column_config.NumberColumn("Vol", format="%.2f%%"),
                "sharpe": st.column_config.ProgressColumn(
                    "Sharpe", format="%.3f",
                    min_value=float(min(0, view["sharpe"].min())),
                    max_value=float(max(0.1, view["sharpe"].max()))),
                "max_drawdown": st.column_config.NumberColumn("Max DD", format="%.2f%%"),
                "hit_rate": st.column_config.NumberColumn("Hit rate", format="%.1f%%"),
                "avg_turnover": st.column_config.NumberColumn("Turnover", format="%.2f"),
            })
        st.caption("CAGR, vol, drawdown and hit rate are shown as decimals "
                   "formatted to percent.")

        left, right = st.columns(2)
        left.altair_chart(chart_scatter(view), use_container_width=True)
        right.altair_chart(chart_sharpe_bars(view.assign(fund=view["label"])),
                           use_container_width=True)

        if rets is not None:
            st.markdown("##### Growth of $1")
            pick = st.multiselect(
                "Funds to overlay", list(view["fund"]),
                default=list(view.nlargest(min(4, len(view)), "sharpe")["fund"]),
                format_func=label, key="cmp_overlay")
            avail = [p for p in pick if p in rets.columns]
            if avail:
                nav = nav_of(rets[avail]).rename(columns={c: label(c) for c in avail})
                st.altair_chart(chart_nav(nav), use_container_width=True)
                st.altair_chart(chart_drawdown(nav), use_container_width=True)


# --------------------------------------------------------------------------
# 2. Fact sheet
# --------------------------------------------------------------------------
with tab_sheet:
    if rets is None:
        st.info("Fund returns not found.")
    else:
        fund = st.selectbox("Fund", sorted(rets.columns), format_func=label,
                            key="sheet_fund")
        r = rets[fund].dropna()
        s = perf_stats(r)
        meta = parse_fund(fund)

        st.subheader(label(fund))
        st.caption(f"{meta['sleeve']} sleeve · {COST_LABEL.get(meta['cost'], meta['cost'])} · "
                   f"{r.index.min():%Y-%m-%d} → {r.index.max():%Y-%m-%d}")

        c = st.columns(6)
        c[0].metric("Growth of $1", f"${s['growth_of_1']:.3f}",
                    f"{s['cum_return']:+.1%}")
        c[1].metric("Ann. return", f"{s['ann_return_cagr']:.2%}")
        c[2].metric("Ann. volatility", f"{s['ann_vol']:.2%}")
        c[3].metric("Sharpe (rf = 0)", f"{s['sharpe']:.3f}")
        c[4].metric("Max drawdown", f"{s['max_drawdown']:.2%}")
        c[5].metric("Hit rate", f"{s['hit_rate']:.1%}")

        nav = nav_of(r).to_frame(label(fund))
        st.altair_chart(chart_nav(nav, "Growth of $1"), use_container_width=True)
        a, b = st.columns([2, 3])
        a.altair_chart(chart_monthly(r), use_container_width=True)
        b.altair_chart(chart_drawdown(nav), use_container_width=True)

        st.divider()
        st.markdown("##### Current holdings")
        st.caption("Target weights from the most recent monthly rebalance.")

        if wts is None:
            st.info("Weights file not found.")
        else:
            fw = wts[wts["fund"].eq(fund)]
            cur = fw[fw["is_current"]] if "is_current" in fw else \
                fw[fw["rebalance_date"].eq(fw["rebalance_date"].max())]
            if cur.empty:
                st.warning("No weights recorded for this fund.")
            else:
                k = st.columns(4)
                k[0].metric("As of", f"{cur['rebalance_date'].max():%Y-%m-%d}")
                k[1].metric("Positions", f"{len(cur)}")
                k[2].metric("Gross exposure", f"{cur['weight'].abs().sum():.2f}×")
                k[3].metric("Net long", f"{cur['weight'].sum():.2f}×")

                top = cur.reindex(cur["weight"].abs().sort_values(
                    ascending=False).index).head(25)
                h1, h2 = st.columns([2, 3])
                h1.dataframe(
                    top[["asset", "weight"]], hide_index=True, width="stretch",
                    column_config={"asset": "Asset",
                                   "weight": st.column_config.NumberColumn(
                                       "Weight", format="%.2f%%")})
                h2.altair_chart(
                    alt.Chart(top, height=460).mark_bar().encode(
                        y=alt.Y("asset:N", sort="-x", title=None),
                        x=alt.X("weight:Q", title="Weight", axis=alt.Axis(format="%")),
                        color=alt.condition(alt.datum.weight > 0,
                                            alt.value("#2e7d5b"), alt.value("#b3403b")),
                        tooltip=["asset:N", alt.Tooltip("weight:Q", format=".2%")]
                    ).properties(title="Top 25 by absolute weight"),
                    use_container_width=True)

                with st.expander("Weights over time"):
                    piv = fw.pivot_table(index="rebalance_date", columns="asset",
                                         values="weight", aggfunc="sum").fillna(0)
                    keep = piv.abs().mean().nlargest(10).index
                    plot = piv[keep].copy()
                    if piv.shape[1] > len(keep):
                        plot["other"] = piv.drop(columns=keep).sum(axis=1)
                    d = plot.reset_index().melt("rebalance_date", var_name="asset",
                                                value_name="weight")
                    mark = alt.Chart(d, height=340).mark_area(opacity=0.85) \
                        if plot.values.min() >= -1e-9 else \
                        alt.Chart(d, height=340).mark_line(interpolate="step-after")
                    st.altair_chart(
                        mark.encode(
                            x=alt.X("rebalance_date:T", title=None),
                            y=alt.Y("weight:Q", title="Weight",
                                    axis=alt.Axis(format="%")),
                            color=alt.Color("asset:N", title=None),
                            tooltip=["rebalance_date:T", "asset:N",
                                     alt.Tooltip("weight:Q", format=".2%")]),
                        use_container_width=True)
                    st.caption("Top 10 assets by average absolute weight; the "
                               "remainder is grouped as *other*.")

        st.download_button("Download daily returns (CSV)",
                           r.to_frame("return").to_csv().encode(),
                           file_name=f"{fund}_returns.csv", mime="text/csv")


# --------------------------------------------------------------------------
# 3. Allocate
# --------------------------------------------------------------------------
with tab_alloc:
    st.subheader("Build an allocation")
    if rets is None:
        st.info("Fund returns not found.")
    else:
        opts = sorted(rets.columns)
        default = [f for f in opts if f.endswith("tc10bp_base")][:3] or opts[:3]
        chosen = st.multiselect("Funds to combine", opts, default=default,
                                format_func=label, key="alloc_pick")

        if not chosen:
            st.info("Pick at least one fund.")
        else:
            st.caption("Set weights below — they are normalised to sum to 100%.")
            raw = {}
            for i, f in enumerate(chosen):
                raw[f] = st.slider(label(f), 0.0, 100.0,
                                   round(100 / len(chosen), 1), 1.0,
                                   key=f"w_{f}")
            tot = sum(raw.values())
            if tot <= 0:
                st.warning("All weights are zero.")
            else:
                w = pd.Series({k: v / tot for k, v in raw.items()})
                sub = rets[chosen].dropna()
                blend = sub @ w
                s = perf_stats(blend)

                st.divider()
                c = st.columns(5)
                c[0].metric("Growth of $1", f"${s['growth_of_1']:.3f}",
                            f"{s['cum_return']:+.1%}")
                c[1].metric("Ann. return", f"{s['ann_return_cagr']:.2%}")
                c[2].metric("Ann. volatility", f"{s['ann_vol']:.2%}")
                c[3].metric("Sharpe (rf = 0)", f"{s['sharpe']:.3f}")
                c[4].metric("Max drawdown", f"{s['max_drawdown']:.2%}")

                nav = pd.concat(
                    [nav_of(blend).rename("Your allocation"),
                     nav_of(sub).rename(columns={c: label(c) for c in chosen})],
                    axis=1)
                st.altair_chart(chart_nav(nav, "Your allocation vs its components"),
                                use_container_width=True)

                left, right = st.columns(2)
                comp = pd.DataFrame({
                    "fund": [label(f) for f in chosen],
                    "weight": w.values,
                    "sharpe": [perf_stats(rets[f])["sharpe"] for f in chosen],
                    "vol_contrib": [w[f] * sub[f].std(ddof=1) * np.sqrt(TRADING_DAYS)
                                    for f in chosen]})
                left.dataframe(comp, hide_index=True, width="stretch",
                               column_config={
                                   "fund": "Fund",
                                   "weight": st.column_config.NumberColumn(
                                       "Weight", format="%.1f%%"),
                                   "sharpe": st.column_config.NumberColumn(
                                       "Sharpe", format="%.3f"),
                                   "vol_contrib": st.column_config.NumberColumn(
                                       "Vol contribution", format="%.2f%%")})

                corr = sub.corr()
                cd = corr.stack().rename("rho").reset_index()
                cd.columns = ["a", "b", "rho"]
                cd["a"] = cd["a"].map(label)
                cd["b"] = cd["b"].map(label)
                right.altair_chart(
                    alt.Chart(cd, height=320).mark_rect().encode(
                        x=alt.X("a:N", title=None, axis=alt.Axis(labelAngle=-40)),
                        y=alt.Y("b:N", title=None),
                        color=alt.Color("rho:Q", title="ρ",
                                        scale=alt.Scale(scheme="blueorange",
                                                        domain=[-1, 1])),
                        tooltip=[alt.Tooltip("rho:Q", format=".2f")]
                    ).properties(title="Correlation of daily returns"),
                    use_container_width=True)

                st.info("**Diversification only goes so far.** These funds are "
                        "built from the same 60 assets, so overlapping positions "
                        "mean a blend does not reduce risk as much as the "
                        "correlation matrix alone suggests — and holding two "
                        "funds means paying both sets of transaction costs on "
                        "trades that may partly offset.", icon="ℹ️")

                st.download_button(
                    "Download allocation returns (CSV)",
                    blend.to_frame("return").to_csv().encode(),
                    file_name="allocation_returns.csv", mime="text/csv")


# --------------------------------------------------------------------------
# 4. Sentiment
# --------------------------------------------------------------------------
with tab_sentiment:
    st.subheader("Sector news sentiment")
    if sent is None:
        st.info("Sentiment index not found.")
    else:
        measures = {"index_raw": "Raw index (aligned day)",
                    "index_lagged": "Lagged signal (usable at t)",
                    "index_z_lagged": "Lagged z-score"}
        avail = {k: v for k, v in measures.items() if k in sent.columns}

        c1, c2, c3 = st.columns([2, 2, 1])
        meas = c1.selectbox("Measure", list(avail), format_func=avail.get, index=1)
        sectors = sorted(sent["sector"].unique())
        pick = c2.multiselect("Sectors", sectors, default=sectors, key="sec_pick")
        smooth = c3.slider("Smoothing (days)", 1, 63, 21)

        d = sent[sent["sector"].isin(pick)].copy()
        if d.empty:
            st.info("Select at least one sector.")
        else:
            wide = d.pivot(index="date", columns="sector", values=meas)
            sm = wide.rolling(smooth, min_periods=1).mean()
            ld = sm.reset_index().melt("date", var_name="sector", value_name="v")

            st.altair_chart(
                alt.Chart(ld, height=380).mark_line(strokeWidth=1.6).encode(
                    x=alt.X("date:T", title=None),
                    y=alt.Y("v:Q", title=avail[meas]),
                    color=alt.Color("sector:N", title=None,
                                    legend=alt.Legend(orient="bottom", columns=5)),
                    tooltip=["date:T", "sector:N", alt.Tooltip("v:Q", format=".4f")]
                ).properties(title=f"{avail[meas]} · {smooth}-day mean").interactive(),
                use_container_width=True)

            m = wide.resample("ME").mean().reset_index().melt(
                "date", var_name="sector", value_name="v")
            st.altair_chart(
                alt.Chart(m, height=300).mark_rect().encode(
                    x=alt.X("yearmonth(date):O", title=None,
                            axis=alt.Axis(labelAngle=-90)),
                    y=alt.Y("sector:N", title=None),
                    color=alt.Color("v:Q", title="Tone",
                                    scale=alt.Scale(scheme="redyellowgreen",
                                                    domainMid=0)),
                    tooltip=["yearmonth(date):O", "sector:N",
                             alt.Tooltip("v:Q", format=".4f")]
                ).properties(title="Monthly mean by sector"),
                use_container_width=True)

            latest = wide.dropna(how="all").iloc[-1].dropna().sort_values()
            l1, l2 = st.columns([3, 2])
            l1.altair_chart(
                alt.Chart(latest.rename("v").reset_index(), height=320).mark_bar()
                .encode(y=alt.Y("sector:N", sort="-x", title=None),
                        x=alt.X("v:Q", title=avail[meas]),
                        color=alt.condition(alt.datum.v > 0,
                                            alt.value("#2e7d5b"),
                                            alt.value("#b3403b")),
                        tooltip=["sector:N", alt.Tooltip("v:Q", format=".4f")])
                .properties(title=f"Latest reading · {wide.dropna(how='all').index[-1]:%Y-%m-%d}"),
                use_container_width=True)

            if {"news_breadth", "staleness_days"} <= set(sent.columns):
                cov = (d.groupby("sector")[["news_breadth", "staleness_days"]]
                       .mean().reset_index())
                l2.dataframe(cov, hide_index=True, width="stretch",
                             column_config={
                                 "sector": "Sector",
                                 "news_breadth": st.column_config.NumberColumn(
                                     "Avg breadth", format="%.1f%%"),
                                 "staleness_days": st.column_config.NumberColumn(
                                     "Avg staleness (d)", format="%.1f")})
                l2.caption("Breadth = share of a sector's tickers with fresh news "
                           "that day. High staleness means the index is mostly "
                           "carried-forward scores rather than new headlines.")

            st.info("**How the signal is timed.** Headlines are mapped to the "
                    "next equity trading day, then lagged one further session. "
                    "A Saturday or Monday headline both land on Monday and are "
                    "first usable for Tuesday's trade — so day *t*'s decision "
                    "uses only sentiment from *t−1* or earlier.", icon="🕐")


# --------------------------------------------------------------------------
# 5. Data
# --------------------------------------------------------------------------
with tab_data:
    eq = _equities()
    st.write(f"Equity prices: {eq.shape[0]:,} rows, {eq['ticker'].nunique()} tickers, "
             f"{eq['date'].min().date()} to {eq['date'].max().date()}")
    st.dataframe(eq.head(20), width="stretch")

    st.divider()
    st.markdown("##### Generated artefacts")
    rows = []
    for p in [FUND_RETURNS, FUND_WEIGHTS, SECTOR_INDEX, PERF_METRICS]:
        rows.append({"file": str(p.relative_to(ROOT)),
                     "exists": p.exists(),
                     "size_kb": round(p.stat().st_size / 1024, 1) if p.exists() else 0,
                     "modified": (pd.Timestamp(p.stat().st_mtime, unit="s")
                                  .strftime("%Y-%m-%d %H:%M") if p.exists() else "—")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    with st.expander("Methodology"):
        st.markdown("""
- **Universe** — 50 US large-cap equities across 10 sectors, plus 10 major
  cryptocurrencies. Crypto returns are left-merged onto the equity trading
  calendar, so weekend-only moves are excluded by design.
- **Estimation** — rolling 2-year (504 trading day) window, rebalanced at each
  month end. Weights computed at the close of the rebalance date earn returns
  from the next session, so there is no look-ahead.
- **Costs** — reported at 0 bp and 10 bp of one-way traded notional. Weights
  drift with prices between rebalances; turnover is measured against the
  drifted book.
- **Sentiment** — headlines scored with VADER on unmodified text, averaged to
  ticker-days, carried forward, then equal-weighted within each sector. The
  signal is lagged one trading day before use.
- **Sharpe** — computed with a zero risk-free rate throughout.
""")
