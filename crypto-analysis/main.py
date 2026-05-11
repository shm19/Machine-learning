"""
Bitcoin Conjecture Analysis
============================
Dataset : BITCOIN Historical Datasets 2018-2026 Binance API (Kaggle)
          https://www.kaggle.com/datasets/novandraanugrah/bitcoin-historical-datasets-2018-2024

Download the daily file from Kaggle, e.g.:
    BTCUSDT_1d_data_2018_to_2025.csv

Usage:
    python btc_conjecture_analysis.py                       # auto-detects CSV in same folder
    python btc_conjecture_analysis.py --file path/to/file.csv

Conjectures tested:
    C1  Weekend direction (Sat-Sun) → next-week Monday open
    C2  Weekday trend (Mon-Fri) → upcoming weekend behavior
    C3  US-open first hour (9:30-10:30 ET) → rest of day / rest of week
        (C3 needs the 1h CSV; daily CSV gives a partial C3 via Mon-return proxy)

Output:
    btc_conjecture_charts.png   — full visual dashboard
    btc_correlation_matrix.png  — all correlation heat-map
    btc_summary.txt             — printed statistics
"""

import argparse
import glob
import sys
import warnings
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")

# ── colour palette ────────────────────────────────────────────────────────────
GREEN  = "#22c55e"
RED    = "#ef4444"
BLUE   = "#3b82f6"
AMBER  = "#f59e0b"
PURPLE = "#8b5cf6"
MUTED  = "#94a3b8"
BG     = "#0f172a"
PANEL  = "#1e293b"
PANEL2 = "#162032"
TEXT   = "#f1f5f9"
TEXT2  = "#94a3b8"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL,
    "axes.edgecolor": "#334155", "axes.labelcolor": TEXT2,
    "text.color": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "grid.color": "#1e293b", "grid.alpha": 0.5,
    "font.family": "monospace", "axes.titlesize": 10,
    "axes.titlecolor": TEXT2, "axes.titlepad": 7,
})

# ── helpers ───────────────────────────────────────────────────────────────────

def pct(x): return round(x * 100, 2)

def label_trend(ret: float, threshold: float = 0.5) -> str:
    if ret >  threshold: return "up"
    if ret < -threshold: return "down"
    return "range"

def bar_colors(series): return [GREEN if v > 0 else RED for v in series]

def annotate_bars(ax, bars, fmt="{:.1f}%"):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.05,
                fmt.format(h), ha="center", va="bottom",
                fontsize=8, color=TEXT2)

def print_section(title): print(f"\n{'─'*60}\n  {title}\n{'─'*60}")

# ── load data ─────────────────────────────────────────────────────────────────

def load_csv(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    # normalise column names from Kaggle Binance format
    rename = {}
    for col in df.columns:
        if "open_time" in col or col == "timestamp": rename[col] = "open_time"
        elif col in ("open",): rename[col] = "open"
        elif col in ("high",): rename[col] = "high"
        elif col in ("low",):  rename[col] = "low"
        elif col in ("close",): rename[col] = "close"
        elif "volume" in col and rename.get("volume") is None: rename[col] = "volume"
    df = df.rename(columns=rename)

    # parse timestamp
    if "open_time" in df.columns:
        try:
            df["date"] = pd.to_datetime(df["open_time"], unit="ms")
        except Exception:
            df["date"] = pd.to_datetime(df["open_time"])
    elif "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    else:
        raise ValueError("Cannot find a date/timestamp column.")

    df = df.set_index("date").sort_index()

    for col in ["open", "high", "low", "close", "volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["close"])
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive all analytical columns from OHLCV daily data."""
    d = df[["open", "high", "low", "close", "volume"]].copy()

    d["day_ret"]  = (d["close"] - d["open"])  / d["open"] * 100   # intra-day return
    d["next_open_ret"] = d["open"].shift(-1)                       # tomorrow's open
    d["weekday"]  = d.index.weekday                                # 0=Mon … 6=Sun
    d["weekday_name"] = d.index.day_name()
    d["week"]     = d.index.isocalendar().week.astype("Int64").astype(int)
    d["year"]     = d.index.year
    d["is_weekend"] = d["weekday"].isin([5, 6])

    # weekend block: aggregate Sat+Sun into one row per weekend
    d["weekend_id"] = (
        d.index.to_period("W").start_time
        .map(lambda x: x + pd.Timedelta(days=5))   # Saturday of that week
    )

    return d


# ─────────────────────────────────────────────────────────────────────────────
# CONJECTURE  C1 — Weekend direction → Monday performance
# ─────────────────────────────────────────────────────────────────────────────

def analyse_c1(d: pd.DataFrame):
    print_section("C1 · Weekend direction → Monday return")

    wknd = (d[d["is_weekend"]]
            .groupby("weekend_id")
            .agg(wknd_ret=("day_ret", "sum"),
                 wknd_vol=("volume", "sum"))
            .reset_index())

    # Monday returns
    mon = d[d["weekday"] == 0][["day_ret", "volume"]].copy()
    mon.index = mon.index.to_period("W").start_time.map(
        lambda x: x + pd.Timedelta(days=5))
    mon.columns = ["mon_ret", "mon_vol"]
    mon.index.name = "weekend_id"
    mon = mon.reset_index()

    c1 = wknd.merge(mon, on="weekend_id", how="inner")
    c1["wknd_trend"] = c1["wknd_ret"].apply(label_trend)

    if c1.empty or len(c1) < 4:
        print("  Not enough matched weekend/Monday pairs — check date range.")
        return c1, pd.DataFrame()

    summary = c1.groupby("wknd_trend")["mon_ret"].agg(["mean", "median", "count"])
    print(summary.round(2))

    corr, pval = stats.pearsonr(c1["wknd_ret"], c1["mon_ret"])
    print(f"\n  Pearson r = {corr:.3f}  (p = {pval:.4f})")

    return c1, summary


# ─────────────────────────────────────────────────────────────────────────────
# CONJECTURE  C2 — Weekday trend → upcoming weekend behavior
# ─────────────────────────────────────────────────────────────────────────────

def analyse_c2(d: pd.DataFrame):
    print_section("C2 · Weekday trend (Mon-Fri) → weekend behavior")

    weekdays = d[~d["is_weekend"]].copy()
    weekends  = d[d["is_weekend"]].copy()

    def iso_week(idx):
        return idx.isocalendar().week.astype("Int64").astype(int).rename("week")

    # aggregate Mon-Fri return per calendar week
    wday_week = (weekdays
                 .groupby(iso_week(weekdays.index))
                 .agg(wday_ret=("day_ret", "sum"),
                      wday_vol=("volume", "mean"))
                 .reset_index())
    wday_week["year"] = weekdays.groupby(
        iso_week(weekdays.index))["year"].first().values

    wend_week = (weekends
                 .groupby(iso_week(weekends.index))
                 .agg(wend_ret=("day_ret", "sum"),
                      wend_vol=("volume", "mean"))
                 .reset_index())
    wend_week["year"] = weekends.groupby(
        iso_week(weekends.index))["year"].first().values

    # merge on week + year
    c2 = wday_week.merge(wend_week, on=["week", "year"], how="inner")
    c2["wday_trend"] = c2["wday_ret"].apply(label_trend)

    summary = c2.groupby("wday_trend")["wend_ret"].agg(["mean", "median", "count"])
    print(summary.round(2))

    corr, pval = stats.pearsonr(c2["wday_ret"], c2["wend_ret"])
    print(f"\n  Pearson r = {corr:.3f}  (p = {pval:.4f})")

    return c2, summary


# ─────────────────────────────────────────────────────────────────────────────
# CONJECTURE  C3 — US open proxy via daily Monday return
#             (For exact C3 you need the 1h CSV — see note in chart)
# ─────────────────────────────────────────────────────────────────────────────

def analyse_c3(d: pd.DataFrame):
    print_section("C3 · Day-of-week returns & US-open proxy")

    dow_stats = (d.groupby("weekday_name")["day_ret"]
                 .agg(["mean", "median", "std", "count"]))
    # reorder Mon-Sun
    order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    dow_stats = dow_stats.reindex(order)
    print(dow_stats.round(3))

    # rolling 4-week momentum check
    d["rolling_4w"] = d["day_ret"].rolling(20).mean()

    return dow_stats


# ─────────────────────────────────────────────────────────────────────────────
# CORRELATION MATRIX — cross-lag features
# ─────────────────────────────────────────────────────────────────────────────

def build_correlation_matrix(d: pd.DataFrame) -> pd.DataFrame:
    feat = pd.DataFrame(index=d.index)
    feat["today_ret"]     = d["day_ret"]
    feat["tomorrow_ret"]  = d["day_ret"].shift(-1)
    feat["next_3d_ret"]   = d["day_ret"].rolling(3).sum().shift(-3)
    feat["next_5d_ret"]   = d["day_ret"].rolling(5).sum().shift(-5)
    feat["prev_day_ret"]  = d["day_ret"].shift(1)
    feat["prev_3d_ret"]   = d["day_ret"].rolling(3).sum()
    feat["prev_wknd_ret"] = d.where(d["is_weekend"])["day_ret"].fillna(0).rolling(2).sum()
    feat["volume_zscore"] = (d["volume"] - d["volume"].rolling(20).mean()) / d["volume"].rolling(20).std()
    feat["volatility"]    = d["day_ret"].rolling(7).std()
    feat["is_monday"]     = (d["weekday"] == 0).astype(int)
    feat["is_weekend"]    = d["is_weekend"].astype(int)
    return feat.dropna()


# ─────────────────────────────────────────────────────────────────────────────
# CHARTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_main(d, c1, c1_summary, c2, c2_summary, dow_stats, out="btc_conjecture_charts.png"):
    fig = plt.figure(figsize=(18, 14), facecolor=BG)
    fig.suptitle("Bitcoin Conjecture Analysis  ·  2018–2025  ·  Binance Daily",
                 fontsize=13, color=TEXT, y=0.99, fontweight="bold")

    gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.58, wspace=0.38,
                           left=0.05, right=0.97, top=0.95, bottom=0.05)

    # ── C1a  Weekend return distribution by trend label ───────────────────────
    ax = fig.add_subplot(gs[0, 0])
    ax.set_title("C1 · weekend return dist.", color=TEXT2)
    cols_map = {"down": RED, "range": AMBER, "up": GREEN}
    for label, grp in c1.groupby("wknd_trend"):
        ax.hist(grp["mon_ret"], bins=25, alpha=0.65,
                color=cols_map.get(label, MUTED), label=label, density=True)
    ax.axvline(0, color=MUTED, lw=0.8, ls="--")
    ax.set_xlabel("Monday return (%)", fontsize=8)
    ax.legend(fontsize=7, facecolor=PANEL, edgecolor="none", labelcolor=TEXT)
    ax.tick_params(labelsize=8)

    # ── C1b  Bar: avg Monday return by weekend trend ──────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_title("C1 · avg Monday return", color=TEXT2)
    order = ["down", "range", "up"]
    vals  = [c1_summary.loc[t, "mean"] if t in c1_summary.index else 0 for t in order]
    b = ax2.bar(order, vals, color=[RED, AMBER, GREEN], alpha=0.85)
    ax2.axhline(0, color=MUTED, lw=0.8, ls="--")
    annotate_bars(ax2, b)
    ax2.set_ylabel("avg return (%)", fontsize=8)
    ax2.tick_params(labelsize=8)

    # ── C1c  Scatter: weekend ret vs Monday ret ───────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_title("C1 · scatter Sat-Sun → Mon", color=TEXT2)
    ax3.scatter(c1["wknd_ret"], c1["mon_ret"],
                c=[GREEN if r > 0 else RED for r in c1["mon_ret"]],
                alpha=0.4, s=12)
    m, b2, *_ = stats.linregress(c1["wknd_ret"], c1["mon_ret"])
    x = np.linspace(c1["wknd_ret"].min(), c1["wknd_ret"].max(), 100)
    ax3.plot(x, m * x + b2, color=BLUE, lw=1.2)
    ax3.axhline(0, color=MUTED, lw=0.6, ls="--")
    ax3.axvline(0, color=MUTED, lw=0.6, ls="--")
    ax3.set_xlabel("Weekend return (%)", fontsize=8)
    ax3.set_ylabel("Monday return (%)", fontsize=8)
    ax3.tick_params(labelsize=8)

    # ── C1d  Asymmetry: green vs red weekend → Monday ─────────────────────────
    ax4 = fig.add_subplot(gs[0, 3])
    ax4.set_title("C1 · win rate after green/red wknd", color=TEXT2)
    for label, col in [("up", GREEN), ("down", RED), ("range", AMBER)]:
        if label not in c1_summary.index: continue
        sub = c1[c1["wknd_trend"] == label]
        wr  = (sub["mon_ret"] > 0).mean() * 100
        cnt = len(sub)
        ax4.barh(label, wr, color=col, alpha=0.8)
        ax4.text(wr + 0.5, label, f"{wr:.1f}%  (n={cnt})",
                 va="center", fontsize=8, color=TEXT2)
    ax4.axvline(50, color=MUTED, lw=0.8, ls="--")
    ax4.set_xlabel("Monday green-day %", fontsize=8)
    ax4.tick_params(labelsize=8)

    # ── C2a  Bar: avg weekend return by weekday trend ─────────────────────────
    ax5 = fig.add_subplot(gs[1, 0])
    ax5.set_title("C2 · avg weekend return", color=TEXT2)
    vals2 = [c2_summary.loc[t, "mean"] if t in c2_summary.index else 0 for t in order]
    b5 = ax5.bar(order, vals2, color=[RED, AMBER, GREEN], alpha=0.85)
    ax5.axhline(0, color=MUTED, lw=0.8, ls="--")
    annotate_bars(ax5, b5)
    ax5.set_ylabel("avg return (%)", fontsize=8)
    ax5.tick_params(labelsize=8)

    # ── C2b  Scatter: weekday ret vs weekend ret ──────────────────────────────
    ax6 = fig.add_subplot(gs[1, 1])
    ax6.set_title("C2 · scatter Mon-Fri → weekend", color=TEXT2)
    ax6.scatter(c2["wday_ret"], c2["wend_ret"],
                c=[GREEN if r > 0 else RED for r in c2["wend_ret"]],
                alpha=0.4, s=12)
    m2, b3, *_ = stats.linregress(c2["wday_ret"], c2["wend_ret"])
    x2 = np.linspace(c2["wday_ret"].min(), c2["wday_ret"].max(), 100)
    ax6.plot(x2, m2 * x2 + b3, color=BLUE, lw=1.2)
    ax6.axhline(0, color=MUTED, lw=0.6, ls="--")
    ax6.axvline(0, color=MUTED, lw=0.6, ls="--")
    ax6.set_xlabel("Weekday return (%)", fontsize=8)
    ax6.set_ylabel("Weekend return (%)", fontsize=8)
    ax6.tick_params(labelsize=8)

    # ── C2c  Rolling 12-week: weekday vs weekend avg return ───────────────────
    ax7 = fig.add_subplot(gs[1, 2:])
    ax7.set_title("C2 · rolling 12-week avg return: weekdays vs weekends", color=TEXT2)
    roll_wday = (d[~d["is_weekend"]]["day_ret"].rolling(60).mean())
    roll_wend = (d[d["is_weekend"]]["day_ret"].rolling(24).mean())
    ax7.plot(roll_wday.index, roll_wday, color=BLUE,   lw=1.1, label="Weekdays (60d MA)")
    ax7.plot(roll_wend.index, roll_wend, color=PURPLE, lw=1.1, label="Weekends (24d MA)")
    ax7.axhline(0, color=MUTED, lw=0.8, ls="--")
    ax7.fill_between(roll_wday.index, roll_wday, 0,
                     where=roll_wday > 0, alpha=0.08, color=BLUE)
    ax7.fill_between(roll_wday.index, roll_wday, 0,
                     where=roll_wday < 0, alpha=0.08, color=RED)
    ax7.set_ylabel("avg daily return (%)", fontsize=8)
    ax7.legend(fontsize=8, facecolor=PANEL, edgecolor="none", labelcolor=TEXT)
    ax7.tick_params(labelsize=8)

    # ── C3a  Day-of-week average return bar chart ─────────────────────────────
    ax8 = fig.add_subplot(gs[2, 0:2])
    ax8.set_title("C3 · avg daily return by day of week", color=TEXT2)
    days_short = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    means  = dow_stats["mean"].values
    stds   = dow_stats["std"].values
    b8 = ax8.bar(days_short, means, color=bar_colors(means), alpha=0.85,
                 yerr=stds / np.sqrt(dow_stats["count"].values),
                 error_kw={"color": TEXT2, "capsize": 3, "linewidth": 0.8})
    ax8.axhline(0, color=MUTED, lw=0.8, ls="--")
    ax8.set_ylabel("avg return (%)", fontsize=8)
    ax8.tick_params(labelsize=8)
    for bar, m in zip(b8, means):
        ax8.text(bar.get_x() + bar.get_width() / 2,
                 m + (0.06 if m >= 0 else -0.18),
                 f"{m:+.2f}%", ha="center", fontsize=7.5, color=TEXT2)

    # ── C3b  Heatmap: avg return by day-of-week × year ───────────────────────
    ax9 = fig.add_subplot(gs[2, 2:])
    ax9.set_title("C3 · avg return heat-map (day × year)", color=TEXT2)
    pivot = d.pivot_table(values="day_ret", index="year",
                          columns="weekday_name", aggfunc="mean")
    pivot = pivot.reindex(columns=["Monday","Tuesday","Wednesday",
                                   "Thursday","Friday","Saturday","Sunday"])
    pivot.columns = days_short
    sns.heatmap(pivot, ax=ax9, cmap="RdYlGn", center=0,
                annot=True, fmt=".1f", annot_kws={"size": 7.5},
                linewidths=0.4, linecolor="#1e293b",
                cbar_kws={"shrink": 0.6})
    ax9.tick_params(labelsize=8)
    ax9.set_ylabel("Year", fontsize=8)
    ax9.set_xlabel("")

    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=BG)
    print(f"\n  Chart saved → {out}")


def plot_correlation_matrix(feat: pd.DataFrame, out="btc_correlation_matrix.png"):
    corr = feat.corr()
    fig, ax = plt.subplots(figsize=(11, 9), facecolor=BG)
    ax.set_facecolor(PANEL)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, ax=ax, mask=mask, cmap="coolwarm", center=0,
                vmin=-1, vmax=1, annot=True, fmt=".2f",
                annot_kws={"size": 8}, linewidths=0.5, linecolor="#1e293b",
                cbar_kws={"shrink": 0.7})
    ax.set_title("Cross-lag correlation matrix — BTC daily features",
                 color=TEXT2, fontsize=11, pad=10)
    ax.tick_params(labelsize=8, colors=TEXT2)
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=BG)
    print(f"  Correlation matrix saved → {out}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default=None,
                        help="Path to Kaggle Binance CSV (daily OHLCV)")
    args = parser.parse_args()

    # auto-detect CSV
    csv_path = args.file
    if not csv_path:
        candidates = (glob.glob("BTCUSDT_1d*.csv") +
                      glob.glob("btc*.csv") +
                      glob.glob("BTC*.csv"))
        if candidates:
            csv_path = candidates[0]
            print(f"  Auto-detected: {csv_path}")
        else:
            print("\n  ERROR: No CSV found.")
            print("  Download from: https://www.kaggle.com/datasets/novandraanugrah/bitcoin-historical-datasets-2018-2024")
            print("  Then run:  python btc_conjecture_analysis.py --file BTCUSDT_1d_data_2018_to_2025.csv\n")
            sys.exit(1)

    print(f"\n  Loading {csv_path} …")
    df  = load_csv(csv_path)
    d   = build_features(df)
    print(f"  Rows: {len(d)}  |  {d.index[0].date()} → {d.index[-1].date()}")

    c1, c1_sum = analyse_c1(d)
    c2, c2_sum = analyse_c2(d)
    dow        = analyse_c3(d)
    feat       = build_correlation_matrix(d)

    plot_main(d, c1, c1_sum, c2, c2_sum, dow)
    plot_correlation_matrix(feat)
    print("\n  Done. Open btc_conjecture_charts.png and btc_correlation_matrix.png\n")


if __name__ == "__main__":
    main()