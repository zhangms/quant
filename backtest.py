"""
回测引擎：
- 分组回测（5 组 + 多空对冲）
- IC / IR 分析
- 组合模拟（含 A 股交易规则）
"""

import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np

from loader import (
    get_monthly_rebalance_dates, get_next_trading_date,
    get_trading_dates, load_factor_panel, get_returns, load_universe
)

DB_PATH = Path(__file__).parent / "ashare.db"


# ── 分组回测 ────────────────────────────────────────────────────────────

def group_backtest(factor_name: str, start: str, end: str,
                   n_groups: int = 5,
                   holding_days: int = 20,
                   rebalance_freq: str = "monthly") -> pd.DataFrame:
    """
    分组回测主函数
    返回：DataFrame index=[调仓日], columns=[G1收益...G5收益, LongShort, LongMinusShort]
    """
    rebal_dates = get_monthly_rebalance_dates(start, end)
    results = []

    for i, rebal_date in enumerate(rebal_dates):
        if i % 10 == 0:
            print(f"[backtest] 分组回测: {i}/{len(rebal_dates)} ({rebal_date})")

        # 取因子截面
        factor_panel = load_factor_panel(rebal_date, [factor_name])
        if factor_panel.empty:
            continue

        # 取股票池
        universe = load_universe(rebal_date)
        factor_panel = factor_panel[factor_panel.index.isin(universe)]

        if len(factor_panel) < n_groups * 2:
            continue

        # 分组
        factor_panel["group"] = pd.qcut(
            factor_panel[factor_name].rank(method="first"),
            q=n_groups, labels=range(1, n_groups + 1)
        )

        # 获取持有期收益
        returns = get_returns(rebal_date, holding_days)
        if returns.empty:
            continue

        # 对齐
        combined = factor_panel.join(returns, how="inner")
        if combined.empty:
            continue

        # 各组收益
        row = {"date": rebal_date}
        for g in range(1, n_groups + 1):
            g_ret = combined.loc[combined["group"] == g, "ret"].mean()
            row[f"G{g}"] = g_ret

        # 多空收益
        g1 = combined.loc[combined["group"] == 1, "ret"].mean()
        g5 = combined.loc[combined["group"] == n_groups, "ret"].mean()
        row["LongShort"] = g5 - g1  # 因子值越大越好？

        # 实际多空方向由因子正负决定，这里取绝对值作为信号强度
        # 默认：G5（高因子值）做多，G1（低因子值）做空
        # 如果因子是逆序的（如换手率已取负），结果自动反转
        results.append(row)

    if not results:
        return pd.DataFrame()

    result_df = pd.DataFrame(results)
    return result_df


def group_backtest_both_directions(factor_name: str, start: str, end: str,
                                   n_groups: int = 5,
                                   holding_days: int = 20) -> dict:
    """
    自动判断因子方向：比较 G5-G1 和 G1-G5，取历史均值正的方向
    返回 {'df': 回测DataFrame, 'direction': '正向'/'反向', 'ir': IR值}
    """
    df = group_backtest(factor_name, start, end, n_groups, holding_days)
    if df.empty:
        return {"df": df, "direction": "未知", "ir": 0}

    long_short_series = df["LongShort"]
    avg = long_short_series.mean()
    ir = long_short_series.mean() / long_short_series.std() if long_short_series.std() > 0 else 0

    # 如果均值 > 0，表示 G5（因子值大的一组）跑赢 G1
    # 即因子值越大越好（正向因子）
    direction = "正向" if avg > 0 else "反向"

    if direction == "反向":
        df["LongShort"] = -df["LongShort"]
        df["LongShortLabel"] = "G1-G5 (反向)"

    return {"df": df, "direction": direction, "ir": ir}


# ── IC / IR 分析 ──────────────────────────────────────────────────────

def ic_analysis(factor_name: str, start: str, end: str,
                holding_days: int = 20) -> pd.DataFrame:
    """
    Rank IC 分析：每月因子 vs 下期收益的 Spearman 秩相关
    返回：DataFrame index=[日期], columns=[rank_ic, p_value]
    """
    rebal_dates = get_monthly_rebalance_dates(start, end)
    results = []

    for rebal_date in rebal_dates:
        # 因子
        fp = load_factor_panel(rebal_date, [factor_name])
        if fp.empty:
            continue

        # 股票池
        universe = load_universe(rebal_date)
        fp = fp[fp.index.isin(universe)]

        # 收益
        returns = get_returns(rebal_date, holding_days)
        if returns.empty:
            continue

        combined = fp.join(returns, how="inner")
        if len(combined) < 20:
            continue

        # Rank IC (Spearman)
        ic = combined[factor_name].corr(combined["ret"], method="spearman")
        results.append({"date": rebal_date, "rank_ic": ic})

    if not results:
        return pd.DataFrame()
    return pd.DataFrame(results)


def ic_summary(ic_df: pd.DataFrame) -> dict:
    """IC 汇总统计"""
    if ic_df.empty:
        return {}
    ic = ic_df["rank_ic"]
    return {
        "mean_ic": ic.mean(),
        "std_ic": ic.std(),
        "ir": ic.mean() / ic.std() if ic.std() > 0 else 0,
        "ic_>0_pct": (ic > 0).mean() * 100,
        "ic_>0_count": (ic > 0).sum(),
        "total_periods": len(ic),
    }


# ── 组合模拟 ────────────────────────────────────────────────────────────

def simulate_portfolio(factor_name: str, start: str, end: str,
                       top_pct: float = 0.2,
                       holding_days: int = 20,
                       cost_rate: float = 0.0013) -> pd.Series:
    """
    模拟 Top 20% 组合的净值曲线（含 A 股交易成本）
    cost_rate: 双边成本 0.13%（佣金 0.025% + 印花税 0.1% + 滑点 0.005%）

    返回：Series index=[调仓日], values=[累计净值]
    """
    rebal_dates = get_monthly_rebalance_dates(start, end)
    nav = 1.0
    navs = [{"date": rebal_dates[0], "nav": 1.0}]
    prev_holdings = set()

    for i, rebal_date in enumerate(rebal_dates):
        if i % 10 == 0:
            print(f"[portfolio] {i}/{len(rebal_dates)} ({rebal_date})")

        # 因子
        fp = load_factor_panel(rebal_date, [factor_name])
        if fp.empty:
            navs.append({"date": rebal_date, "nav": nav})
            continue

        universe = load_universe(rebal_date)
        fp = fp[fp.index.isin(universe)]
        fp = fp.dropna()

        # 取 top_pct
        n_hold = max(1, int(len(fp) * top_pct))
        top_codes = fp.nlargest(n_hold, factor_name).index.tolist()

        # 获取持有期收益
        returns = get_returns(rebal_date, holding_days)
        if returns.empty:
            navs.append({"date": rebal_date, "nav": nav})
            continue

        # 当前持有收益
        port_ret = returns.reindex(top_codes).mean()

        # 换手率
        current_set = set(top_codes)
        turnover = len(current_set - prev_holdings) + len(prev_holdings - current_set)
        turnover_rate = turnover / max(len(current_set), 1)

        # 扣除交易成本
        net_ret = port_ret - cost_rate * turnover_rate
        nav *= (1 + net_ret)
        navs.append({"date": rebal_date, "nav": nav})

        prev_holdings = current_set

    return pd.DataFrame(navs)


def performance_report(nav_df: pd.DataFrame) -> dict:
    """组合绩效报告"""
    if nav_df.empty or len(nav_df) < 2:
        return {}

    nav = nav_df["nav"].values
    rets = pd.Series(np.diff(nav) / nav[:-1])

    total_ret = nav[-1] / nav[0] - 1
    years = (pd.Timestamp(nav_df["date"].iloc[-1]) -
             pd.Timestamp(nav_df["date"].iloc[0])).days / 365.25
    ann_ret = (1 + total_ret) ** (1 / years) - 1 if years > 0 else 0
    volatility = rets.std() * np.sqrt(12 / (len(rets) / max(len(rets), 1)))  # 年化
    sharpe = ann_ret / volatility if volatility > 0 else 0
    max_dd = _max_drawdown(nav)
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else 0

    return {
        "total_return": f"{total_ret*100:.2f}%",
        "annual_return": f"{ann_ret*100:.2f}%",
        "annual_volatility": f"{volatility*100:.2f}%",
        "sharpe_ratio": f"{sharpe:.2f}",
        "max_drawdown": f"{max_dd*100:.2f}%",
        "calmar_ratio": f"{calmar:.2f}",
        "years": f"{years:.1f}",
    }


def _max_drawdown(nav: np.ndarray) -> float:
    peak = np.maximum.accumulate(nav)
    dd = (nav - peak) / peak
    return dd.min()


# ── 一键分析 ────────────────────────────────────────────────────────────

def full_analysis(factor_name: str, start: str, end: str):
    """
    对一个因子跑完整分析流程
    """
    print(f"\n{'='*60}")
    print(f"因子: {factor_name}")
    print(f"区间: {start} ~ {end}")
    print(f"{'='*60}\n")

    # 1. IC
    print("▶ IC 分析...")
    ic_df = ic_analysis(factor_name, start, end)
    if ic_df.empty:
        print("  [跳过] 数据不足")
        return
    summary = ic_summary(ic_df)
    print(f"  Mean IC: {summary['mean_ic']:.4f}")
    print(f"  Std IC:  {summary['std_ic']:.4f}")
    print(f"  IR:      {summary['ir']:.3f}")
    print(f"  IC>0%:   {summary['ic_>0_pct']:.1f}% ({summary['ic_>0_count']}/{summary['total_periods']})")

    # 2. 分组回测
    print("\n▶ 分组回测...")
    gb = group_backtest_both_directions(factor_name, start, end)
    df = gb["df"]
    if not df.empty:
        print(f"  方向: {gb['direction']} (IR={gb['ir']:.3f})")
        g_cols = [c for c in df.columns if c.startswith("G")]
        for c in g_cols:
            avg = df[c].mean()
            print(f"  {c}: 平均 {avg*100:.2f}%")
        ls_avg = df["LongShort"].mean()
        print(f"  Long-Short: 平均 {ls_avg*100:.2f}%")

    # 3. 组合模拟
    print("\n▶ Top 20% 组合模拟...")
    nav_df = simulate_portfolio(factor_name, start, end)
    perf = performance_report(nav_df)
    if perf:
        for k, v in perf.items():
            print(f"  {k}: {v}")

    # 4. 保存结果
    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    clean_name = factor_name.replace("/", "_")

    if not ic_df.empty:
        ic_df.to_csv(out_dir / f"{clean_name}_ic.csv", index=False)
    if not df.empty:
        df.to_csv(out_dir / f"{clean_name}_groups.csv", index=False)
    if not nav_df.empty:
        nav_df.to_csv(out_dir / f"{clean_name}_nav.csv", index=False)

    print(f"\n  结果已保存到 results/{clean_name}_*.csv")
    return {"ic": summary, "groups": gb, "nav": nav_df, "perf": perf}


if __name__ == "__main__":
    full_analysis("momentum_20d", "2023-01-01", "2024-12-31")
