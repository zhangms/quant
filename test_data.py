"""
合成数据生成器 —— 生成模拟 A 股数据供开发和测试
===============================================
模拟 100 只股票，5 年日线，含截面因子结构
"""

import sqlite3
from pathlib import Path
from datetime import datetime, timedelta

import pandas as pd
import numpy as np

DB_PATH = Path(__file__).parent / "ashare.db"


def generate_trading_dates(start: str = "2018-01-01",
                           end: str = "2025-07-17") -> list[str]:
    """生成交易日历（周一~周五，去掉春节和国庆假期）"""
    dates = pd.bdate_range(start, end)
    # 去掉一些常见假期（简化版）
    holiday_ranges = [
        ("2020-01-24", "2020-02-02"),  # 春节
        ("2020-10-01", "2020-10-08"),  # 国庆
        ("2021-02-11", "2021-02-17"),
        ("2021-10-01", "2021-10-07"),
        ("2022-01-31", "2022-02-06"),
        ("2022-10-01", "2022-10-07"),
        ("2023-01-21", "2023-01-27"),
        ("2023-10-01", "2023-10-06"),
        ("2024-02-10", "2024-02-18"),
    ]
    for h_start, h_end in holiday_ranges:
        dates = dates[~((dates >= h_start) & (dates <= h_end))]
    return [d.strftime("%Y-%m-%d") for d in dates]


def generate_stock_data(
    n_stocks: int = 100,
    start: str = "2018-01-01",
    end: str = "2025-07-17",
    seed: int = 42,
) -> pd.DataFrame:
    """
    生成合成股票日线数据

    每只股票的价格走势由三部分叠加：
    1. 市场因子（大盘走势，所有股票共有）
    2. 行业因子（分组效应）
    3. 个股特殊波动

    因子结构：
      - 50% 的股票有高动量
      - 25% 的股票有低波动+高质量
      - 25% 的股票有低估值+高换手
    """
    rng = np.random.default_rng(seed)
    dates = generate_trading_dates(start, end)
    n_dates = len(dates)

    print(f"[test_data] 生成 {n_stocks} 只股票 × {n_dates} 个交易日")

    # ── 基础参数 ──
    # 每只股票的因子属性（真实值，用于验证回测能否发现）
    factor_profiles = {
        "high_momentum": {  # 50%
            "momentum_scale": 1.5,
            "vol_scale": 1.0,
            "turnover_base": 0.02,
            "quality": 0.12,
            "value": 0.08,
            "label": "高动量",
        },
        "low_vol_quality": {  # 25%
            "momentum_scale": 1.0,
            "vol_scale": 0.5,
            "turnover_base": 0.01,
            "quality": 0.18,
            "value": 0.06,
            "label": "低波+质量",
        },
        "value_high_turnover": {  # 25%
            "momentum_scale": 0.8,
            "vol_scale": 1.3,
            "turnover_base": 0.04,
            "quality": 0.06,
            "value": 0.12,
            "label": "价值+高换手",
        },
    }

    # 分配 profile
    assignments = (
        ["high_momentum"] * (n_stocks // 2)
        + ["low_vol_quality"] * (n_stocks // 4)
        + ["value_high_turnover"] * (n_stocks // 4)
    )
    rng.shuffle(assignments)

    # ── 市场因子（单因子市场收益）──
    # 年化 8% 波动 18%
    market_returns = rng.normal(0.08 / 242, 0.18 / np.sqrt(242), n_dates)
    market_price = np.cumprod(1 + market_returns) * 100

    records = []
    codes = [f"SYNTH{i:06d}" for i in range(n_stocks)]

    for i in range(n_stocks):
        code = codes[i]
        profile_key = assignments[i]
        p = factor_profiles[profile_key]

        # 个股 beta
        beta = rng.uniform(0.6, 1.4)

        # 个股特质收益
        specific_vol = rng.uniform(0.15, 0.35) / np.sqrt(242)
        specific_returns = rng.normal(0, specific_vol, n_dates)

        # 总收益率
        total_returns = (
            beta * market_returns
            + specific_returns
            + rng.normal(0, 0.001)  # 微调噪音
        )

        # 价格序列
        price = np.cumprod(1 + total_returns) * rng.uniform(5, 50)

        # OHLC（用 close 生成）
        daily_vol = np.abs(specific_returns) * 2 + 0.005
        opens = price * (1 + rng.normal(0, daily_vol))
        highs = np.maximum(opens, price) * (1 + np.abs(rng.normal(0, daily_vol * 0.5)))
        lows = np.minimum(opens, price) * (1 - np.abs(rng.normal(0, daily_vol * 0.5)))

        # 成交量（与价格波动和换手率相关）
        turnover_base = p["turnover_base"]
        turnovers = np.abs(
            turnover_base + rng.normal(0, turnover_base * 0.3, n_dates)
        ).clip(0.001, 0.15)
        volumes = turnovers * rng.integers(1e8, 1e10) / price
        amounts = volumes * price

        for j in range(n_dates):
            records.append({
                "code": code,
                "date": dates[j],
                "open": round(float(opens[j]), 2),
                "high": round(float(highs[j]), 2),
                "low": round(float(lows[j]), 2),
                "close": round(float(price[j]), 2),
                "volume": round(float(volumes[j]), 0),
                "amount": round(float(amounts[j]), 0),
                "turnover": round(float(turnovers[j]), 6),
                "pct_chg": round(float(total_returns[j] * 100), 2),
                "adj_factor": 1.0,
                # 因子真实值（用于验证）
                "true_momentum_20d": p["momentum_scale"],
                "true_volatility_20d": p["vol_scale"],
                "true_quality": p["quality"],
                "true_value": p["value"],
                "profile": p["label"],
            })

    return pd.DataFrame(records)


def generate_financials(df: pd.DataFrame) -> pd.DataFrame:
    """为每只股票生成季度财务数据"""
    rng = np.random.default_rng(42)
    codes = df["code"].unique()
    quarters = pd.date_range("2018-03-31", "2025-06-30", freq="QE")

    records = []
    for code in codes:
        profile = df[df["code"] == code]["profile"].iloc[0]
        base_roe = {
            "高动量": 0.10, "低波+质量": 0.18, "价值+高换手": 0.06,
        }.get(profile, 0.10)
        base_pb = {
            "高动量": 3.0, "低波+质量": 4.5, "价值+高换手": 1.5,
        }.get(profile, 3.0)

        for q in quarters:
            date_str = q.strftime("%Y-%m-%d")
            roe = base_roe + rng.normal(0, 0.03)
            pb = base_pb + rng.normal(0, 0.5)
            records.append({
                "code": code,
                "end_date": date_str,
                "ann_date": (q + timedelta(days=30)).strftime("%Y-%m-%d"),
                "roe": round(max(roe, -0.3), 4),
                "eps": round(rng.uniform(0.1, 3.0), 2),
                "revenue": round(rng.uniform(1e9, 1e11), 0),
                "net_profit": round(rng.uniform(1e8, 1e10), 0),
                "total_assets": round(rng.uniform(1e10, 1e12), 0),
                "pb": round(max(pb, 0.5), 2),
                "pe": round(rng.uniform(5, 50), 2),
                "gross_margin": round(rng.uniform(0.2, 0.8), 4),
            })
    return pd.DataFrame(records)


def init_test_db(n_stocks: int = 100):
    """初始化测试数据库"""
    print("=" * 50)
    print(f"生成合成数据: {n_stocks} 只股票")
    print("=" * 50)

    conn = sqlite3.connect(str(DB_PATH))
    from data import SCHEMA_SQL
    conn.executescript(SCHEMA_SQL)

    # 1. 日线数据
    df = generate_stock_data(n_stocks)
    df.to_sql("daily", conn, if_exists="replace", index=False)

    # 2. 股票列表
    codes = df["code"].unique()
    stocks = pd.DataFrame({
        "code": codes,
        "name": [f"SYNTH-{c[-4:]}" for c in codes],
        "list_date": ["2000-01-01"] * len(codes),
        "delist_date": [""] * len(codes),
        "is_st": [0] * len(codes),
        "industry": ["合成"] * len(codes),
    })
    stocks.to_sql("stocks", conn, if_exists="replace", index=False)

    # 3. 财务数据
    fin = generate_financials(df)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS financials (
            code TEXT NOT NULL, end_date TEXT NOT NULL,
            ann_date TEXT, roe REAL, eps REAL,
            revenue REAL, net_profit REAL,
            total_assets REAL, pb REAL, pe REAL,
            gross_margin REAL,
            PRIMARY KEY (code, end_date)
        );
    """)
    fin.to_sql("financials", conn, if_exists="replace", index=False)

    conn.commit()
    conn.close()

    n_daily = len(df)
    n_fin = len(fin)
    print(f"[ok] daily: {n_daily:,} 行")
    print(f"[ok] financials: {n_fin:,} 行")
    print(f"[ok] stocks: {len(codes)} 只")
    print(f"[ok] 交易日: {df['date'].nunique()}")


if __name__ == "__main__":
    init_test_db(100)
    print("\n数据库已就绪，运行: python run.py backtest")
