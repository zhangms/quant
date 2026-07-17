"""
集成测试：下载少量股票日线 → 计算因子 → 回测
用 8 只蓝筹股快速验证流程
"""
import os
import sys
import time
import sqlite3
from pathlib import Path

import pandas as pd
import numpy as np
import akshare as ak

sys.path.insert(0, str(Path(__file__).parent))
from data import DB_PATH, SCHEMA_SQL, download_daily
from loader import get_conn, get_trading_dates
from factors import FactorEngine, save_factors
from backtest import full_analysis

# 使用系统代理（环境变量已设）
# 8 只覆盖沪深主板/中小板/创业板
TEST_CODES = [
    "000001", "000002", "000333", "000568",   # 平安 万科 美的 泸州
    "600519", "600036", "601318", "600887",   # 茅台 招行 中国平安 伊利
]


def init_test_db():
    """下载 8 只股票日线"""
    print("=" * 50)
    print("初始化测试数据库 (8 只蓝筹股)")
    print("=" * 50)

    conn = sqlite3.connect(str(DB_PATH))
    conn.executescript(SCHEMA_SQL)
    conn.close()
    print(f"[ok] 数据库: {DB_PATH}")

    df = pd.DataFrame({"code": TEST_CODES, "name": [""]*len(TEST_CODES),
                        "list_date": ["2000-01-01"]*len(TEST_CODES)})
    conn = get_conn()
    df.to_sql("stocks", conn, if_exists="replace", index=False)
    conn.close()

    for i, code in enumerate(TEST_CODES):
        for attempt in range(3):
            try:
                print(f"  [{i+1}/{len(TEST_CODES)}] {code}...", end=" ", flush=True)
                df = download_daily(code, "2018-01-01")
                conn = get_conn()
                df.to_sql("daily", conn, if_exists="append", index=False)
                conn.commit()
                conn.close()
                print(f"{len(df)} 行")
                break
            except Exception as e:
                print(f"重试 {attempt+1}: {e}")
                time.sleep(3)
        time.sleep(1.5)  # 拉长间隔避免被限

    conn = get_conn()
    n = conn.execute("SELECT COUNT(*) FROM daily").fetchone()[0]
    d = conn.execute("SELECT COUNT(DISTINCT date) FROM daily").fetchone()[0]
    c = conn.execute("SELECT COUNT(DISTINCT code) FROM daily").fetchone()[0]
    conn.close()
    print(f"\n[ok] daily: {n} 行, {d} 个交易日, {c} 只股票")


def test_factors():
    """因子计算 + 标准化"""
    print("\n" + "=" * 50)
    print("因子计算")
    print("=" * 50)

    dates = get_trading_dates("2023-06-01", "2024-06-01")
    if not dates:
        print("[跳过] 无数据")
        return

    test_dates = dates[::30][:4]
    for dt in test_dates:
        print(f"\n▶ {dt}")
        engine = FactorEngine(dt)
        # 只算有数据支持的因子
        names = ["momentum_20d", "volatility_20d", "turnover_avg_20d"]
        try:
            df = engine.compute_all(names)
            print(f"  因子: {len(df.columns)}, 股票: {len(df)}")
            for col in df.columns:
                print(f"    {col}: {df[col].notna().sum()} 只, "
                      f"均值={df[col].mean():.4f}, 标准差={df[col].std():.4f}")

            df_norm = engine.normalize(df)
            save_factors(dt, df_norm)

            composite = engine.composite(df_norm)
            print(f"  综合打分 Top3: {composite.nlargest(3).to_dict()}")
        except Exception as e:
            print(f"  [跳过] {e}")


def test_backtest():
    """对一个因子跑完整回测"""
    print("\n" + "=" * 50)
    print("回测验证 (momentum_20d)")
    print("=" * 50)

    dates = get_trading_dates("2023-01-01", "2024-12-31")
    print(f"交易日: {len(dates)}")

    try:
        result = full_analysis("momentum_20d", "2023-06-01", "2024-12-31")
        if result:
            print("\n✅ 回测完成")
    except Exception as e:
        print(f"[ERROR] {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    t0 = time.time()

    # 先清理旧的
    if DB_PATH.exists():
        DB_PATH.unlink()

    init_test_db()
    test_factors()
    test_backtest()

    elapsed = time.time() - t0
    print(f"\n总耗时: {elapsed:.0f}s")
