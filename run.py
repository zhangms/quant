"""
一键运行：数据下载 → 因子计算 → 回测
=====================================
首次运行：python run.py init
日常更新：python run.py update
跑回测：  python run.py backtest
"""

import sys
import time
from pathlib import Path

import akshare as ak
import pandas as pd
import numpy as np
import sqlite3

# 先装 baostock（用来查上市日期）
try:
    import baostock as bs
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "baostock", "-q"])
    import baostock as bs

from data import (
    DB_PATH, SCHEMA_SQL,
    download_daily, download_all_daily,
    download_stock_list,
)
from loader import get_conn, load_universe, get_trading_dates, get_monthly_rebalance_dates
from factors import FactorEngine, save_factors
from backtest import full_analysis


# ── 数据下载 ────────────────────────────────────────────────────────────

def cmd_init():
    """首次初始化：建库 + 下载全 A 股票 + 全部日线 + 财务"""
    print("=" * 50)
    print("初始化量化数据库")
    print("=" * 50)

    # 1. 建表
    conn = sqlite3.connect(str(DB_PATH))
    conn.executescript(SCHEMA_SQL)
    conn.close()
    print(f"[ok] 数据库: {DB_PATH}")

    # 2. 下载股票列表
    print("\n▶ 下载全 A 股票列表...")
    df = download_stock_list()
    conn = get_conn()
    df[["code", "name", "list_date"]].to_sql(
        "stocks", conn, if_exists="replace", index=False
    )
    conn.close()
    print(f"[ok] 股票列表: {len(df)} 只")

    # 3. 全部日线
    print(f"\n▶ 下载全 A 日线 (2015-01-01 ~ 至今)...")
    print("  这将花费 10-30 分钟...")
    codes = df["code"].tolist()
    step = 100
    for i in range(0, len(codes), step):
        batch = codes[i:i + step]
        print(f"  batch {i//step + 1}/{(len(codes)-1)//step + 1}: {batch[0]}...")
        download_all_daily(batch, start="2015-01-01", batch_wait=0.15)
    print("[ok] 日线下载完成")

    # 4. 基础财务（只拉最新几期，约 1 秒/只，挑一些代表性股票先）
    print("\n▶ 下载基础财务（沪深300成分股 + 部分小票）...")
    # 优先大市值股票
    fin_codes = codes[:500]
    conn = get_conn()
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
    for i, code in enumerate(fin_codes):
        if i % 50 == 0:
            print(f"  financials: {i}/{len(fin_codes)}")
        try:
            # 用 akshare 股票财务指标
            df = ak.stock_financial_abstract(symbol=code)
            if df.empty:
                continue
            # 列映射（不同版本 ak 列名可能不同，适配一下）
            col_map = {}
            for c in df.columns:
                if "代码" in c: col_map[c] = "code"
                elif "报告期" in c: col_map[c] = "end_date"
                elif "营业" in c: col_map[c] = "revenue"
                elif "净利" in c: col_map[c] = "net_profit"
                elif "净资产收益率" in c or "净资产" in c: col_map[c] = "roe"
                elif "每股收益" in c: col_map[c] = "eps"
                elif "毛利率" in c: col_map[c] = "gross_margin"
                elif "总资产" in c: col_map[c] = "total_assets"
            if "code" not in col_map:
                # 尝试用 stock_financial_abstract 的另一种字段
                continue
            df.rename(columns=col_map, inplace=True)
            df["code"] = code
            df["end_date"] = pd.to_datetime(df["end_date"]).dt.strftime("%Y-%m-%d")
            # 只保留有映射的列
            keep = [v for v in col_map.values() if v in df.columns]
            df[keep].to_sql("financials", conn, if_exists="append", index=False)
            conn.commit()
        except Exception as e:
            pass
        time.sleep(0.1)
    conn.close()
    print("[ok] 财务数据下载完成")

    # 5. 用日线数据标记 ST 状态（股票名称包含 ST）
    print("\n▶ 标记 ST 股票...")
    conn = get_conn()
    # 从日线中找 ST 标记：未来可以从 daily 表的 name 判断
    conn.execute("""
        CREATE TABLE IF NOT EXISTS st_status (
            code TEXT NOT NULL, date TEXT NOT NULL,
            is_st INTEGER NOT NULL,
            PRIMARY KEY (code, date)
        )
    """)
    # 用 stock_zh_a_st_em 接口拉取实时 ST 列表
    try:
        st_df = ak.stock_zh_a_st_em()
        st_codes = set(st_df["代码"].tolist())
        dates = get_trading_dates("2015-01-01", "2025-07-17")
        for d in dates[::22]:  # 每个月标记一次
            for code in st_codes:
                conn.execute(
                    "INSERT OR IGNORE INTO st_status VALUES (?,?,1)",
                    (code, d)
                )
            conn.commit()
    except Exception as e:
        print(f"  ST 标记跳过: {e}")
    conn.close()
    print("[ok] ST 标记完成")

    print("\n✅ 初始化完成！现在可以运行: python run.py backtest")


def cmd_update():
    """增量更新数据"""
    from data import update_daily_batch
    update_daily_batch()
    print("[ok] 更新完成")


def cmd_backtest():
    """跑全因子回测"""
    start = "2020-01-01"
    end = "2025-07-17"

    print("=" * 50)
    print(f"全因子回测: {start} ~ {end}")
    print("=" * 50)

    from factors import FACTOR_REGISTRY

    results = []
    for name in FACTOR_REGISTRY:
        print(f"\n{'#'*50}")
        print(f"# 因子: {name}")
        print(f"{'#'*50}")
        try:
            result = full_analysis(name, start, end)
            if result and result.get("ic"):
                ic = result["ic"]
                perf = result.get("perf", {})
                results.append({
                    "factor": name,
                    "mean_ic": ic.get("mean_ic", 0),
                    "ir": ic.get("ir", 0),
                    "ic_pct": ic.get("ic_>0_pct", 0),
                    "ann_ret": perf.get("annual_return", ""),
                    "sharpe": perf.get("sharpe_ratio", ""),
                    "max_dd": perf.get("max_drawdown", ""),
                })
        except Exception as e:
            print(f"  [ERROR] {name}: {e}")
            import traceback
            traceback.print_exc()

    # 汇总
    if results:
        summary = pd.DataFrame(results)
        summary = summary.sort_values("ir", ascending=False)
        print("\n\n" + "=" * 60)
        print("因子排名（按 IR 降序）")
        print("=" * 60)
        print(summary.to_string(index=False))
        summary.to_csv(Path(__file__).parent / "results" / "factor_ranking.csv", index=False)
        print("\n结果已保存到 results/factor_ranking.csv")


def cmd_quicktest():
    """快速测试：只跑一个因子，验证流程通了"""
    print("快速测试 momentum_20d...")
    start = "2023-01-01"
    end = "2024-12-31"

    # 1. 计算因子
    engine = FactorEngine("2023-06-30")
    df = engine.compute_all(["momentum_20d", "volatility_20d", "turnover_avg_20d"])
    df_norm = engine.normalize(df)
    print("因子截面（前 10 行）:")
    print(df_norm.head(10))

    composite = engine.composite(df_norm)
    print(f"\n综合打分（前 10）:")
    print(composite.sort_values(ascending=False).head(10))

    # 2. 保存
    save_factors("2023-06-30", df_norm)

    # 3. 回测
    full_analysis("momentum_20d", start, end)


def cmd_check_data():
    """检查数据完整性"""
    conn = get_conn()
    info = {}
    info["stocks"] = conn.execute("SELECT COUNT(*) FROM stocks").fetchone()[0]
    info["daily_rows"] = conn.execute("SELECT COUNT(*) FROM daily").fetchone()[0]
    info["daily_dates"] = conn.execute("SELECT COUNT(DISTINCT date) FROM daily").fetchone()[0]
    info["daily_codes"] = conn.execute("SELECT COUNT(DISTINCT code) FROM daily").fetchone()[0]
    try:
        info["fin_rows"] = conn.execute("SELECT COUNT(*) FROM financials").fetchone()[0]
        info["fin_codes"] = conn.execute("SELECT COUNT(DISTINCT code) FROM financials").fetchone()[0]
    except Exception:
        info["fin_rows"] = 0
    try:
        info["factor_rows"] = conn.execute("SELECT COUNT(*) FROM factors").fetchone()[0]
    except Exception:
        info["factor_rows"] = 0
    conn.close()

    print("数据完整性检查:")
    for k, v in info.items():
        print(f"  {k}: {v:,}")


if __name__ == "__main__":
    cmds = {
        "init": cmd_init,
        "update": cmd_update,
        "backtest": cmd_backtest,
        "quicktest": cmd_quicktest,
        "check": cmd_check_data,
    }

    if len(sys.argv) < 2:
        print("用法: python run.py [init|update|backtest|quicktest|check]")
        print()
        print("  init      首次运行 - 下载数据 + 建库（10-30 分钟）")
        print("  update    增量更新最新数据")
        print("  backtest  全因子回测分析")
        print("  quicktest 快速验证流程（取少量数据测试）")
        print("  check     检查数据完整性")
        sys.exit(1)

    cmd = sys.argv[1]
    if cmd in cmds:
        cmds[cmd]()
    else:
        print(f"未知命令: {cmd}")
        sys.exit(1)
