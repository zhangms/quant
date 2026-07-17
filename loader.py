"""
数据加载与清洗 —— 从 SQLite 读取并做截面切片
============================================
- 从 SQLite 读出日线 + 财务
- 去 ST、去次新、去停牌
- 输出标准 DataFrame：index=[code], columns=[factors...]
"""

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import numpy as np

DB_PATH = Path(__file__).parent / "ashare.db"


def get_conn() -> sqlite3.Connection:
    return sqlite3.connect(str(DB_PATH))


def load_universe(date: str, min_list_days: int = 365) -> list[str]:
    """
    获取 date 时刻的可交易股票池：
    - 已上市 >= min_list_days 天
    - 非 ST/*ST/退市
    - 当日有交易（未停牌）
    """
    conn = get_conn()
    # 所有股票及其上市日
    stocks = pd.read_sql("SELECT code, list_date FROM stocks", conn)

    # 日线中当日有数据的
    daily = pd.read_sql(
        f"SELECT DISTINCT code FROM daily WHERE date = '{date}'", conn
    )
    conn.close()

    # 过滤上市天数
    cutoff = pd.Timestamp(date) - timedelta(days=min_list_days)
    stocks["list_date"] = pd.to_datetime(stocks["list_date"], errors="coerce")
    eligible = stocks[stocks["list_date"] <= cutoff]["code"].tolist()

    # 取交集
    universe = set(eligible) & set(daily["code"].tolist())

    # 加载当日所有股票名称，剔除 ST
    st_codes = _get_st_codes(date)
    universe -= st_codes

    return sorted(universe)


def _get_st_codes(date: str) -> set[str]:
    """通过股票名称判断 ST：从 stocks 表拿名称，结合 st_status 表"""
    conn = get_conn()
    try:
        # 优先 st_status 表
        st = pd.read_sql(
            f"SELECT code FROM st_status WHERE date = '{date}' AND is_st = 1",
            conn
        )
        st_codes = set(st["code"].tolist())
    except Exception:
        st_codes = set()

    # 补充：通过名称判断（名称在 stocks 中是固定的，但 ST 状态动态）
    stocks = pd.read_sql("SELECT code, name FROM stocks", conn)
    conn.close()
    for _, row in stocks.iterrows():
        name = str(row.get("name", ""))
        if any(x in name for x in ["ST", "*ST", "退"]):
            st_codes.add(row["code"])
    return st_codes


def load_daily_panel(date: str) -> pd.DataFrame:
    """
    读取 date 日截面所有股票行情
    返回：index=[code], columns=[open, high, low, close, volume, amount, adj_factor]
    """
    conn = get_conn()
    df = pd.read_sql(
        f"SELECT * FROM daily WHERE date = '{date}'", conn,
        index_col="code"
    )
    conn.close()
    return df


def load_history(code: str, start: str, end: str) -> pd.DataFrame:
    """单只股票的历史日线"""
    conn = get_conn()
    df = pd.read_sql(
        f"SELECT * FROM daily WHERE code = '{code}' AND date BETWEEN '{start}' AND '{end}' ORDER BY date",
        conn, index_col="date"
    )
    conn.close()
    return df


def load_financials(code: str) -> pd.DataFrame:
    """单只股票的历史财务"""
    conn = get_conn()
    df = pd.read_sql(
        f"SELECT * FROM financials WHERE code = '{code}' ORDER BY end_date",
        conn
    )
    conn.close()
    return df


def load_factor_panel(date: str, factors: list[str] = None) -> pd.DataFrame:
    """
    从 factors 表读出 date 截面的所有因子值
    返回：index=[code], columns=[factor_name...]
    """
    conn = get_conn()
    query = f"SELECT code, factor_name, value FROM factors WHERE date = '{date}'"
    if factors:
        fmt = ",".join(f"'{f}'" for f in factors)
        query += f" AND factor_name IN ({fmt})"
    raw = pd.read_sql(query, conn)
    conn.close()

    if raw.empty:
        return pd.DataFrame()

    pivot = raw.pivot_table(
        index="code", columns="factor_name", values="value", aggfunc="first"
    )
    pivot.columns.name = None
    return pivot


def get_trading_dates(start: str, end: str) -> list[str]:
    """获取交易日列表（从 daily 表提取）"""
    conn = get_conn()
    dates = pd.read_sql(
        f"SELECT DISTINCT date FROM daily WHERE date BETWEEN '{start}' AND '{end}' ORDER BY date",
        conn
    )
    conn.close()
    return dates["date"].tolist()


def get_monthly_rebalance_dates(start: str, end: str) -> list[str]:
    """每月最后一个交易日作为调仓日"""
    dates = get_trading_dates(start, end)
    df = pd.DataFrame({"date": pd.to_datetime(dates)})
    df["ym"] = df["date"].dt.strftime("%Y-%m")
    rebal = df.groupby("ym").last()["date"].dt.strftime("%Y-%m-%d").tolist()
    return rebal


def get_next_trading_date(date: str) -> str:
    """下一交易日"""
    conn = get_conn()
    row = conn.execute(
        f"SELECT DISTINCT date FROM daily WHERE date > '{date}' ORDER BY date LIMIT 1"
    ).fetchone()
    conn.close()
    return row[0] if row else date


def get_returns(date: str, holding_days: int = 20) -> pd.Series:
    """
    计算 date 买入、持有 holding_days 个交易日的收益率
    返回 Series: index=[code], values=ret
    用后复权价格计算
    """
    next_date = get_next_trading_date(date)
    conn = get_conn()

    # 查找 holding_days 个交易日后的日期
    rows = conn.execute(
        f"SELECT DISTINCT date FROM daily WHERE date >= '{next_date}' ORDER BY date LIMIT {holding_days}"
    ).fetchall()
    if len(rows) < holding_days:
        conn.close()
        return pd.Series(dtype=float)
    end_date = rows[-1][0]

    # 起始价格
    start_df = pd.read_sql(
        f"SELECT code, close * adj_factor AS price FROM daily WHERE date = '{next_date}'",
        conn
    )
    # 结束价格
    end_df = pd.read_sql(
        f"SELECT code, close * adj_factor AS price FROM daily WHERE date = '{end_date}'",
        conn
    )
    conn.close()

    if start_df.empty or end_df.empty:
        return pd.Series(dtype=float)

    merged = start_df.merge(end_df, on="code", suffixes=("_start", "_end"))
    merged["ret"] = merged["price_end"] / merged["price_start"] - 1
    merged.set_index("code", inplace=True)
    return merged["ret"]


if __name__ == "__main__":
    # 测试
    print(get_trading_dates("2024-01-01", "2024-01-10")[:5])
