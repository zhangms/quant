"""
数据层：AkShare → SQLite
========================
全 A 股票日线 + 复权因子 + 基础财务 + ST 状态
"""

import sqlite3
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import akshare as ak
import pandas as pd
import numpy as np

DB_PATH = Path(__file__).parent / "ashare.db"

# ── Schema ──────────────────────────────────────────────────────────────

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS stocks (
    code       TEXT PRIMARY KEY,
    name       TEXT,
    list_date  TEXT,
    delist_date TEXT,
    is_st      INTEGER DEFAULT 0,
    industry   TEXT
);

CREATE TABLE IF NOT EXISTS daily (
    code   TEXT NOT NULL,
    date   TEXT NOT NULL,
    open   REAL,
    high   REAL,
    close  REAL,
    volume REAL,
    amount REAL,
    turnover REAL,
    pct_chg REAL,
    adj_factor REAL DEFAULT 1.0,
    PRIMARY KEY (code, date)
);

CREATE TABLE IF NOT EXISTS st_status (
    code    TEXT NOT NULL,
    date    TEXT NOT NULL,
    is_st   INTEGER NOT NULL,
    PRIMARY KEY (code, date)
);

CREATE INDEX IF NOT EXISTS idx_daily_date ON daily(date);
CREATE INDEX IF NOT EXISTS idx_daily_code ON daily(code);
"""


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.executescript(SCHEMA_SQL)
    return conn


# ── Stock list ──────────────────────────────────────────────────────────

def download_stock_list(min_date: str = "2015-01-01") -> pd.DataFrame:
    """从 AkShare 拉取全 A 股票列表，过滤上市足够久的股票"""
    df = ak.stock_info_a_code_name()
    df.columns = ["code", "name"]

    # 补齐上市日期（AkShare没有直接接口，用 Baostock）
    import baostock as bs
    bs.login()
    # baostock 用 sh / sz 前缀
    codes_sz = [c for c in df["code"] if not c.startswith("8")]
    sh_list = []
    sz_list = []
    for c in codes_sz:
        bs_code = f"sh.{c}" if c.startswith("6") else f"sz.{c}"
        rs = bs.query_stock_basic(bs_code)
        while rs.next():
            row = rs.get_row_data()
            sh_list.append({"code": c, "list_date": row[3]})
    bs.logout()
    if sh_list:
        list_df = pd.DataFrame(sh_list)
        df = df.merge(list_df, on="code", how="left")

    df["list_date"] = pd.to_datetime(df["list_date"], errors="coerce")

    # 过滤：上市满 1 年（剔除次新股）
    cutoff = pd.Timestamp(min_date) - pd.DateOffset(years=1)
    df = df[df["list_date"] <= cutoff].copy()

    print(f"[data] 有效股票: {len(df)} 只")
    return df


# ── ST 状态 ─────────────────────────────────────────────────────────────

def download_st_status() -> pd.DataFrame:
    """拉取 ST/*ST 状态的每日快照"""
    try:
        df = ak.stock_zt_pool_strong(context_type="1")  # 板块统计
    except Exception:
        return pd.DataFrame()
    # 这个接口不稳定，后面从日线数据也能判断 ST（股票名包含 ST）
    return df


def _is_st_name(name: str) -> bool:
    return any(x in name for x in ["ST", "*ST", "退"])


# ── Daily data ─────────────────────────────────────────────────────────

def download_daily(code: str, start: str = "2015-01-01",
                   end: Optional[str] = None,
                   max_retries: int = 3) -> pd.DataFrame:
    """单只股票的日线 + 复权因子，带重试"""
    end = end or datetime.now().strftime("%Y%m%d")

    for attempt in range(max_retries):
        try:
            df = ak.stock_zh_a_hist(
                symbol=code.replace(".", ""),
                period="daily",
                start_date=start.replace("-", ""),
                end_date=end.replace("-", ""),
                adjust="",
            )
            break
        except Exception as e:
            if attempt < max_retries - 1:
                import time as _t
                _t.sleep(2 * (attempt + 1))
                continue
            raise

    col_map = {
        "日期": "date", "开盘": "open", "收盘": "close",
        "最高": "high", "最低": "low", "成交量": "volume",
        "成交额": "amount", "换手率": "turnover", "涨跌幅": "pct_chg",
    }
    df.rename(columns=col_map, inplace=True)
    df["code"] = code
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")

    first_close = df["close"].iloc[0]
    df["adj_factor"] = df["close"] / first_close if first_close else 1.0

    cols = ["code", "date", "open", "high", "low", "close",
            "volume", "amount", "turnover", "pct_chg", "adj_factor"]
    return df[cols]


def download_all_daily(codes: list[str], start: str = "2015-01-01",
                       batch_wait: float = 0.3):
    """批量下载，写入 SQLite"""
    conn = _conn()
    total = len(codes)
    for i, code in enumerate(codes):
        if i % 50 == 0:
            print(f"[data] daily: {i}/{total}")
        try:
            df = download_daily(code, start)
            if df.empty:
                continue
            df.to_sql("daily", conn, if_exists="append", index=False)
            conn.commit()
        except Exception as e:
            print(f"[data] 跳过 {code}: {e}")
        time.sleep(batch_wait)
    conn.close()
    print(f"[data] daily 下载完成, 共 {total} 只")


# ── 基础财务 ────────────────────────────────────────────────────────────

FIN_SCHEMA = """
CREATE TABLE IF NOT EXISTS financials (
    code       TEXT NOT NULL,
    end_date   TEXT NOT NULL,   -- 财报截止日
    ann_date   TEXT,            -- 公告日
    roe        REAL,
    eps        REAL,
    revenue    REAL,
    net_profit REAL,
    total_assets REAL,
    pb         REAL,
    pe         REAL,
    gross_margin REAL,
    PRIMARY KEY (code, end_date)
);
"""


def download_financials(code: str) -> pd.DataFrame:
    """单只股票的季度财务摘要"""
    try:
        df = ak.stock_financial_abstract(symbol=code)
        if df.empty:
            return df
        col_map = {
            "股票代码": "code", "报告期": "end_date",
            "营业收入": "revenue", "净利润": "net_profit",
            "每股净资产": "bps", "每股收益": "eps",
            "净资产收益率": "roe", "毛利率": "gross_margin",
            "总资产": "total_assets",
        }
        df.rename(columns=col_map, inplace=True)
        df["code"] = code
        df["end_date"] = pd.to_datetime(df["end_date"]).dt.strftime("%Y-%m-%d")
        return df[list(col_map.values())]
    except Exception:
        return pd.DataFrame()


# ── 统一入口 ────────────────────────────────────────────────────────────

def init_db():
    """初始化数据库 + 下载全 A 股票列表"""
    conn = _conn()
    conn.execute("CREATE TABLE IF NOT EXISTS stocks (code TEXT PRIMARY KEY, name TEXT, list_date TEXT)")
    conn.close()


def update_daily_batch():
    """增量更新：只拉最近 N 天数据"""
    conn = _conn()
    last = conn.execute("SELECT MAX(date) FROM daily").fetchone()[0]
    start = last or "2015-01-01"
    # 从已入库的股票拉取
    codes = [r[0] for r in conn.execute("SELECT code FROM stocks").fetchall()]
    conn.close()
    if not codes:
        print("[data] 先运行 init_pipeline() 拉取股票列表")
        return
    print(f"[data] 增量更新 {len(codes)} 只, 从 {start}")
    download_all_daily(codes, start)


if __name__ == "__main__":
    # 快速测试
    df = download_daily("000001")
    print(df.head())
    print(df.tail())
