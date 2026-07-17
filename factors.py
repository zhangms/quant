"""
因子计算框架 + 经典截面因子
===========================
内置 5 个主力因子，每个都注册到 FACTOR_REGISTRY。

用法：
    engine = FactorEngine(date)
    engine.compute("momentum_20d")
    engine.compute("volume_turnover")
    engine.compute_all()
    df = engine.to_dataframe()   # index=[code], columns=[factor...]
"""

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import numpy as np
from scipy.stats import mstats

DB_PATH = Path(__file__).parent / "ashare.db"

# ── 因子注册表 ──────────────────────────────────────────────────────────

FACTOR_REGISTRY: dict[str, "type[BaseFactor]"] = {}


def register(cls):
    FACTOR_REGISTRY[cls.name] = cls
    return cls


# ── 基础类 ──────────────────────────────────────────────────────────────

class BaseFactor:
    name: str = ""
    description: str = ""

    def __init__(self, date: str):
        self.date = date
        self._conn = sqlite3.connect(str(DB_PATH))
        self._value: pd.Series | None = None

    def compute(self) -> pd.Series:
        """返回 Series: index=[code], values=factor_value"""
        raise NotImplementedError

    def _load_daily(self, start: str, end: str) -> pd.DataFrame:
        """加载区间内的 daily 数据"""
        df = pd.read_sql(
            f"SELECT * FROM daily WHERE date BETWEEN '{start}' AND '{end}' ORDER BY date",
            self._conn
        )
        return df

    def _load_single_date(self, date: str) -> pd.DataFrame:
        return pd.read_sql(
            f"SELECT * FROM daily WHERE date = '{date}'", self._conn,
            index_col="code"
        )

    def cleanup(self):
        if self._conn:
            self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.cleanup()


# ── 因子 1: 20 日动量 ──────────────────────────────────────────────────

@register
class Momentum20d(BaseFactor):
    name = "momentum_20d"
    description = "过去 20 个交易日总收益率（后复权）"

    def compute(self) -> pd.Series:
        conn = self._conn
        rows = conn.execute(
            f"SELECT DISTINCT date FROM daily WHERE date <= '{self.date}' "
            f"ORDER BY date DESC LIMIT 21"
        ).fetchall()
        if len(rows) < 21:
            return pd.Series(dtype=float)
        start_date = rows[-1][0]  # 最远的日期
        # 使用后复权价格
        start_df = pd.read_sql(
            f"SELECT code, close * adj_factor AS p0 FROM daily WHERE date = '{start_date}'",
            conn
        )
        end_df = pd.read_sql(
            f"SELECT code, close * adj_factor AS p1 FROM daily WHERE date = '{self.date}'",
            conn
        )
        merged = start_df.merge(end_df, on="code")
        merged["ret"] = merged["p1"] / merged["p0"] - 1
        return merged.set_index("code")["ret"]


# ── 因子 2: 20 日动量（剔除最近 5 日，剥离反转效应） ─────────────────

@register
class Momentum20dSkip5(BaseFactor):
    name = "momentum_20d_skip5"
    description = "过去 20 日动量，剔除最近 5 日（剥离短期反转）"

    def compute(self) -> pd.Series:
        conn = self._conn
        rows = conn.execute(
            f"SELECT DISTINCT date FROM daily WHERE date <= '{self.date}' "
            f"ORDER BY date DESC LIMIT 21"
        ).fetchall()
        if len(rows) < 21:
            return pd.Series(dtype=float)
        # 取前 5 天开始，到 20 天前结束
        start_date = rows[-1][0]
        # 剥离最近 5 天：用 rows[4][0] 作为 end_date（第5个最新的日期）
        end_date = rows[4][0]
        start_df = pd.read_sql(
            f"SELECT code, close * adj_factor AS p0 FROM daily WHERE date = '{start_date}'",
            conn
        )
        end_df = pd.read_sql(
            f"SELECT code, close * adj_factor AS p1 FROM daily WHERE date = '{end_date}'",
            conn
        )
        merged = start_df.merge(end_df, on="code")
        merged["ret"] = merged["p1"] / merged["p0"] - 1
        return merged.set_index("code")["ret"]


# ── 因子 3: 20 日波动率 ────────────────────────────────────────────────

@register
class Volatility20d(BaseFactor):
    name = "volatility_20d"
    description = "过去 20 日日收益率的标准差"

    def compute(self) -> pd.Series:
        conn = self._conn
        rows = conn.execute(
            f"SELECT DISTINCT date FROM daily WHERE date <= '{self.date}' "
            f"ORDER BY date DESC LIMIT 21"
        ).fetchall()
        if len(rows) < 21:
            return pd.Series(dtype=float)
        start_date = rows[-1][0]
        df = pd.read_sql(
            f"SELECT code, date, close * adj_factor AS price FROM daily "
            f"WHERE date BETWEEN '{start_date}' AND '{self.date}' ORDER BY date",
            conn
        )
        # 计算日收益
        df["ret"] = df.groupby("code")["price"].pct_change()
        vol = df.groupby("code")["ret"].std(ddof=0)
        return vol


# ── 因子 4: 日均换手率（流动性——低换手=好）─────────────────────────

@register
class TurnoverAvg20d(BaseFactor):
    name = "turnover_avg_20d"
    description = "过去 20 日日均换手率（越低越好，属于流动性因子）"

    def compute(self) -> pd.Series:
        conn = self._conn
        rows = conn.execute(
            f"SELECT DISTINCT date FROM daily WHERE date <= '{self.date}' "
            f"ORDER BY date DESC LIMIT 20"
        ).fetchall()
        if len(rows) < 20:
            return pd.Series(dtype=float)
        start_date = rows[-1][0]
        df = pd.read_sql(
            f"SELECT code, turnover FROM daily "
            f"WHERE date BETWEEN '{start_date}' AND '{self.date}'",
            conn
        )
        if "turnover" not in df.columns:
            return pd.Series(dtype=float)
        avg = df.groupby("code")["turnover"].mean()
        # 逆序：低换手 = 高分（通常低换手股票有流动性溢价）
        return -avg


# ── 因子 5: Amihud 非流动性指标 ──────────────────────────────────────

@register
class AmihudIlliquidity(BaseFactor):
    name = "amihud_illiquidity"
    description = "Amihud 非流动性: |r| / 成交额(亿), 20日均值"

    def compute(self) -> pd.Series:
        conn = self._conn
        rows = conn.execute(
            f"SELECT DISTINCT date FROM daily WHERE date <= '{self.date}' "
            f"ORDER BY date DESC LIMIT 20"
        ).fetchall()
        if len(rows) < 20:
            return pd.Series(dtype=float)
        start_date = rows[-1][0]
        df = pd.read_sql(
            f"SELECT code, date, close, amount FROM daily "
            f"WHERE date BETWEEN '{start_date}' AND '{self.date}' ORDER BY date",
            conn
        )
        df["ret_abs"] = df.groupby("code")["close"].pct_change().abs()
        df["amihud"] = df["ret_abs"] / (df["amount"] / 1e8)  # 亿
        df["amihud"] = df["amihud"].replace([np.inf, -np.inf], np.nan)
        avg = df.groupby("code")["amihud"].mean()
        return avg  # 越高越不流动（逆序因子，越小越好）


# ── 因子 6: 市净率倒数（价值因子）──────────────────────────────────────

@register
class EPFromPB(BaseFactor):
    name = "ep_from_pb"
    description = "市净率倒数 E/P ≈ ROE / PB，价值因子"

    def compute(self) -> pd.Series:
        conn = self._conn
        # 从 financials 表拿最近的 PB 和 ROE
        fin = pd.read_sql(
            f"SELECT f.code, f.roe, f.pb FROM financials f "
            f"JOIN (SELECT code, MAX(end_date) AS max_dt FROM financials "
            f"WHERE end_date <= '{self.date}' GROUP BY code) latest "
            f"ON f.code = latest.code AND f.end_date = latest.max_dt",
            conn
        )
        if fin.empty:
            return pd.Series(dtype=float)
        fin["ep"] = fin["roe"] / fin["pb"]
        fin = fin.replace([np.inf, -np.inf], np.nan).dropna(subset=["ep"])
        return fin.set_index("code")["ep"]


# ── 因子 7: ROE（质量因子）──────────────────────────────────────────────

@register
class ROE(BaseFactor):
    name = "roe"
    description = "净资产收益率 ROE（质量因子）"

    def compute(self) -> pd.Series:
        conn = self._conn
        fin = pd.read_sql(
            f"SELECT f.code, f.roe FROM financials f "
            f"JOIN (SELECT code, MAX(end_date) AS max_dt FROM financials "
            f"WHERE end_date <= '{self.date}' GROUP BY code) latest "
            f"ON f.code = latest.code AND f.end_date = latest.max_dt",
            conn
        )
        if fin.empty:
            return pd.Series(dtype=float)
        return fin.set_index("code")["roe"]


# ── 因子引擎 ────────────────────────────────────────────────────────────

class FactorEngine:
    """按日期计算多个因子，输出截面 DataFrame"""

    def __init__(self, date: str):
        self.date = date
        self._values: dict[str, pd.Series] = {}

    def compute(self, name: str) -> pd.Series:
        if name in self._values:
            return self._values[name]
        cls = FACTOR_REGISTRY.get(name)
        if cls is None:
            raise KeyError(f"未知因子: {name}, 可用: {list(FACTOR_REGISTRY.keys())}")
        instance = cls(self.date)
        try:
            val = instance.compute()
            self._values[name] = val
            return val
        finally:
            instance.cleanup()

    def compute_all(self, names: list[str] | None = None) -> pd.DataFrame:
        names = names or list(FACTOR_REGISTRY.keys())
        for n in names:
            self.compute(n)
        return self.to_dataframe()

    def to_dataframe(self) -> pd.DataFrame:
        df = pd.DataFrame(self._values)
        return df

    def normalize(self, df: pd.DataFrame,
                  method: str = "zscore",
                  winsor: float = 0.05) -> pd.DataFrame:
        """
        因子标准化
        method: "zscore" | "rank"
        winsor: 上下尾截断比例（0.05 = 去除两端 5%）
        """
        result = df.copy()
        for col in result.columns:
            vals = result[col].dropna()
            if len(vals) < 10:
                continue

            if winsor > 0:
                lb = vals.quantile(winsor)
                ub = vals.quantile(1 - winsor)
                vals = vals.clip(lb, ub)

            if method == "zscore":
                mean, std = vals.mean(), vals.std()
                if std > 0:
                    result[col] = (result[col] - mean) / std
            elif method == "rank":
                result[col] = vals.rank(pct=True)
            else:
                raise ValueError(f"未知标准化方法: {method}")

        result = result.clip(-3, 3)  # z-score 极端值截断
        return result

    def composite(self, df: pd.DataFrame,
                  weights: dict[str, float] | None = None) -> pd.Series:
        """
        等权或加权合成综合打分
        weights: {factor_name: weight}，None 时等权
        """
        if weights is None:
            n = len(df.columns)
            weights = {c: 1.0 / n for c in df.columns}
        total = pd.Series(0.0, index=df.index)
        for col, w in weights.items():
            if col in df.columns:
                total += df[col].fillna(0) * w
        return total


# ── 保存因子到数据库 ─────────────────────────────────────────────────────

def save_factors(date: str, df: pd.DataFrame):
    """将因子截面保存到 factors 表"""
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS factors (
            code  TEXT NOT NULL,
            date  TEXT NOT NULL,
            factor_name TEXT NOT NULL,
            value REAL,
            PRIMARY KEY (code, date, factor_name)
        )
    """)
    rows = []
    for code in df.index:
        for col in df.columns:
            v = df.loc[code, col]
            if pd.notna(v):
                rows.append((code, date, col, float(v)))
    if rows:
        conn.executemany(
            "INSERT OR REPLACE INTO factors VALUES (?,?,?,?)", rows
        )
        conn.commit()
    conn.close()
    print(f"[factors] 保存 {len(rows)} 条因子记录 ({date})")


if __name__ == "__main__":
    print("可用因子:", list(FACTOR_REGISTRY.keys()))
    for name, cls in FACTOR_REGISTRY.items():
        print(f"  {name}: {cls.description}")
