"""数据访问层：交易日切分、parquet 读取、张量构造、训练段统计量。

数据事实（由 `experiments/audit_data.py` 逐项校验，见 `results/audit_report.txt`）：

- 20 个交易日（date 0–19），每日 4,681 或 4,682 个 tick，50 只股票，共 4,681,350 行；
- 行序严格按 (date, time, code) 升序，因此 `reshape(-1, 50, 100)` 是安全的；
- f000–f082 为 float16 连续特征，f083–f099 为 int8 离散特征（取值 0/1/2）；
- y0–y2 为已标准化标签，无缺失。

切分固定为：训练 0–13 / 验证 14–16 / 测试 17–19，任何统计量只能来自训练段。
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[1]

N_STOCK = 50
N_FEAT = 100
N_CONT = 83          # f000–f082
N_DISC = 17          # f083–f099
N_TICK = 4681        # 常规交易日的 tick 数（7 个日子为 4682）

FEATS = [f"f{i:03d}" for i in range(N_FEAT)]
YS = ["y0", "y1", "y2"]
LABEL_WEIGHTS = np.array([0.2, 0.3, 0.5])

TRAIN_DAYS = list(range(0, 14))
VAL_DAYS = [14, 15, 16]
TEST_DAYS = [17, 18, 19]

DATA_ENV = "INTRADAY_DATA"


def default_data_path() -> Path:
    """数据路径优先级：环境变量 > 仓库内 data/public.parquet > 样本日。

    完整数据约 360 MB，不进仓库（GitHub 单文件上限 100 MB），见 `data/README.md`。
    """
    env = os.environ.get(DATA_ENV)
    if env:
        return Path(env).expanduser()
    full = REPO_ROOT / "data" / "public.parquet"
    if full.exists():
        return full
    return REPO_ROOT / "data" / "sample" / "public_day00.parquet"


def resolve_data(path: str | os.PathLike | None = None) -> Path:
    p = Path(path).expanduser() if path else default_data_path()
    if not p.exists():
        raise FileNotFoundError(
            f"找不到数据文件：{p}\n"
            f"  完整数据请放到 data/public.parquet，或设置环境变量 {DATA_ENV}=<parquet 路径>；\n"
            f"  仓库内自带 data/sample/public_day00.parquet 可跑单日冒烟测试。"
        )
    return p


def scan(path: str | os.PathLike | None = None) -> pl.LazyFrame:
    return pl.scan_parquet(str(resolve_data(path)))


def available_dates(path: str | os.PathLike | None = None) -> list[int]:
    return (
        scan(path).select(pl.col("date").unique().sort()).collect()["date"].to_list()
    )


def day_frame(lf: pl.LazyFrame, day: int) -> pl.DataFrame:
    frame = lf.filter(pl.col("date") == day).sort(["time", "code"]).collect()
    if frame.is_empty():
        raise ValueError(f"date={day} 在数据中不存在")
    if frame.height % N_STOCK:
        raise ValueError(f"date={day} 行数 {frame.height} 不是 50 的整数倍")
    return frame


def day_tensors(lf: pl.LazyFrame, day: int):
    """返回 (x, y)：x=[T,50,100] float32，y=[T,50,3] float32。"""
    frame = day_frame(lf, day)
    ticks = frame.height // N_STOCK
    x = frame.select(FEATS).to_numpy().astype(np.float32).reshape(ticks, N_STOCK, N_FEAT)
    y = frame.select(YS).to_numpy().astype(np.float32).reshape(ticks, N_STOCK, len(YS))
    return x, y


def train_stats(lf: pl.LazyFrame, n_cols: int = N_CONT, days=None):
    """训练段逐列均值/标准差。

    n_cols=83  -> 只标准化连续列（正式配置）
    n_cols=100 -> 离散列也去均值（"不做特征工程"的对照，见 experiments/ablate.py）

    标准差接近 0（如 f019 恒为常数）或非有限时置 1，避免放大噪声。
    """
    days = TRAIN_DAYS if days is None else list(days)
    cols = FEATS[:n_cols]
    st = (
        lf.filter(pl.col("date").is_in(days))
        .select(
            [pl.col(c).mean().alias(f"{c}__m") for c in cols]
            + [pl.col(c).std().alias(f"{c}__s") for c in cols]
        )
        .collect()
        .to_dicts()[0]
    )
    mu = np.array([st[f"f{i:03d}__m"] for i in range(n_cols)], dtype=np.float64)
    sd = np.array([st[f"f{i:03d}__s"] for i in range(n_cols)], dtype=np.float64)
    sd = np.where((sd < 1e-3) | ~np.isfinite(sd), 1.0, sd)
    return mu.astype(np.float32), sd.astype(np.float32)


def pearson(pred: np.ndarray, target: np.ndarray) -> float:
    """池化 Pearson（参考口径：全部样本合并后算一次）。"""
    p = np.asarray(pred, dtype=np.float64).ravel()
    t = np.asarray(target, dtype=np.float64).ravel()
    p = p - p.mean()
    t = t - t.mean()
    den = np.sqrt((p * p).sum() * (t * t).sum())
    return float((p * t).sum() / den)
