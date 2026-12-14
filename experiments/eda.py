"""数据体检：确认 schema、每日步数、离散特征取值、目标分布与自相关。"""
import time

import polars as pl

from _paths import data_path  # noqa: E402

PATH = str(data_path())
t0 = time.time()

lf = pl.scan_parquet(PATH)
schema = lf.collect_schema()
names = schema.names()
feats = sorted([c for c in names if c.startswith("f")], key=lambda s: int(s[1:]))
disc = [f"f{i:03d}" for i in range(83, 100)]

print("=" * 66)
print(f"列数 {len(names)}   特征列 {len(feats)}")
print(f"前 4 列 {names[:4]}   后 4 列 {names[-4:]}")
print(f"特征序号 0..99 连续完整: {feats == [f'f{i:03d}' for i in range(100)]}")

n = lf.select(pl.len()).collect().item()
print(f"总行数 {n:,}   (README 写 4,681,350)")

per_day = (
    lf.group_by("date")
    .agg(
        pl.len().alias("rows"),
        pl.col("code").n_unique().alias("codes"),
        pl.col("time").min().alias("t_min"),
        pl.col("time").max().alias("t_max"),
    )
    .sort("date")
    .collect()
).with_columns((pl.col("rows") / 50).alias("steps"))
print("\n--- 每个交易日的形状 ---")
print(per_day)
print(f"每日步数唯一值: {per_day['steps'].unique().sort().to_list()}")
print(f"每日 code 数唯一值: {per_day['codes'].unique().sort().to_list()}")

print("\n--- 离散特征 f83-f99 的取值 ---")
uniq = lf.select([pl.col(c).unique().sort().alias(c) for c in disc]).collect().to_dicts()[0]
for k, v in uniq.items():
    print(f"{k}: {v}")

print("\n--- 目标 y0-y2 分布 ---")
stats = lf.select(
    [pl.col(c).mean().alias(f"{c}_mean") for c in ("y0", "y1", "y2")]
    + [pl.col(c).std().alias(f"{c}_std") for c in ("y0", "y1", "y2")]
    + [pl.col(c).min().alias(f"{c}_min") for c in ("y0", "y1", "y2")]
    + [pl.col(c).max().alias(f"{c}_max") for c in ("y0", "y1", "y2")]
).collect().to_dicts()[0]
for k, v in stats.items():
    print(f"{k}: {v:.4f}")

print("\n--- 缺失值(仅列非零项) ---")
nulls = lf.select(
    [pl.col(c).null_count().alias(c) for c in feats + ["y0", "y1", "y2", "code", "date", "time"]]
).collect().to_dicts()[0]
bad = {k: v for k, v in nulls.items() if v}
print(bad if bad else "无任何缺失值")

print("\n--- 相邻时间步自相关(按 code 分组, lag1) ---")
ac = (
    lf.sort(["code", "date", "time"])
    .select(
        pl.col("y0").shift(1).over("code").alias("l0"),
        pl.col("y1").shift(1).over("code").alias("l1"),
        pl.col("y2").shift(1).over("code").alias("l2"),
        pl.col("y0"),
        pl.col("y1"),
        pl.col("y2"),
    )
    .drop_nulls()
    .select(
        pl.corr("y0", "l0").alias("ac_y0"),
        pl.corr("y1", "l1").alias("ac_y1"),
        pl.corr("y2", "l2").alias("ac_y2"),
    )
    .collect()
    .to_dicts()[0]
)
print({k: round(v, 4) for k, v in ac.items()})

print(f"\n耗时 {time.time() - t0:.1f}s")
