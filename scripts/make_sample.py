"""从一个完整的 public.parquet 中抽出若干天，生成仓库内的演示样本。

用法：
    python scripts/make_sample.py --data /path/to/public.parquet --day 0
    python scripts/make_sample.py --day 0 1 --out data/sample/public_day00_01.parquet
"""
from __future__ import annotations

import argparse
import os

import polars as pl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="完整 public.parquet 路径")
    ap.add_argument("--day", type=int, nargs="+", default=[0], help="要抽取的交易日")
    ap.add_argument("--out", default="data/sample/public_day00.parquet")
    args = ap.parse_args()

    days = sorted(set(args.day))
    frame = (
        pl.scan_parquet(args.data)
        .filter(pl.col("date").is_in(days))
        .collect()
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    frame.write_parquet(args.out, compression="zstd", statistics=False)
    print(f"{days} -> {args.out}  {frame.shape[0]:,} 行  "
          f"{os.path.getsize(args.out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
