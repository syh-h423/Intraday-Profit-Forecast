"""推理包的推理成本体检：参数量、单日耗时、峰值显存。

性能约束：单日 4,681 个 tick × 3 个模型需在 180 s 内完成推理。
本脚本按参考口径（每日 reset、逐 tick predict）计时，同时报告参数量与显存，
用来回答"这套集成在正式评测硬件上是否安全"。

用法：
    python experiments/bench_latency.py                        # 样本日，CPU
    python experiments/bench_latency.py --date 17 18 --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import time

import torch

from _paths import DATA, SUBMISSION, data_path
from src.evaluate import Evaluator


def count_params(commit_dir: str) -> dict:
    total = 0
    per_label = {}
    for label in range(3):
        cfg = json.load(open(f"{commit_dir}/conf/Model_{label}.json", encoding="utf-8"))
        ckpt = torch.load(f"{commit_dir}/model/Model_{label}.pth", map_location="cpu",
                          weights_only=True)
        n = sum(v.numel() for v in ckpt.values())
        per_label[f"Model_{label}"] = n
        total += n
    return {"total": total, "per_label": per_label}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(data_path()))
    ap.add_argument("--commit_dir", default=str(SUBMISSION))
    ap.add_argument("--date", type=int, nargs="+", default=[0])
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    info = count_params(args.commit_dir)
    print(f"数据 {args.data}")
    print(f"参数量 合计 {info['total']:,}   " +
          "  ".join(f"{k} {v:,}" for k, v in info["per_label"].items()))

    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    evaluator = Evaluator(args.data, args.commit_dir, args.device)
    t0 = time.perf_counter()
    result = evaluator.evaluate(args.date, progress=False)
    seconds = time.perf_counter() - t0

    print(f"日期 {args.date}  {seconds:.1f} s / {len(args.date)} 日 = {seconds / len(args.date):.1f} s/日")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.device.startswith("cuda"):
        peak = torch.cuda.max_memory_allocated() / 1024 ** 2
        print(f"峰值显存 {peak:.1f} MB")
    print("参考：单日推理预算 180 s（本机数值随硬件与 torch 版本变化，不能外推为正式评测结果）")


if __name__ == "__main__":
    main()
