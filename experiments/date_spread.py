"""测"换一批日期，分数会变多少"——不碰测试段 17-19。

动机：
    上一轮测出同配置换 seed 的 σ 只有 0.0012，远小于预期。这说明"种子噪声"
    不是决策的主要威胁。真正的不确定性在"验证段只取 3 天"这件事本身：
    3 个交易日只是全部行情里的一个小样本，换三天分数可能差很多。

做法：
    在训练段 0-13 上做 3 天滑动窗口，逐窗用参考 Evaluator 评一次，
    看这些窗口分数的离散程度。这些日期模型训练时见过，所以绝对分数偏高，
    但我们要的是"波动幅度"，这个量和绝对高低无关。

注意：
    这个 spread 回答的是"绝对分数能外推到未来多远"，不是"A 比 B 谁好"。
    A/B 比较时两者面对同一批日期，日期噪声相互抵消，该用 seed 噪声。
"""
import argparse
import importlib.util
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from _paths import REPO, data_path  # noqa: E402

DATA = str(data_path())
EVAL = str(REPO / "src" / "evaluate.py")


def load_evaluator():
    spec = importlib.util.spec_from_file_location("_official_eval", EVAL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_official_eval"] = mod
    spec.loader.exec_module(mod)
    return mod.Evaluator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", default=str(REPO / "submission"))
    ap.add_argument("--days-from", type=int, default=0)
    ap.add_argument("--days-to", type=int, default=13)
    ap.add_argument("--span", type=int, default=3, help="每个窗口包含几天，与验证段对齐")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--device", default="cuda:0" if __import__("torch").cuda.is_available() else "cpu")
    args = ap.parse_args()

    Evaluator = load_evaluator()
    ev = Evaluator(DATA, args.commit, args.device)

    rows = []
    print(f"{'窗口':<18}{'corr0':>8}{'corr1':>8}{'corr2':>8}{'score':>8}")
    print("-" * 50)
    for start in range(args.days_from, args.days_to - args.span + 2, args.step):
        win = list(range(start, start + args.span))
        if win[-1] > args.days_to:
            continue
        r = ev.evaluate(win)
        rows.append(r)
        print(f"{str(win):<18}{r['corr0']:>8.4f}{r['corr1']:>8.4f}{r['corr2']:>8.4f}{r['score']:>8.4f}")

    scores = [r["score"] for r in rows]
    sds = {k: statistics.stdev([r[k] for r in rows]) for k in ("corr0", "corr1", "corr2", "score")}
    print("-" * 50)
    print(f"窗口数 {len(rows)}   每窗 {args.span} 天   日期范围 {args.days_from}-{args.days_to}")
    print(f"score: mean {statistics.fmean(scores):.4f}  sd {sds['score']:.4f}  "
          f"min {min(scores):.4f}  max {max(scores):.4f}  range {max(scores)-min(scores):.4f}")
    for k in ("corr0", "corr1", "corr2"):
        print(f"{k}: sd {sds[k]:.4f}")
    print()
    print("解读：这是「换三天，分数能差多少」的分布宽度。")
    print(f"      两个配置在同一批日期上的差异若小于 2*sd={2*sds['score']:.4f}，")
    print("      就不能断言它在新日期上也会更好。")


if __name__ == "__main__":
    main()
