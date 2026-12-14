"""参考口径评测器：逐日 reset、逐 tick predict、全部样本合并算 Pearson。

与参考实现 `script/evaluate.py` 的计算完全一致（同一套 sums 累加与 denominator），
只做了两处工程化改动：路径参数化、CLI 默认值指向仓库内 `submission/`。

用法：
    python -m src.evaluate --date 17 18 19
    python -m src.evaluate --data data/public.parquet --commit_dir submission --device cuda:0
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

from .data import LABEL_WEIGHTS, N_STOCK, N_FEAT, REPO_ROOT, resolve_data

SCORE_WEIGHTS = LABEL_WEIGHTS


class Evaluator:
    """加载一个提交目录（base.py / network.py / conf / model），按参考口径打分。"""

    def __init__(self, parquet_path, commit_path=None, device="cpu",
                 labels=(0, 1, 2), network_path=None):
        self.parquet_path = str(resolve_data(parquet_path))
        self.device = device
        commit_path = str(commit_path or (REPO_ROOT / "submission"))
        self.commit_path = commit_path
        self.labels = tuple(labels)
        network_path = network_path or os.path.join(commit_path, "network.py")
        if not os.path.exists(network_path):
            raise FileNotFoundError(f"找不到 network.py：{network_path}")

        module_name = f"_submission_{id(self)}"
        spec = importlib.util.spec_from_file_location(
            module_name,
            network_path,
            submodule_search_locations=[os.path.abspath(os.path.dirname(network_path))],
        )
        network = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = network
        spec.loader.exec_module(network)

        self.models = []
        for label in self.labels:
            with open(os.path.join(commit_path, "conf", f"Model_{label}.json")) as f:
                config = json.load(f)
            model = getattr(network, config["model"])(config).to(device)
            path = os.path.join(commit_path, "model", f"Model_{label}.pth")
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            model.eval()
            self.models.append(model)

    @torch.no_grad()
    def evaluate(self, date=None, progress=True):
        data = pl.scan_parquet(self.parquet_path)
        if date is None:
            dates = data.select(pl.col("date").unique().sort()).collect()["date"].to_list()
        else:
            dates = [date] if isinstance(date, int) else sorted(set(date))

        sums = np.zeros((6, len(self.labels)), dtype=np.float64)
        iterator = dates
        if progress:
            try:
                from tqdm import tqdm

                iterator = tqdm(dates, desc="Evaluating")
            except ImportError:
                pass

        for day in iterator:
            frame = data.filter(pl.col("date") == day).sort(["time", "code"]).collect()
            if frame.is_empty():
                raise ValueError(f"date={day} 不存在")
            features = sorted(
                [name for name in frame.columns if name.startswith("f")],
                key=lambda name: int(name[1:]),
            )
            x = frame.select(features).to_numpy().astype(np.float32).reshape(-1, N_STOCK, N_FEAT)
            x = torch.from_numpy(x).to(self.device)
            y = frame.select(["y0", "y1", "y2"]).to_numpy().astype(np.float64)

            predictions = torch.empty((len(x), N_STOCK, len(self.labels)), device=self.device)
            for model in self.models:
                model.reset()
            for tick, current in enumerate(x):
                for label, model in enumerate(self.models):
                    prediction = model.predict(current.clone())
                    if prediction.shape != (N_STOCK, 1):
                        raise ValueError(
                            f"model{label}: date={day}, tick={tick}, "
                            f"shape={tuple(prediction.shape)}, expected=(50, 1)"
                        )
                    predictions[tick, :, label] = prediction[:, 0]

            if not torch.isfinite(predictions).all():
                tick, code, label = (~torch.isfinite(predictions)).nonzero()[0].tolist()
                raise ValueError(f"model{label}: date={day}, tick={tick}, code={code}: NaN/Inf")

            p = predictions.cpu().numpy().astype(np.float64).reshape(-1, len(self.labels))
            y = y[:, list(self.labels)]
            sums += np.stack(
                (
                    np.full(len(self.labels), len(y)),
                    p.sum(0),
                    y.sum(0),
                    (p * p).sum(0),
                    (y * y).sum(0),
                    (p * y).sum(0),
                )
            )

        n, p, y, pp, yy, py = sums
        denominator = np.sqrt(np.maximum(pp - p * p / n, 0) * np.maximum(yy - y * y / n, 0))
        if (denominator == 0).any():
            raise ValueError("invalid predict")
        corr = (py - p * y / n) / denominator
        w = SCORE_WEIGHTS[list(self.labels)]
        out = {f"corr{label}": round(float(c), 4) for label, c in zip(self.labels, corr)}
        out["score"] = round(float(corr @ w / w.sum()), 4)
        return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="按参考口径评测提交目录")
    parser.add_argument("--data", default=None, help="parquet 路径，默认 data/public.parquet")
    parser.add_argument("--commit_dir", default=str(REPO_ROOT / "submission"))
    parser.add_argument("--date", type=int, nargs="+", help="评估日，留空则全部")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--labels", type=int, nargs="+", default=[0, 1, 2],
                        help="只评部分标签（默认三个全评；单标签用于检查训练产物）")
    parser.add_argument("--network", default=None, help="network.py 路径，默认 <commit_dir>/network.py")
    args = parser.parse_args(argv)

    evaluator = Evaluator(args.data, args.commit_dir, args.device,
                          labels=args.labels, network_path=args.network)
    result = evaluator.evaluate(args.date)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
