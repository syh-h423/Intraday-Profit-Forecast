"""训练单个标签的基线模型（MLP / GRU），产物可直接用 `src.evaluate` 加载。

例：
    python -m src.train --label 2 --window 16 --epochs 16 --seed 42 --device cuda:0
    python -m src.train --label 0 --model mlp --epochs 4          # 无时序对照

切分固定为训练 0–13 / 验证 14–16：训练段统计量只由训练日计算，验证日不参与，
否则均值方差会把验证段信息带进特征。产物写在 `runs/exp_label{label}{tag}/`，
结构与 `commit/` 一致（conf/Model_i.json + model/Model_i.pth），可直接评测。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.nn import functional as F

from .data import (
    N_CONT,
    N_STOCK,
    REPO_ROOT,
    TRAIN_DAYS,
    VAL_DAYS,
    available_dates,
    day_tensors,
    resolve_data,
    train_stats,
)
from .models import train_net


def ic_loss(pred, target, eps=1e-6):
    """逐 tick 截面 Pearson 的负均值。

    评分是"全部样本合并后算一次 Pearson"，而单 tick 的截面相关与之高度一致
    （每个 tick 样本数相同，权重近似相等）。直接优化它，比逐点 Huber 更贴近
    评测口径——后者把"截面排序对但水平偏"与"排序错"当成等价损失。
    标签几乎不变的 tick 会让分母趋零，用 eps 兜底并把相关截到 [-1, 1]。
    """
    p = pred - pred.mean(dim=1, keepdim=True)
    t = target - target.mean(dim=1, keepdim=True)
    num = (p * t).sum(dim=1)
    den = torch.sqrt((p * p).sum(dim=1) * (t * t).sum(dim=1) + eps)
    return -(num / den).clamp(-1.0, 1.0).mean()


@torch.no_grad()
def seq_score(model, lf, days, device, label, fast=False):
    """逐日 reset、逐 tick predict，最后合并算 Pearson（与参考评测同口径）。"""
    sums = np.zeros(6, dtype=np.float64)
    model.eval()
    for day in days:
        x, y = day_tensors(lf, day)
        x = torch.from_numpy(x).to(device)
        if fast:
            with torch.no_grad():
                preds = torch.cat(
                    [model(x[i : i + 1024])[..., 0] for i in range(0, x.shape[0], 1024)], 0
                )
        else:
            model.reset()
            preds = torch.empty((x.shape[0], N_STOCK), device=device)
            for t in range(x.shape[0]):
                preds[t] = model.predict(x[t].clone())[:, 0]
        p = preds.cpu().numpy().astype(np.float64).ravel()
        target = y.astype(np.float64)[:, :, label].ravel()
        sums += np.array(
            [
                target.size,
                p.sum(),
                target.sum(),
                (p * p).sum(),
                (target * target).sum(),
                (p * target).sum(),
            ],
            dtype=np.float64,
        )
    n, p, t, pp, tt, pt = sums
    corr = (pt - p * t / n) / np.sqrt((pp - p * p / n) * (tt - t * t / n))
    return float(corr)


def _pick_days(requested, available, explicit: bool, what: str):
    missing = [d for d in requested if d not in available]
    if not missing:
        return requested
    if explicit:
        raise SystemExit(
            f"{what} 中的 {missing} 不在数据里。当前数据可用日期：{available}\n"
            f"自带样本只有 day 0，完整数据请放到 data/public.parquet。"
        )
    kept = [d for d in requested if d in available]
    if not kept:
        raise SystemExit(f"数据里没有任何 {what}：{requested}")
    print(f"[warn] 数据缺少 {what} {missing}，本次只用 {kept}")
    return kept


def main(argv=None):
    ap = argparse.ArgumentParser(description="训练单个标签的基线模型")
    ap.add_argument("--label", type=int, required=True, choices=[0, 1, 2])
    ap.add_argument("--model", default="gru", choices=["gru", "mlp"])
    ap.add_argument("--window", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--batch", type=int, default=64, help="每个 batch 的 tick 数")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=4.0, help="标签截断到 ±clipσ")
    ap.add_argument("--no-clip", action="store_true")
    ap.add_argument("--decimate", type=int, default=1, help="训练样本按此间隔抽样")
    ap.add_argument("--feat", default="full", choices=["full", "cont", "raw"])
    ap.add_argument("--loss", default="huber", choices=["huber", "mse", "ic", "mseic"])
    ap.add_argument("--ic-w", type=float, default=1.0)
    ap.add_argument("--data", default=None, help="parquet 路径")
    ap.add_argument("--train-days", default="", help="逗号分隔，留空用 0-13")
    ap.add_argument("--val-days", default="", help="逗号分隔，留空用 14-16")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="", help="产物目录，默认 runs/exp_label{label}")
    ap.add_argument("--tag", default="")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    data_path = resolve_data(args.data)
    lf = pl.scan_parquet(str(data_path))
    available = available_dates(data_path)

    train_days = (
        [int(v) for v in args.train_days.split(",") if v.strip()]
        if args.train_days
        else list(TRAIN_DAYS)
    )
    val_days = (
        [int(v) for v in args.val_days.split(",") if v.strip()]
        if args.val_days
        else list(VAL_DAYS)
    )
    train_days = _pick_days(train_days, available, bool(args.train_days), "训练日")
    val_days = _pick_days(val_days, available, bool(args.val_days), "验证日")

    mu, sd = train_stats(lf, 100 if args.feat == "raw" else N_CONT, train_days)
    config = {
        "model": "GRU" if args.model == "gru" else "MLP",
        "window": args.window,
        "hidden": args.hidden,
        "label": args.label,
        "seed": args.seed,
        "feat": args.feat,
        "loss": args.loss,
        "ic_w": args.ic_w,
        "clip": 0.0 if args.no_clip else args.clip,
    }
    model = getattr(train_net, config["model"])(config).to(device)
    with torch.no_grad():
        model.feat.mu.copy_(torch.from_numpy(mu).to(device))
        model.feat.sd.copy_(torch.from_numpy(sd).to(device))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    fast = args.model == "mlp" and args.window == 1

    cache = {}
    for d in train_days:
        x_day, y_day = day_tensors(lf, d)
        cache[d] = (torch.from_numpy(x_day), torch.from_numpy(y_day))
    n_param = sum(p.numel() for p in model.parameters())
    print(
        f"[label {args.label}] {config['model']} feat={args.feat} window={args.window} "
        f"epochs={args.epochs} seed={args.seed} params={n_param:,} 数据={data_path.name}"
    )

    for epoch in range(args.epochs):
        model.train()
        total, n_batch = 0.0, 0
        days = list(train_days)
        np.random.shuffle(days)
        for day in days:
            x, y = cache[day]
            target = y[:, :, args.label]
            starts = np.arange(args.window - 1, x.shape[0], max(args.decimate, 1))
            np.random.shuffle(starts)
            for i in range(0, len(starts), args.batch):
                tb = starts[i : i + args.batch]
                idx = torch.stack(
                    [torch.arange(t - args.window + 1, t + 1) for t in tb]
                )
                xb = x[idx].to(device, non_blocking=True)
                yb = target[torch.as_tensor(tb)].to(device, non_blocking=True)
                if not args.no_clip:
                    yb = yb.clamp(-args.clip, args.clip)
                pred = model(xb if args.model == "gru" else xb[:, -1])[..., 0]
                if args.loss == "ic":
                    loss = args.ic_w * ic_loss(pred, yb) + (1.0 - args.ic_w) * F.smooth_l1_loss(
                        pred, yb, beta=1.0
                    )
                elif args.loss == "mse":
                    loss = F.mse_loss(pred, yb)
                elif args.loss == "mseic":
                    loss = F.mse_loss(pred, yb) + args.ic_w * ic_loss(pred, yb)
                else:
                    loss = F.smooth_l1_loss(pred, yb, beta=1.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                total += loss.detach().item()
                n_batch += 1
        sched.step()
        if not args.quiet:
            msg = f"  ep {epoch + 1:02d}/{args.epochs} loss {total / max(n_batch, 1):.4f}"
            if (epoch + 1) % 4 == 0 or epoch == args.epochs - 1:
                corr = seq_score(model, lf, val_days, device, args.label, fast=fast)
                msg += f"  | val corr{args.label} {corr:.4f}"
            print(msg, flush=True)

    out = Path(args.out) if args.out else REPO_ROOT / "runs" / f"exp_label{args.label}"
    (out / "model").mkdir(parents=True, exist_ok=True)
    (out / "conf").mkdir(parents=True, exist_ok=True)
    name = f"Model_{args.label}{args.tag}"
    with open(out / "conf" / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    torch.save(model.state_dict(), out / "model" / f"{name}.pth")
    print(f"已保存 {out / 'conf' / (name + '.json')} 与 model/{name}.pth")
    return out


if __name__ == "__main__":
    main()
