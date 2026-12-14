"""量一次：当前 tick 之外的历史信息，到底还藏着多少与 y 相关的成分。

动机（与任何外部实现无关）：
    base30 的 MLP 输入只有当前 tick 的截面快照，reset() 空实现，看不到上一 tick。
    而标签的截面自相关高达 0.694 / 0.926 / 0.974（自家审计数据算得）。
    于是有一个未验证的缺口：历史 x 里是否还有当前 x 用不到的信息？

做法（无架构假设，用最小二乘做"信息量上限"）：
    - 逐日流式读 parquet，单日排成 [T, 50, 83]
    - 四组特征：
        A = 当前 z (83)
        B = A + 差分 dz1/dz5/dz20
        C = A + 差分 + 滚动均值差 m5/m20 + 滚动波动 s5/s20
        D = 只有时序项（dz + 滚动，去掉当前 z）—— 测时序项自身的信息量
    - 每个 tick 对截面去均值（与 base30 Featurizer 口径一致）
    - 按天留一：13 天累 XtX/Xty → 岭回归 → 留出天预测
    - 把所有留出天的预测合并，按合并样本 Pearson 口径算 IC

    岭回归在截面去均值后，样本外 R² = IC²，所以只报 IC 就够，而且与评分口径可直接比。

注意：
    逐 tick 截面 Pearson 对"减去截面均值"不敏感，所以 z 与 zc 在这套测度下相同。
    本脚本衡量的是"跨期新信息"，不是"截面相对位置的价值"（后者已由消融证明是 +0.035）。
"""
import json
import os
import time

import numpy as np
import polars as pl

from _paths import RUNS, data_path  # noqa: E402

DATA = str(data_path())
OUT = str(RUNS / "seqinfo")
CONT = [f"f{i:03d}" for i in range(83)]
YS = ["y0", "y1", "y2"]
DAYS = list(range(14))
BLOCK = 600          # 每次处理的 tick 数，控制内存峰值
RIDGE = 1e-3         # λ = RIDGE * n_train（特征已 z-score，对角≈n）


def lags():
    return {
        "dz1": 1,
        "dz5": 5,
        "dz20": 20,
    }


def scan_stats(days):
    """第一遍：训练段 83 个连续列的 mu/sd。"""
    lf = pl.scan_parquet(DATA)
    cnt = 0
    s = np.zeros(83)
    ss = np.zeros(83)
    for d in days:
        a = (lf.filter(pl.col("date") == d).select(CONT).collect()
             .to_numpy().astype(np.float64))
        cnt += a.shape[0]
        s += a.sum(0)
        ss += (a * a).sum(0)
    mu = s / cnt
    var = ss / cnt - mu ** 2
    sd = np.sqrt(np.maximum(var, 1e-12))
    return mu, sd


def build(x, mu, sd):
    """x: [T,50,83] 原始 -> 四组特征（未去均值）。"""
    T = x.shape[0]
    z = (x - mu) / sd
    out = {"A": [z]}

    dz = {}
    for name, k in lags().items():
        d = np.zeros_like(z)
        d[k:] = z[k:] - z[:-k]
        dz[name] = d
    out["B"] = [z] + [dz[n] for n in lags()]

    roll = []
    for k in (5, 20):
        # 滚动均值差：当前值相对近期中枢的偏离（用 t 及之前，含当前）
        cs = np.cumsum(z, axis=0)
        ma = np.empty_like(z)
        ma[:] = np.nan
        ma[k - 1:] = (cs[k - 1:] - np.concatenate(
            [np.zeros((1,) + z.shape[1:], z.dtype), cs[:-k]], 0)) / k
        m = np.zeros_like(z)
        m[k - 1:] = z[k - 1:] - ma[k - 1:]      # 偏离，前 k-1 行为 0
        roll.append(m)
        # 滚动波动
        cs2 = np.cumsum(z * z, axis=0)
        m2 = np.empty_like(z)
        m2[:] = np.nan
        m2[k - 1:] = (cs2[k - 1:] - np.concatenate(
            [np.zeros((1,) + z.shape[1:], z.dtype), cs2[:-k]], 0)) / k
        v = np.zeros_like(z)
        v[k - 1:] = np.sqrt(np.maximum(m2[k - 1:] - ma[k - 1:] ** 2, 0.0))
        roll.append(v)
    out["C"] = [z] + [dz[n] for n in lags()] + roll
    out["D"] = [dz[n] for n in lags()] + roll
    return out


def day_blocks(d):
    """第二遍：逐天读，返回 [(X 去均值后的块, y 去均值后的块)]。"""
    lf = pl.scan_parquet(DATA)
    fr = (lf.filter(pl.col("date") == d).select(["time", "code"] + CONT + YS)
          .sort(["time", "code"]).collect())
    T = fr.height // 50
    x = fr.select(CONT).to_numpy().astype(np.float32).reshape(T, 50, 83)
    y = fr.select(YS).to_numpy().astype(np.float32).reshape(T, 50, 3)
    return x, y


def add(g, X, Y, n):
    """累加 XtX / Xty（块内升到 float64，累加器常驻 float64）。"""
    X = X.astype(np.float64, copy=False)
    Y = Y.astype(np.float64, copy=False)
    g["xtx"] += X.T @ X
    g["xty"] += X.T @ Y
    g["n"] += n


def cs_center(X, T):
    """[T*50, p] -> 逐 tick 截面去均值（原地，省一份拷贝）。"""
    X3 = X.reshape(T, 50, -1)
    X3 -= X3.mean(1, keepdims=True)
    return X


def fit_predict(g, lam_rel, X, T):
    p = g["xtx"].shape[0]
    lam = lam_rel * g["n"]
    A = g["xtx"] + lam * np.eye(p)
    beta = np.linalg.solve(A, g["xty"])
    out = np.empty((T * 50, 3))
    for i in range(0, T, BLOCK):
        lo, hi = i * 50, min((i + BLOCK) * 50, T * 50)
        out[lo:hi] = X[lo:hi].astype(np.float64) @ beta
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    mu, sd = scan_stats(DAYS)
    print(f"[stats] 完成 mu/sd，{time.time()-t0:.1f}s", flush=True)

    # 第一遍：逐天构造特征并累加每天的 XtX/Xty
    per_day = {}     # day -> {key: (xtx, xty, n)}
    ystore = {}      # day -> [T*50,3] 去均值后的 y
    for d in DAYS:
        x, y = day_blocks(d)
        T = x.shape[0]
        feats = build(x, mu, sd)
        ym = y.reshape(T * 50, 3).astype(np.float64)
        ym = ym - ym.mean(0, keepdims=True)
        ystore[d] = ym
        dd = {}
        for key, blocks in feats.items():
            X = np.concatenate([b.reshape(T * 50, b.shape[-1]) for b in blocks], 1)
            X = np.ascontiguousarray(X, dtype=np.float32)
            cs_center(X, T)
            G = {"xtx": None, "xty": None, "n": 0}
            for i in range(0, T, BLOCK):
                xb = X[i * 50:min((i + BLOCK) * 50, T * 50)]
                yb = ym[i * 50:min((i + BLOCK) * 50, T * 50)]
                if G["xtx"] is None:
                    p = xb.shape[1]
                    G["xtx"] = np.zeros((p, p))
                    G["xty"] = np.zeros((p, 3))
                add(G, xb, yb, xb.shape[0])
            dd[key] = G
        per_day[d] = dd
        print(f"[day {d:02d}] T={T} 组={list(dd)}  {time.time()-t0:.1f}s", flush=True)

    # 按天留一
    result = {}
    for key in ("A", "B", "C", "D"):
        pred_all = []
        y_all = []
        day_ic = {}
        for d in DAYS:
            g = {"xtx": np.zeros_like(per_day[d][key]["xtx"]),
                 "xty": np.zeros_like(per_day[d][key]["xty"]), "n": 0}
            for e in DAYS:
                if e == d:
                    continue
                g["xtx"] += per_day[e][key]["xtx"]
                g["xty"] += per_day[e][key]["xty"]
                g["n"] += per_day[e][key]["n"]

            x, y = day_blocks(d)
            T = x.shape[0]
            blocks = build(x, mu, sd)[key]
            X = np.concatenate([b.reshape(T * 50, b.shape[-1]) for b in blocks], 1)
            X = np.ascontiguousarray(X, dtype=np.float32)
            cs_center(X, T)
            p = fit_predict(g, RIDGE, X, T)
            del X, blocks, x
            pred_all.append(p)
            y_all.append(ystore[d])
            c = [np.corrcoef(p[:, j], ystore[d][:, j])[0, 1] for j in range(3)]
            day_ic[d] = c
        P = np.concatenate(pred_all, 0)
        Y = np.concatenate(y_all, 0)
        pooled = [float(np.corrcoef(P[:, j], Y[:, j])[0, 1]) for j in range(3)]
        arr = np.array([[day_ic[d][j] for d in DAYS] for j in range(3)])   # [3,14]
        result[key] = {
            "pooled_ic": pooled,
            "score": float(np.dot(pooled, [0.2, 0.3, 0.5])),
            "day_mean": arr.mean(1).tolist(),
            "day_sd": arr.std(1, ddof=1).tolist(),
            "dim": int(per_day[0][key]["xtx"].shape[0]),
        }
        print(f"[{key}] dim={result[key]['dim']:4d} "
              f"pooled={[round(v,4) for v in pooled]} score={result[key]['score']:.4f} "
              f"({time.time()-t0:.1f}s)", flush=True)

    with open(os.path.join(OUT, "seqinfo.json"), "w") as f:
        json.dump(result, f, indent=2)

    print("\n=== 汇总（样本外，按天留一，合并样本 Pearson）===")
    print(f"{'组':<3}{'维度':>5}  {'corr0':>7}{'corr1':>7}{'corr2':>7}  {'score':>7}")
    for key in ("A", "B", "C", "D"):
        r = result[key]
        print(f"{key:<3}{r['dim']:>5}  " +
              "".join(f"{v:>7.4f}" for v in r["pooled_ic"]) + f"  {r['score']:>7.4f}")
    print("\n相对 A 的增量：")
    for key in ("B", "C", "D"):
        d = [result[key]["pooled_ic"][j] - result["A"]["pooled_ic"][j] for j in range(3)]
        print(f"  {key} - A: corr0{d[0]:+.4f} corr1{d[1]:+.4f} corr2{d[2]:+.4f} "
              f"score{result[key]['score']-result['A']['score']:+.4f}")


if __name__ == "__main__":
    main()
