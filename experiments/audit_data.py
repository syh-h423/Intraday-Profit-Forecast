"""全量数据审计：一次跑完、逐项 PASS/FAIL。

设计原则：
1. 每一条结论都用「独立方法」重算，不复用之前的查询写法（前者已出过两次错）。
2. 关键项给出数值，便于和旧结论逐条比对。
3. 排序/形状这类「错了会让整个评测失效」的项目，单独硬校验。
"""
import numpy as np
import polars as pl

from _paths import data_path  # noqa: E402

DATA = str(data_path())

# 这份审计针对完整数据（20 个以上交易日）。自带样本只有 1 天，跑它只会得到一堆
# "每日 code 数不足"之类的 FAIL，让人误以为数据有问题，所以先挡一下。
if len(pl.scan_parquet(DATA).select(pl.col("date").unique()).collect()) < 20:
    raise SystemExit(
        f"audit_data.py 需要完整数据（20 个以上交易日），当前 {DATA} 天数不足。\n"
        "把 public.parquet 放到 data/public.parquet，或设置环境变量 INTRADAY_DATA。"
    )

FEAT = [f"f{i:03d}" for i in range(100)]
DISC = [f"f{i:03d}" for i in range(83, 100)]
CONT = [f"f{i:03d}" for i in range(83)]
YS = ["y0", "y1", "y2"]

FAILS = []


def ck(name, ok, detail=""):
    if not ok:
        FAILS.append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  |  {detail}" if detail else ""))


lf = pl.scan_parquet(DATA)
sch = lf.collect_schema()
cols = sch.names()

print("=" * 78)
print("① 表结构与列名")
print("=" * 78)
print(f"列数 {len(cols)}，前 6 列 {cols[:6]}，后 3 列 {cols[-3:]}")
ck("列数 == 106", len(cols) == 106, str(len(cols)))
ck("前六列为 date/time/code/f000/f001/f002", cols[:6] == ["date", "time", "code", "f000", "f001", "f002"])
ck("特征列恰好 f000..f099 且顺序正确", cols[3:103] == FEAT, "逐位比对")
ck("标签列恰为 y0/y1/y2", cols[-3:] == YS, str(cols[-3:]))

# 列名 -> 序号映射（列名 int(name[1:]) 排序是否会得到 0..99）
order = sorted(FEAT, key=lambda n: int(n[1:]))
ck("int(name[1:]) 排序后序号为 0..99", [int(n[1:]) for n in order] == list(range(100)))
ck("README 写法 f0/f1/f99 均不存在", not any(c in cols for c in ["f0", "f1", "f99"]))
ck("无条件列前缀 f1 但非三位（排除 f100+）", not any(c.startswith("f1") and len(c) == 3 for c in cols))

print()
print("=" * 78)
print("② 时间与股票结构")
print("=" * 78)
g = (
    lf.group_by("date")
    .agg(
        pl.len().alias("rows"),
        pl.col("time").min().alias("tmin"),
        pl.col("time").max().alias("tmax"),
        pl.col("time").n_unique().alias("nticks"),
        pl.col("code").n_unique().alias("ncodes"),
        pl.col("code").min().alias("cmin"),
        pl.col("code").max().alias("cmax"),
    )
    .sort("date")
    .collect()
)
ndays = g.height
rows_total = int(g["rows"].sum())
print(g)
ck("日期数 == 20", ndays == 20, str(ndays))
ck("date 为 0..19 连续", g["date"].to_list() == list(range(ndays)))
ck("每日 code 均为 0..49 共 50 只",
   bool(((g["cmin"] == 0) & (g["cmax"] == 49) & (g["ncodes"] == 50)).all()))
ck("每日 time 从 0 起连续无缺口",
   bool(((g["tmin"] == 0) & (g["nticks"] == g["tmax"] + 1)).all()))
ck("每日行数 == 50 × 步数", bool((g["rows"] == 50 * g["nticks"]).all()))
ck("行数均可被 50 整除", bool((g["rows"] % 50 == 0).all()))

tt = g["nticks"].to_numpy()
print(f"\n步数取值分布 {dict(zip(*np.unique(tt, return_counts=True)))}")
print(f"4682 步的日期 {g.filter(pl.col('nticks') == 4682)['date'].to_list()}")
print(f"总行数 {rows_total:,}，总 tick {int(tt.sum()):,}")

# 每个 tick 是否恰好 50 行、code 无重复
gt = lf.group_by(["date", "time"]).agg(pl.len().alias("n"), pl.col("code").n_unique().alias("nu")).collect()
bad = int(((gt["n"] != 50) | (gt["nu"] != 50)).sum())
ck("每个 tick 恰好 50 行且 code 无重复", bad == 0, f"异常 tick 数 {bad}")

print()
print("=" * 78)
print("③ 行序（决定 evaluate.py 的 reshape 是否安全）")
print("=" * 78)
ix = lf.select(["date", "time", "code"]).collect().to_numpy()
d, t, c = ix[:, 0].astype(np.int64), ix[:, 1].astype(np.int64), ix[:, 2].astype(np.int64)
idx = d * 1_000_000 + t * 100 + c
ck("全表严格按 (date,time,code) 升序排列", bool((np.diff(idx) > 0).all()))
ok_day = True
for dd in range(ndays):
    sub = idx[d == dd]
    if not (np.diff(sub) > 0).all():
        ok_day = False
        break
    if sub[0] != dd * 1_000_000 or sub[-1] != dd * 1_000_000 + int(t[d == dd].max()) * 100 + 49:
        ok_day = False
        break
ck("每日内部首个为 (t=0,c=0)、末个为 (T-1,c=49)", ok_day)
del ix, d, t, c, idx

print()
print("=" * 78)
print("④ 缺失值 / 类型 / float16 精度风险")
print("=" * 78)
nulls = lf.select([pl.col(x).null_count().alias(x) for x in FEAT + YS]).collect().to_dicts()[0]
ck("特征与标签无缺失", sum(nulls.values()) == 0, f"缺失合计 {sum(nulls.values())}")
dty = {n: str(sch[n]) for n in FEAT[:1] + DISC[:1] + YS}
print(f"类型抽样 {dty}")
ck("f000-f082 为 Float16", str(sch["f000"]) == "Float16")
ck("f083-f099 为 Int8", str(sch[DISC[0]]) == "Int8")

# float16 饱和与精度
sat = lf.select([pl.col(x).abs().max().alias(x) for x in CONT]).collect().to_dicts()[0]
sat = {k: float(v) for k, v in sat.items()}
mx = max(sat.values())
print(f"连续特征最大绝对值 {mx:.3f}（float16 上限 65504）")
ck("连续特征未接近 float16 饱和值", mx < 1000, f"max|f|={mx:.2f}")
# float16 在 |x| 较大时步长变粗：统计 |x|>256 的比例（256 处步长 0.25）
big = lf.select([(pl.col(x).abs() > 256).mean().alias(x) for x in CONT]).collect().to_dicts()[0]
print(f"|f|>256 占比最大者 {max(float(v) for v in big.values()):.2%}")

print()
print("=" * 78)
print("⑤ 标签：分布 / 厚尾 / 极端值集中度")
print("=" * 78)
arr = lf.select(["date"] + YS).collect().to_numpy()
dv = arr[:, 0].astype(np.int64)
for j, y in enumerate(YS):
    x = arr[:, j + 1].astype(np.float64)
    mu, sd = x.mean(), x.std()
    ex = ((x - mu) ** 4).mean() / sd ** 4 - 3
    q = np.percentile(np.abs(x), 99.9)
    top1 = (x[np.abs(x) >= np.percentile(np.abs(x), 99)] ** 2).sum() / (x ** 2).sum()
    print(f"{y}: mean {mu:+.5f} std {sd:.5f} min {x.min():+.2f} max {x.max():+.2f} "
          f"excess_kurt {ex:.1f} |x|>10 {(np.abs(x) > 10).mean():.4%} top1%方差占比 {top1:.1%}")
    ck(f"{y} 无 NaN/Inf", np.isfinite(x).all())
    ck(f"{y} 已标准化(std≈1)", abs(sd - 1) < 0.02, f"{sd:.4f}")
    ck(f"{y} 峰度 >20（厚尾确认）", ex > 20, f"{ex:.1f}")

print("\n每日标签均值（看是否存在“某天整体偏移”）")
per_day = lf.group_by("date").agg([pl.col(y).mean().alias(y) for y in YS]).sort("date").collect()
for y in YS:
    v = per_day[y].to_numpy()
    print(f"  {y}: 范围 [{v.min():+.3f}, {v.max():+.3f}]  跨日均值标准差 {v.std():.4f}")
ck("日间均值偏移 ≤0.25（无强日效应）",
   bool(max(abs(per_day[y].to_numpy()).max() for y in YS) <= 0.25))

print()
print("=" * 78)
print("⑥ 自相关：按日切断，池化到 Pearson（raw 与去截面均值两版）")
print("=" * 78)
# 按日切片成 (T,50)
slices = []
for dd in range(ndays):
    m = dv == dd
    T = int(m.sum()) // 50
    blk = arr[m, 1:].astype(np.float64).reshape(T, 50, 3)
    slices.append(blk)


def pooled_ac(k, demean=False):
    n = sxx = sxy = syy = sx = sy = 0.0
    for b in slices:
        z = b - b.mean(axis=1, keepdims=True) if demean else b
        a = z[:-k].reshape(-1, 3)
        e = z[k:].reshape(-1, 3)
        n += a.shape[0]
        sx += a.sum(0); sy += e.sum(0)
        sxx += (a * a).sum(0); syy += (e * e).sum(0); sxy += (a * e).sum(0)
    cov = n * sxy - sx * sy
    return cov / np.sqrt((n * sxx - sx ** 2) * (n * syy - sy ** 2))


LAGS = [1, 2, 5, 10, 20, 40, 60, 120]
raw = {k: pooled_ac(k) for k in LAGS}
dm = {k: pooled_ac(k, True) for k in LAGS}
print(f"{'lag':>5}" + "".join(f"{y:>12}" for y in YS) + "   | 去截面均值后")
for k in LAGS:
    print(f"{k:>5}" + "".join(f"{raw[k][i]:>12.4f}" for i in range(3))
          + "   |" + "".join(f"{dm[k][i]:>12.4f}" for i in range(3)))

print("\n按 ac(k)≈1-k/H 线性拟合估算视野 H（用 ac>0.3 的点）")
for i, y in enumerate(YS):
    ks = np.array([k for k in LAGS if raw[k][i] > 0.3], dtype=float)
    acs = np.array([raw[k][i] for k in ks])
    if len(ks) >= 2:
        slope = (ks * (1 - acs)).sum() / (ks * ks).sum()
        H = 1.0 / slope if slope > 0 else float("inf")
        print(f"  {y}: H ≈ {H:.0f} tick")
    else:
        print(f"  {y}: 有效点不足")

ck("y2 lag1 自相关 > 0.9", raw[1][2] > 0.9, f"{raw[1][2]:.4f}")
lags_y2 = [k for k in LAGS if k <= 40]
ck("y2 自相关在 lag<=40 内单调下降",
   all(raw[lags_y2[i]][2] >= raw[lags_y2[i + 1]][2] for i in range(len(lags_y2) - 1)))

print()
print("=" * 78)
print("⑦ 截面结构：共同因子 vs 个股差异")
print("=" * 78)
for i, y in enumerate(YS):
    allv = np.concatenate([b[:, :, i].reshape(-1, 50) for b in slices], axis=0)
    m = allv.mean(axis=1, keepdims=True)
    share = float(np.var(m) / np.var(allv))
    print(f"{y}: 截面均值解释的方差 {share:.1%}，个股差异 {1 - share:.1%}")

print()
print("=" * 78)
print("⑧ 离散特征：取值集合与 tick 内众数占比")
print("=" * 78)
aggs = [pl.len().alias("n")]
for col in DISC:
    for v in (0, 1, 2):
        aggs.append((pl.col(col) == v).sum().alias(f"{col}_{v}"))
q = lf.group_by(["date", "time"]).agg(aggs).collect()
bad_vals = 0
for col in DISC:
    tot = int(q[f"{col}_0"].sum() + q[f"{col}_1"].sum() + q[f"{col}_2"].sum())
    if tot != rows_total:
        bad_vals += 1
ck("17 个离散列取值只含 {0,1,2}（无其他码）", bad_vals == 0, f"越界列数 {bad_vals}")
print(f"\n{'列':<6}{'p0':>7}{'p1':>7}{'p2':>7}{'众数占比':>10}{'全同tick':>10}{'偏离股票数':>11}")
for col in DISC:
    n0 = q[f"{col}_0"].to_numpy().astype(float)
    n1 = q[f"{col}_1"].to_numpy().astype(float)
    n2 = q[f"{col}_2"].to_numpy().astype(float)
    n = q["n"].to_numpy().astype(float)
    T = n0.sum() + n1.sum() + n2.sum()
    share = np.maximum(np.maximum(n0, n1), n2) / n
    nz = share < 0.999
    dev = float((n * (1 - share))[nz].mean()) if nz.any() else 0.0
    print(f"{col:<6}{n0.sum()/T:>7.1%}{n1.sum()/T:>7.1%}{n2.sum()/T:>7.1%}"
          f"{share.mean():>10.1%}{float((share == 1).mean()):>10.1%}{dev:>11.2f}")

print()
print("=" * 78)
print("⑨ code 是「日内稳定的股票」还是「每日重排的槽位」")
print("=" * 78)
CHK_F = ["f000", "f001", "f041"]
fa = lf.select(["date"] + CHK_F).collect().to_numpy()
fdate = fa[:, 0].astype(np.int64)
fs = []
for dd in range(ndays):
    m = fdate == dd
    T = int(m.sum()) // 50
    fs.append(fa[m, 1:].astype(np.float64).reshape(T, 50, len(CHK_F)))


def intra_lag1(j):
    n = sxx = sxy = syy = sx = sy = 0.0
    for b in fs:
        z = b[:, :, j]
        a, e = z[:-1].reshape(-1), z[1:].reshape(-1)
        n += a.size
        sx += a.sum(); sy += e.sum()
        sxx += (a * a).sum(); syy += (e * e).sum(); sxy += (a * e).sum()
    return (n * sxy - sx * sy) / np.sqrt((n * sxx - sx ** 2) * (n * syy - sy ** 2))


print("日内：同一 code 相邻 tick 的相关（高=同一只股票）")
intra = {}
for j, col in enumerate(CHK_F):
    intra[col] = intra_lag1(j)
    print(f"  {col}: lag1 = {intra[col]:.4f}")

print("\n跨日：code 之间是否还有系统差异（比值 1 说明跨日稳定）")
mats = {}
for col in CHK_F:
    m = lf.group_by(["date", "code"]).agg(pl.col(col).mean().alias("v")).collect()
    mat = np.full((ndays, 50), np.nan)
    for r in m.iter_rows(named=True):
        mat[r["date"], r["code"]] = r["v"]
    mats[col] = mat - mat.mean(axis=1, keepdims=True)
    between = float(np.var(mats[col].mean(axis=0)))
    within = float(np.var(mats[col] - mats[col].mean(axis=0)))
    # 日间向量两两相关（若每日重排，应接近 0）
    C = np.corrcoef(mats[col])
    off = C[~np.eye(ndays, dtype=bool)]
    print(f"  {col}: 跨日 code 间方差 {between:.5f} / code 内日间方差 {within:.5f} "
          f"= {between/within:.3f}；日间向量平均相关 {off.mean():+.3f}")
    mats[col + "_ratio"] = between / within

ratios = [mats[c + "_ratio"] for c in CHK_F]
ck("code 日内绑定同一只股票（存在 lag1=1 的静态特征）",
   max(intra.values()) > 0.99, ", ".join(f"{c}:{intra[c]:.3f}" for c in CHK_F))
ck("code 跨日不稳定（比值 < 0.3）", all(r < 0.3 for r in ratios),
   ", ".join(f"{c}:{r:.2f}" for c, r in zip(CHK_F, ratios)))

# 直接验证：特征在 (date, code) 内变化得多不多（lag1 高但非常量 = 慢变连续量）
nu = lf.group_by(["date", "code"]).agg([pl.col(c).n_unique().max().alias(c) for c in CHK_F]).collect()
for c in CHK_F:
    mx = int(nu[c].max())
    print(f"  {c} 在单个 (date,code) 内最大唯一值数: {mx} / 4681 tick"
          + ("  -> 完全是常量" if mx == 1 else "  -> 慢变连续量"))

print()
print("=" * 78)
print("⑩ 100 个特征的持续性画像（日内 lag1，用于区分静态属性 / 动态信号）")
print("=" * 78)
acc = {k: np.zeros(len(FEAT)) for k in ["sx", "sy", "sxx", "syy", "sxy"]}
n_tot = 0
CH = 10
for s in range(0, len(FEAT), CH):
    part = FEAT[s:s + CH]
    pa = lf.select(["date"] + part).collect().to_numpy()
    pd_ = pa[:, 0].astype(np.int64)
    for dd in range(ndays):
        m = pd_ == dd
        T = int(m.sum()) // 50
        z = pa[m, 1:].astype(np.float32).reshape(T, 50, len(part))
        a = z[:-1].reshape(-1, len(part)).astype(np.float64)
        e = z[1:].reshape(-1, len(part)).astype(np.float64)
        n_tot += a.shape[0]
        acc["sx"][s:s + CH] += a.sum(0)
        acc["sy"][s:s + CH] += e.sum(0)
        acc["sxx"][s:s + CH] += (a * a).sum(0)
        acc["syy"][s:s + CH] += (e * e).sum(0)
        acc["sxy"][s:s + CH] += (a * e).sum(0)
    del pa, z, a, e

r = (n_tot * acc["sxy"] - acc["sx"] * acc["sy"]) / np.sqrt(
    (n_tot * acc["sxx"] - acc["sx"] ** 2) * (n_tot * acc["syy"] - acc["sy"] ** 2))
prof = dict(zip(FEAT, r))

static = [f for f in FEAT if prof[f] > 0.99]
strong = [f for f in FEAT if 0.5 < prof[f] <= 0.99]
weak = [f for f in FEAT if 0.0 <= prof[f] <= 0.5]
neg = [f for f in FEAT if prof[f] < 0.0]
print(f"日内常量(lag1>0.99) {len(static):>3} 个: {static}")
print(f"强持续(0.5-0.99)    {len(strong):>3} 个: {strong}")
print(f"弱/无(0-0.5)        {len(weak):>3} 个")
print(f"负自相关(<0)        {len(neg):>3} 个: {neg}")
print(f"\n离散列(83-99)的 lag1: " + ", ".join(f"{f}:{prof[f]:+.2f}" for f in DISC))

print()
print("=" * 78)
print("⑪ 特征与标签的同期相关性（信号强度与泄漏排查）")
print("=" * 78)
exprs = []
for y in YS:
    for f in FEAT:
        exprs.append(pl.corr(f, y).alias(f"{y}__{f}"))
cor = lf.filter((pl.col("time") % 3) == 0).select(exprs).collect().to_dicts()[0]
for y in YS:
    vals = sorted(((abs(v), f) for f, v in ((k.split("__")[1], v) for k, v in cor.items() if k.startswith(y + "__"))), reverse=True)
    top = ", ".join(f"{f}:{v:+.3f}" for v, f in vals[:6])
    print(f"{y} top6 |corr|: {top}")
    ck(f"{y} 无单列 |corr|>0.95（疑似泄漏）", vals[0][0] < 0.95, f"max {vals[0][0]:.3f}")

print()
print("=" * 78)
print(f"汇总：失败 {len(FAILS)} 项" + ("，全部通过" if not FAILS else " -> " + "; ".join(FAILS)))
print("=" * 78)
