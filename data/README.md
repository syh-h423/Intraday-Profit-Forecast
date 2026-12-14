# 数据说明

## 仓库里带了什么

`sample/public_day00.parquet` —— 公开数据集的**第 0 个交易日**，4,681 个 tick × 50 只标的 × 106 列，约 22 MB。

它足以跑通完整链路（加载 → 逐 tick 推理 → 参考口径打分），用于验证代码，不能用于训练有意义的模型：

```bash
python -m src.evaluate --date 0 --device cpu
python -m src.train --label 2 --train-days 0 --val-days 0 --epochs 1
```

## 完整数据为什么不进仓库

| 项目 | 说明 |
|---|---|
| 体积 | `public.parquet` 约 378 MB（解压后 4,681,350 行），超过 GitHub 单文件 100 MB 上限 |
| 归属 | 数据为第三方发布的匿名高频行情，本仓库不转分发；完整数据请自行获取，仓库仅附带单日样例 |

拿到后放到 `data/public.parquet` 即可，代码会自动优先读它：

```bash
# 方式一：放到默认位置
cp <你的下载路径>/public.parquet data/public.parquet

# 方式二：任意位置 + 环境变量
export INTRADAY_DATA=/path/to/public.parquet     # Windows: set INTRADAY_DATA=D:\...\public.parquet
```

## 字段

| 列 | 数量 | 含义 | 类型 |
|---|---|---|---|
| `date` | 1 | 交易日编号 0–19，按时间顺序 | int8 |
| `time` | 1 | 日内 tick 序号，从 0 起连续 | int16 |
| `code` | 1 | 匿名标的 0–49，跨日重新排列 | int8 |
| `f000`–`f082` | 83 | 已标准化的连续特征 | float16 |
| `f083`–`f099` | 17 | 离散特征，取值 {0, 1, 2} | int8 |
| `y0`–`y2` | 3 | 三个已标准化的预测目标 | float32 |

结构核对（行数、行序、每 tick 是否恰好 50 行、缺失与 float16 溢出风险）由 `experiments/audit_data.py` 完成，输出见 `results/data_audit.txt`（0 项失败）。

## 切分

| 用途 | 日期 |
|---|---|
| 训练 | 0–13 |
| 验证 | 14–16 |
| 公开测试（只用于最终自查，不参与任何调参） | 17–19 |

标签在日内相邻 tick 的自相关为 0.69 / 0.93 / 0.97，因此**任何验证都必须按天整块留出**，随机切分会让测试样本的近邻留在训练集里。
