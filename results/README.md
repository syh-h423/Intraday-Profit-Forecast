# results/ —— 实验产物

所有文件都是脚本的输出，不是手写表格；`docs/` 里的数字都能在这里找到来源。

| 文件 | 产生方式 | 内容 |
|---|---|---|
| `data_audit.txt` | `experiments/audit_data.py` | 11 组结构检查（行数、行序、类型、float16 溢出、单列相关性），0 项失败 |
| `ablation_12fold.csv` | 消融训练 + 12 折评测 | 7 组单变量消融的折均值/折 sd/验证段分数 |
| `ablation_30epoch.csv` | 同上（30 轮） | `base30 / A_raw30 / A_cont30 / B_noclip30 / B_mse30` |
| `ablation_folds_12fold.json` | 同上 | 逐折分数（每折一个数），做配对 t 检验用 |
| `ablation_folds_30epoch.json` | 同上 | 同上（30 轮） |
| `sweep.csv` | 训练扫描 | 早期 seed 噪声扫描（MLP 基线） |
| `seed_spread.json` | `src/train.py` 换 seed 重训 | 同配置 3 个种子的折均值与验证段分数 |
| `ens_8fold.json` | 8 折集成评测 | 每折 `s1 / s2 / ens` 的分数与三标签 corr，可直接配对 |
| `ens4.json` | 4 成员集成评测 | 每折 `s1–s4 / ens2 / ens3` 与成员两两预测相关 |
| `ens_n.json` | 成员数扫描 | 1–4 个成员在不同折上的分数 |
| `ens_diversity.json` | 成员多样性 | 每折每成员的分数与 corr |
| `evaldays_v7.json` | 参考口径逐日评测 | 推理包在 day 14–19 的逐日 corr/score 与单日耗时 |

## 复算

`ens_8fold.json` 的配对统计（README 与 docs 引用的那组）：

```bash
python - <<'PY'
import json, statistics as st, math
d = json.load(open("results/ens_8fold.json"))
for a, b in [("ens", "s1"), ("ens", "s2")]:
    diffs = [x[a] - x[b] for x in d]
    m, sd = st.fmean(diffs), st.stdev(diffs)
    print(a, b, f"{m:+.4f}", f"t={m/(sd/math.sqrt(len(diffs))):.2f}",
          f"{sum(v > 0 for v in diffs)}/{len(diffs)} 同向")
PY
```

消融的配对检验（同一批 12 折窗口，逐折做差）：

```bash
python - <<'PY'
import json, statistics as st, math
d = json.load(open("results/ablation_folds_30epoch.json"))
base = d["base30"]
for name, folds in d.items():
    if name == "base30":
        continue
    diffs = [a - b for a, b in zip(folds, base)]
    m, sd = st.fmean(diffs), st.stdev(diffs)
    print(f"{name:<10} Δ={m:+.4f} t={m/(sd/math.sqrt(len(diffs))):+.2f} "
          f"{sum(v > 0 for v in diffs)}/{len(diffs)} 同向")
PY
```
