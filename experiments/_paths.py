"""实验脚本共用的路径解析。

所有脚本都能从任意工作目录直接跑：`sys.path[0]` 是脚本所在目录，
所以 `from _paths import ...` 一定成立。

数据路径优先级：环境变量 INTRADAY_DATA > 仓库 data/public.parquet > 自带样本日。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def data_path() -> Path:
    env = os.environ.get("INTRADAY_DATA")
    if env:
        return Path(env).expanduser()
    full = REPO / "data" / "public.parquet"
    if full.exists():
        return full
    return REPO / "data" / "sample" / "public_day00.parquet"


DATA = data_path()
EVAL = REPO / "src" / "evaluate.py"
SUBMISSION = REPO / "submission"
RUNS = REPO / "runs"          # 训练/评测产物，已被 .gitignore 忽略
RESULTS = REPO / "results"
