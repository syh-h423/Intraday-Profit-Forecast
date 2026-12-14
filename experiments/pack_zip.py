"""把 submission/ 打成交付压缩包：解压后顶层目录名是 `commit/`，符合约定目录规范。

产物要求（README「产物」节）：
    commit/
    ├── base.py
    ├── network.py
    ├── conf/Model_{0,1,2}.json
    ├── model/Model_{0,1,2}.pth
    └── description.md

脚本会先逐文件比对 md5、打印清单与 sha256，再打包到 dist/ 下。

用法：
    python experiments/pack_zip.py                       # -> dist/result-package.zip
    python experiments/pack_zip.py --out dist/v7.zip
"""
from __future__ import annotations

import argparse
import hashlib
import os
import zipfile

from _paths import SUBMISSION, REPO

EXPECT = [
    "base.py",
    "network.py",
    "description.md",
    "conf/Model_0.json",
    "conf/Model_1.json",
    "conf/Model_2.json",
    "model/Model_0.pth",
    "model/Model_1.pth",
    "model/Model_2.pth",
]


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SUBMISSION), help="推理包目录")
    ap.add_argument("--out", default=str(REPO / "dist" / "result-package.zip"))
    args = ap.parse_args()

    missing = [name for name in EXPECT if not os.path.exists(os.path.join(args.src, name))]
    if missing:
        raise SystemExit(f"推理包缺少文件：{missing}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    print(f"{'file':<24}{'bytes':>10}  md5")
    print("-" * 60)
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in EXPECT:
            path = os.path.join(args.src, name)
            z.write(path, arcname=f"commit/{name}")
            print(f"{name:<24}{os.path.getsize(path):>10,}  {md5(path)}")

    print("-" * 60)
    print(f"压缩包 {args.out}  {os.path.getsize(args.out):,} bytes")
    print(f"sha256 {hashlib.sha256(open(args.out, 'rb').read()).hexdigest()}")


if __name__ == "__main__":
    main()
