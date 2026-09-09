#!/usr/bin/env python3
"""按 JSON 映射批量设置注册表条目的来源（source）并同步 offload.source。

reconcile_backup.py 新建的条目来源只能写成 local；本工具用一份人工核对过的映射补上真实下载仓，
之后 `aim info` 给出的重下命令、`aim offload --restore` 失败时的提示才是对的。

映射文件格式（JSON 对象，id → 来源）：
  {
    "ltx-2.3-mlx-q8": {"type": "huggingface", "repo_id": "dgrauet/ltx-2.3-mlx-q8"},
    "nsfw-wan2.1-t2v-1.3b": {"type": "local", "note": "组装目录：转换键名 + umT5/VAE"}
  }
用法：set_sources.py <mapping.json> [--apply]
"""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

REG = Path(os.environ.get("AIM_HOME", Path.home() / ".aim")) / "registry.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mapping")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    mapping = json.load(open(a.mapping))
    data = json.load(open(REG))
    changed, missing = [], []
    for m in data["models"]:
        src = mapping.get(m["id"])
        if not src:
            continue
        new = {"type": src.get("type", "local"), "repo_id": src.get("repo_id", m["id"])}
        if src.get("note"):
            new["note"] = src["note"]
        off_src = f"hf:{new['repo_id']}" if new["type"] == "huggingface" else (f"ms:{new['repo_id']}" if new["type"] == "modelscope" else "")
        changed.append((m["id"], m.get("source"), new))
        m["source"] = new
        if m.get("offload"):
            m["offload"]["source"] = off_src
    missing = sorted(set(mapping) - {c[0] for c in changed})
    for mid, old, new in changed:
        print(f"  {mid:45s} {json.dumps(old, ensure_ascii=False)[:50]:50s} -> {json.dumps(new, ensure_ascii=False)}")
    if missing:
        print(f"映射里有但注册表没有的 id：{missing}")
    if not a.apply:
        print(f"\n(dry-run，{len(changed)} 条待改；加 --apply 执行)")
        return
    bak = REG.with_name(f"registry.json.pre-fixsrc-{time.strftime('%Y%m%d-%H%M%S')}")
    shutil.copy2(REG, bak)
    with open(REG, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"\n已改 {len(changed)} 条；原注册表备份在 {bak}")


if __name__ == "__main__":
    main()
