#!/usr/bin/env python3
"""把可移动根（backup root）上的模型目录与 aim 注册表对齐。

背景：模型若是用 cp/mv 手工搬到备份盘（而不是 `aim offload`），注册表里的 canonical 仍指向主盘，
主盘上可能只剩符号链接甚至已删除；备份盘上新出现的目录则完全没有登记。本工具：
  1. 已登记但数据实际在备份盘的：canonical 改为 backup 根 + 写入与 `aim offload` 相同结构的 offload 记录
     （status=offline / root / path / source / offloaded_at），之后 `aim list`、`aim offload --list`、`aim offload <id> --restore` 都能正确工作；
  2. 备份盘上未登记的目录：按所在分区的 category 新建条目（id = 目录名，重名加 backup- 前缀）；
  3. 主盘路径写错但数据仍在的：用 --path-fix ID=真实路径 修正；
  4. 主盘与备份盘都找不到数据的：只报告，不动。

用法：
  reconcile_backup.py                      # dry-run，只打印计划
  reconcile_backup.py --apply              # 写回（先复制 registry.json 为 registry.json.pre-reconcile-<时间>）
  reconcile_backup.py --root backup        # 指定可移动根 id（默认取 config.json 里第一个 removable 根）
  reconcile_backup.py --path-fix whisper-large-v3-turbo=~/AI/store/asr/model/whisper-large-v3-turbo
  reconcile_backup.py --ws-category ml-fastvlm=llm/vision   # workspace-archive 下按关键词指定 category
"""
import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

AIM_HOME = Path(os.environ.get("AIM_HOME", Path.home() / ".aim"))
REG = AIM_HOME / "registry.json"
CFG = AIM_HOME / "config.json"
# 备份盘分区 → aim category（与 `aim offload --restore` 落回 store/<category>/<id> 的布局一致）
SECTIONS = [
    ("store/image", "image"), ("store/video", "video"),
    ("store/llm/chat", "llm/chat"), ("store/llm/vision", "llm/vision"), ("store/llm/embedding", "llm/embedding"),
    ("store/asr/model", "asr/model"), ("store/tts/model", "tts/model"), ("store/nli", "nli/seq2seq"),
    ("store/image-gen/checkpoint", "image-gen/checkpoint"), ("store/image-gen/lora", "image-gen/lora"),
    ("store/image-gen/vae", "image-gen/vae"), ("store/image-gen/text-encoder", "image-gen/text-encoder"),
]
SKIP_TOP = {"image", "video", "llm", "asr", "tts", "nli", "hf-cache", "image-gen"}
TOP_LEVEL_CATEGORY = "llm/chat"   # store/<id> 直接落在根下的旧布局（早期 offload）


def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())


def sanitize(s):
    return re.sub(r"[^a-z0-9._-]", "-", s.lower()).strip("-")


def path_stats(p):
    total, fmt = 0, ""
    for f in p.rglob("*"):
        if not f.is_file() or f.name.startswith("._"):
            continue
        try:
            total += f.stat().st_size
        except OSError:
            continue
        s = f.suffix.lower()
        if s == ".safetensors":
            fmt = "safetensors"
        elif s == ".gguf":
            fmt = fmt or "gguf"
        elif s in (".pt", ".pth", ".bin", ".onnx", ".ckpt"):
            fmt = fmt or s.lstrip(".")
    return total, fmt


def source_str(src):
    t, rid = src.get("type", ""), src.get("repo_id", "")
    if t == "huggingface" and rid:
        return f"hf:{rid}"
    if t == "modelscope" and rid:
        return f"ms:{rid}"
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--root", default="", help="可移动根 id（默认 config.json 第一个 removable 根）")
    ap.add_argument("--path-fix", action="append", default=[], metavar="ID=PATH", help="修正主盘错误路径")
    ap.add_argument("--ws-category", action="append", default=[], metavar="KEYWORD=CATEGORY",
                    help="workspace-archive 目录按关键词指定 category")
    a = ap.parse_args()

    cfg = json.load(open(CFG))
    roots = {r["id"]: Path(r["path"]) for r in cfg["roots"]}
    primary_id = min(cfg["roots"], key=lambda r: r.get("priority", 99))["id"]
    primary = roots[primary_id]
    bid = a.root or next((r["id"] for r in cfg["roots"] if r.get("removable")), "")
    if not bid or bid not in roots:
        sys.exit(f"找不到可移动根（--root），config 里的根：{list(roots)}")
    B = roots[bid]
    if not B.exists():
        sys.exit(f"根 {bid} 未挂载：{B}")
    ws_cat = dict(x.split("=", 1) for x in a.ws_category)
    path_fix = {k: Path(v).expanduser() for k, v in (x.split("=", 1) for x in a.path_fix)}

    data = json.load(open(REG))
    models = data["models"]
    by_id = {m["id"]: m for m in models}

    def canonical_abs(m):
        c = m.get("canonical", {})
        return roots.get(c.get("root", primary_id), primary) / c.get("path", "")

    def entry_for_dir(p):
        r = str(p.relative_to(B))
        for m in models:
            c = m.get("canonical", {})
            cp, root = c.get("path", ""), c.get("root", primary_id)
            if root == bid and cp == r:
                return m, "already-backup"
            if root != bid:
                ap_ = canonical_abs(m)
                try:
                    if ap_.is_symlink() and Path(os.readlink(ap_)).resolve() == p.resolve():
                        return m, "symlink"
                except OSError:
                    pass
                # root=store 时 path 相对 store 目录；统一成相对 primary 根的形式再比
                full_rel = cp if root == primary_id else str((roots[root] / cp).relative_to(primary)) if str(roots[root]).startswith(str(primary)) else cp
                if full_rel == r:
                    return m, "same-relpath"
            sp = m.get("source", {}).get("path", "")
            if sp:
                try:
                    spp = Path(sp)
                    if spp.is_symlink() and Path(os.readlink(spp)).resolve() == p.resolve():
                        return m, "source-symlink"
                except OSError:
                    pass
        return None, ""

    targets = []
    for rel, cat in SECTIONS:
        d = B / rel
        if d.is_dir():
            targets += [(x, cat) for x in sorted(d.iterdir()) if x.is_dir() and not x.name.startswith((".", "._"))]
    store = B / "store"
    if store.is_dir():
        targets += [(x, TOP_LEVEL_CATEGORY) for x in sorted(store.iterdir())
                    if x.is_dir() and x.name not in SKIP_TOP and not x.name.startswith(".")]
    wa = B / "workspace-archive"
    if wa.is_dir():
        # 以主盘 ~/workspace 下指向归档目录的符号链接为准
        links = os.popen(f"find {Path.home()}/workspace -maxdepth 7 -type l 2>/dev/null").read().split("\n")
        for l in filter(None, links):
            t = os.readlink(l)
            if t.startswith(str(wa)) and Path(t).is_dir():
                cat = next((v for k, v in ws_cat.items() if k in t), "uncategorized")
                targets.append((Path(t), cat))

    plan = {"fix": [], "new": [], "skip": [], "pathfix": [], "stale": []}
    seen = set()
    for p, cat in targets:
        r = str(p.relative_to(B))
        m, how = entry_for_dir(p)
        if m:
            seen.add(m["id"])
            if how == "already-backup" and m.get("offload", {}).get("status") == "offline":
                plan["skip"].append((m["id"], r))
            else:
                plan["fix"].append((m, r, how))
        else:
            plan["new"].append((p, r, cat))
    for mid, real in path_fix.items():
        m = by_id.get(mid)
        if m and real.exists() and not canonical_abs(m).exists():
            try:
                newp = str(real.relative_to(primary))
            except ValueError:
                newp = str(real)
            plan["pathfix"].append((m, newp))
            seen.add(mid)
    for m in models:
        if m.get("canonical", {}).get("root", primary_id) != bid and m["id"] not in seen:
            ap_ = canonical_abs(m)
            if not ap_.exists() and not ap_.is_symlink():
                plan["stale"].append((m["id"], str(ap_)))

    print(f"=== reconcile {'APPLY' if a.apply else 'DRY-RUN'} === root={bid} ({B}) entries={len(models)} dirs={len(targets)}")
    print(f"\n-- 改为 {bid}+offline（{len(plan['fix'])}）--")
    for m, r, how in plan["fix"]:
        c = m.get("canonical", {})
        print(f"  {m['id']:45s} {c.get('root', '?')}:{c.get('path', '')}  ->  {bid}:{r}   [{how}]")
    print(f"\n-- 新建条目（{len(plan['new'])}）--")
    for p, r, cat in plan["new"]:
        print(f"  {sanitize(p.name):45s} category={cat:22s} {bid}:{r}")
    print(f"\n-- 修正主盘错误路径（{len(plan['pathfix'])}）--")
    for m, newp in plan["pathfix"]:
        c = m.get("canonical", {})
        print(f"  {m['id']:45s} {c.get('root', '?')}:{c.get('path', '')}  ->  {primary_id}:{newp}")
    print(f"\n-- 已对齐，跳过（{len(plan['skip'])}）--")
    for i, r in plan["skip"]:
        print(f"  {i:45s} {r}")
    print(f"\n-- 主盘与备份盘都找不到数据（{len(plan['stale'])}，不动）--")
    for i, ap_ in plan["stale"]:
        print(f"  {i:45s} {ap_}")
    if not a.apply:
        print("\n(dry-run，未写入；加 --apply 执行)")
        return

    bak = REG.with_name(f"registry.json.pre-reconcile-{time.strftime('%Y%m%d-%H%M%S')}")
    shutil.copy2(REG, bak)
    ts = now_iso()
    for m, r, how in plan["fix"]:
        m["canonical"] = {"root": bid, "path": r}
        m["offload"] = {"status": "offline", "root": bid, "path": r, "source": source_str(m.get("source", {})), "offloaded_at": ts}
        if "backup" not in m.setdefault("tags", []):
            m["tags"].append("backup")
    for m, newp in plan["pathfix"]:
        m["canonical"] = {"root": primary_id, "path": newp}
    for p, r, cat in plan["new"]:
        mid = sanitize(p.name)
        if mid in by_id:
            mid = sanitize(f"backup-{p.name}")
        size, fmt = path_stats(p)
        src = {"type": "local", "repo_id": p.name}
        entry = {
            "id": mid, "name": p.name, "source": src, "format": fmt, "size_bytes": size, "category": cat,
            "category_source": "manual", "tags": ["backup"], "canonical": {"root": bid, "path": r},
            "native_cas": False, "engines": [], "provisions": [], "external_links": [], "storage": {},
            "offload": {"status": "offline", "root": bid, "path": r, "source": "", "offloaded_at": ts},
            "added_at": ts,
        }
        models.append(entry)
        by_id[mid] = entry
    with open(REG, "w") as f:
        json.dump({"version": data.get("version", 1), "models": models}, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"\n写回完成：{len(plan['fix'])} 改、{len(plan['new'])} 新、{len(plan['pathfix'])} 路径修正；原注册表备份在 {bak}")


if __name__ == "__main__":
    main()
