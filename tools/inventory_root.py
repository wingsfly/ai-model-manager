#!/usr/bin/env python3
"""按分区列出某个存储根（默认第一个 removable 根）上的模型目录：大小、文件格式、README 标题、说明、主盘是否留有符号链接。
输出 markdown 到 stdout。

用法：inventory_root.py [--root backup] [--notes notes.json]
  notes.json：{"目录名": "说明文字"} —— 可选，给清单加人工说明列。
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

AIM_HOME = Path(os.environ.get("AIM_HOME", Path.home() / ".aim"))
HOME = Path.home()
EXT = {".safetensors": "safetensors", ".gguf": "gguf", ".pt": "pt", ".pth": "pt", ".bin": "bin",
       ".ckpt": "ckpt", ".onnx": "onnx", ".npz": "npz"}
SECTIONS = [
    ("生图模型", "store/image"), ("生视频模型", "store/video"), ("LLM 对话", "store/llm/chat"),
    ("LLM 视觉/多模态", "store/llm/vision"), ("Embedding", "store/llm/embedding"), ("ASR", "store/asr/model"),
    ("TTS", "store/tts/model"), ("NLI", "store/nli"), ("HF 缓存存档", "store/hf-cache"),
    ("ComfyUI 生图资产 checkpoint", "store/image-gen/checkpoint"), ("ComfyUI 生图资产 lora", "store/image-gen/lora"),
    ("ComfyUI 生图资产 vae", "store/image-gen/vae"), ("ComfyUI 生图资产 text-encoder", "store/image-gen/text-encoder"),
]
SKIP_TOP = {"image", "video", "llm", "asr", "tts", "nli", "hf-cache", "image-gen"}


def du(p):
    out = subprocess.run(["du", "-sk", str(p)], capture_output=True, text=True).stdout.split()
    return int(out[0]) * 1024 if out else 0


def fmt(b):
    return f"{b/1e9:.1f} GB" if b >= 1e9 else f"{b/1e6:.0f} MB"


def formats(p, limit=20000):
    c, n = {}, 0
    for root, dirs, files in os.walk(p):
        dirs[:] = [d for d in dirs if not d.startswith("._")]
        for f in files:
            if f.startswith("._"):
                continue
            n += 1
            e = os.path.splitext(f)[1].lower()
            if e in EXT:
                c[EXT[e]] = c.get(EXT[e], 0) + 1
            if n > limit:
                break
    return ", ".join(f"{k}×{v}" for k, v in sorted(c.items(), key=lambda x: -x[1])) or "-"


def readme_title(p):
    f = Path(p) / "README.md"
    if f.exists():
        try:
            for line in f.read_text(errors="replace").splitlines():
                if line.strip().startswith("# "):
                    return line.strip()[2:][:60]
        except OSError:
            pass
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="")
    ap.add_argument("--notes", default="")
    a = ap.parse_args()
    cfg = json.load(open(AIM_HOME / "config.json"))
    roots = {r["id"]: Path(r["path"]) for r in cfg["roots"]}
    primary = roots[min(cfg["roots"], key=lambda r: r.get("priority", 99))["id"]]
    bid = a.root or next((r["id"] for r in cfg["roots"] if r.get("removable")), "")
    B = roots[bid]
    notes = json.load(open(a.notes)) if a.notes else {}

    def linked(p):
        rel = os.path.relpath(p, B)
        cands = [primary / rel] if rel.startswith("store/") else []
        if rel.startswith("workspace-archive/"):
            cands.append(HOME / "workspace" / rel[len("workspace-archive/"):])
        for c in cands:
            if c.is_symlink():
                return "主盘链接 " + str(c).replace(str(HOME), "~")
        return ""

    def section(title, dirs, label=lambda d: d.name):
        rows = [(label(d), du(d), formats(d), readme_title(d), notes.get(d.name, ""), linked(d))
                for d in dirs if d.is_dir() and not d.name.startswith((".", "._"))]
        if not rows:
            return 0
        total = sum(r[1] for r in rows)
        print(f"\n## {title}（{len(rows)} 项，{fmt(total)}）\n")
        print("| 目录 | 大小 | 文件格式 | README 标题 | 说明 | 主盘链接 |\n|---|---|---|---|---|---|")
        for name, size, f, t, note, l in sorted(rows, key=lambda r: -r[1]):
            print(f"| `{name}` | {fmt(size)} | {f} | {t} | {note} | {l} |")
        return total

    print(f"# 存储根 `{bid}`（{B}）模型清单（{time.strftime('%Y-%m-%d %H:%M')}）\n")
    st = os.statvfs(B)
    print(f"磁盘：总 {st.f_blocks*st.f_frsize/1e9:.0f} GB，余 {st.f_bavail*st.f_frsize/1e9:.0f} GB。\n")
    kids = lambda p: sorted(p.iterdir()) if p.is_dir() else []
    grand = 0
    for title, rel in SECTIONS:
        grand += section(f"{title} {rel}", kids(B / rel))
    grand += section("store 顶层大模型目录", [d for d in kids(B / "store") if d.name not in SKIP_TOP])
    wa = B / "workspace-archive"
    if wa.is_dir():
        links = os.popen(f"find {HOME}/workspace -maxdepth 7 -type l 2>/dev/null").read().split("\n")
        ws = [Path(os.readlink(l)) for l in filter(None, links) if os.readlink(l).startswith(str(wa))]
        grand += section("工程 checkpoint 归档 workspace-archive", ws, label=lambda d: str(d.relative_to(wa)))
    other = [d for d in kids(B) if d.name not in ("store", "workspace-archive")]
    grand += section("其他", other)
    print(f"\n**以上合计约 {fmt(grand)}**\n")


if __name__ == "__main__":
    main()
