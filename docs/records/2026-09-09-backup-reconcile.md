# 2026-09-09 备份盘迁移、去重与注册表对齐记录

机器：20.3（M4 Max 128 GB）。主根 `~/AI`，可移动根 `backup` = `/Volumes/Backup/AI`（ExFAT，不支持符号/硬链接）。
起因：主盘只剩 12 GiB，图/视频模型与部分 LLM、工程 checkpoint 需要搬到备份盘；搬完后发现 aim 注册表与备份盘严重脱节。

## 一、迁移（cp + 逐字节核对 + 删源留链接）

aim 自带的 `offload` 是 `shutil.move` 后不核对；这次数据量大（>200 GB），改用外部脚本：`cp -R` → `compare_tree.py --cmp`（逐文件大小 + 逐字节 cmp）→ 通过后删源 → 原位置建符号链接指向备份盘（与 aim `organize` 的"move + symlink back"一致，`aim resolve` 与引用旧路径的脚本照常）。

| 批次 | 内容 | 大小 | 去向 |
|---|---|---|---|
| 1 | Wan2.2 T2V-A14B 8-bit | 42.4 GB | `store/video/wan2.2-t2v-a14b-8bit` |
| 1 | LTX-2.3 q8 HF 快照（3 个 transformer 变体 + 2 蒸馏 LoRA + connector/VAE/上采样器） | 87.5 GB | `store/video/ltx-2.3-mlx-q8/`（`cp -RL` 解开 HF 缓存符号链接成普通目录；ltx-2-mlx `--model` 接受本地目录） |
| 2 | fastvlm / texas-trainer qwen7b 融合 / index-tts 工程 checkpoint | 47.4 GB | `workspace-archive/AI/...` |
| 2 | qwen3.8-27b-uncensored-hauhaucs-q4kp、qwen3.8-27b-4bit、spark-x2.5-4b | 43.2 GB | `store/llm/chat/` |

另删主盘 12 个 mt5 训练 `optimizer.pt`（26 GB，最终权重已在备份盘）。主盘可用 12 → 244 GiB。

教训：备份盘曾经 USB 2 Hub 接入，只有 41 MB/s（`ioreg -p IOUSB -l` 里 Device Speed=2）；直插 USB-C 后 Device Speed=4、读 909 MB/s。大拷贝前先看链路。

## 二、去重

备份盘 `ComfyUI/models/{unet,text_encoders}` 里的 flux1-dev（23.8 GB）、t5xxl_fp16（9.8 GB）、clip_l 与 `store/image-gen/` 逐字节相同，删除 ComfyUI 侧副本（当前 ComfyUI Desktop 的 base 是主盘 `~/AI/ComfyUI`，其 models 子目录为空壳，备份盘那份只是旧存档）。备份盘余 28 → 64 GB。

## 三、注册表对齐（tools/reconcile_backup.py）

对齐前：注册表 94 条；备份盘 51 个模型目录里 25 条未登记（含所有 genmedia 图/视频模型、image-gen 资产、mt5 微调、q4kp），25 条已登记但 canonical 仍是主盘或虽在 backup 根却没有 offline 标记，另有 4 条主盘路径写错（`store/asr/` 漏 `model/`、`store/store/` 重复、ws- 条目相对路径错）。

对齐后：119 条；51 条 `canonical.root=backup` + `offload.status=offline`（与 `aim offload` 写出的记录同结构）；`aim offload --list` 列出全部 51 条；`aim offload <id> --restore` 可搬回主盘 `store/<category>/<id>`。新建条目的来源仓用 `tools/set_sources.py` 按 `docs/records/2026-09-09-backup-sources.json` 补正。

命令：

```bash
tools/reconcile_backup.py \
  --ws-category ml-fastvlm=llm/vision --ws-category texas-trainer=llm/chat --ws-category index-tts=tts/model \
  --path-fix whisper-large-v3-turbo=~/AI/store/asr/model/whisper-large-v3-turbo \
  --path-fix embed-qwen3-embedding-0.6b=~/AI/store/embedding/qwen3-embedding-0.6b \
  --path-fix nli-mdeberta-v3-base-mnli-xnli=~/AI/store/nli/mdeberta-v3-base-mnli-xnli \
  --path-fix ws-open-llm-vtuber-sherpa-sensevoice=~/workspace/AI/App/Open-LLM-VTuber/models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 \
  --apply
tools/set_sources.py docs/records/2026-09-09-backup-sources.json --apply
tools/inventory_root.py --notes docs/records/2026-09-09-backup-notes.json > docs/records/2026-09-09-backup-inventory.md
```

## 四、已知限制

- `aim resolve` 对离线模型返回的是它恢复后在主盘应在的位置（aim 设计如此，对 aim 自己 offload 的条目也一样），不是备份盘路径；直接用备份盘路径的工具（mlx-gen webui 等）不受影响。
- ExFAT 上做不了链接，`aim provision --engine comfyui` 只能在主盘完成：先 `aim offload flux1-dev --restore` 再 `aim provision flux1-dev --engine comfyui --subdir unet`。
- 备份盘上 `wan2.1-t2v-1.3b-ref`（5.7 GB，官方参考 transformer）与 `nsfw-wan-1.3b-src`（2.8 GB，原始单文件）是转换核对的中间产物，用户决定保留。
