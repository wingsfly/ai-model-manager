# AIM Registry 92-Entry Reconciliation (2026-10-09)

## Scope and Method

Compared the preserved 159-entry snapshot `~/.aim/registry.json.bak.preserved-20261009-104152` with the current 68-entry registry. This report lists all 92 IDs absent from the current registry.

For each old canonical/offload path, checked whether it exists and recursively counted readable files by unique `(device,inode)` so HF cache symlinks and hardlinks are not double-counted. Broken/unreadable links are counted. A moved-path check used the same relative path under the configured AIM roots. This verifies filesystem presence and approximate byte totals only; it does not prove loader compatibility or compare every file checksum.

## Summary

- 92 / 92 entries have readable model files; no broken/unreadable file links were found.
- 90 entries are within 3% or 64 MiB of the old recorded size; 2 need size/version review.
- 33 were marked offline on Backup in the preserved registry; 59 were marked online.
- 1 entry has moved from its old path; 1 has a same-source/current-ID alias.
- Restored the missing model state into the live registry after path preflight: 90 entries added, one MossFormer record merged into its existing same-source entry, and two XTTS records consolidated because they resolve to the same physical model tree. The separate legacy XTTS ID is intentionally not retained as a duplicate.

### Items Requiring Special Handling

- `tts_models-multilingual-multi-dataset-xtts_v2`: 同一物理目录的 Coqui 安装名；已将 Coqui provision 合并进 `hf-coqui-xtts-v2`，按实际目录刷新体积为 2,089,351,495 B（22 个唯一文件），不保留重复模型 ID。旧记录为 1,876,049,618 B。
- `qwen3.8-27b-8bit`: 旧路径已不存在，数据位于主盘 `/Users/hjma/AI/store/llm/chat/qwen3.8-27b-8bit`；canonical root 已改为 `primary`，体积按实际文件刷新为 29,531,534,384 B（22 个唯一文件）。
- `huihui-qwen3.8-27b-abliterated-q4kp`: Backup 上数据存在；体积按实际文件刷新为 16,810,714,400 B（1 个唯一文件），保留其 offline 状态和原有分类/标签。
- `hf-alibabasglab-mossformer2-se-48k`: 已将正确的 `audio/enhancement` 分类、canonical 路径和实际体积 221,556,543 B 合并进当前同源 ID `hf-alibabasglab-mossformer2_se_48k`，没有创建第二个同源登记。

## Per-Entry Results

| ID | Category | Old size (GB) | Old state | Measured files / GB | Result | Path checked |
|---|---|---:|---|---:|---|---|
| `backup-qwen3.6-35b-a3b-uncensored-hauhaucs` | `llm/chat` | 44.50 | offline / `backup` | 11 / 44.50 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/store/llm/vision/qwen3.6-35b-a3b-uncensored-hauhaucs-aggressive` |
| `embed-bge-m3` | `llm/embedding` | 4.59 | offline / `backup` | 31 / 4.59 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/store/llm/embedding/bge-m3` |
| `embed-qwen3-embedding-0.6b` | `llm/embedding` | 0.25 | online / `primary` | 13 / 0.25 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/embedding/qwen3-embedding-0.6b` |
| `embed-qwen3-embedding-4b` | `llm/embedding` | 8.06 | offline / `backup` | 20 / 8.06 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/store/llm/embedding/qwen3-embedding-4b` |
| `faster-whisper-large-v3-turbo` | `asr/model` | 1.62 | online / `primary` | 9 / 1.62 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/asr/model/faster-whisper-large-v3-turbo` |
| `fastmetal-5b-qad` | `video` | 19.52 | offline / `backup` | 45 / 19.52 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/store/video/fastmetal-5b-qad` |
| `fish-checkpoints` | `tts/model` | 11.01 | online / `primary` | 41 / 11.01 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/tts/model/fish-checkpoints` |
| `fun-asr-nano-2512` | `asr/model` | 1.68 | online / `primary` | 18 / 1.68 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/asr/model/fun-asr-nano-2512` |
| `gemma3n` | `llm/chat` | 7.55 | online / `primary` | 5 / 7.55 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/llm/chat/gemma3n` |
| `glm-4.5-air-4bit` | `llm/chat` | 60.16 | offline / `backup` | 47 / 60.16 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/store/glm-4.5-air-4bit` |
| `gpt-oss-120b-gguf` | `llm/chat` | 65.82 | offline / `backup` | 17 / 65.82 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/store/gpt-oss-120b-gguf` |
| `granite-speech-5.0-470m-turboctc` | `asr/model` | 0.95 | online / `primary` | 17 / 0.95 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/asr/model/granite-speech-5.0-470m-turboctc` |
| `hf-alibabasglab-mossformer2-se-48k` | `audio/enhancement` | 0.22 | online / `primary` | 7 / 0.22 | 同源登记别名 `hf-alibabasglab-mossformer2_se_48k`；该别名当前登记 0 B / llm/chat，需合并元数据 | `/Users/hjma/AI/store/audio/enhancement/hf-alibabasglab-mossformer2-se-48k` |
| `hf-coqui-xtts-v2` | `tts/model` | 2.09 | online / `primary` | 22 / 2.09 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/tts/model/hf-coqui-xtts-v2` |
| `hf-facebook-nllb-200-distilled-600m` | `translation/model` | 2.48 | online / `primary` | 12 / 2.48 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/translation/model/hf-facebook-nllb-200-distilled-600m` |
| `hf-facebook-w2v-bert-2.0` | `asr/model` | 2.32 | offline / `backup` | 3 / 2.32 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/store/asr/model/hf-facebook-w2v-bert-2.0` |
| `hf-hexgrad-kokoro-82m` | `tts/model` | 0.33 | online / `primary` | 16 / 0.33 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/tts/model/hf-hexgrad-kokoro-82m` |
| `hf-ibm-granite-granite-4.0-1b-speech` | `asr/model` | 4.64 | online / `primary` | 21 / 4.64 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/asr/model/hf-ibm-granite-granite-4.0-1b-speech` |
| `hf-ilintar-moss-soundeffect-gguf` | `audio/generation` | 7.05 | online / `primary` | 7 / 7.05 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/audio/generation/hf-ilintar-moss-soundeffect-gguf` |
| `hf-indexteam-indextts-2` | `tts/model` | 5.90 | online / `primary` | 25 / 5.90 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/tts/model/hf-indexteam-indextts-2` |
| `hf-jonatasgrosman-wav2vec2-large-xlsr-53-chinese-zh-cn` | `asr/model` | 1.28 | offline / `backup` | 5 / 1.28 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/store/asr/model/hf-jonatasgrosman-wav2vec2-large-xlsr-53-chinese-zh-cn` |
| `hf-jonatasgrosman-wav2vec2-large-xlsr-53-japanese` | `asr/model` | 1.27 | offline / `backup` | 5 / 1.27 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/store/asr/model/hf-jonatasgrosman-wav2vec2-large-xlsr-53-japanese` |
| `hf-microsoft-vibevoice-asr-streaming-1.5b` | `asr/model` | 5.65 | online / `primary` | 19 / 5.65 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/asr/model/hf-microsoft-vibevoice-asr-streaming-1.5b` |
| `hf-mlx-community-dialoguesidon-bf16` | `audio/separation` | 0.89 | online / `primary` | 7 / 0.89 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/audio/separation/hf-mlx-community-dialoguesidon-bf16` |
| `hf-mlx-community-moss-tts-nano-100m` | `tts/model` | 0.29 | online / `primary` | 10 / 0.29 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/tts/model/hf-mlx-community-moss-tts-nano-100m` |
| `hf-mlx-community-qwen3-asr-1.7b-8bit` | `asr/model` | 2.47 | online / `primary` | 14 / 2.47 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/asr/model/hf-mlx-community-qwen3-asr-1.7b-8bit` |
| `hf-openbmb-voxcpm2` | `tts/model` | 4.96 | online / `primary` | 9 / 4.96 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/tts/model/hf-openbmb-voxcpm2` |
| `hf-openmoss-team-moss-audio-tokenizer-nano` | `tts/codec` | 0.09 | online / `primary` | 11 / 0.09 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/tts/codec/hf-openmoss-team-moss-audio-tokenizer-nano` |
| `hf-openmoss-team-moss-audio-tokenizer-v2` | `tts/codec` | 8.50 | online / `primary` | 18 / 8.50 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/tts/codec/hf-openmoss-team-moss-audio-tokenizer-v2` |
| `hf-openmoss-team-moss-tts-local-transformer-v1.5` | `tts/model` | 9.12 | online / `primary` | 21 / 9.12 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/tts/model/hf-openmoss-team-moss-tts-local-transformer-v1.5` |
| `hf-qwen-qwen3-asr-1.7b` | `asr/model` | 4.71 | online / `primary` | 40 / 4.71 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/asr/model/hf-qwen-qwen3-asr-1.7b` |
| `hf-sparkaudio-spark-tts-0.5b` | `tts/model` | 3.95 | online / `primary` | 47 / 3.95 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/tts/model/hf-sparkaudio-spark-tts-0.5b` |
| `hf-systran-faster-whisper-large-v2` | `asr/model` | 3.09 | offline / `backup` | 4 / 3.09 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/store/asr/model/hf-systran-faster-whisper-large-v2` |
| `hf-xiaomimimo-mimo-audio-7b-instruct` | `audio/multimodal` | 16.05 | online / `primary` | 17 / 16.05 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/audio/multimodal/hf-xiaomimimo-mimo-audio-7b-instruct` |
| `hf-xiaomimimo-mimo-audio-tokenizer` | `audio/codec` | 3.91 | online / `primary` | 7 / 3.91 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/audio/codec/hf-xiaomimimo-mimo-audio-tokenizer` |
| `huihui-qwen3.8-27b-abliterated-q4kp` | `llm/chat` | 17.92 | offline / `backup` | 1 / 16.81 | 文件存在但与旧记录体积不符；先核实版本/统计口径，再恢复 | `/Volumes/Backup/AI/store/llm/chat/huihui-qwen3.8-27b-abliterated` |
| `huihui-qwen3.8-27b-abliterated-q6kp` | `llm/chat` | 25.92 | offline / `backup` | 1 / 25.92 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/store/llm/chat/qwen3.8-27b-uncensored-hauhaucs-q6kp` |
| `llava-phi3` | `llm/chat` | 2.93 | offline / `backup` | 6 / 2.93 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/store/llm/chat/llava-phi3` |
| `lora-qwen-image-nsfw` | `image/lora` | 0.19 | online / `primary` | 10 / 0.19 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/image/lora/lora-qwen-image-nsfw` |
| `lora-zimage-nsfw-master` | `image/lora` | 1.24 | online / `primary` | 7 / 1.24 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/image/lora/lora-zimage-nsfw-master` |
| `ltx-2.3-mlx-q8` | `video` | 87.51 | offline / `backup` | 46 / 87.51 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/store/video/ltx-2.3-mlx-q8` |
| `moshika-mlx-q4` | `audio/realtime` | 5.19 | online / `primary` | 8 / 5.19 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/audio/realtime/moshika-mlx-q4` |
| `moss-music-8b-thinking-4bit` | `audio/music-analysis` | 6.03 | online / `primary` | 16 / 6.03 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/audio/music-analysis/moss-music-8b-thinking-4bit` |
| `moss-transcribe-diarize` | `asr/model` | 1.83 | online / `primary` | 23 / 1.83 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/asr/model/moss-transcribe-diarize` |
| `ms-funaudiollm-fun-cosyvoice3-0.5b-2512` | `tts/model` | 9.75 | online / `primary` | 20 / 9.75 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/tts/model/ms-funaudiollm-fun-cosyvoice3-0.5b-2512` |
| `ms-iic-cosyvoice-300m-sft` | `tts/model` | 5.75 | online / `primary` | 19 / 5.75 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/tts/model/ms-iic-cosyvoice-300m-sft` |
| `ms-iic-sensevoicesmall` | `asr/model` | 0.94 | online / `primary` | 22 / 0.94 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/asr/model/ms-iic-sensevoicesmall` |
| `ms-pengzhendong-fireredasr-aed-l` | `asr/model` | 4.68 | online / `primary` | 10 / 4.68 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/asr/model/ms-pengzhendong-fireredasr-aed-l` |
| `ms-pengzhendong-wetext` | `tts/text-normalizer` | 0.05 | online / `primary` | 44 / 0.05 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/.cache/modelscope/hub/models/pengzhendong/wetext` |
| `mt5-finetuned-v13` | `llm/chat` | 1.22 | offline / `backup` | 8 / 1.22 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/store/llm/chat/mt5-finetuned-v13` |
| `mt5-finetuned-v15b` | `llm/chat` | 1.22 | offline / `backup` | 8 / 1.22 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/store/llm/chat/mt5-finetuned-v15b` |
| `mt5-finetuned-v19` | `llm/chat` | 1.22 | offline / `backup` | 8 / 1.22 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/store/llm/chat/mt5-finetuned-v19` |
| `mt5-finetuned-v20` | `llm/chat` | 1.22 | offline / `backup` | 8 / 1.22 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/store/llm/chat/mt5-finetuned-v20` |
| `nemotron-3.5-asr-streaming-0.6b-8bit` | `asr/model` | 0.76 | online / `primary` | 9 / 0.76 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/asr/model/nemotron-3.5-asr-streaming-0.6b-8bit` |
| `nli-mdeberta-v3-base-mnli-xnli` | `nli/seq2seq` | 2.59 | online / `primary` | 15 / 2.59 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/nli/mdeberta-v3-base-mnli-xnli` |
| `nsfw-wan-1.3b-src` | `video` | 2.84 | offline / `backup` | 3 / 2.84 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/store/video/nsfw-wan-1.3b-src` |
| `nsfw-wan2.1-t2v-1.3b` | `video` | 14.47 | offline / `backup` | 26 / 14.47 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/store/video/nsfw-wan2.1-t2v-1.3b` |
| `qwen3-8b-q4` | `llm/chat` | 5.03 | online / `primary` | 1 / 5.03 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/llm/chat/qwen3-8b-q4` |
| `qwen3-asr-0.6b-8bit` | `asr/model` | 1.01 | online / `primary` | 14 / 1.01 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/asr/model/qwen3-asr-0.6b-8bit` |
| `qwen3-embedding-8b-mxfp8` | `llm/embedding` | 7.82 | online / `primary` | 25 / 7.82 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/llm/chat/qwen3-embedding-8b-mxfp8` |
| `qwen3-forcedaligner-0.6b-8bit` | `asr/model` | 1.28 | online / `primary` | 14 / 1.28 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/asr/model/qwen3-forcedaligner-0.6b-8bit` |
| `qwen3-next-80b-a3b-thinking-4bit` | `llm/chat` | 44.86 | offline / `backup` | 47 / 44.86 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/store/qwen3-next-80b-a3b-thinking-4bit` |
| `qwen3-tts-12hz-0.6b-customvoice-8bit` | `tts/model` | 1.97 | online / `primary` | 17 / 1.97 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/tts/model/qwen3-tts-12hz-0.6b-customvoice-8bit` |
| `qwen3-vl-embedding-2b` | `llm/embedding` | 4.27 | online / `primary` | 21 / 4.27 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/llm/embedding/qwen3-vl-embedding-2b` |
| `qwen3-vl-embedding-8b` | `llm/embedding` | 16.31 | online / `primary` | 25 / 16.31 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/llm/embedding/qwen3-vl-embedding-8b` |
| `qwen3.5-27b-8bit` | `llm/chat` | 29.53 | offline / `backup` | 77 / 29.53 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/store/qwen3.5-27b-8bit` |
| `qwen3.5-35b-a3b-8bit` | `llm/chat` | 37.75 | offline / `backup` | 85 / 37.75 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/store/qwen3.5-35b-a3b-8bit` |
| `qwen3.6-35b-a3b-4bit` | `llm/chat` | 20.43 | offline / `backup` | 37 / 20.43 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/store/qwen3.6-35b-a3b-4bit` |
| `qwen3.8-27b-4bit` | `llm/chat` | 16.08 | offline / `backup` | 37 / 16.08 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/store/llm/chat/qwen3.8-27b-4bit` |
| `qwen3.8-27b-8bit` | `llm/chat` | 29.53 | online / `backup`; moved | 22 / 29.53 | 旧路径缺失，已在主/其他 root 找到数据；需确认迁移后恢复登记 | `/Users/hjma/AI/store/llm/chat/qwen3.8-27b-8bit` |
| `qwen3.8-27b-uncensored-hauhaucs-q4kp` | `llm/chat` | 18.85 | offline / `backup` | 4 / 18.85 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/store/llm/chat/qwen3.8-27b-uncensored-hauhaucs-q4kp` |
| `sam-audio-small` | `audio/separation` | 2.41 | online / `primary` | 8 / 2.41 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/audio/separation/sam-audio-small` |
| `sherpa-onnx-zipformer-zh-en` | `asr/model` | 0.62 | online / `primary` | 45 / 0.62 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/asr/model/sherpa-onnx-zipformer-zh-en` |
| `spark-tts-0.5b` | `tts/model` | 3.95 | online / `primary` | 147 / 3.96 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/tts/model/spark-tts-0.5b` |
| `spark-x2.5-4b` | `llm/chat` | 8.24 | offline / `backup` | 56 / 8.24 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/store/llm/chat/spark-x2.5-4b` |
| `torch-utmos22_strong_step7459_v1` | `audio/quality` | 0.41 | online / `primary` | 1 / 0.41 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/.cache/torch/hub/checkpoints/utmos22_strong_step7459_v1.pt` |
| `tts_models-en-ljspeech-tacotron2-ddc` | `tts/model` | 0.11 | online / `primary` | 2 / 0.11 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/tts/model/tts_models-en-ljspeech-tacotron2-ddc` |
| `tts_models-multilingual-multi-dataset-xtts_v2` | `tts/model` | 1.88 | online / `primary` | 22 / 2.09 | 文件存在但与旧记录体积不符；先核实版本/统计口径，再恢复 | `/Users/hjma/AI/store/tts/model/tts_models-multilingual-multi-dataset-xtts_v2` |
| `url-nemotron-3-diarization-q8-0-gguf` | `audio/diarization` | 0.11 | online / `primary` | 1 / 0.11 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/audio/diarization/url-nemotron-3-diarization-q8-0-gguf` |
| `url-silero-vad-v6.2.3-onnx` | `audio/vad` | 0.00 | online / `primary` | 1 / 0.00 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/audio/vad/url-silero-vad-v6.2.3-onnx` |
| `url-smart-turn-v3.2-cpu-onnx` | `audio/turn-detection` | 0.01 | online / `primary` | 1 / 0.01 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/audio/turn-detection/url-smart-turn-v3.2-cpu-onnx` |
| `vocoder_models-en-ljspeech-hifigan_v2` | `tts/vocoder` | 0.00 | online / `primary` | 2 / 0.00 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/tts/vocoder/vocoder_models-en-ljspeech-hifigan_v2` |
| `voxtral-mini-4b-realtime-2602-4bit` | `asr/model` | 3.15 | online / `primary` | 9 / 3.15 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/asr/model/voxtral-mini-4b-realtime-2602-4bit` |
| `wan2.1-t2v-1.3b-ref` | `video` | 5.68 | offline / `backup` | 6 / 5.68 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/store/video/wan2.1-t2v-1.3b-ref` |
| `wan2.2-t2v-a14b-8bit` | `video` | 42.44 | offline / `backup` | 73 / 42.44 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/store/video/wan2.2-t2v-a14b-8bit` |
| `wan2.2-ti2v-5b-8bit` | `video` | 18.19 | offline / `backup` | 58 / 18.19 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/store/video/wan2.2-ti2v-5b-8bit` |
| `whisper-large-v3-turbo` | `asr/model` | 1.62 | online / `primary` | 1 / 1.62 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/asr/model/whisper-large-v3-turbo` |
| `whisper-large-v3-turbo-pt` | `asr/model` | 1.62 | online / `primary` | 1 / 1.62 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/AI/store/asr/model/whisper-large-v3-turbo-pt` |
| `ws-fastvlm-checkpoints` | `llm/vision` | 26.31 | offline / `backup` | 65 / 26.31 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/workspace-archive/AI/MMM/ml-fastvlm/checkpoints` |
| `ws-index-tts-checkpoints` | `tts/model` | 5.90 | offline / `backup` | 48 / 5.90 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/workspace-archive/AI/Audio/index-tts/checkpoints` |
| `ws-open-llm-vtuber-sherpa-sensevoice` | `asr/model` | 1.18 | online / `primary` | 11 / 1.18 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Users/hjma/workspace/AI/App/Open-LLM-VTuber/models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17` |
| `ws-texas-trainer-qwen7b-sft` | `llm/chat` | 15.24 | offline / `backup` | 20 / 15.24 | 文件存在，文件量与旧记录相符；可作为恢复登记候选 | `/Volumes/Backup/AI/workspace-archive/AI/Practics/texas-trainer/artifacts/sft/qwen7b-nlhe-v1-fused` |

## Restoration Record

- Live registry now has 158 unique IDs. 90 of the missing records were added; MossFormer was merged into its existing same-source record. The XTTS Coqui install-name record was merged into `hf-coqui-xtts-v2` because both paths resolve to the same model tree. Thus the old snapshot has 157 IDs represented as IDs; two legacy IDs are intentionally represented by the two merged entries rather than duplicated.
- The current-only `hf-org-model` entry was left untouched.
- Gemma E4B description was updated to `Instruction-tuned multimodal Gemma 4 E4B model in 4-bit MLX format.`
- Before writing, the prior live registry and its current `.bak` were copied to `registry.json.pre-restore-92-20261009-123834` and `registry.json.bak.pre-restore-92-20261009-123834` under `~/.aim`. The preserved 159-entry snapshot was not modified.
- No model files were moved, copied, or deleted as part of restoration.

## Registry Count Change Analysis

- The live registry had 68 entries, while the preserved snapshot had 159; 67 IDs overlapped, the current registry had one additional `hf-org-model`, and 92 historical IDs were absent.
- The immediate `.bak` captured only the 1,329-byte placeholder registry immediately before the 68-entry file was written. The one-second timestamp sequence strongly indicates a whole-registry replacement/write, not a natural sequence of model removals. It does not identify which exact command or process performed the write; available local shell history predates it.
- A test-like `hf-org-model` entry in both the pre-write `.bak` and current registry is consistent with a test/demo registry being directed at the real `~/.aim` location or copied over it. The repository's current `tests/conftest.py` explicitly redirects `AIM_HOME` to a temporary directory, and the download E2E tests use a temporary home, so the checked-in test suite is not established as the cause. Another script/CLI invocation or an external test remains possible, not proven.
- The restored registry combines the 68-entry live state with reconciled historical model data instead of restoring the old snapshot wholesale. Preserve the new pre-restoration backups and inspect registry-writing commands/scripts for an accidental production `AIM_HOME`/registry path before attributing the incident to a specific tool.
