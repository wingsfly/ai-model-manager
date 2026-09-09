# 存储根 `backup`（/Volumes/Backup/AI）模型清单（2026-09-09 12:31）

磁盘：总 1000 GB，余 64 GB。


## 生图模型 store/image（6 项，97.7 GB）

| 目录 | 大小 | 文件格式 | README 标题 | 说明 | 主盘链接 |
|---|---|---|---|---|---|
| `z-image-turbo` | 32.9 GB | safetensors×7 | 1. Load the pipeline | Z-Image Turbo 原仓（fp32 transformer + Qwen3-4B 编码器），只在重新量化时需要 |  |
| `qwen-image-8bit` | 29.5 GB | safetensors×16 | qwen-image-8bit | Qwen-Image 8-bit（webui 在用；中文文字最强） |  |
| `z-image-turbo-mlx8` | 11.0 GB | safetensors×7 | z-image-turbo-mlx8 | Z-Image Turbo 8-bit MLX 运行版（webui 在用） |  |
| `z-image-turbo-nsfw-v2-mlx8` | 11.0 GB | safetensors×7 | z-image-turbo-nsfw-v2-mlx8 | tewea NSFW v2 微调 8-bit（webui 在用；与原版差异极小） |  |
| `flux2-klein-4b-8bit` | 8.6 GB | safetensors×5 | flux.2-klein-4b-8bit | FLUX.2 klein 4B 8-bit（webui 在用） |  |
| `seedvr2-3b-8bit` | 4.7 GB | safetensors×3 | seedvr2-3b-8bit | SeedVR2-3B 放大/修复（mlxgen upscale） |  |

## 生视频模型 store/video（7 项，190.7 GB）

| 目录 | 大小 | 文件格式 | README 标题 | 说明 | 主盘链接 |
|---|---|---|---|---|---|
| `ltx-2.3-mlx-q8` | 87.5 GB | safetensors×13 | dgrauet/ltx-2.3-mlx-q8 | LTX-2.3 q8：transformer dev/distilled/distilled-1.1 各 20.6 GB + 蒸馏 LoRA×2 + connector/VAE/上采样器（webui 在用，本地目录加载） |  |
| `wan2.2-t2v-a14b-8bit` | 42.5 GB | safetensors×20 | wan2.2-t2v-a14b-diffusers-8bit | Wan2.2 T2V-A14B 8-bit MoE（webui 在用） |  |
| `fastmetal-5b-qad` | 19.5 GB | safetensors×5 | FastMetal-5B-QAD | FastMetal-5B-QAD 蒸馏视频（fastvideo venv，最快） |  |
| `wan2.2-ti2v-5b-8bit` | 18.2 GB | safetensors×7 | wan2.2-ti2v-5b-diffusers-8bit | Wan2.2 TI2V-5B 8-bit 非蒸馏（webui 在用；其 umT5 编码器也被 NSFW Wan 复用） |  |
| `nsfw-wan2.1-t2v-1.3b` | 14.5 GB | safetensors×5 |  | NSFW_Wan_1.3b exp_e14 组装目录：转换后的 transformer + umT5 + wan21 VAE（webui 在用） |  |
| `wan2.1-t2v-1.3b-ref` | 5.7 GB | safetensors×2 |  | 官方 Wan2.1-T2V-1.3B diffusers transformer，仅作键名转换核对基准 |  |
| `nsfw-wan-1.3b-src` | 2.8 GB | safetensors×1 |  | NSFW_Wan_1.3b 原始单文件 + prompting-guide.json |  |

## LLM 对话 store/llm/chat（14 项，146.9 GB）

| 目录 | 大小 | 文件格式 | README 标题 | 说明 | 主盘链接 |
|---|---|---|---|---|---|
| `qwen3.8-27b-uncensored-hauhaucs-q6kp` | 25.9 GB | gguf×1 |  | GGUF q6，规划模型测试用 |  |
| `hf-bocciderock-mlx_qwen3_omni_4bit` | 21.7 GB | safetensors×5 |  | Qwen3-Omni 4bit MLX |  |
| `qwen3.8-27b-uncensored-hauhaucs-q4kp` | 18.9 GB | gguf×2 |  | GGUF q4，2026-09-09 从主盘迁来，主盘留链接 | 主盘链接 ~/AI/store/llm/chat/qwen3.8-27b-uncensored-hauhaucs-q4kp |
| `huihui-qwen3.8-27b-abliterated` | 16.8 GB | gguf×1 |  | GGUF，hh-server-start.sh 引用 |  |
| `qwen3.8-27b-4bit` | 16.1 GB | safetensors×3 | mlx-community/Qwen3.8-27B-4bit | MLX 4-bit，2026-09-09 从主盘迁来（规划 A/B 测试） | 主盘链接 ~/AI/store/llm/chat/qwen3.8-27b-4bit |
| `hf-qwen-qwen2.5-7b` | 15.2 GB | safetensors×4 | Qwen2.5-7B |  |  |
| `hf-mlx-community-gemma-4-12b-it-4bit` | 11.0 GB | safetensors×3 |  |  |  |
| `spark-x2.5-4b` | 8.2 GB | safetensors×5 | Spark-X2.5 | Spark-X2.5-4B，自定义架构（已定不入选），2026-09-09 迁来 | 主盘链接 ~/AI/store/llm/chat/spark-x2.5-4b |
| `hf-google-mt5-small` | 5.2 GB | onnx×4, bin×1 |  |  |  |
| `llava-phi3` | 2.9 GB | gguf×1 |  |  |  |
| `mt5-finetuned-v13` | 1.2 GB | safetensors×1, bin×1 |  |  |  |
| `mt5-finetuned-v15b` | 1.2 GB | safetensors×1, bin×1 |  |  |  |
| `mt5-finetuned-v19` | 1.2 GB | safetensors×1, bin×1 |  |  |  |
| `mt5-finetuned-v20` | 1.2 GB | safetensors×1, bin×1 |  |  |  |

## LLM 视觉/多模态 store/llm/vision（2 项，93.1 GB）

| 目录 | 大小 | 文件格式 | README 标题 | 说明 | 主盘链接 |
|---|---|---|---|---|---|
| `hf-mistralai-voxtral-small-24b-2507` | 48.5 GB | safetensors×11 | Voxtral Small 1.0 (24B) - 2507 | Voxtral Small 24B（aim offload） |  |
| `qwen3.6-35b-a3b-uncensored-hauhaucs-aggressive` | 44.5 GB | gguf×2 |  | GGUF 去限制版 |  |

## Embedding store/llm/embedding（2 项，12.7 GB）

| 目录 | 大小 | 文件格式 | README 标题 | 说明 | 主盘链接 |
|---|---|---|---|---|---|
| `qwen3-embedding-4b` | 8.1 GB | safetensors×2 | Qwen3-Embedding-4B |  |  |
| `bge-m3` | 4.6 GB | pt×2, bin×1, onnx×1 | BGE-M3 ([paper](https://arxiv.org/pdf/2402.03216.pdf), [code |  |  |

## ASR store/asr/model（4 项，8.0 GB）

| 目录 | 大小 | 文件格式 | README 标题 | 说明 | 主盘链接 |
|---|---|---|---|---|---|
| `hf-systran-faster-whisper-large-v2` | 3.1 GB | bin×1 |  |  |  |
| `hf-facebook-w2v-bert-2.0` | 2.3 GB | safetensors×1 |  |  |  |
| `hf-jonatasgrosman-wav2vec2-large-xlsr-53-chinese-zh-cn` | 1.3 GB | bin×1 |  |  |  |
| `hf-jonatasgrosman-wav2vec2-large-xlsr-53-japanese` | 1.3 GB | bin×1 |  |  |  |

## HF 缓存存档 store/hf-cache（3 项，24.4 GB）

| 目录 | 大小 | 文件格式 | README 标题 | 说明 | 主盘链接 |
|---|---|---|---|---|---|
| `models--microsoft--Phi-4-multimodal-instruct` | 11.2 GB | safetensors×4 |  | aim offload 的 HF 缓存存档 |  |
| `models--mistralai--Voxtral-Mini-3B-2507` | 9.4 GB | safetensors×3 |  | aim offload 的 HF 缓存存档 |  |
| `models--facebook--mms-1b-all` | 3.9 GB | safetensors×2 |  | aim offload 的 HF 缓存存档 |  |

## ComfyUI 生图资产 checkpoint store/image-gen/checkpoint（3 项，36.8 GB）

| 目录 | 大小 | 文件格式 | README 标题 | 说明 | 主盘链接 |
|---|---|---|---|---|---|
| `flux1-dev` | 23.8 GB | safetensors×1 |  | FLUX.1-dev 全量（ComfyUI 侧重复副本已于 2026-09-09 删除） |  |
| `sd_xl_base_1.0` | 6.9 GB | safetensors×1 |  |  |  |
| `sd_xl_refiner_1.0` | 6.1 GB | safetensors×1 |  |  |  |

## ComfyUI 生图资产 lora store/image-gen/lora（1 项，346 MB）

| 目录 | 大小 | 文件格式 | README 标题 | 说明 | 主盘链接 |
|---|---|---|---|---|---|
| `flux_lustly-ai_v1` | 346 MB | safetensors×1 |  |  |  |

## ComfyUI 生图资产 vae store/image-gen/vae（1 项，336 MB）

| 目录 | 大小 | 文件格式 | README 标题 | 说明 | 主盘链接 |
|---|---|---|---|---|---|
| `ae` | 336 MB | safetensors×1 |  |  |  |

## ComfyUI 生图资产 text-encoder store/image-gen/text-encoder（2 项，10.0 GB）

| 目录 | 大小 | 文件格式 | README 标题 | 说明 | 主盘链接 |
|---|---|---|---|---|---|
| `t5xxl_fp16` | 9.8 GB | safetensors×1 |  | FLUX 文本编码器（ComfyUI 侧重复副本已删除） |  |
| `clip_l` | 246 MB | safetensors×1 |  | FLUX 文本编码器（ComfyUI 侧重复副本已删除） |  |

## store 顶层大模型目录（6 项，258.6 GB）

| 目录 | 大小 | 文件格式 | README 标题 | 说明 | 主盘链接 |
|---|---|---|---|---|---|
| `gpt-oss-120b-gguf` | 65.8 GB | gguf×3 | gpt-oss-120b | aim offload |  |
| `glm-4.5-air-4bit` | 60.2 GB | safetensors×12 | mlx-community/GLM-4.5-Air-4bit | aim offload（omlx） |  |
| `qwen3-next-80b-a3b-thinking-4bit` | 44.9 GB | safetensors×9 | mlx-community/Qwen3-Next-80B-A3B-Thinking-4bit | aim offload（omlx） |  |
| `qwen3.5-35b-a3b-8bit` | 37.8 GB | safetensors×8 | mlx-community/Qwen3.5-35B-A3B-8bit | aim offload（omlx） |  |
| `qwen3.5-27b-8bit` | 29.5 GB | safetensors×6 | mlx-community/Qwen3.5-27B-8bit | aim offload |  |
| `qwen3.6-35b-a3b-4bit` | 20.4 GB | safetensors×4 | mlx-community/Qwen3.6-35B-A3B-4bit | aim offload |  |

## 工程 checkpoint 归档 workspace-archive（3 项，47.5 GB）

| 目录 | 大小 | 文件格式 | README 标题 | 说明 | 主盘链接 |
|---|---|---|---|---|---|
| `AI/MMM/ml-fastvlm/checkpoints` | 26.3 GB | safetensors×8, bin×5 |  |  | 主盘链接 ~/workspace/AI/MMM/ml-fastvlm/checkpoints |
| `AI/Practics/texas-trainer/artifacts/sft/qwen7b-nlhe-v1-fused` | 15.2 GB | safetensors×3 |  |  | 主盘链接 ~/workspace/AI/Practics/texas-trainer/artifacts/sft/qwen7b-nlhe-v1-fused |
| `AI/Audio/index-tts/checkpoints` | 5.9 GB | pt×5, safetensors×1 |  |  | 主盘链接 ~/workspace/AI/Audio/index-tts/checkpoints |

## 其他（2 项，9.0 GB）

| 目录 | 大小 | 文件格式 | README 标题 | 说明 | 主盘链接 |
|---|---|---|---|---|---|
| `ComfyUI` | 9.0 GB | npz×4, pt×2 |  |  |  |
| `omlx` | 1 MB | - |  |  |  |

**以上合计约 936.0 GB**

