# Primary Store Layout Reconciliation (2026-10-09)

## Scope

Reconciled the primary `/Users/hjma/AI/store` layout with the live AIM registry and
checked known workspace consumers. Model payloads were preserved. Where paths changed,
the old path remains as a symlink to preserve existing consumers.

## Changes

- Moved Qwen3 Embedding 0.6B and 8B into `store/llm/embedding/`; updated both AIM
  canonical paths and corrected their measured sizes. Promoted the 0.6B
  `model.safetensors` from `._____temp/` into the model root.
- Moved Gemma 4 E4B 4-bit/8-bit store payloads into `store/llm/vision/` and updated
  measured sizes. The 4-bit AIM canonical now points to the complete managed store,
  with `native_cas=false` and local resolved revision
  `deb1db712068b1c9f83fb1c97f08c1204b9459a1`; the old Hugging Face snapshot paths still
  resolve through compatibility symlinks.
- Moved FunASR CampPlus to `audio/speaker`, CT-Punc to `audio/punctuation`, Paraformer
  English/Chinese to `asr/model`, and MLX Parakeet, Pipecat Smart Turn, and UsefulSensors
  Moonshine to `asr/model`.
- Moved Amphion MaskGCT and ResembleAI Chatterbox to `tts/model`, Vocos and NVIDIA
  BigVGAN to `tts/vocoder`, and Kyutai Moshiko to `audio/multimodal`. AIM categories and
  category provenance were corrected based on model metadata/model function.
- Fish Audio S2 Pro is classified as `tts/model` from its local model card. Its store
  directory contains metadata only; AIM still reports 0 model bytes, and its native HF
  cache has a dangling snapshot reference.
- Merged the ASR-side F5-TTS tree into `tts/model`. All overlapping files were
  SHA-256-identical; missing variants were added without overwriting existing files.
- Corrected NLI to `store/nli/seq2seq/<model-id>` and updated its AIM canonical path.
- Removed the empty accidental `store/store` directory and the test-only `hf-org-model`
  registry entry, which had no files and referred to a temporary HF cache path.
- Replaced the stale test-placeholder `registry.json.bak` with a copy of the final live
  registry. The old placeholder backup was retained as
  `~/.aim/registry.json.bak.pre-store-layout-20261009-124827`.
- Completed AIM's supported category list to cover all categories in the live registry,
  retaining the legacy `image/lora` category; added a taxonomy regression test.
- Updated AIOS_MVP's Qwen embedding default path and the OMLX symlink to the new
  `llm/embedding` location.

## Verification

- `aim list --json`: 157 records; registry has 157 unique IDs.
- Every primary canonical path under `store/` exists and matches
  `store/<category>/<model-id>`; no mismatches remain.
- Compatibility symlinks were retained at the old paths.
- `pytest -q`: 273 passed. AIOS_MVP `emb_ab.py` passed `py_compile`.
- `aim verify --json` remains non-clean: 80 issues across 22 models (58
  `broken_snapshot_file`, 19 `missing_weight`, 2 `dangling_ref`, 1 `missing_ref`).
  Affected IDs include `hf-qwen-qwen2.5-7b`, `hf-bocciderock-mlx_qwen3_omni_4bit`,
  `hf-fishaudio-s2-pro`, and 19 others. The Gemma 4-bit missing-weight issue was
  resolved by changing its canonical path; the other cache issues were not altered.

## Remaining Boundaries

- There are additional physical model-like directories not represented by an exact AIM
  registry entry. They were left in place because some may be client assets, historical
  copies, or intentional archives; registering or deleting them requires per-model
  provenance and consumer checks.
- Empty `store/video` remains as a category scaffold. Empty or incomplete download
  directories outside the reconciled set were not removed.
- Do not bulk-delete broken Hugging Face cache links based only on `aim verify`; first
  compare with store payloads, external consumers, and any Backup/offload copies.

## Compatibility Link Cleanup (2026-10-09)

- Removed 19 old primary-store category/path compatibility symlinks after the user asked
  to clean migrated paths.
- Hugging Face snapshot files had direct references to some of those aliases. Repointed 81
  affected cache symlinks to files in each model's canonical category directory before
  verification; no model payloads were moved or deleted in this cleanup.
- Kept native cache blob/snapshot links, the XTTS conventional client alias, and three
  primary paths that intentionally link to offline Backup models.
- `aim verify --json` returned to 13 issues, all missing-weight cases.
