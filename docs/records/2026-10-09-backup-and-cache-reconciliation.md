# Backup and Cache Reconciliation (2026-10-09)

## Backup Layout

- Backup root: `/Volumes/Backup/AI`; model store: `/Volumes/Backup/AI/store`.
- Six registered offline LLMs were in the legacy `store/<id>` layout. Their payloads were
  moved into `store/llm/chat/<id>`, and relative symlinks were retained at the former paths:
  `glm-4.5-air-4bit`, `gpt-oss-120b-gguf`, `qwen3-next-80b-a3b-thinking-4bit`,
  `qwen3.5-27b-8bit`, `qwen3.5-35b-a3b-8bit`, and `qwen3.6-35b-a3b-4bit`.
- Updated each corresponding `canonical.path` and `offload.path` in the live registry.
- Corrected `backup-qwen3.6-35b-a3b-uncensored-hauhaucs` category to `llm/vision`,
  matching its existing physical directory.
- A timestamped registry backup was created before edits:
  `~/.aim/registry.json.pre-backup-layout-20261009-131342`.

## Cache Integrity

The initial `aim verify --json` reported 80 issues across 22 models. Complete payloads
were found on Backup for five native Hugging Face cache entries; their AIM canonical and
offline metadata were redirected to these existing payloads, with measured sizes recorded:

- `hf-qwen-qwen2.5-7b` -> `store/llm/chat/hf-qwen-qwen2.5-7b`
- `hf-bocciderock-mlx_qwen3_omni_4bit` -> `store/llm/chat/hf-bocciderock-mlx_qwen3_omni_4bit`
- `hf-google-mt5-small` -> `store/llm/chat/hf-google-mt5-small`
- `hf-mlx-community-gemma-4-12b-it-4bit` -> `store/llm/chat/hf-mlx-community-gemma-4-12b-it-4bit`
- `hf-mistralai-voxtral-small-24b-2507` -> `store/llm/vision/hf-mistralai-voxtral-small-24b-2507`

Fish Audio S2 Pro's full local tree was found at
`/Users/hjma/AI/store/tts/model/fish-checkpoints/s2-pro` (11,011,631,073 bytes). Its
registry canonical was updated from the broken HF cache to this managed path, with
`native_cas=false` and measured size. A registry backup was created before this edit at
`~/.aim/registry.json.pre-fishaudio-cache-repair-20261009-131445`.

The ModelScope WeText tree is present and contains `.fst` finite-state assets. AIM's
native ModelScope verifier previously treated these as missing weights. `.fst` was added
to the recognized weight suffixes and a regression test added in
`tests/test_verify_native.py`.

After these fixes, `aim verify --json` reports 15 issues:

- One dangling cache reference: `hf-alibabasglab-mossformer2_ss_16k`.
- Fourteen missing-weight entries: `hf-facebook-bart-base`, `hf-models-ae`,
  `hf-models-clip_l`, `hf-models-flux1-dev`, `hf-models-flux2-klein-4b-8bit`,
  `hf-models-flux_lustly-ai_v1`, `hf-models-qwen-image-8bit`,
  `hf-models-sd_xl_base_1.0`, `hf-models-sd_xl_refiner_1.0`,
  `hf-models-seedvr2-3b-8bit`, `hf-models-t5xxl_fp16`, `hf-models-z-image-turbo`,
  `hf-models-z-image-turbo-mlx8`, and `hf-models-z-image-turbo-nsfw-v2-mlx8`.

No complete copies for those 15 entries were found in the primary or Backup store. Their
registry entries and cache metadata were retained; no cache files were deleted and missing
weights were not represented as complete.

## Verification

- Every Backup offline registry path exists: 38 checked, 0 missing.
- `aim verify --json`: 15 remaining issues, down from 80.
- `pytest -q tests/test_verify_native.py`: 12 passed.
- `pytest -q`: 274 passed.
- `git diff --check`: clean.

## Follow-up Removal (2026-10-09)

At the user's request, removed the registry entries and incomplete local HF cache
directories for `hf-alibabasglab-mossformer2_ss_16k` (metadata-only cache) and
`hf-facebook-bart-base` (cache without weights). Their registry backup is
`~/.aim/registry.json.pre-remove-models-20261009-134556`. The separate Store model
`hf-alibabasglab-mossformer2-se-48k` was not changed. `aim verify --json` now reports 13
issues, all `missing_weight` on the image-generation entries listed above.

Keep the remaining model descriptions and categories in AIM. Availability should describe
local state only (for example, locally available or locally missing); do not add custom
remote-service fields to the generic AIM registry.

## Compatibility Link Cleanup (2026-10-09)

- Removed six old root-level compatibility symlinks from Backup `store/`; all six target
  category directories remain intact.
- Repointed 81 affected primary Hugging Face cache symlinks away from removed legacy
  category aliases and directly to their current canonical store files.
- The three primary links to offline Backup models were retained; these are active access
  paths, not migration aliases. Native Hugging Face blob/snapshot links and the XTTS client
  alias were also retained.
- `aim verify --json` reports the same 13 missing-weight issues as before the cleanup.
- A separate filesystem scan found 106 dangling HF cache symlinks across 13 repositories.
  They are not links under the removed Store aliases (some point to unavailable local
  copies of offline models), so were left for a separate cache-cleanup decision.
