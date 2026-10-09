# AIM Project and Local Operations Context

Living notes for continuing AIM development and model-management work across sessions.
Update this file when the machine layout, dependencies, important model roles, or external
distribution workflow changes. This is an operational summary, not the model registry.

- Last checked: 2026-10-09
- AIM version reported by the local CLI: `v0.3.0`
- Host context: macOS, user home `/Users/hjma`

## Source of Truth

- The live AIM registry is authoritative for registration, categories, storage paths,
  engine provisions, and online/offline status. Query it with `aim list --json`,
  `aim info <model_id> --json`, and `aim status` rather than copying a full inventory here.
- A registry entry does not prove that all model files are present or usable. Check the
  resolved path, file sizes, and `aim verify` before describing a model as complete.
- Model purpose below is only stated where known. Category is a storage/classification
  label, not evidence that a model is currently used by an application.

## Runtime and Download Tools

- Python: `>=3.10`; `pyproject.toml` declares no Python runtime dependencies. AIM is
  distributed as the single-file CLI `aim.py`.
- Detected source tools on the last check: Hugging Face `hf` and `hfd`, `ollama`,
  `modelscope`, `curl`, `wget`, `python3`, `whisper`, `git`, and `git-lfs`.
- The Civitai downloader `civitdl` was not installed at the last check; install it only
  if Civitai downloads are needed.
- AIM download should delegate to official or established source tooling where possible
  (for example `hf`, ModelScope CLI, Ollama, `curl`/`wget`) rather than introducing a
  parallel downloader. Keep source credentials out of this document and command logs.

## Local Layout and Environment

- AIM primary root: `/Users/hjma/AI`.
- Canonical managed store: `/Users/hjma/AI/store/<category>/<model-id>/`.
- Hugging Face cache: `/Users/hjma/AI/huggingface/hub` (`HF_HOME` is
  `/Users/hjma/AI/huggingface`; `HF_HUB_CACHE` overrides the hub directory).
- Ollama model cache: `/Users/hjma/AI/ollama/models`.
- ModelScope, PyTorch Hub, and Whisper default caches resolve under `~/.cache` unless
  their corresponding environment variables are changed.
- Important root rule: configure AIM's primary root as `/Users/hjma/AI`, not its `store`
  child. AIM constructs category/store paths beneath the root; using `.../AI/store` as
  the root can produce an unintended nested `store/store` destination.
- `OLLAMA_HOST` was observed as `0.0.0.0`. This exposes the Ollama listener beyond
  loopback depending on host networking/firewall; do not change it as part of unrelated
  AIM work, but account for it when diagnosing access or security.
- Never write tokens, proxy passwords, or other secrets into this document. Current
  environment values should be inspected with `aim env show --json`, which masks secrets.

## Current AIM Snapshot

Observed on 2026-10-09 with the local AIM CLI; see the registry-count note below for a
later same-day count change:

- 159 models registered; 3 entries reported zero size in `aim list --json`.
- `aim status` estimated 978.0 GB logical model bytes, 286.0 GB online, and 692.0 GB in
  offline archives. These are registry-derived estimates, not a fresh filesystem audit.
- Primary disk reported 926.4 GB total and 121.8 GB free at that time; these figures are
  volatile and should be refreshed before storage decisions.
- 3 external consumers were registered and 76 models were unprovisioned at that time.
- Registry categories are primarily ASR (`asr/model`), chat LLM (`llm/chat`), TTS
  (`tts/model`), image generation, multimodal/vision, and video. The current exact list
  and paths are available from `aim list --json`.

### Backup Layout and Cache Integrity (2026-10-09)

- Backup AIM root is `/Volumes/Backup/AI`; its model store is
  `/Volumes/Backup/AI/store`. Thirty-eight registry entries are marked offline on this
  root, and all 38 registered offline paths existed at the last verification.
- Six legacy root-level chat model directories were moved under
  `store/llm/chat/`; compatibility symlinks remain at the former paths.
- Five models whose native Hugging Face cache snapshots were broken now point to complete
  Backup payloads: Qwen2.5-7B, Qwen3 Omni, Google mT5-small, Gemma 4 12B, and Voxtral.
  Fish Audio S2 Pro now points to its complete managed tree at
  `store/tts/model/fish-checkpoints/s2-pro`.
- AIM verify fell from 80 issues to 13 after two empty/incomplete model entries and their
  HF cache directories were removed. The remaining 13 are missing-weight image-generation
  entries with no complete payload under primary or Backup; cache metadata and registry
  records were retained rather than deleted. See
  `docs/records/2026-10-09-backup-and-cache-reconciliation.md` for affected IDs and scope.
- ModelScope `.fst` assets are now accepted as valid model weights by `aim verify`, with a
  regression test for the WeText text-normalization model.

### Registry Count Change (2026-10-09)

- A later read-only check found 68 entries in both `~/.aim/registry.json` and
  `aim list --json`; `aim` resolves to this repository's `aim.py`, and no `AIM_HOME`
  override was set.
- `~/.aim/registry.json.bak.preserved-20261009-104152` contains the earlier 159-entry
  registry. Of those IDs, 67 remain in the current registry and 92 do not; the current
  registry has one extra ID, `hf-org-model`. The Gemma E4B entry is present in both.
- The automatic `registry.json.bak` timestamped 12:00:57 contains only the test-like
  placeholder `hf-org-model`; `registry.json` was written at 12:00:58 with 68 entries.
  This is evidence that the registry was replaced/rebuilt from a reduced or test-derived
  state, not a different CLI path. The local shell history is older, so the exact command
  or process cannot be established from available records.
- Of the 92 missing entries, the preserved registry marked 33 as offline and 59 as online.
  A filesystem reconciliation found all model trees; 90 records were restored, the
  MossFormer same-source entry was merged into its current ID, and the two XTTS records
  were consolidated because they share one physical model tree. The current-only
  `hf-org-model` was left untouched. The live registry now has 158 unique IDs.
- A read-only filesystem reconciliation found data for all 92: 90 match the old recorded
  size within tolerance, one moved to the primary root, one has a current same-source ID
  alias, and two have size differences requiring review. Those discrepancies were
  reconciled by using measured physical file sizes. Full per-entry findings and the
  restoration record are in `docs/records/2026-10-09-aim-registry-reconciliation.md`.
- The immediate pre-write backup contained only the test-like `hf-org-model` placeholder,
  and its timestamp is one second before the 68-entry registry write. This points to a
  whole-file replacement/rebuild. Although that placeholder is consistent with a test/demo
  registry, this repository's current tests redirect AIM_HOME to temporary directories;
  no checked-in test is established as the cause. Available history does not prove the
  exact command or process.

### Models with Known Context

| Model | Current registry context | Known purpose / handling |
|---|---|---|
| `mlx-community/gemma-3-12b-it-4bit` | Registered as `llm/vision`; canonical path `/Users/hjma/AI/store/llm/vision/hf-mlx-community-gemma-3-12b-it-4bit` | Local MLX 4-bit multimodal model; moved into AIM's category-based store for shared model management. |
| `mlx-community/gemma-4-E4B-it-4bit` | Category `llm/vision`; AIM canonical is `/Users/hjma/AI/store/llm/vision/hf-mlx-community-gemma-4-e4b-it-4bit`, 5,249,811,602 bytes; source resolved revision is the complete local snapshot `deb1db712068b1c9f83fb1c97f08c1204b9459a1`. HF cache links point directly to canonical store files; legacy category aliases were removed. | MatrixHub upload was verified 2026-10-09: exact weight size and SHA-256 match remote. The HF cache `refs/main` still points at a metadata-only snapshot; AIM resolves the complete managed store instead. |
| `mlx-community/gemma-4-E4B-it-8bit` | Registered in the HF cache; OSA configuration previously referenced the 8-bit variant as its default | OSA's configured default was 8-bit; the 4-bit variant was an available option, not the configured default. Recheck OSA config before relying on this. |
| `mlx-community/Kokoro-82M-4bit` and `mlx-community/Kokoro-82M-bf16` | Both appeared in the local AIM registry on the last check | TTS models. Distinguish these from the separate `Kokoro-82M` repository/model previously uploaded to MatrixHub; identical naming does not establish identical artifacts. |

### Primary Store Layout Reconciliation (2026-10-09)

- Reorganized model directories under category paths, including the two Qwen embeddings,
  Gemma 4 E4B variants, FunASR components, Parakeet/SmartTurn/Moonshine, TTS, vocoder, and
  multimodal-audio models. Legacy category aliases were later removed; HF snapshot links
  now point directly to canonical store files.
- Merged the duplicate F5-TTS store trees additively into `store/tts/model`; overlapping
  weights were SHA-256 checked before merge. Its old ASR alias was later removed.
- `qwen3-embedding-0.6b` now lives under `store/llm/embedding`; its weight was promoted
  from `._____temp/model.safetensors` to the model root. The 8B embedding now lives under
  the same category. `AIOS_MVP/mem-eval/emb_ab.py` and the OMLX symlink use the new path.
- NLI now uses `store/nli/seq2seq/<model-id>`. Removed the empty erroneous `store/store`
  directory and the test-only `hf-org-model` registry row, which pointed to a temporary
  path and had no corresponding files. Current registry has 157 unique entries.
- AIM's supported category list now includes the categories already present in the live
  registry, with a regression test. The empty `store/video` scaffold is retained.
- Gemma 4 E4B 4-bit now has a managed-store canonical path and `native_cas=false`; its
  complete local snapshot revision is recorded. The old HF snapshot paths still resolve
  through compatibility symlinks, while the incomplete `refs/main` snapshot is not used
  as AIM's canonical model path.
- The original store-layout pass reported 80 HF-cache issues; follow-up reconciliation
  reduced these to 13 local missing-weight entries. See
  `docs/records/2026-10-09-backup-and-cache-reconciliation.md` for the current list.
- Removed 19 primary and six Backup compatibility aliases. Repointed 81 HF snapshot links
  to canonical store files; retained cache-internal links, the XTTS client alias, and active
  paths to offline Backup models.
- A broader HF cache scan still finds 106 dangling snapshot symlinks across 13 repositories.
  These are cache references outside the removed Store aliases (including snapshots for
  offline models); they were not deleted in the layout cleanup.

The inventory under `docs/records/2026-09-09-backup-inventory.md` describes the Backup
volume at that date. It is a dated archive snapshot, not the current primary-disk or
MatrixHub inventory.

## NAS MatrixHub Distribution

- The user's self-hosted MatrixHub on the NAS is the intended private model distribution
  repository; do not confuse it with the Backup volume or Gitea.
- The MatrixHub project named `models` is used to group model repositories.
- Uploading a model and verifying that it is complete are separate steps. Confirm the
  remote repository, revision/commit, file tree, and weight sizes through MatrixHub before
  deleting a local copy or marking the upload as backed up.
- Verified on 2026-10-09 that `models/gemma-4-E4B-it-4bit` exists on MatrixHub at revision
  `c308e036fb0f5fd428b0d4be1eaafc35d451dfea`, with 11 files and 5,249,574,525 bytes
  reported storage. The `model.safetensors` is 5,217,361,182 bytes; its remote LFS SHA-256
  `339409bd18494955556e1fde6ccc15faaa9f707b911b74791fe290b9d722beed` exactly matches the
  local AIM Store file. The remote README and `aim.json` retain upstream source,
  `llm/vision` category, Apache-2.0 license, MLX format, and intended multimodal use.
- This confirms the upload is complete and byte-identical for the main weight file. Keep
  the MatrixHub model card/`aim.json` and revision history; do not delete those descriptions.
  Local deletion is a separate storage decision and should wait until the AIM Store/cache
  mismatch above is reconciled and no local consumer requires the files.
- Keep a model card/README and provenance metadata with each uploaded model: upstream
  repository and revision, AIM category, architecture/format and quantization, intended
  use, license, runtime requirements, and any known limitations. Remove transient junk
  (temporary checkpoints, logs, OS metadata), not useful documentation. Prefer retaining
  a verified remote model rather than deleting its descriptive record.
- Do not store MatrixHub credentials or NAS connection details in this repository.
  Consult the PersonalServices project for current infrastructure access instructions.

## Working Rules for Follow-up Tasks

- Preserve existing user changes in the worktree. Check `git status` before edits and
  avoid unrelated code files when the task is documentation or inventory maintenance.
- Before moving/deleting model data, compare AIM registry metadata with actual paths and
  file contents; use dry-run/verification options where available.
- For model uploads, verify remote file tree and commit/revision before removing local
  data. Record the outcome here only after evidence is available.
- Refresh volatile environment, disk, and model-count figures when making storage
  decisions; do not treat the snapshot above as live state.

## Refresh Checklist

Run these read-only checks when updating this page:

```bash
aim --version
aim status
aim list --json
aim sources list
aim env show --json
```

Use `aim info <model_id> --json`, filesystem inspection, and `aim verify` for any model
whose completeness, purpose, or storage path is material to the task. Keep secrets masked.
