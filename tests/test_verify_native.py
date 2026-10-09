import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import aim


class VerifyNativeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.primary = base / "primary"
        self.backup = base / "backup"
        self.primary.mkdir()
        self.backup.mkdir()
        self.config = {"roots": [
            {"id": "primary", "path": str(self.primary), "priority": 1},
            {"id": "backup", "path": str(self.backup), "priority": 2},
        ]}
        self.registry = aim.Registry()
        self.registry.models = []

    def tearDown(self):
        self.tmp.cleanup()

    def verify(self, model):
        self.registry.models = [model]
        return aim.op_verify(self.config, self.registry)

    def hf_model(self, cache_path):
        return aim.ModelEntry(
            id="hf-model", name="org/model", source={"type": "huggingface"},
            native_cas=True, canonical={"root": "backup", "path": str(cache_path)},
        )

    def test_complete_huggingface_snapshot_passes_on_secondary_root(self):
        repo = self.backup / "hub" / "models--org--model"
        snapshot = repo / "snapshots" / "commit-1"
        snapshot.mkdir(parents=True)
        (repo / "refs").mkdir()
        (repo / "refs" / "main").write_text("commit-1\n", encoding="utf-8")
        (snapshot / "model.safetensors").write_bytes(b"weights")

        self.assertEqual(self.verify(self.hf_model(repo)), [])

    def test_huggingface_snapshot_with_numpy_weights_passes(self):
        repo = self.backup / "hub" / "models--org--mlx-model"
        snapshot = repo / "snapshots" / "commit-1"
        snapshot.mkdir(parents=True)
        (repo / "refs").mkdir()
        (repo / "refs" / "main").write_text("commit-1\n", encoding="utf-8")
        (snapshot / "weights.npz").write_bytes(b"weights")

        self.assertEqual(self.verify(self.hf_model(repo)), [])

    def test_huggingface_snapshot_with_packaged_model_archive_passes(self):
        repo = self.backup / "hub" / "models--org--packaged-model"
        snapshot = repo / "snapshots" / "commit-1"
        snapshot.mkdir(parents=True)
        (repo / "refs").mkdir()
        (repo / "refs" / "main").write_text("commit-1\n", encoding="utf-8")
        (snapshot / "model-package.zip").write_bytes(b"archive")

        self.assertEqual(self.verify(self.hf_model(repo)), [])

    def test_huggingface_dangling_ref_and_missing_weights_are_reported(self):
        repo = self.backup / "hub" / "models--org--model"
        (repo / "refs").mkdir(parents=True)
        (repo / "refs" / "main").write_text("missing-commit\n", encoding="utf-8")
        issues = self.verify(self.hf_model(repo))
        self.assertEqual([i["type"] for i in issues], ["dangling_ref"])

        snapshot = repo / "snapshots" / "missing-commit"
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_text("{}", encoding="utf-8")
        issues = self.verify(self.hf_model(repo))
        self.assertIn("missing_weight", {i["type"] for i in issues})

    def test_models_scope_requires_metadata_and_a_weight(self):
        repo = self.backup / "hub" / "models" / "org" / "model"
        repo.mkdir(parents=True)
        model = aim.ModelEntry(
            id="ms-model", name="org/model", source={"type": "modelscope"},
            native_cas=True, canonical={"root": "backup", "path": str(repo)},
        )
        self.assertEqual({i["type"] for i in self.verify(model)},
                         {"missing_metadata", "missing_weight"})
        (repo / "configuration.json").write_text("{}", encoding="utf-8")
        (repo / "pytorch_model.bin").write_bytes(b"weights")
        self.assertEqual(self.verify(model), [])

    def test_modelscope_fst_assets_count_as_weights(self):
        repo = self.backup / "hub" / "models" / "pengzhendong" / "wetext"
        repo.mkdir(parents=True)
        (repo / "configuration.json").write_text("{}", encoding="utf-8")
        (repo / "zh_tn.fst").write_bytes(b"fst asset")
        model = aim.ModelEntry(
            id="wetext", name="pengzhendong/wetext", source={"type": "modelscope"},
            native_cas=True, canonical={"root": "backup", "path": str(repo)},
        )
        self.assertEqual(self.verify(model), [])

    def test_offloaded_model_checks_mounted_archive_presence(self):
        path = self.backup / "store" / "offline-model"
        path.mkdir(parents=True)
        (path / "weights.bin").write_bytes(b"weights")
        model = aim.ModelEntry(
            id="offline-model", name="offline-model", source={"type": "local"},
            canonical={"root": "backup", "path": str(path)},
            offload={"status": "offline", "root": "backup", "path": str(path)},
        )
        self.assertEqual(self.verify(model), [])

        model.offload["path"] = "absent"
        model.canonical["path"] = "absent"
        self.assertEqual(self.verify(model)[0]["type"], "missing_archive")

    def test_file_manifest_detects_missing_and_size_changed_artifacts(self):
        model_path = self.primary / "store" / "manifest-model"
        model_path.mkdir(parents=True)
        weight = model_path / "weights.bin"
        weight.write_bytes(b"weights")
        model = aim.ModelEntry(
            id="manifest-model", name="manifest-model", source={"type": "local"},
            canonical={"root": "primary", "path": "store/manifest-model"},
            artifact_manifest=[{"path": "weights.bin", "size_bytes": 7}],
        )
        self.registry.models = [model]
        self.assertEqual(aim.op_verify(self.config, self.registry, files=True), [])
        weight.write_bytes(b"x")
        issues = aim.op_verify(self.config, self.registry, files=True)
        self.assertEqual(issues[0]["type"], "artifact_size_mismatch")
        weight.unlink()
        self.assertEqual(aim.op_verify(self.config, self.registry, files=True)[0]["type"],
                         "artifact_missing")

    def test_missing_model_does_not_receive_redundant_manifest_warning(self):
        model = aim.ModelEntry(
            id="missing-model", source={"type": "local"},
            canonical={"root": "primary", "path": "store/missing-model"},
        )
        self.registry.models = [model]
        issues = aim.op_verify(self.config, self.registry, files=True)
        self.assertEqual([item["type"] for item in issues], ["missing_canonical"])

    def test_file_manifest_validates_available_sha256(self):
        import hashlib
        model_path = self.primary / "store" / "hashed-model"
        model_path.mkdir(parents=True)
        weight = model_path / "weights.bin"
        weight.write_bytes(b"payload")
        model = aim.ModelEntry(
            id="hashed-model", source={"type": "local"},
            canonical={"root": "primary", "path": "store/hashed-model"},
            artifact_manifest=[{"path": "weights.bin", "size_bytes": 7,
                                "sha256": hashlib.sha256(b"payload").hexdigest()}],
        )
        self.registry.models = [model]
        self.assertEqual(aim.op_verify(self.config, self.registry, files=True), [])
        weight.write_bytes(b"changed")
        self.assertEqual(aim.op_verify(self.config, self.registry, files=True)[0]["type"],
                         "artifact_hash_mismatch")

    def test_metadata_verification_reports_only_stronger_category_signal(self):
        model_path = self.primary / "store" / "category-model"
        model_path.mkdir(parents=True)
        model = aim.ModelEntry(
            id="category-model", name="org/model", source={"type": "huggingface", "repo_id": "org/model"},
            category="asr/model", category_source="repo_keyword",
            canonical={"root": "primary", "path": "store/category-model"},
        )
        self.registry.models = [model]
        with patch.object(aim, "classify_model", return_value=("tts/model", "pipeline_tag")):
            issues = aim.op_verify(self.config, self.registry, metadata=True)
        self.assertEqual([i["type"] for i in issues], ["category_drift"])

    def test_legacy_manifest_recording_is_labeled_unverified_and_skips_partials(self):
        baseline_dir = self.primary / "store" / "legacy"
        baseline_dir.mkdir(parents=True)
        (baseline_dir / "weights.bin").write_bytes(b"weight")
        partial_dir = self.primary / "store" / "partial"
        partial_dir.mkdir(parents=True)
        (partial_dir / "weights.bin.incomplete").write_bytes(b"partial")
        baseline_model = aim.ModelEntry(
            id="legacy", canonical={"root": "primary", "path": "store/legacy"})
        partial_model = aim.ModelEntry(
            id="partial", canonical={"root": "primary", "path": "store/partial"})
        self.registry.models = [baseline_model, partial_model]
        with patch.object(self.registry, "save"):
            result = aim.op_record_artifact_manifests(self.config, self.registry)
        self.assertEqual(result["recorded"][0]["model"], "legacy")
        self.assertEqual(baseline_model.artifact_manifest_state, "observed_baseline_unverified")
        self.assertEqual(result["skipped"][0]["reason"], "partial_or_unreadable")


if __name__ == "__main__":
    unittest.main()
