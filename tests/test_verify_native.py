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


if __name__ == "__main__":
    unittest.main()
