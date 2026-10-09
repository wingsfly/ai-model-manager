import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import aim


class OrphansNativeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "AI"
        self.root.mkdir()
        self.config = aim.default_config()
        self.config["roots"] = [{"id": "primary", "path": str(self.root), "priority": 1}]
        self.config["engines"]["huggingface"].update({
            "enabled": True, "model_dir": "huggingface/hub", "native_cas": True,
        })
        self.cache = self.root / "huggingface" / "hub"
        self.cache.mkdir(parents=True)
        self.registry = aim.Registry()
        self.registry.models = []

    def tearDown(self):
        self.tmp.cleanup()

    def make_repo(self, name="models--org--model", complete=True):
        repo = self.cache / name
        (repo / "blobs").mkdir(parents=True)
        (repo / "refs").mkdir()
        commit = "commit-1"
        (repo / "refs" / "main").write_text(commit, encoding="utf-8")
        if complete:
            snapshot = repo / "snapshots" / commit
            snapshot.mkdir(parents=True)
            blob = repo / "blobs" / "weight-blob"
            blob.write_bytes(b"weights")
            (snapshot / "model.safetensors").symlink_to(blob)
        return repo

    def test_native_hf_scan_finds_unregistered_repo_and_cache_debris(self):
        repo = self.make_repo()
        (repo / "snapshots" / "stale-commit").mkdir()
        (repo / "blobs" / "unreferenced-blob").write_bytes(b"orphan")
        (repo / "blobs" / "partial.incomplete").write_bytes(b"partial")

        issues = aim.op_orphans(self.config, self.registry, engine_filter="huggingface")

        issue_types = {issue["type"] for issue in issues}
        self.assertIn("unregistered_repo", issue_types)
        self.assertIn("stale_snapshot", issue_types)
        self.assertIn("unreferenced_blob", issue_types)
        self.assertIn("partial_download", issue_types)

    def test_native_hf_registered_repo_is_not_an_orphan(self):
        repo = self.make_repo()
        model = aim.ModelEntry(
            id="custom-id", name="custom", source={"type": "huggingface", "repo_id": "org/model"},
            native_cas=True, canonical={"root": "primary", "path": str(repo)},
        )
        self.registry.models = [model]

        self.assertEqual(aim.op_orphans(self.config, self.registry, "huggingface"), [])

    def test_unknown_engine_is_rejected(self):
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            issues = aim.op_orphans(self.config, self.registry, "not-an-engine")
        self.assertEqual(issues, [{"type": "unknown_engine", "engine": "not-an-engine"}])


if __name__ == "__main__":
    unittest.main()
