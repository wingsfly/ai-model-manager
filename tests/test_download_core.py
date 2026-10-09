import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import aim


class DownloadCoreTests(unittest.TestCase):
    def test_parse_download_source_hf(self):
        src, model_id, err = aim._parse_download_source("hf:Qwen/Qwen2-7B")
        self.assertEqual(err, "")
        self.assertEqual(src["type"], "huggingface")
        self.assertEqual(src["repo_id"], "Qwen/Qwen2-7B")
        self.assertEqual(model_id, "qwen2-7b")

    def test_parse_download_source_invalid(self):
        src, model_id, err = aim._parse_download_source("bad-source")
        self.assertIsNone(src)
        self.assertEqual(model_id, "")
        self.assertTrue(err)

    def test_infer_category(self):
        src = {"type": "huggingface", "repo_id": "black-forest-labs/FLUX.1-dev"}
        cat = aim._infer_download_category(src, "flux-1-dev")
        self.assertEqual(cat, "image-gen/checkpoint")

    def test_resolve_download_dest_auto(self):
        root = aim.StorageRoot(id="primary", path="/tmp/ai")
        dest, mode = aim._resolve_download_dest(root, "m1", "llm/chat", "")
        self.assertEqual(mode, "auto")
        self.assertEqual(dest, Path("/tmp/ai") / "store" / "llm/chat" / "m1")

    def test_resolve_download_dest_explicit(self):
        root = aim.StorageRoot(id="primary", path="/tmp/ai")
        dest, mode = aim._resolve_download_dest(root, "m1", "llm/chat", "~/custom/model")
        self.assertEqual(mode, "explicit")
        self.assertTrue(str(dest).endswith("custom/model"))

    def test_store_path_normalization_base_root(self):
        root = aim.StorageRoot(id="r1", path="/tmp/ai")
        self.assertEqual(root.store_path, Path("/tmp/ai/store"))

    def test_store_path_normalization_store_root(self):
        root = aim.StorageRoot(id="r2", path="/tmp/ai/store")
        self.assertEqual(root.store_path, Path("/tmp/ai/store"))

    def test_resolve_download_dest_when_root_already_store(self):
        root = aim.StorageRoot(id="primary", path="/tmp/ai/store")
        dest, mode = aim._resolve_download_dest(root, "m2", "llm/chat", "")
        self.assertEqual(mode, "auto")
        self.assertEqual(dest, Path("/tmp/ai/store/llm/chat/m2"))

    def test_scrub_hfd_secret_files_preserves_non_secret_resume_metadata(self):
        with TemporaryDirectory() as tmp:
            metadata = Path(tmp) / ".hfd"
            metadata.mkdir()
            command = metadata / "last_download_command"
            command.write_text(
                "REPO_ID=org/model HF_TOKEN=secret-token REVISION=main\n"
                "REPO_ID=org/model HF_TOKEN= hf_token-with-space REVISION=main\n",
                encoding="utf-8",
            )
            urls = metadata / "aria2c_urls.txt"
            urls.write_text(
                "https://example/file\n"
                " header=Authorization: Bearer secret-token\n"
                " out=model.safetensors\n",
                encoding="utf-8",
            )

            aim._scrub_hfd_secret_files(Path(tmp))
            aim._scrub_hfd_secret_files(Path(tmp))

            self.assertEqual(
                command.read_text(encoding="utf-8"),
                "REPO_ID=org/model HF_TOKEN= REVISION=main\n"
                "REPO_ID=org/model HF_TOKEN= REVISION=main\n",
            )
            self.assertEqual(
                urls.read_text(encoding="utf-8"),
                "https://example/file\n out=model.safetensors\n",
            )
            self.assertEqual(command.stat().st_mode & 0o777, 0o600)
            self.assertEqual(urls.stat().st_mode & 0o777, 0o600)

    def test_huggingface_revision_uses_revision_capable_cli(self):
        with TemporaryDirectory() as tmp:
            captured = {}

            def execute(**kwargs):
                captured.update(kwargs)
                return aim.DownloadResult(success=True)

            options = aim.DownloadOptions(revision="a" * 40)
            with patch.object(aim.shutil, "which", return_value="/bin/hf"), \
                 patch.object(aim, "_execute_backend_command", side_effect=execute):
                result = aim._download_hf("org/model", Path(tmp), {"roots": [{"path": tmp}], "defaults": {}},
                                           options, {"job_id": "test"})
            self.assertTrue(result.success)
            self.assertEqual(captured["cmd"][:3], ["hf", "download", "org/model"])
            self.assertIn("--revision", captured["cmd"])
            self.assertIn("a" * 40, captured["cmd"])

    def test_huggingface_revision_lookup_returns_commit_and_lfs_hashes(self):
        payload = {"sha": "commit-sha", "siblings": [{
            "rfilename": "model.safetensors",
            "lfs": {"oid": "sha256:" + "b" * 64, "size": 123},
        }]}
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(payload).encode()
        with patch("urllib.request.build_opener") as build_opener:
            build_opener.return_value.open.return_value = response
            result = aim._fetch_hf_revision_manifest("org/model", "main", "http://proxy")
        self.assertEqual(result["resolved_revision"], "commit-sha")
        self.assertEqual(result["files"]["model.safetensors"]["sha256"], "b" * 64)

    def test_modelscope_revision_lookup_keeps_file_revisions_per_file(self):
        payload = {"Data": {"Files": [{
            "Path": "weights.bin", "Revision": "file-rev", "Sha256": "c" * 64, "Size": 99,
        }]}}
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(payload).encode()
        with patch("urllib.request.build_opener") as build_opener:
            build_opener.return_value.open.return_value = response
            result = aim._fetch_modelscope_revision_manifest("org/model", "master")
        self.assertEqual(result["resolved_revision"], "")
        self.assertEqual(result["files"]["weights.bin"]["file_revision"], "file-rev")
        self.assertEqual(result["files"]["weights.bin"]["sha256"], "c" * 64)


if __name__ == "__main__":
    unittest.main()
