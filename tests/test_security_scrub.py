import tempfile
import unittest
from pathlib import Path

import aim


class HfdSecretScrubTests(unittest.TestCase):
    def test_historical_scrub_defaults_to_dry_run_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ai"
            metadata = root / "store" / "llm" / "chat" / "model" / ".hfd"
            metadata.mkdir(parents=True)
            command = metadata / "last_download_command"
            command.write_text("HF_TOKEN=secret-token REVISION=main\n", encoding="utf-8")
            urls = metadata / "aria2c_urls.txt"
            urls.write_text(
                "https://example/model.safetensors\n"
                " header=Authorization: Bearer bearer-secret\n"
                " out=model.safetensors\n",
                encoding="utf-8",
            )
            config = {"roots": [{"id": "primary", "path": str(root), "priority": 1}]}

            preview = aim.op_scrub_hfd_secrets(config)
            self.assertEqual(preview["files_scanned"], 2)
            self.assertEqual(preview["files_changed"], 2)
            self.assertEqual(preview["secret_values_redacted"], 2)
            self.assertIn("secret-token", command.read_text(encoding="utf-8"))

            applied = aim.op_scrub_hfd_secrets(config, dry_run=False)
            self.assertEqual(applied["files_changed"], 2)
            self.assertNotIn("secret-token", command.read_text(encoding="utf-8"))
            self.assertNotIn("Bearer", urls.read_text(encoding="utf-8"))
            self.assertIn("REVISION=main", command.read_text(encoding="utf-8"))
            self.assertEqual(command.stat().st_mode & 0o777, 0o600)
            self.assertEqual(urls.stat().st_mode & 0o777, 0o600)

            repeated = aim.op_scrub_hfd_secrets(config, dry_run=False)
            self.assertEqual(repeated["files_scanned"], 2)
            self.assertEqual(repeated["files_changed"], 0)
            self.assertEqual(repeated["secret_values_redacted"], 0)

    def test_scrub_does_not_follow_hfd_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "root"
            outside = Path(tmp) / "outside"
            root.mkdir()
            outside.mkdir()
            metadata = outside / ".hfd"
            metadata.mkdir()
            secret_file = metadata / "last_download_command"
            secret_file.write_text("HF_TOKEN=secret-token\n", encoding="utf-8")
            (root / "model").mkdir()
            (root / "model" / ".hfd").symlink_to(metadata, target_is_directory=True)
            config = {"roots": [{"id": "primary", "path": str(root), "priority": 1}]}

            result = aim.op_scrub_hfd_secrets(config, dry_run=False)

            self.assertEqual(result["files_scanned"], 0)
            self.assertIn("secret-token", secret_file.read_text(encoding="utf-8"))

    def test_scrub_rejects_unknown_storage_root(self):
        with self.assertRaisesRegex(ValueError, "Unknown storage root"):
            aim.op_scrub_hfd_secrets({"roots": []}, root_id="missing")


if __name__ == "__main__":
    unittest.main()
