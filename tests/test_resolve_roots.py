import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import aim


class ResolveRootsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name) / ".aim"
        self.primary = Path(self.tmp.name) / "AI"
        self.backup = Path(self.tmp.name) / "Backup" / "AI"
        self.home.mkdir()
        self.primary.mkdir()
        self.backup.mkdir(parents=True)
        config = {
            "version": 1,
            "roots": [
                {"id": "primary", "path": str(self.primary), "label": "primary", "priority": 1},
                {"id": "backup", "path": str(self.backup), "label": "backup", "priority": 2},
            ],
        }
        (self.home / "config.json").write_text(json.dumps(config), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def run_resolve(self, model, *args):
        (self.home / "registry.json").write_text(
            json.dumps({"version": 1, "models": [model]}), encoding="utf-8"
        )
        output = io.StringIO()
        with patch.object(aim, "AIM_HOME", self.home), patch.object(
            sys, "argv", ["aim", "resolve", model["id"], *args]
        ), contextlib.redirect_stdout(output):
            code = aim.main()
        return code, output.getvalue().strip()

    def test_resolve_uses_the_registered_secondary_root(self):
        model_path = self.backup / "store" / "asr" / "model" / "checkpoint"
        model_path.mkdir(parents=True)
        (model_path / "weights.safetensors").write_bytes(b"weights")
        model = aim.ModelEntry(
            id="backup-model", name="backup-model", source={"type": "local"},
            format="safetensors", canonical={"root": "backup", "path": "store/asr/model/checkpoint"},
        ).to_dict()

        code, output = self.run_resolve(model, "--json")

        self.assertEqual(code, aim.EXIT_OK)
        result = json.loads(output)
        self.assertTrue(result["ok"])
        self.assertEqual(result["path"], str(model_path.resolve()))

    def test_resolve_reports_offloaded_model_as_offline(self):
        model = aim.ModelEntry(
            id="offline-model", name="offline-model", source={"type": "local"},
            canonical={"root": "backup", "path": "store/model"},
            offload={"status": "offline", "root": "backup", "path": "store/model"},
        ).to_dict()

        code, output = self.run_resolve(model, "--json")

        self.assertEqual(code, aim.EXIT_FAILED)
        result = json.loads(output)
        self.assertEqual(result["error"]["code"], "model_offline")
        self.assertEqual(result["error"]["details"]["archive_path"],
                         str(self.backup / "store" / "model"))

    def test_resolve_reports_unmounted_root(self):
        config_path = self.home / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["roots"][1]["path"] = str(self.backup / "unmounted")
        config_path.write_text(json.dumps(config), encoding="utf-8")
        model = aim.ModelEntry(
            id="unmounted-model", name="unmounted-model", source={"type": "local"},
            canonical={"root": "backup", "path": "store/model"},
        ).to_dict()

        code, output = self.run_resolve(model, "--json")

        self.assertEqual(code, aim.EXIT_FAILED)
        self.assertEqual(json.loads(output)["error"]["code"], "root_unavailable")

    def test_resolve_reports_unknown_root(self):
        model = aim.ModelEntry(
            id="unknown-root-model", name="unknown-root-model", source={"type": "local"},
            canonical={"root": "missing", "path": "store/model"},
        ).to_dict()

        code, output = self.run_resolve(model, "--json")

        self.assertEqual(code, aim.EXIT_FAILED)
        self.assertEqual(json.loads(output)["error"]["code"], "unknown_root")

    def test_resolve_rejects_absolute_canonical_path_outside_root(self):
        external = Path(self.tmp.name) / "external-model"
        external.mkdir()
        model = aim.ModelEntry(
            id="external-model", name="external-model", source={"type": "local"},
            canonical={"root": "primary", "path": str(external)},
        ).to_dict()
        code, output = self.run_resolve(model, "--json")
        self.assertEqual(code, aim.EXIT_FAILED)
        self.assertEqual(json.loads(output)["error"]["code"], "invalid_canonical_path")

    def test_config_validate_reports_overlapping_roots(self):
        empty_registry = aim.Registry()
        empty_registry.models = []
        issues = aim._validate_config(json.loads((self.home / "config.json").read_text()), empty_registry)
        self.assertEqual(issues, [])
        config = json.loads((self.home / "config.json").read_text())
        config["roots"].append({"id": "nested", "path": str(self.primary / "store")})
        issues = aim._validate_config(config, empty_registry)
        self.assertEqual(issues[0]["type"], "overlapping_roots")

    def test_status_json_is_single_structured_document(self):
        (self.home / "registry.json").write_text(json.dumps({"version": 1, "models": []}), encoding="utf-8")
        with patch.object(sys, "argv", ["aim", "status", "--json"]), \
             patch.object(aim, "AIM_HOME", self.home), contextlib.redirect_stdout(io.StringIO()) as captured:
            code = aim.main()
        self.assertEqual(code, aim.EXIT_OK)
        self.assertIn("logical_model_bytes", json.loads(captured.getvalue()))

    def test_resolve_accepts_huggingface_source_expression(self):
        model_path = self.primary / "store" / "llm" / "model" / "checkpoint"
        model_path.mkdir(parents=True)
        model = aim.ModelEntry(
            id="custom-qwen", name="Qwen", source={"type": "huggingface", "repo_id": "mlx-community/Qwen"},
            canonical={"root": "primary", "path": "store/llm/model/checkpoint"},
        ).to_dict()
        code, output = self.run_resolve(model, "--json")
        self.assertEqual(code, aim.EXIT_OK)
        # Use the source expression as the positional reference.
        with patch.object(sys, "argv", ["aim", "resolve", "hf:mlx-community/Qwen", "--json"]), \
             patch.object(aim, "AIM_HOME", self.home), contextlib.redirect_stdout(io.StringIO()) as captured:
            code = aim.main()
        self.assertEqual(code, aim.EXIT_OK)
        self.assertEqual(json.loads(captured.getvalue())["id"], "custom-qwen")

    def test_info_json_not_found_returns_error_json_and_nonzero(self):
        (self.home / "registry.json").write_text(json.dumps({"version": 1, "models": []}), encoding="utf-8")
        with patch.object(sys, "argv", ["aim", "info", "not-present", "--json"]), \
             patch.object(aim, "AIM_HOME", self.home), contextlib.redirect_stdout(io.StringIO()) as captured:
            code = aim.main()
        self.assertEqual(code, aim.EXIT_FAILED)
        result = json.loads(captured.getvalue())
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "model_not_found")

    def test_info_exposes_persisted_model_description(self):
        description = "Instruction-tuned multimodal Gemma 4 E4B model in 4-bit MLX format."
        model = aim.ModelEntry(id="gemma", name="Gemma 4 E4B", description=description)
        (self.home / "registry.json").write_text(
            json.dumps({"version": 1, "models": [model.to_dict()]}), encoding="utf-8"
        )
        with patch.object(sys, "argv", ["aim", "info", "gemma", "--json"]), \
             patch.object(aim, "AIM_HOME", self.home), contextlib.redirect_stdout(io.StringIO()) as captured:
            code = aim.main()
        self.assertEqual(code, aim.EXIT_OK)
        self.assertEqual(json.loads(captured.getvalue())["description"], description)

        rendered = io.StringIO()
        with contextlib.redirect_stdout(rendered):
            aim.display_model_info(model)
        self.assertIn(f"Description: {description}", rendered.getvalue())

    def test_resolve_reports_ambiguous_source(self):
        entries = [aim.ModelEntry(
            id=model_id, name=model_id,
            source={"type": "huggingface", "repo_id": "org/shared"},
            canonical={"root": "primary", "path": "store/llm/model/" + model_id},
        ).to_dict() for model_id in ("variant-a", "variant-b")]
        (self.home / "registry.json").write_text(json.dumps({"version": 1, "models": entries}), encoding="utf-8")
        with patch.object(sys, "argv", ["aim", "resolve", "hf:org/shared", "--json"]), \
             patch.object(aim, "AIM_HOME", self.home), contextlib.redirect_stdout(io.StringIO()) as captured:
            code = aim.main()
        self.assertEqual(code, aim.EXIT_FAILED)
        self.assertEqual(json.loads(captured.getvalue())["error"]["code"], "ambiguous_source")


if __name__ == "__main__":
    unittest.main()
