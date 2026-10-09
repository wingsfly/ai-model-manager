import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import aim


class MigrateExternalTests(unittest.TestCase):
    def test_external_canonical_moves_to_category_store_and_keeps_consumer_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "AI"
            source = base / "client" / "models" / "sensevoice"
            source.mkdir(parents=True)
            (source / "model.onnx").write_bytes(b"weights")
            config = {"roots": [{"id": "primary", "path": str(root), "priority": 1}]}
            model = aim.ModelEntry(
                id="sensevoice", name="SenseVoice", source={"type": "local"},
                category="asr/model", canonical={"root": "primary", "path": str(source)},
            )
            registry = aim.Registry()
            registry.models = [model]

            with patch.object(registry, "save"):
                self.assertTrue(aim.op_migrate(config, registry, model.id, "primary"))

            managed = root / "store" / "asr/model" / "sensevoice"
            self.assertEqual(model.canonical, {"root": "primary", "path": "store/asr/model/sensevoice"})
            self.assertTrue((managed / "model.onnx").is_file())
            self.assertTrue(source.is_symlink())
            self.assertEqual(source.resolve(), managed.resolve())
            self.assertEqual(model.external_links, [{
                "path": str(source), "consumer": "canonical-source", "link_type": "symlink",
            }])
            self.assertEqual(aim.op_verify(config, registry), [])

    def test_existing_destination_prevents_migration(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "AI"
            source = base / "external" / "model"
            source.mkdir(parents=True)
            (source / "weights.bin").write_bytes(b"weights")
            destination = root / "store" / "asr/model" / "model"
            destination.mkdir(parents=True)
            config = {"roots": [{"id": "primary", "path": str(root), "priority": 1}]}
            model = aim.ModelEntry(
                id="model", category="asr/model", canonical={"root": "primary", "path": str(source)})
            registry = aim.Registry()
            registry.models = [model]

            with patch.object(registry, "save"):
                self.assertFalse(aim.op_migrate(config, registry, model.id, "primary"))

            self.assertTrue((source / "weights.bin").is_file())
            self.assertEqual(model.canonical["path"], str(source))


if __name__ == "__main__":
    unittest.main()
