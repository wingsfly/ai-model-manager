import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import aim


class CliJsonTests(unittest.TestCase):
    def test_scan_json_has_single_document_and_captured_diagnostics(self):
        registry = MagicMock()
        registry.models = []

        def scan(*args):
            print("diagnostic line")
            return []

        output = io.StringIO()
        with TemporaryDirectory() as tmp, \
                patch.object(aim, "load_config", return_value={"roots": []}), \
                patch.object(aim, "Registry", return_value=registry), \
                patch.object(aim, "AIM_HOME", Path(tmp)), \
                patch.object(aim, "op_scan", side_effect=scan), \
                patch.object(sys, "argv", ["aim", "scan", "--json"]), \
                contextlib.redirect_stdout(output):
            code = aim.main()

        self.assertEqual(code, aim.EXIT_OK)
        payload = json.loads(output.getvalue())
        self.assertEqual(payload["diagnostics"], ["diagnostic line"])
        self.assertTrue(payload["ok"])

    def test_migrate_json_missing_model_returns_machine_readable_failure(self):
        registry = MagicMock()
        registry.find.return_value = None
        output = io.StringIO()
        with TemporaryDirectory() as tmp, \
                patch.object(aim, "load_config", return_value={"roots": []}), \
                patch.object(aim, "Registry", return_value=registry), \
                patch.object(aim, "AIM_HOME", Path(tmp)), \
                patch.object(sys, "argv", ["aim", "migrate", "missing", "--to", "store", "--json"]), \
                contextlib.redirect_stdout(output):
            code = aim.main()

        self.assertEqual(code, aim.EXIT_FAILED)
        payload = json.loads(output.getvalue())
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["failed"], ["missing"])
        self.assertEqual(payload["diagnostics"], [])

    def test_verify_json_keeps_warning_only_result_successful(self):
        registry = MagicMock()
        output = io.StringIO()
        warning = {"severity": "warning", "type": "artifact_manifest_missing"}
        with TemporaryDirectory() as tmp, \
                patch.object(aim, "load_config", return_value={"roots": []}), \
                patch.object(aim, "Registry", return_value=registry), \
                patch.object(aim, "AIM_HOME", Path(tmp)), \
                patch.object(aim, "op_verify", return_value=[warning]), \
                patch.object(sys, "argv", ["aim", "verify", "--json"]), \
                contextlib.redirect_stdout(output):
            code = aim.main()

        self.assertEqual(code, aim.EXIT_OK)
        payload = json.loads(output.getvalue())
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["warnings"], [warning])
        self.assertEqual(payload["errors"], [])


if __name__ == "__main__":
    unittest.main()
