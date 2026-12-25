"""Unit tests for the OpenCC Chinese conversion adapter (`resources/adapters/opencc/entry.py`)."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ENTRY_PATH = Path(__file__).resolve().parent.parent / "resources" / "adapters" / "opencc" / "entry.py"

spec = importlib.util.spec_from_file_location("vinput_adapter_opencc", ENTRY_PATH)
assert spec is not None and spec.loader is not None
opencc_adapter = importlib.util.module_from_spec(spec)
sys.modules["vinput_adapter_opencc"] = opencc_adapter
spec.loader.exec_module(opencc_adapter)


class TestOpenCcAdapter(unittest.TestCase):
    def test_normalize_opencc_config_valid_and_invalid(self) -> None:
        self.assertEqual(opencc_adapter.normalize_opencc_config("s2hk"), "s2hk.json")
        self.assertEqual(opencc_adapter.normalize_opencc_config("s2twp.json"), "s2twp.json")

        for bad in ("", "   ", "../evil", "a/b", "a\\b"):
            with self.assertRaises(opencc_adapter.ConfigError):
                opencc_adapter.normalize_opencc_config(bad)

    def test_load_config_defaults_and_env(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(opencc_adapter.load_config().config_file, "s2t.json")

        with mock.patch.dict(os.environ, {"OPENCC_CONFIG": "s2hk"}, clear=True):
            self.assertEqual(opencc_adapter.load_config().config_file, "s2hk.json")

    def test_run_plain_text_and_command_json(self) -> None:
        fake_completed = subprocess.CompletedProcess(
            args=["/usr/bin/opencc", "-c", "s2hk.json"],
            returncode=0,
            stdout="簡體中文\n",
            stderr="",
        )

        with (
            mock.patch.dict(os.environ, {"OPENCC_CONFIG": "s2hk"}, clear=True),
            mock.patch.object(opencc_adapter.shutil, "which", return_value="/usr/bin/opencc"),
            mock.patch.object(opencc_adapter.subprocess, "run", return_value=fake_completed) as mock_run,
        ):
            out = io.StringIO()
            err = io.StringIO()
            with (
                mock.patch.object(sys, "stdin", io.StringIO("简体中文")),
                mock.patch.object(sys, "stdout", out),
                mock.patch.object(sys, "stderr", err),
            ):
                self.assertEqual(opencc_adapter.main(), opencc_adapter.EXIT_SUCCESS)
            self.assertEqual(out.getvalue(), "簡體中文\n")
            self.assertEqual(err.getvalue(), "")
            self.assertEqual(mock_run.call_args.args[0], ["/usr/bin/opencc", "-c", "s2hk.json"])

            out2 = io.StringIO()
            err2 = io.StringIO()
            cmd_payload = json.dumps({"text": "转繁体", "selected": "简体中文"})
            with (
                mock.patch.object(sys, "stdin", io.StringIO(cmd_payload)),
                mock.patch.object(sys, "stdout", out2),
                mock.patch.object(sys, "stderr", err2),
            ):
                self.assertEqual(opencc_adapter.main(), opencc_adapter.EXIT_SUCCESS)
            self.assertEqual(out2.getvalue(), "簡體中文\n")
            self.assertEqual(err2.getvalue(), "")
            self.assertEqual(mock_run.call_args.kwargs["input"], "简体中文")

    def test_missing_opencc_emits_jsonl_notification(self) -> None:
        out = io.StringIO()
        err = io.StringIO()
        with (
            mock.patch.dict(os.environ, {"LANG": "en_US.UTF-8"}, clear=True),
            mock.patch.object(opencc_adapter.shutil, "which", return_value=None),
            mock.patch.object(sys, "stdin", io.StringIO("简体中文")),
            mock.patch.object(sys, "stdout", out),
            mock.patch.object(sys, "stderr", err),
        ):
            self.assertEqual(opencc_adapter.main(), opencc_adapter.EXIT_USAGE_ERROR)

        self.assertEqual(out.getvalue(), "")
        payload = json.loads(err.getvalue().strip())
        self.assertEqual(payload["title"], "OpenCC Conversion Adapter")
        self.assertIn("opencc", payload["body"].lower())

    def test_nonzero_exit_emits_runtime_error(self) -> None:
        failed = subprocess.CompletedProcess(
            args=["/usr/bin/opencc", "-c", "bad.json"],
            returncode=1,
            stdout="",
            stderr="config not found",
        )
        out = io.StringIO()
        err = io.StringIO()
        with (
            mock.patch.dict(os.environ, {"LANG": "zh_CN.UTF-8"}, clear=True),
            mock.patch.object(opencc_adapter.shutil, "which", return_value="/usr/bin/opencc"),
            mock.patch.object(opencc_adapter.subprocess, "run", return_value=failed),
            mock.patch.object(sys, "stdin", io.StringIO("简体中文")),
            mock.patch.object(sys, "stdout", out),
            mock.patch.object(sys, "stderr", err),
        ):
            self.assertEqual(opencc_adapter.main(), opencc_adapter.EXIT_RUNTIME_ERROR)

        payload = json.loads(err.getvalue().strip())
        self.assertIn("OpenCC", payload["title"])
        self.assertIn("config not found", payload["body"])

    @unittest.skipIf(shutil.which("opencc") is None, "opencc CLI not installed")
    def test_live_opencc_s2hk(self) -> None:
        with mock.patch.dict(os.environ, {"OPENCC_CONFIG": "s2hk"}, clear=True):
            cfg = opencc_adapter.load_config()
            self.assertEqual(opencc_adapter.convert_text("简体中文", cfg), "簡體中文")


if __name__ == "__main__":
    unittest.main()
