# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Exercise Piper startup errors without installed voice assets or speaker access."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from piper_loader import PiperModelError, load_piper_voice


class PiperLoaderTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.model = Path(temp.name) / "custom.onnx"
        self.config = Path(f"{self.model}.json")
        self.model.write_bytes(b"invalid model")
        self.settings = {
            "audio": {"sample_rate": 22050},
            "num_symbols": 4,
            "num_speakers": 1,
            "espeak": {"voice": "en"},
            "phoneme_id_map": {"_": [0], "^": [1], "$": [2], "a": [3]},
        }
        self.config.write_text(json.dumps(self.settings))

    def test_missing_files(self):
        self.config.unlink()
        with self.assertRaisesRegex(PiperModelError, "Missing Piper file.*custom.onnx.json"):
            load_piper_voice(self.model)
        self.model.unlink()
        with self.assertRaisesRegex(PiperModelError, "Missing Piper file.*custom.onnx"):
            load_piper_voice(self.model)

    def test_empty_files(self):
        for path in (self.model, self.config):
            original = path.read_bytes()
            path.write_bytes(b"")
            with self.assertRaisesRegex(PiperModelError, "Empty Piper file"):
                load_piper_voice(self.model)
            path.write_bytes(original)

    def test_wrong_argument(self):
        with self.assertRaisesRegex(PiperModelError, "Pass the .onnx path"):
            load_piper_voice(self.config)

    def test_bad_json(self):
        for data in (b"{", b"[]", b"{}", b"\\xff", b"<html>"):
            self.config.write_bytes(data)
            with self.assertRaisesRegex(PiperModelError, "Invalid Piper configuration"):
                load_piper_voice(self.model)

    def test_invalid_settings(self):
        for change in ({"audio": {"sample_rate": 0}}, {"num_speakers": -1},
                       {"phoneme_id_map": {"a": [4]}}, {"inference": {"length_scale": 0}}):
            self.config.write_text(json.dumps(self.settings | change))
            with self.assertRaisesRegex(PiperModelError, "Invalid Piper configuration"):
                load_piper_voice(self.model)

    def test_unreadable_onnx(self):
        with self.assertRaisesRegex(PiperModelError, "Cannot load Piper model"):
            load_piper_voice(self.model)

    @patch("piper_loader.PiperVoice.load")
    def test_speaker_count_mismatch(self, load):
        load.return_value.session.get_inputs.return_value = [
            SimpleNamespace(name=k) for k in ("input", "input_lengths", "scales", "sid")
        ]
        with self.assertRaisesRegex(PiperModelError, "speaker count"):
            load_piper_voice(self.model)

    @patch("piper_loader.PiperVoice.load")
    def test_cori_integrity_before_runtime(self, load):
        model = self.model.rename(self.model.with_name("cori-med.onnx"))
        self.config.rename(Path(f"{model}.json"))
        with self.assertRaisesRegex(PiperModelError, "Cori checksum mismatch"):
            load_piper_voice(model)
        with patch("piper_loader.CORI_MODEL", "a" * 64), patch("piper_loader.hashlib.file_digest") as digest:
            digest.return_value.hexdigest.return_value = "a" * 64
            with self.assertRaisesRegex(PiperModelError, "checksum mismatch.*onnx.json"):
                load_piper_voice(model)
        load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
