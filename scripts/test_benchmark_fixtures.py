# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmark_fixtures import FixtureError, inspect_inputs
from prepare_benchmark_audio import generate_benchmark_audio


class FixtureTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.manifest = self.folder / "prompts.json"
        self.manifest.write_text('[{"id":1,"name":"hello"}]')
        self.wav = self.folder / "prompt_01_hello.wav"
        self.wav.write_bytes(b"original")

    def inspect(self):
        return inspect_inputs(self.folder, self.manifest, [self.wav.name])

    def test_legacy_and_overwrite(self):
        self.assertEqual(self.inspect()["input_voice"]["model"], "unknown")
        with self.assertRaises(FixtureError):
            generate_benchmark_audio(self.manifest, self.folder)
        self.assertEqual(self.wav.read_bytes(), b"original")

    def test_missing(self):
        self.wav.unlink()
        with self.assertRaises(FixtureError):
            self.inspect()

    def test_changed_inputs(self):
        data = self.inspect()
        data["input_voice"] = dict(model="test", model_sha256="a"*64, config_sha256="b"*64)
        (self.folder / "fixtures.json").write_text(json.dumps(data))
        self.assertEqual(self.inspect(), data)
        self.wav.write_bytes(b"changed")
        with self.assertRaises(FixtureError):
            self.inspect()
        self.wav.write_bytes(b"original")
        self.manifest.write_text("[]")
        with self.assertRaises(FixtureError):
            self.inspect()

    def test_invalid_voice_hash(self):
        data = self.inspect()
        data["input_voice"] = dict(model="test", model_sha256="invalid", config_sha256="b"*64)
        (self.folder / "fixtures.json").write_text(json.dumps(data))
        with self.assertRaises(FixtureError):
            self.inspect()
