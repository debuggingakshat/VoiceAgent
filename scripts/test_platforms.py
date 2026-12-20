# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Offline platform selection checks. No native drivers or executables are run."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import audio_backend
from audio_ingest import AudioIngestionError, normalize_to_wav
from builtin_tools import create_builtin_tool_registry
from transcribe_audio import _whisper_binary
from transcribe_file import parse_audio_path_input
from webrtc_aec3 import get_library_path


class PlatformTests(unittest.TestCase):
    def test_windows_whisper_build_layouts(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sys, "platform", "win32"):
            root = Path(tmp)
            (root / "Release").mkdir()
            for name in ("whisper-cli", "whisper-server"):
                flat = root / (name + ".exe")
                flat.touch()
                self.assertEqual(_whisper_binary(name, root), flat)
                release = root / "Release" / flat.name
                release.touch()
                self.assertEqual(_whisper_binary(name, root), release)

    def test_posix_whisper_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for platform in ("linux", "darwin"):
                with patch.object(sys, "platform", platform):
                    self.assertEqual(_whisper_binary("whisper-server", root), root / "whisper-server")

    def test_windows_input_keeps_path_separators(self):
        with patch.object(sys, "platform", "win32"):
            for path in (r"\\server\share\my clip.wav", r"C:\Music\sample.wav"):
                for quote in ('"', "'", ""):
                    self.assertEqual(parse_audio_path_input(quote + path + quote), Path(path))

    def test_native_backend_selection_and_fallback(self):
        for platform, library in (("win32", "webrtc_aec3.dll"), ("linux", "libwebrtc_aec3.so")):
            with (
                self.subTest(platform=platform),
                patch.object(sys, "platform", platform),
                patch.object(audio_backend, "WebRTCAEC3Backend") as native,
                patch.object(audio_backend, "StandardSoundDeviceBackend") as standard,
            ):
                self.assertEqual(get_library_path().name, library)
                native.return_value._has_apm = True
                self.assertIs(audio_backend.get_audio_backend(), native.return_value)
                standard.assert_not_called()
                native.side_effect = OSError("missing bridge")
                self.assertIs(audio_backend.get_audio_backend(), standard.return_value)

    def test_missing_decoder_lists_only_available_formats(self):
        with tempfile.TemporaryDirectory() as tmp, patch("audio_ingest.shutil.which", return_value=None):
            source = Path(tmp) / "take.mp3"
            source.write_bytes(b"fixture")
            for platform in ("win32", "linux"):
                with patch.object(sys, "platform", platform), self.assertRaises(AudioIngestionError) as error:
                    normalize_to_wav(source, temp_dir=Path(tmp))
                self.assertIn("Supported extensions: .wav, .wave.", str(error.exception))
                self.assertIn("FFmpeg", str(error.exception))
                self.assertNotIn("brew", str(error.exception))

    def test_tool_availability(self):
        portable = {"get_current_datetime", "get_disk_space", "search_workspace_notes",
                    "set_timer", "set_alarm", "list_timers", "cancel_timer"}
        mac = {"get_battery_status", "get_wifi_status", "read_clipboard",
               "open_macos_app", "open_web_url", "add_macos_reminder"}
        for platform in ("win32", "linux", "darwin"):
            with self.subTest(platform=platform), patch.object(sys, "platform", platform):
                registry, timers = create_builtin_tool_registry()
                self.addCleanup(timers.shutdown)
                expected = portable | mac if platform == "darwin" else portable
                self.assertEqual(set(registry.names()), expected)
                self.assertEqual({s["function"]["name"] for s in registry.ollama_tools()}, expected)


if __name__ == "__main__":
    unittest.main()
