# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Offline regression tests for local Ollama startup."""

from email.message import Message
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError

import chat_with_ollama as chat


class OllamaStartupTests(unittest.TestCase):
    @patch.object(chat, "urlopen")
    def test_only_accept_model_list(self, request):
        response = request.return_value.__enter__.return_value
        for body, expected in [(b'{"models":[]}', True), (b'{}', False), (b'Not Ollama', False)]:
            response.read.return_value = body
            self.assertEqual(chat.is_ollama_reachable(), expected)
        request.side_effect = HTTPError(chat.DEFAULT_ENDPOINT, 404, "Missing", Message(), None)
        self.assertFalse(chat.is_ollama_reachable())

    @patch.object(chat, "is_ollama_reachable", side_effect=[False, True])
    @patch.object(chat.subprocess, "Popen")
    def test_retry_keeps_starting_process(self, spawn, probe):
        manager = chat.OllamaServerManager()
        manager.process = MagicMock()
        manager.process.poll.return_value = None
        self.assertEqual(manager.ensure_running(), (True, False))
        spawn.assert_not_called()

    @patch.object(chat, "ensure_ollama_running", return_value=(True, False))
    @patch.object(chat, "urlopen")
    def test_warmup_requires_completed_response(self, request, ensure):
        response = request.return_value.__enter__.return_value
        for body in (b'{"done":false}', b'{"error":"missing model"}', b'{}'):
            response.read.return_value = body
            result = chat.warm_ollama_model()
            self.assertFalse(result.reachable)
            self.assertTrue(result.error)
        response.read.return_value = b'{"done":true}'
        self.assertTrue(chat.warm_ollama_model().reachable)


if __name__ == "__main__":
    unittest.main()
