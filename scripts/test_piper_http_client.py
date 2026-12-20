# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Cori protocol tests without network access or a running voice model."""

import io
import json
import unittest
import wave
from http.client import IncompleteRead
from unittest.mock import MagicMock

import numpy as np

from piper_http_client import MAX_BYTES, PiperClient, PiperHTTPError, decode_cori


def wav():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setparams((1, 2, 22050, 0, "NONE", ""))
        f.writeframes(b"\x00\x80\x00\x00\xff\x7f")
    return buf.getvalue()


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.client = PiperClient()
        self.conn = MagicMock()
        self.client.connection = self.conn
        self.response = self.conn.getresponse.return_value.__enter__.return_value
        self.response.status = 200
        self.response.length = len(wav())
        self.response.getheader.return_value = "text/html; charset=utf-8"
        self.response.read.return_value = wav()

    def test_post_and_decode(self):
        reply = self.client.synthesize("Hello, café.")
        method, path, body, headers = self.conn.request.call_args.args
        self.assertEqual((method, path), ("POST", "/synthesize"))
        self.assertEqual(headers["Content-Type"], "application/json")
        self.assertEqual(json.loads(body), {"text": "Hello, café."})
        np.testing.assert_array_equal(reply.samples, [-1., 0., 32767/32768])
        self.assertEqual(reply.samples.dtype, np.float32)
        np.testing.assert_array_equal(reply.samples, decode_cori(wav(), "audio/wav"))

    def test_blank(self):
        with self.assertRaises(ValueError):
            self.client.synthesize("  ")
        self.conn.request.assert_not_called()

    def test_invalid_audio(self):
        data = wav()
        for bad in [data[:-2], data+b"x", b"<html>"*10, data[:44]]:
            with self.assertRaises(PiperHTTPError):
                decode_cori(bad, "text/html")
        for pos in (0, 4, 8, 12, 16, 20, 22, 24, 28, 32, 34, 36, 40):
            bad = bytearray(data)
            bad[pos] ^= 1
            with self.subTest(pos=pos), self.assertRaises(PiperHTTPError):
                decode_cori(bytes(bad), "audio/wav")
        with self.assertRaises(PiperHTTPError):
            decode_cori(data, "application/json")

    def test_reject_before_read(self):
        for status, length in [(500, 50), (302, 50), (200, None), (200, MAX_BYTES+1)]:
            self.response.status, self.response.length = status, length
            with self.assertRaises(PiperHTTPError):
                self.client.synthesize("Test")
        self.response.read.assert_not_called()

    def test_transport_failures(self):
        for error in (TimeoutError(), ConnectionRefusedError(), IncompleteRead(b"RIFF")):
            self.response.read.side_effect = error
            with self.assertRaises(PiperHTTPError):
                self.client.synthesize("Test")
        self.assertEqual(self.conn.close.call_count, 3)
        self.assertEqual(self.conn.request.call_count, 3)
