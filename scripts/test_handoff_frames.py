# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

import unittest

import numpy as np

from streaming_pipeline import _handoff_frames


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.frames = [np.full(512, i, dtype=np.float32) for i in range(35)]

    def test_nearby_ack_gap_and_pending_reads_once(self):
        f = self.frames
        result = _handoff_frames(f, f[17:25], f[5:11])
        self.assertEqual([x[0] for x in result], list(range(2, 35)))

    def test_distinct_older_ack_excluded(self):
        f = self.frames
        result = _handoff_frames(f, f[18:25], f[5:11])
        self.assertEqual([x[0] for x in result], list(range(15, 35)))

    def test_expired_window_preserves_decision(self):
        f = self.frames
        self.assertIs(_handoff_frames(f[20:], f, []), f)
        self.assertEqual(_handoff_frames(f, [], f[:3]), [])
