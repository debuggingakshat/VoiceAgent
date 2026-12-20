# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

import unittest
from unittest.mock import Mock, patch

import test_audio_abort as probe


class AbortLifecycleTests(unittest.TestCase):
    def test_timeout_does_not_count_as_clean_shutdown(self):
        stream = Mock(active=False)
        with patch.object(probe.sd, "OutputStream", return_value=stream), \
                patch.object(probe.threading, "Thread") as worker, patch.object(probe.time, "sleep"):
            worker.return_value.is_alive.return_value = True
            self.assertFalse(probe.run_abort_timing_test()[1])
        stream.close.assert_called_once()

    def test_output_failure_stops_and_joins_mic(self):
        with patch.object(probe.sd, "OutputStream", side_effect=RuntimeError("device lost")), \
                patch.object(probe.threading, "Thread") as worker:
            with self.assertRaisesRegex(RuntimeError, "device lost"):
                probe.run_full_duplex_test()
            worker.return_value.join.assert_called_once()
