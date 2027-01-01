"""Model loading may back off but cannot omit or reorder weights."""
from hashlib import sha256
from io import BytesIO
import unittest
from unittest.mock import patch

from gui.experts.load_pacing import LoadPacer, MIB


class ScanPacingTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.enterContext(patch('gui.experts.load_pacing.time.monotonic', lambda: self.now))
        self.enterContext(patch('gui.experts.load_pacing.time.sleep', self.advance))
        self.enterContext(patch('gui.experts.load_pacing.package_sensor', return_value=None))
        self.enterContext(patch('gui.experts.load_pacing.Path.read_text',
                                return_value='some avg10=0.00 avg60=0.00 total=1'))
        self.pacer = LoadPacer()

    def advance(self, seconds):
        self.now += seconds

    def test_hash_and_fallback_rate(self):
        data = b'abcd' * (2 * MIB) + b'end'
        digest = sha256()
        for block in self.pacer.chunks(BytesIO(data)):
            self.assertLessEqual(len(block), 2 * MIB)
            digest.update(block)
        self.assertEqual(digest.digest(), sha256(data).digest())
        self.assertAlmostEqual(self.now, len(data) / (320 * MIB))

    def test_hot_start_mid_scan_and_cooldown(self):
        values = [61, 59, 57, 72, 65, 58, 60, 55]
        with patch.object(self.pacer, 'temperature', side_effect=values):
            self.assertEqual(list(self.pacer.chunks(BytesIO(b'body'))), [b'body'])
        self.assertAlmostEqual(self.pacer.paused, 0.5)

    def test_slow_reader_does_not_build_credit_or_sleep_twice(self):
        with patch.object(self.pacer, 'temperature', return_value=45):
            blocks = self.pacer.chunks(BytesIO(b'a' * (4 * MIB)))
            next(blocks)
            self.advance(0.1)
            next(blocks)
            self.assertEqual(self.now, 0.1)
            self.assertEqual(list(blocks), [])
            self.assertAlmostEqual(self.now, 0.1 + 2 / 400)

    def test_hot_sample_during_hash_prevents_next_read(self):
        body = BytesIO(b'x' * (6 * MIB))
        with patch.object(self.pacer, 'temperature', side_effect=[48, 78, 78]):
            blocks = self.pacer.chunks(body)
            self.assertEqual(len(next(blocks)), 2 * MIB)
            with self.assertRaisesRegex(RuntimeError, 'too hot'):
                next(blocks)
        self.assertEqual(body.tell(), 2 * MIB)

    def test_isolated_peak_pauses_then_resumes_same_digest_after_stable_readings(self):
        body = b'x' * (2 * MIB) + b'final bytes'
        values = [48, 81, 52, 61] + [52] * 12
        with patch.object(self.pacer, 'temperature', side_effect=values):
            self.assertEqual(b''.join(self.pacer.chunks(BytesIO(body))), body)
        self.assertAlmostEqual(self.pacer.paused, 1.2)

    def test_extreme_peak_or_lost_sensor_fails_before_reading(self):
        for values in ([84], [65, None]):
            handle = BytesIO(b'body')
            with patch.object(self.pacer, 'temperature', side_effect=values):
                with self.assertRaises(RuntimeError):
                    list(self.pacer.chunks(handle))
            self.assertEqual(handle.tell(), 0)

    def test_pressure_backoff_is_sticky_and_never_skips_bytes(self):
        data = bytes(range(256)) * (5 * MIB // 256)
        with patch('gui.experts.load_pacing.Path.read_text',
                   side_effect=['some avg10=12.3', 'some avg10=5', 'some avg10=0', 'some avg10=0']):
            blocks = self.pacer.chunks(BytesIO(data))
            seen = [next(blocks)]
            self.advance(.5)
            seen.append(next(blocks))
            self.advance(.5)
            seen.append(next(blocks))
            self.advance(2.1)
            seen.extend(blocks)
        self.assertEqual([len(x) // MIB for x in seen], [1, 1, 1, 2])
        self.assertEqual(b"".join(seen), data)

    def test_cpu_pressure_is_optional(self):
        for error in (OSError(), ValueError(), KeyError()):
            with patch('gui.experts.load_pacing.Path.read_text', side_effect=error):
                self.assertFalse(LoadPacer().busy())

    def test_sustained_heat_cannot_admit_a_partial_model(self):
        handle = BytesIO(b'a')
        with patch.object(self.pacer, 'temperature', return_value=75):
            with self.assertRaisesRegex(RuntimeError, 'cooling'):
                list(self.pacer.chunks(handle))
        self.assertEqual(handle.tell(), 0)
        self.assertLess(self.now, 45.2)
