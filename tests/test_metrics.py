import unittest

from backend.metrics import PerformanceRecorder, percentile


class PercentileTests(unittest.TestCase):
    def test_linear_interpolation(self):
        values = [1, 2, 3, 4, 5]
        self.assertAlmostEqual(percentile(values, 0.50), 3.0)
        self.assertAlmostEqual(percentile(values, 0.95), 4.8)

    def test_empty_and_single(self):
        self.assertEqual(percentile([], 0.95), 0.0)
        self.assertEqual(percentile([7], 0.95), 7.0)


class RecorderTests(unittest.TestCase):
    def test_session_summary_and_rate(self):
        recorder = PerformanceRecorder()
        recorder.session_started("ses_1", 12.5, now=0.0)
        recorder.record_frame("ses_1", 10, now=0.0)
        recorder.record_frame("ses_1", 20, now=0.5)
        recorder.record_frame("ses_1", 30, now=1.0)

        summary = recorder.session_summary("ses_1")
        self.assertEqual(summary["count"], 3)
        self.assertEqual(summary["p50Ms"], 20.0)
        self.assertEqual(summary["p95Ms"], 29.0)
        self.assertEqual(summary["maxMs"], 30.0)
        self.assertEqual(summary["ratePerSec"], 2.0)
        self.assertEqual(summary["firstLoadMs"], 12.5)

    def test_unknown_session_returns_none(self):
        self.assertIsNone(PerformanceRecorder().session_summary("ses_404"))

    def test_global_summary_includes_launches(self):
        recorder = PerformanceRecorder()
        recorder.session_started("ses_1", 1.0, now=0.0)
        recorder.record_frame("ses_1", 5, now=0.0)
        recorder.record_frame("ses_1", 7, now=1.0)
        recorder.record_launch(4)
        recorder.record_launch(6)

        summary = recorder.summary()
        self.assertEqual(summary["sessions"], 1)
        self.assertEqual(summary["count"], 2)
        self.assertEqual(summary["launch"]["count"], 2)
        self.assertEqual(summary["launch"]["p50Ms"], 5.0)

    def test_empty_summary(self):
        summary = PerformanceRecorder().summary()
        self.assertEqual(summary["count"], 0)
        self.assertEqual(summary["p95Ms"], 0.0)
        self.assertEqual(summary["launch"]["count"], 0)


if __name__ == "__main__":
    unittest.main()
