import unittest

from backend.state_machine import StabilityFilter


class StabilityFilterTests(unittest.TestCase):
    def feed(self, filter_, frames):
        return [filter_.update(t_ms, class_id, score, margin) for t_ms, class_id, score, margin in frames]

    def test_confirms_after_three_consecutive_frames(self):
        filter_ = StabilityFilter()
        first, second, third = self.feed(filter_, [
            (0, "A", 0.9, 0.5), (100, "A", 0.9, 0.5), (200, "A", 0.9, 0.5),
        ])
        self.assertIsNone(first["stableClassId"])
        self.assertIsNone(second["stableClassId"])
        self.assertEqual(second["candidateFrames"], 2)
        self.assertEqual(third["stableClassId"], "A")
        self.assertTrue(third["stableChanged"])
        self.assertEqual(third["candidateFrames"], 3)

    def test_thresholds_are_inclusive(self):
        filter_ = StabilityFilter()
        results = self.feed(filter_, [(0, "A", 0.80, 0.15)] * 3)
        self.assertEqual(results[-1]["stableClassId"], "A")

    def test_low_confidence_clears_candidate(self):
        filter_ = StabilityFilter()
        self.feed(filter_, [(0, "A", 0.9, 0.5), (100, "A", 0.9, 0.5)])
        rejected = filter_.update(200, "A", 0.79, 0.5)
        self.assertIsNone(rejected["stableClassId"])
        self.assertIsNone(rejected["candidateClassId"])
        self.assertEqual(rejected["candidateFrames"], 0)
        self.assertTrue(rejected["uncertain"])

        results = self.feed(filter_, [(300, "A", 0.9, 0.5), (400, "A", 0.9, 0.5), (500, "A", 0.9, 0.5)])
        self.assertEqual(results[-1]["stableClassId"], "A")

    def test_low_margin_counts_as_uncertain(self):
        filter_ = StabilityFilter()
        result = filter_.update(0, "A", 0.9, 0.14)
        self.assertTrue(result["uncertain"])
        self.assertIsNone(result["stableClassId"])

    def test_gap_over_250ms_restarts_count(self):
        filter_ = StabilityFilter()
        self.feed(filter_, [(0, "A", 0.9, 0.5), (100, "A", 0.9, 0.5)])
        restarted = filter_.update(400, "A", 0.9, 0.5)
        self.assertEqual(restarted["candidateFrames"], 1)
        self.assertIsNone(restarted["stableClassId"])

        results = self.feed(filter_, [(500, "A", 0.9, 0.5), (600, "A", 0.9, 0.5)])
        self.assertEqual(results[-1]["stableClassId"], "A")

    def test_gap_of_exactly_250ms_keeps_count(self):
        filter_ = StabilityFilter()
        self.feed(filter_, [(0, "A", 0.9, 0.5), (250, "A", 0.9, 0.5), (500, "A", 0.9, 0.5)])
        self.assertEqual(filter_.stable_class_id, "A")

    def test_uncertain_frames_keep_stable_state(self):
        filter_ = StabilityFilter()
        self.feed(filter_, [(0, "A", 0.9, 0.5)] * 3)
        result = filter_.update(300, "A", 0.5, 0.5)
        self.assertEqual(result["stableClassId"], "A")
        self.assertFalse(result["stableChanged"])
        self.assertTrue(result["uncertain"])

    def test_switching_candidate_resets_count(self):
        filter_ = StabilityFilter()
        results = self.feed(filter_, [
            (0, "A", 0.9, 0.5), (100, "A", 0.9, 0.5),
            (200, "B", 0.9, 0.5), (300, "B", 0.9, 0.5),
        ])
        self.assertIsNone(results[-1]["stableClassId"])
        self.assertEqual(results[-1]["candidateClassId"], "B")
        self.assertEqual(results[-1]["candidateFrames"], 2)

        confirmed = filter_.update(400, "B", 0.9, 0.5)
        self.assertEqual(confirmed["stableClassId"], "B")
        self.assertTrue(confirmed["stableChanged"])

    def test_new_class_needs_three_frames_to_replace_stable(self):
        filter_ = StabilityFilter()
        self.feed(filter_, [(0, "A", 0.9, 0.5)] * 3)
        second = filter_.update(300, "B", 0.9, 0.5)
        self.assertEqual(second["stableClassId"], "A")
        self.assertFalse(second["stableChanged"])

        self.feed(filter_, [(400, "B", 0.9, 0.5), (500, "B", 0.9, 0.5)])
        self.assertEqual(filter_.stable_class_id, "B")

    def test_non_monotonic_timestamp_resets_count(self):
        filter_ = StabilityFilter()
        self.feed(filter_, [(0, "A", 0.9, 0.5), (100, "A", 0.9, 0.5)])
        result = filter_.update(50, "A", 0.9, 0.5)
        self.assertEqual(result["candidateFrames"], 1)

    def test_reset_clears_state(self):
        filter_ = StabilityFilter()
        self.feed(filter_, [(0, "A", 0.9, 0.5)] * 3)
        filter_.reset()
        self.assertIsNone(filter_.stable_class_id)
        result = filter_.update(0, "A", 0.9, 0.5)
        self.assertEqual(result["candidateFrames"], 1)

    def test_constructor_validates_options(self):
        for kwargs in ({"confidence": 1.5}, {"margin": -0.1}, {"stable_frames": 0}, {"max_gap_ms": 0}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    StabilityFilter(**kwargs)


if __name__ == "__main__":
    unittest.main()
