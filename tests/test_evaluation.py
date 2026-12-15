import unittest

from backend.evaluation import match_events


class MatchTests(unittest.TestCase):
    def test_duplicate_wrong_and_late_are_counted(self):
        expected = [{"actionId": "A", "startMs": 100, "endMs": 200},
                    {"actionId": "B", "startMs": 300, "endMs": 500}]
        events = [{"actionId": "A", "tMs": 100}, {"actionId": "A", "tMs": 200},
                  {"actionId": "A", "tMs": 450}, {"actionId": "B", "tMs": 501}]
        result = match_events(expected, events)
        self.assertEqual(result["hits"], 1)
        self.assertEqual(result["falseTriggers"], 3)
        self.assertEqual(result["misses"], 1)
        self.assertEqual(result["missed"], [expected[1]])

    def test_idle_clip_all_triggers_are_false(self):
        result = match_events([], [{"actionId": "A", "tMs": 1}])
        self.assertEqual(result["falseTriggers"], 1)
        self.assertEqual(result["misses"], 0)

    def test_overlapping_windows_can_only_consume_one_event_each(self):
        expected = [{"actionId": "A", "startMs": 20, "endMs": 200},
                    {"actionId": "A", "startMs": 80, "endMs": 100}]
        events = [{"actionId": "A", "tMs": 180}, {"actionId": "A", "tMs": 90}]
        self.assertEqual(match_events(expected, events)["hits"], 2)
