import unittest

from backend.rules import RuleEngine


def pose_rule(class_id="A", rule_id="rul_0001", action_id="act_0001", enabled=True):
    return {
        "ruleId": rule_id, "type": "pose", "classId": class_id,
        "actionId": action_id, "enabled": enabled,
    }


def state_rule(rule_id="rul_0002", from_id="CLOSED", to_id="OPEN", action_id="act_0001"):
    return {
        "ruleId": rule_id, "type": "state_change",
        "fromClassId": from_id, "toClassId": to_id,
        "actionId": action_id, "enabled": True,
    }


def sequence_rule(rule_id="rul_0003", steps=("S6", "S2", "S1"), timeout=2000):
    return {
        "ruleId": rule_id, "type": "sequence", "classIds": list(steps),
        "stepTimeoutMs": timeout, "actionId": "act_0001", "enabled": True,
    }


class PoseRuleTests(unittest.TestCase):
    def test_triggers_once_per_entry(self):
        engine = RuleEngine([pose_rule("A")], idle_class_id="IDLE")
        self.assertEqual(len(engine.update(0, "A", stable_changed=True)), 1)
        self.assertEqual(engine.update(100, "A", stable_changed=False), [])
        self.assertEqual(engine.update(200, "A", stable_changed=False), [])

    def test_requires_idle_to_rearm(self):
        engine = RuleEngine([pose_rule("A")], idle_class_id="IDLE")
        engine.update(0, "A", stable_changed=True)
        self.assertEqual(engine.update(100, "B", stable_changed=True), [])
        self.assertEqual(engine.update(200, "A", stable_changed=True), [])
        engine.update(300, "IDLE", stable_changed=True)
        self.assertEqual(len(engine.update(400, "A", stable_changed=True)), 1)

    def test_uncertain_frames_keep_lock(self):
        engine = RuleEngine([pose_rule("A")], idle_class_id="IDLE")
        engine.update(0, "A", stable_changed=True)
        self.assertEqual(engine.update(100, None, stable_changed=False, uncertain=True), [])
        self.assertEqual(engine.update(200, "A", stable_changed=False), [])

    def test_disabled_rule_ignored(self):
        engine = RuleEngine([pose_rule("A", enabled=False)], idle_class_id="IDLE")
        self.assertEqual(engine.update(0, "A", stable_changed=True), [])

    def test_reset_rearms(self):
        engine = RuleEngine([pose_rule("A")], idle_class_id="IDLE")
        engine.update(0, "A", stable_changed=True)
        engine.reset()
        self.assertEqual(len(engine.update(100, "A", stable_changed=True)), 1)


class StateChangeRuleTests(unittest.TestCase):
    def test_first_stable_state_only_builds_baseline(self):
        engine = RuleEngine([state_rule()], idle_class_id="IDLE")
        self.assertEqual(engine.update(0, "CLOSED", stable_changed=True), [])
        self.assertEqual(engine.update(100, "CLOSED", stable_changed=False), [])

    def test_confirmed_transition_triggers_and_updates_baseline(self):
        engine = RuleEngine([state_rule()], idle_class_id="IDLE")
        engine.update(0, "CLOSED", stable_changed=True)
        events = engine.update(100, "OPEN", stable_changed=True)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["classId"], "OPEN")
        self.assertEqual(engine.update(200, "OPEN", stable_changed=False), [])
        self.assertEqual(engine.update(300, "CLOSED", stable_changed=True), [])
        self.assertEqual(len(engine.update(400, "OPEN", stable_changed=True)), 1)

    def test_short_occlusion_keeps_baseline(self):
        engine = RuleEngine([state_rule()], idle_class_id="IDLE")
        engine.update(0, "CLOSED", stable_changed=True)
        engine.update(200, None, stable_changed=False, uncertain=True)
        engine.update(800, None, stable_changed=False, uncertain=True)
        self.assertEqual(len(engine.update(1000, "OPEN", stable_changed=True)), 1)

    def test_baseline_expires_after_timeout(self):
        engine = RuleEngine([state_rule()], idle_class_id="IDLE")
        engine.update(0, "CLOSED", stable_changed=True)
        engine.update(1600, None, stable_changed=False, uncertain=True)
        self.assertEqual(engine.update(1700, "OPEN", stable_changed=True), [])

    def test_scene_switch_clears_baseline(self):
        engine = RuleEngine([state_rule()], idle_class_id="IDLE")
        engine.update(0, "CLOSED", stable_changed=True)
        engine.update(100, "OTHER", stable_changed=True)
        self.assertEqual(engine.update(200, "OPEN", stable_changed=True), [])

    def test_short_idle_occlusion_keeps_baseline(self):
        engine = RuleEngine([state_rule()], idle_class_id="IDLE")
        engine.update(0, "CLOSED", stable_changed=True)
        engine.update(400, "IDLE", stable_changed=True)
        self.assertEqual(len(engine.update(900, "OPEN", stable_changed=True)), 1)

    def test_unrelated_state_timeout_clears_baseline(self):
        engine = RuleEngine([state_rule()], idle_class_id="IDLE")
        engine.update(0, "CLOSED", stable_changed=True)
        engine.update(100, "OTHER", stable_changed=True)
        engine.update(1700, "OTHER", stable_changed=False)
        self.assertEqual(engine.update(1800, "OPEN", stable_changed=True), [])


class SequenceRuleTests(unittest.TestCase):
    def test_completes_in_order_once(self):
        engine = RuleEngine([sequence_rule()], idle_class_id="IDLE")
        self.assertEqual(engine.update(0, "S6", stable_changed=True), [])
        self.assertEqual(engine.update(100, "S6", stable_changed=False), [])
        self.assertEqual(engine.update(200, "S2", stable_changed=True), [])
        events = engine.update(300, "S1", stable_changed=True)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["classId"], "S1")
        self.assertEqual(engine.update(400, "S1", stable_changed=False), [])

    def test_requires_idle_before_next_round(self):
        engine = RuleEngine([sequence_rule()], idle_class_id="IDLE")
        for t, step in enumerate(("S6", "S2", "S1")):
            engine.update(t * 100, step, stable_changed=True)
        for t, step in enumerate(("S6", "S2", "S1"), start=1):
            self.assertEqual(engine.update(t * 100 + 400, step, stable_changed=True), [])

        engine.update(800, "IDLE", stable_changed=True)
        engine.update(900, "S6", stable_changed=True)
        engine.update(1000, "S2", stable_changed=True)
        self.assertEqual(len(engine.update(1100, "S1", stable_changed=True)), 1)

    def test_idle_between_steps_keeps_progress(self):
        engine = RuleEngine([sequence_rule()], idle_class_id="IDLE")
        engine.update(0, "S6", stable_changed=True)
        engine.update(100, "IDLE", stable_changed=True)
        engine.update(200, "S2", stable_changed=True)
        self.assertEqual(len(engine.update(300, "S1", stable_changed=True)), 1)

    def test_wrong_step_resets(self):
        engine = RuleEngine([sequence_rule()], idle_class_id="IDLE")
        engine.update(0, "S6", stable_changed=True)
        engine.update(100, "S1", stable_changed=True)
        engine.update(200, "S2", stable_changed=True)
        self.assertEqual(engine.update(300, "S1", stable_changed=True), [])

    def test_step_timeout_resets(self):
        engine = RuleEngine([sequence_rule(timeout=2000)], idle_class_id="IDLE")
        engine.update(0, "S6", stable_changed=True)
        engine.update(1000, "S2", stable_changed=True)
        self.assertEqual(engine.update(3100, "S1", stable_changed=True), [])

    def test_restart_from_first_step_after_mistake(self):
        engine = RuleEngine([sequence_rule()], idle_class_id="IDLE")
        engine.update(0, "S6", stable_changed=True)
        engine.update(100, "S2", stable_changed=True)
        engine.update(200, "S1", stable_changed=True)
        engine.update(300, "IDLE", stable_changed=True)
        engine.update(400, "S6", stable_changed=True)
        engine.update(500, "S2", stable_changed=True)
        self.assertEqual(len(engine.update(600, "S1", stable_changed=True)), 1)

    def test_step_hits_reported_once(self):
        engine = RuleEngine([sequence_rule()], idle_class_id="IDLE")
        engine.update(0, "S6", stable_changed=True)
        engine.update(100, "S6", stable_changed=False)
        self.assertEqual(
            [(hit["stepIndex"], hit["classId"]) for hit in engine.take_step_hits()],
            [(0, "S6")],
        )
        self.assertEqual(engine.take_step_hits(), [])

        engine.update(200, "S2", stable_changed=True)
        engine.update(300, "S1", stable_changed=True)
        self.assertEqual([hit["stepIndex"] for hit in engine.take_step_hits()], [1, 2])

    def test_event_ids_are_unique(self):
        engine = RuleEngine([pose_rule("A"), sequence_rule()], idle_class_id="IDLE")
        first = engine.update(0, "A", stable_changed=True)[0]["eventId"]
        engine.update(100, "IDLE", stable_changed=True)
        second = engine.update(200, "A", stable_changed=True)[0]["eventId"]
        self.assertNotEqual(first, second)


if __name__ == "__main__":
    unittest.main()
