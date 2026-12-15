import json
import os
import tempfile
import unittest
from pathlib import Path

from backend import config, store


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "projects"
        self.project = store.create_project({"name": "配置测试"}, root=self.root)
        self.pid = self.project["projectId"]

    def tearDown(self):
        self._tmp.cleanup()

    def reload(self):
        return store.load_project(self.pid, root=self.root)

    def add_ok(self):
        return config.add_class(self.pid, "OK", root=self.root)

    def add_action(self, name="示例1", exe=r"C:\Demo\demo-1.exe"):
        return config.save_action(self.pid, {"name": name, "exePath": exe}, root=self.root)

    def test_add_class_allocates_sequential_stable_ids(self):
        first = config.add_class(self.pid, "OK", root=self.root)
        second = config.add_class(self.pid, "  竖拇指  ", root=self.root)
        self.assertEqual((first["classId"], second["classId"]), ("cls_0002", "cls_0003"))
        self.assertEqual(second["name"], "竖拇指")
        self.assertEqual(self.reload()["counters"]["category"], 4)

    def test_add_class_rejects_empty_name_and_keeps_counter(self):
        for bad in ("", "   ", None, 5):
            with self.subTest(name=bad):
                with self.assertRaises(store.ProjectValidationError):
                    config.add_class(self.pid, bad, root=self.root)
        self.assertEqual(self.reload()["counters"]["category"], 2)

    def test_add_class_unknown_project(self):
        with self.assertRaises(store.ProjectNotFound):
            config.add_class("prj_000000000000", "OK", root=self.root)

    def test_save_action_allocates_and_normalizes_path(self):
        action = self.add_action(exe="demo-programs/demo-1.exe")
        self.assertEqual(action["actionId"], "act_0001")
        self.assertTrue(os.path.isabs(action["exePath"]))
        self.assertTrue(action["exePath"].endswith("demo-1.exe"))

    def test_rebind_action_keeps_id(self):
        self.add_action()
        updated = config.save_action(
            self.pid,
            {"actionId": "act_0001", "name": "示例1-改", "exePath": r"C:\Demo\other.exe"},
            root=self.root,
        )
        self.assertEqual(updated["actionId"], "act_0001")
        stored = self.reload()["actions"]
        self.assertEqual(len(stored), 1)
        self.assertEqual(stored[0]["actionId"], "act_0001")
        self.assertEqual(stored[0]["name"], "示例1-改")
        self.assertEqual(stored[0]["exePath"], r"C:\Demo\other.exe")

    def test_overlay_only_and_rebind_to_program(self):
        action = config.save_action(self.pid, {
            "name": "开灯", "overlay": "lamp", "overlayPosition": [.2, .7],
        }, root=self.root)
        self.assertEqual(self.reload()["actions"], [action])
        self.assertEqual(config.get_status(self.pid, root=self.root)["missingActionIds"], [])
        updated = config.save_action(self.pid, {
            "actionId": action["actionId"], "name": "按钮", "exePath": "missing.exe", "overlay": "none",
        }, root=self.root)
        self.assertEqual(self.reload()["actions"], [updated])
        self.assertNotIn("overlayPosition", updated)
        self.assertEqual(config.get_status(self.pid, root=self.root)["missingActionIds"], [action["actionId"]])

    def test_invalid_overlay_or_missing_output_rejected(self):
        for fields in ({"overlay": "none"}, {"overlay": []}, {"overlay": "unknown", "exePath": "x.exe"},
                       {"overlay": "car", "overlayPosition": [True, .1]},
                       {"overlay": "fan", "overlayPosition": [1, float("nan")]},
                       {"overlay": "lamp", "overlayPosition": [1.1, .2]},
                       {"overlay": "arrow", "overlayPosition": [0]},
                       {"overlayPosition": [0, 0], "exePath": "x.exe"}):
            with self.subTest(fields=fields), self.assertRaises(store.ProjectValidationError):
                config.save_action(self.pid, {"name": "测试", **fields}, root=self.root)
        self.assertEqual(self.reload()["actions"], [])

    def test_save_action_unknown_id(self):
        with self.assertRaises(store.ProjectValidationError):
            config.save_action(
                self.pid,
                {"actionId": "act_0009", "name": "x", "exePath": "a.exe"},
                root=self.root,
            )

    def test_save_rule_allocates_and_defaults_enabled(self):
        category = self.add_ok()
        self.add_action()
        rule = config.save_rule(
            self.pid,
            {"type": "pose", "actionId": "act_0001", "classId": category["classId"]},
            root=self.root,
        )
        self.assertEqual(rule["ruleId"], "rul_0001")
        self.assertTrue(rule["enabled"])
        self.assertTrue(self.reload()["rules"][0]["enabled"])

    def test_save_rule_rejects_bad_refs_and_idle_pose(self):
        category = self.add_ok()
        with self.assertRaises(store.ProjectValidationError):
            config.save_rule(
                self.pid,
                {"type": "pose", "actionId": "act_9999", "classId": category["classId"]},
                root=self.root,
            )
        self.add_action()
        for class_id in ("cls_0001", "cls_9999"):
            with self.subTest(class_id=class_id):
                with self.assertRaises(store.ProjectValidationError):
                    config.save_rule(
                        self.pid,
                        {"type": "pose", "actionId": "act_0001", "classId": class_id},
                        root=self.root,
                    )

    def test_save_rule_unknown_type_and_fields(self):
        self.add_action()
        with self.assertRaises(store.ProjectValidationError):
            config.save_rule(self.pid, {"type": "wave", "actionId": "act_0001"}, root=self.root)
        with self.assertRaises(store.ProjectValidationError):
            config.save_rule(
                self.pid,
                {"type": "pose", "actionId": "act_0001", "classId": "cls_0002", "extra": 1},
                root=self.root,
            )

    def test_sequence_rule_defaults_and_update(self):
        config.add_class(self.pid, "数字2", root=self.root)
        config.add_class(self.pid, "数字1", root=self.root)
        self.add_action()
        rule = config.save_rule(
            self.pid,
            {"type": "sequence", "actionId": "act_0001", "classIds": ["cls_0002", "cls_0003"]},
            root=self.root,
        )
        self.assertEqual(rule["stepTimeoutMs"], 2000)

        updated = config.save_rule(
            self.pid,
            {
                "ruleId": rule["ruleId"],
                "type": "sequence",
                "actionId": "act_0001",
                "classIds": ["cls_0003", "cls_0002"],
                "stepTimeoutMs": 1500,
            },
            root=self.root,
        )
        self.assertEqual(updated["ruleId"], rule["ruleId"])
        stored = self.reload()["rules"][0]
        self.assertEqual(stored["classIds"], ["cls_0003", "cls_0002"])
        self.assertEqual(stored["stepTimeoutMs"], 1500)

    def test_sequence_rejects_repeated_step(self):
        config.add_class(self.pid, "数字2", root=self.root)
        self.add_action()
        with self.assertRaises(store.ProjectValidationError):
            config.save_rule(
                self.pid,
                {"type": "sequence", "actionId": "act_0001", "classIds": ["cls_0002", "cls_0002"]},
                root=self.root,
            )

    def test_get_status_reports_missing_program(self):
        action = self.add_action(exe=r"C:\NotExist\missing.exe")
        status = config.get_status(self.pid, root=self.root)
        self.assertFalse(status["model"]["ready"])
        self.assertEqual(status["model"]["reason"], "尚未启用模型")
        self.assertEqual(status["missingActionIds"], [action["actionId"]])
        self.assertFalse(status["actions"][0]["ready"])
        self.assertFalse(status["ready"])

    def test_get_status_ready_with_model_and_program(self):
        directory = self.root / self.pid / "versions" / "ver_0001"
        directory.mkdir()
        project = self.reload()
        project["activeVersion"] = "ver_0001"
        store.save_project(project, root=self.root)

        (directory / "head.keras").write_bytes(b"head")
        (directory / "version.json").write_text(json.dumps({
            "versionId": "ver_0001",
            "classIds": [item["classId"] for item in project["categories"]],
            "featureDim": 1024,
            "backbone": {"digest": "abc", "preprocessVersion": "v1"},
            "weightsFile": "head.keras",
        }), encoding="utf-8")

        exe = self.root / "demo.exe"
        exe.write_text("", encoding="utf-8")
        self.add_action(exe=str(exe))

        status = config.get_status(self.pid, root=self.root)
        self.assertTrue(status["model"]["ready"])
        self.assertTrue(status["actions"][0]["ready"])
        self.assertEqual(status["missingActionIds"], [])
        self.assertTrue(status["ready"])

    def test_get_status_passes_session_through(self):
        session = {"sessionId": "ses_0001", "source": "camera", "mode": "control"}
        status = config.get_status(self.pid, session=session, root=self.root)
        self.assertEqual(status["session"], session)


if __name__ == "__main__":
    unittest.main()
