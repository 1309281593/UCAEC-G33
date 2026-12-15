import copy
import json
import tempfile
import unittest
from pathlib import Path

from backend import store

ROOT = Path(__file__).resolve().parents[1]


class StoreTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "projects"

    def tearDown(self):
        self._tmp.cleanup()

    def make(self, settings=None):
        return store.create_project(settings or {"name": "课堂演示"}, root=self.root)

    def sample(self):
        path = ROOT / "backend" / "sample_project.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def test_create_initializes_layout_and_idle(self):
        project = self.make()
        project_id = project["projectId"]

        self.assertRegex(project_id, r"^prj_[0-9a-f]{12}$")
        self.assertEqual([c["classId"] for c in project["categories"]], ["cls_0001"])
        self.assertTrue(project["categories"][0]["isIdle"])
        self.assertIsNone(project["activeVersion"])
        self.assertEqual(project["counters"], {"category": 2, "action": 1, "rule": 1, "version": 1})
        for sub in store._SUBDIRS:
            self.assertTrue((self.root / project_id / sub).is_dir(), sub)

    def test_create_uses_given_settings_and_unique_ids(self):
        first = self.make({"name": "项目 A", "roi": [0.1, 0.2, 0.9, 0.8]})
        second = self.make({"name": "项目 B"})
        self.assertNotEqual(first["projectId"], second["projectId"])
        loaded = store.load_project(first["projectId"], root=self.root)
        self.assertEqual(loaded["roi"], [0.1, 0.2, 0.9, 0.8])
        self.assertEqual(loaded["name"], "项目 A")

    def test_save_persists_and_bumps_updated_at(self):
        project = self.make()
        project["name"] = "改过的名字"
        project["updatedAt"] = "2020-01-01T00:00:00+08:00"
        store.save_project(project, root=self.root)

        loaded = store.load_project(project["projectId"], root=self.root)
        self.assertEqual(loaded["name"], "改过的名字")
        self.assertNotEqual(loaded["updatedAt"], "2020-01-01T00:00:00+08:00")

    def test_save_leaves_no_temp_files(self):
        project = self.make()
        store.save_project(project, root=self.root)
        leftovers = list((self.root / project["projectId"]).glob(".*.tmp"))
        self.assertEqual(leftovers, [])

    def test_create_rejects_bad_input(self):
        for settings in ({"name": "  "}, {"roi": [0.5, 0.1, 0.4, 0.9]}, {"unknown": 1}):
            with self.subTest(settings=settings):
                with self.assertRaises(store.ProjectValidationError):
                    self.make(settings)

    def test_load_rejects_bad_project_id(self):
        for project_id in ("../escape", "prj_XYZ", "", None):
            with self.subTest(project_id=project_id):
                with self.assertRaises(store.ProjectNotFound):
                    store.load_project(project_id, root=self.root)

    def test_sample_project_is_valid(self):
        self.assertEqual(store.validate_project(self.sample()), [])

    def test_validation_catches_semantic_errors(self):
        cases = []

        duplicate = self.sample()
        duplicate["categories"][1]["classId"] = "cls_0001"
        cases.append(("classId 重复", duplicate))

        two_idle = self.sample()
        two_idle["categories"][1]["isIdle"] = True
        cases.append(("恰好有一个", two_idle))

        pose_on_idle = self.sample()
        pose_on_idle["rules"][0]["classId"] = "cls_0001"
        cases.append(("不能指向空闲类", pose_on_idle))

        missing_action = self.sample()
        missing_action["rules"][0]["actionId"] = "act_9999"
        cases.append(("不存在的动作", missing_action))

        same_state = self.sample()
        same_state["rules"][1]["toClassId"] = same_state["rules"][1]["fromClassId"]
        cases.append(("不能相同", same_state))

        repeat_step = self.sample()
        repeat_step["rules"].append({
            "ruleId": "rul_0003", "type": "sequence", "enabled": True,
            "actionId": "act_0001", "stepTimeoutMs": 2000,
            "classIds": ["cls_0002", "cls_0002", "cls_0004"],
        })
        repeat_step["counters"]["rule"] = 4
        cases.append(("相邻步骤不能相同", repeat_step))

        small_counter = self.sample()
        small_counter["counters"]["category"] = 4
        cases.append(("counters.category", small_counter))

        unknown_key = self.sample()
        unknown_key["extra"] = 1
        cases.append(("未知字段", unknown_key))

        for needle, project in cases:
            with self.subTest(needle=needle):
                issues = store.validate_project(project)
                self.assertTrue(any(needle in issue for issue in issues), issues)

    def test_schema_version_too_new(self):
        project = self.make()
        project["schemaVersion"] = 2
        with self.assertRaises(store.SchemaVersionError):
            store.save_project(project, root=self.root)

    def test_load_reports_corrupt_json(self):
        broken = self.root / "prj_000000000000"
        broken.mkdir(parents=True)
        (broken / "project.json").write_text("{oops", encoding="utf-8")
        with self.assertRaises(store.ProjectValidationError):
            store.load_project("prj_000000000000", root=self.root)
        self.assertEqual(store.list_projects(root=self.root), [])

    def test_list_projects_skips_broken_and_returns_summaries(self):
        self.make({"name": "项目 A"})
        self.make({"name": "项目 B"})
        broken = self.root / "prj_ffffffffffff"
        broken.mkdir(parents=True)
        (broken / "project.json").write_text("{}", encoding="utf-8")

        summaries = store.list_projects(root=self.root)
        self.assertEqual(sorted(item["name"] for item in summaries), ["项目 A", "项目 B"])
        self.assertTrue(all(item["path"].endswith(item["projectId"]) for item in summaries))
        self.assertEqual(store.list_projects(root=self.root / "missing"), [])

    def test_saving_validation_error_does_not_touch_disk(self):
        project = self.make()
        before = (self.root / project["projectId"] / "project.json").read_text(encoding="utf-8")
        bad = copy.deepcopy(project)
        bad["roi"] = [0.9, 0.1, 0.2, 0.8]
        with self.assertRaises(store.ProjectValidationError):
            store.save_project(bad, root=self.root)
        after = (self.root / project["projectId"] / "project.json").read_text(encoding="utf-8")
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
