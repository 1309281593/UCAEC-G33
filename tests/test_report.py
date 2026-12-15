import csv
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from backend import config, report, store
from backend.events import EventStore


class ReportTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.root = base / "projects"
        self.results = base / "results"
        project = store.create_project({"name": "验收测试"}, root=self.root)
        self.pid = project["projectId"]
        config.add_class(self.pid, "OK", root=self.root)
        self.events = EventStore()

    def tearDown(self):
        self._tmp.cleanup()

    def record(self, event_id, launch_result, rule_type="pose"):
        self.events.record(self.pid, {
            "eventId": event_id, "sessionId": "ses_0001", "frameId": 3,
            "source": "camera", "tMs": 200.0, "classId": "cls_0002",
            "ruleId": "rul_0001", "type": rule_type, "versionId": "ver_0001",
            "actionId": "act_0001", "launch": {"result": launch_result},
        }, root=self.root)

    def export(self, **kwargs):
        return report.export_acceptance(
            self.pid, root=self.root, results_dir=self.results,
            now=datetime(2026, 12, 3, 12, 0, 0), **kwargs,
        )

    def test_exports_markdown_and_archives_events(self):
        self.record("evt_0001", "STARTED")
        self.record("evt_0002", "PREVIEW", rule_type="state_change")

        result = self.export(performance={
            "count": 120, "firstLoadMs": 2100.0, "p50Ms": 62.5, "p95Ms": 180.0,
            "ratePerSec": 9.2, "launch": {"p95Ms": 35.0},
        })

        report_path = Path(result["reportPath"])
        self.assertTrue(report_path.is_file())
        self.assertEqual(report_path.name, f"{self.pid}_20261203-120000.md")
        self.assertTrue(Path(result["eventsPath"]).is_file())
        self.assertEqual(result["events"]["total"], 2)
        self.assertEqual(result["events"]["byResult"], {"STARTED": 1, "PREVIEW": 1})

        text = report_path.read_text(encoding="utf-8")
        self.assertIn("事件统计", text)
        self.assertIn("STARTED", text)
        self.assertIn("state_change", text)
        self.assertIn("P95", text)
        self.assertIn("2100.0 ms", text)

        with Path(result["eventsPath"]).open("r", newline="", encoding="utf-8") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 2)

    def test_includes_active_version_details(self):
        directory = self.root / self.pid / "versions" / "ver_0001"
        directory.mkdir(parents=True)
        (directory / "head.keras").write_bytes(b"head")
        (directory / "version.json").write_text(json.dumps({
            "versionId": "ver_0001",
            "classIds": ["cls_0001", "cls_0002"],
            "featureDim": 1024,
            "backbone": {"digest": "abc", "preprocessVersion": "v1"},
            "weightsFile": "head.keras",
            "metrics": {"valLoss": 0.12, "valAccuracy": 0.95},
        }), encoding="utf-8")
        project = store.load_project(self.pid, root=self.root)
        project["activeVersion"] = "ver_0001"
        store.save_project(project, root=self.root)

        result = self.export()
        text = Path(result["reportPath"]).read_text(encoding="utf-8")
        self.assertIn("ver_0001", text)
        self.assertIn("2 类", text)
        self.assertIn("0.12", text)

    def test_no_events_still_writes_report(self):
        result = self.export()
        self.assertIsNone(result["eventsPath"])
        text = Path(result["reportPath"]).read_text(encoding="utf-8")
        self.assertIn("暂无事件", text)
        self.assertIn("未提供性能数据", text)

    def test_preview_cannot_substitute_for_control_feedback(self):
        output = self.export(performance={"p95Ms": 12, "ratePerSec": 10,
                                          "feedback": {"count": 0, "p95Ms": 0}})
        text = Path(output["reportPath"]).read_text(encoding="utf-8")
        self.assertIn("动作反馈 P95 | 未测量", text)
        self.assertIn("启动请求 P95 | 未测量", text)
        self.assertIn("无法判定", text)

    def test_latency_target_uses_feedback_and_rate(self):
        output = self.export(performance={"p95Ms": 12, "ratePerSec": 10,
                                          "feedback": {"count": 2, "p95Ms": 851}})
        text = Path(output["reportPath"]).read_text(encoding="utf-8")
        self.assertIn("动作反馈 P95 | 851 ms", text)
        self.assertIn("未达到", text)


if __name__ == "__main__":
    unittest.main()
