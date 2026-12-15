import tempfile
import unittest
from pathlib import Path

from backend.launcher import Launcher


class FakeProcess:
    def __init__(self):
        self.exit_code = None

    def poll(self):
        return self.exit_code


class FakePopen:
    def __init__(self):
        self.calls = []
        self.process = FakeProcess()

    def __call__(self, args, **kwargs):
        self.calls.append((args, kwargs))
        return self.process


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.exe = Path(self._tmp.name) / "示例1.exe"
        self.exe.write_bytes(b"MZ")
        self.action = {"actionId": "act_0001", "name": "示例1", "exePath": str(self.exe)}

    def tearDown(self):
        self._tmp.cleanup()

    def test_starts_with_absolute_path_and_cwd(self):
        popen = FakePopen()
        result = Launcher(popen=popen).launch(self.action)
        self.assertEqual(result["result"], "STARTED")
        self.assertEqual(result["actionId"], "act_0001")
        self.assertGreaterEqual(result["durationMs"], 0.0)
        self.assertEqual(popen.calls, [([str(self.exe)], {"shell": False, "cwd": str(self.exe.parent)})])

    def test_ar_only_never_starts_a_process_even_in_control(self):
        popen = FakePopen()
        launcher = Launcher(popen=popen)
        action = {"name": "开灯", "overlay": "lamp", "overlayPosition": [.3, .4]}
        for preview, outcome in ((True, "PREVIEW"), (False, "OVERLAY")):
            result = launcher.launch(action, preview=preview)
            self.assertEqual(result["result"], outcome)
            self.assertEqual(result["overlay"], "lamp")
            self.assertEqual(result["overlayPosition"], [.3, .4])
        self.assertEqual(popen.calls, [])

    def test_program_and_overlay_share_the_same_trigger(self):
        popen = FakePopen()
        launcher = Launcher(popen=popen)
        action = {**self.action, "overlay": "car"}
        self.assertEqual(launcher.launch(action, preview=True)["overlay"], "car")
        self.assertEqual(popen.calls, [])
        for expected in ("STARTED", "ALREADY_RUNNING"):
            outcome = launcher.launch(action)
            self.assertEqual(outcome["result"], expected)
            self.assertEqual(outcome["overlay"], "car")
        self.assertEqual(len(popen.calls), 1)

    def test_old_demo_actions_can_opt_out(self):
        launcher = Launcher()
        for exe, effect in (("ThumbUp.exe", "like"), ("BookOpen.exe", "lamp")):
            action = {"exePath": "C:/demo/" + exe}
            self.assertEqual(launcher.launch(action, preview=True)["overlay"], effect)
            action["overlay"] = "none"
            self.assertNotIn("overlay", launcher.launch(action, preview=True))

    def test_second_launch_reports_already_running(self):
        popen = FakePopen()
        launcher = Launcher(popen=popen)
        launcher.launch(self.action)
        self.assertEqual(launcher.launch(self.action)["result"], "ALREADY_RUNNING")
        self.assertEqual(len(popen.calls), 1)

    def test_relaunch_after_process_exit(self):
        popen = FakePopen()
        launcher = Launcher(popen=popen)
        launcher.launch(self.action)
        popen.process.exit_code = 0
        self.assertEqual(launcher.launch(self.action)["result"], "STARTED")
        self.assertEqual(len(popen.calls), 2)

    def test_preview_does_not_start(self):
        popen = FakePopen()
        result = Launcher(popen=popen).launch(self.action, preview=True)
        self.assertEqual(result["result"], "PREVIEW")
        self.assertEqual(popen.calls, [])

    def test_missing_file_failed(self):
        popen = FakePopen()
        action = {"actionId": "act_0001", "name": "缺失", "exePath": str(self.exe) + ".missing"}
        result = Launcher(popen=popen).launch(action)
        self.assertEqual(result["result"], "FAILED")
        self.assertIn("缺失", result["reason"])
        self.assertEqual(popen.calls, [])

    def test_popen_failure_reports_failed(self):
        def broken(*_args, **_kwargs):
            raise OSError("拒绝访问")

        result = Launcher(popen=broken).launch(self.action)
        self.assertEqual(result["result"], "FAILED")
        self.assertIn("拒绝访问", result["reason"])


if __name__ == "__main__":
    unittest.main()
