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
