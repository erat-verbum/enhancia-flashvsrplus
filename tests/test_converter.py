"""Isolated worker converter process tests (GPU-free, stdlib-only child)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from enhancia_flashvsrplus import converter
from enhancia_flashvsrplus.child import _config_from_json
from enhancia_flashvsrplus.config import Config
from enhancia_flashvsrplus.control import JobControl
from enhancia_flashvsrplus.jobs import JobManager
from tests.support import (
    make_config,
    make_mkv,
    make_submission,
    wait_until,
)

ROOT = Path(__file__).resolve().parent.parent

FAKE_WORKER = r"""
import json, os, signal, sys, time
control = os.fdopen(int(sys.argv[1]), "r", encoding="utf-8")
events = os.fdopen(int(sys.argv[2]), "w", encoding="utf-8")
def send(message):
    events.write(json.dumps(message) + "\n")
    events.flush()
def mark(path, value):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(str(value))
initial = json.loads(control.readline())
test = initial["parameters"].get("test", {})
mode = test["mode"]
if "pid_file" in test:
    mark(test["pid_file"], os.getpid())
if "config_file" in test:
    mark(test["config_file"], json.dumps(initial["config"], sort_keys=True))
if mode == "complete":
    send({"event": "progress", "percent": 25, "eta_seconds": 40})
    send({"event": "progress", "percent": 90, "eta_seconds": 2})
    send({"event": "result", "outcome": "completed"})
elif mode == "error":
    send({"event": "error", "message": "child boom"})
    sys.exit(1)
elif mode == "crash":
    sys.exit(7)
elif mode == "wait_action":
    mark(test["ready_file"], "ready")
    send({"event": "progress", "percent": 10, "eta_seconds": None})
    for line in control:
        message = json.loads(line)
        action = message.get("action")
        if action in ("pause", "suspend", "cancel", "shutdown"):
            mark(test["action_file"], action)
            send({"event": "result", "outcome": "stopped"})
            break
elif mode == "ignore_control":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    mark(test["ready_file"], "ready")
    while True:
        time.sleep(1)
"""


def _fake_command(control_fd: int, events_fd: int) -> list[str]:
    return [
        sys.executable,
        "-c",
        FAKE_WORKER,
        str(control_fd),
        str(events_fd),
    ]


def _real_child_command(body: str):
    """Build a worker command that exercises cli._job and child.run_child."""
    script = (
        "import os, sys, time\n"
        "from pathlib import Path\n"
        "from enhancia_flashvsrplus import cli, converter\n"
        "from enhancia_flashvsrplus.outcomes import RunOutcome\n"
        "def fake_conversion(job_id, parameters, config, control, on_progress):\n"
        f"{body}\n"
        "converter.run_conversion = fake_conversion\n"
        "sys.stderr = open('/dev/null', 'w')\n"
        "raise SystemExit(cli.main(['_job', sys.argv[1], sys.argv[2]]))\n"
    )

    def command(control_fd: int, events_fd: int) -> list[str]:
        return [
            sys.executable,
            "-c",
            script,
            str(control_fd),
            str(events_fd),
        ]

    return command


class IsolatedConverterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = make_config(self.root)
        self.parameters = {"input": str(self.root / "input" / "movie.mkv")}

    def tearDown(self):
        self.tmp.cleanup()

    def test_completed_child_relays_progress_and_exits_cleanly(self):
        progress = []
        config_file = self.root / "config.json"
        pid_file = self.root / "pid.txt"
        parameters = {
            **self.parameters,
            "test": {
                "mode": "complete",
                "config_file": str(config_file),
                "pid_file": str(pid_file),
            },
        }
        with mock.patch.object(
            converter, "_worker_command", side_effect=_fake_command
        ):
            outcome = converter.run_conversion_isolated(
                "job_test", parameters, self.config, JobControl(), lambda p, e: progress.append((p, e))
            )
        self.assertEqual(outcome, converter.RunOutcome.COMPLETED)
        self.assertEqual(progress, [(25, 40), (90, 2)])
        received = json.loads(config_file.read_text(encoding="utf-8"))
        self.assertEqual(received["state_dir"], str(self.config.state_dir))
        self.assertEqual(received["output_dir"], str(self.config.output_dir))
        self.assertEqual(received["device"], self.config.device)
        pid = int(pid_file.read_text(encoding="utf-8"))
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def test_control_actions_are_relayed_and_child_exits_before_return(self):
        for action, method in (
            ("pause", "request_pause"),
            ("suspend", "request_suspend"),
            ("cancel", "request_cancel"),
            ("shutdown", "request_shutdown"),
        ):
            with self.subTest(action=action), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                config = make_config(root)
                control = JobControl()
                ready_file = root / "ready"
                action_file = root / "action"
                pid_file = root / "pid"
                parameters = {
                    "input": str(root / "input" / "movie.mkv"),
                    "test": {
                        "mode": "wait_action",
                        "ready_file": str(ready_file),
                        "action_file": str(action_file),
                        "pid_file": str(pid_file),
                    },
                }
                result = {}
                errors = []

                def run():
                    try:
                        result["outcome"] = converter.run_conversion_isolated(
                            "job_test",
                            parameters,
                            config,
                            control,
                            lambda _p, _e: None,
                        )
                    except BaseException as exc:  # noqa: BLE001
                        errors.append(exc)

                with mock.patch.object(
                    converter, "_worker_command", side_effect=_fake_command
                ):
                    thread = threading.Thread(target=run)
                    thread.start()
                    wait_until(ready_file.exists)
                    getattr(control, method)()
                    thread.join(timeout=5)
                    self.assertFalse(thread.is_alive())
                self.assertEqual(errors, [])
                self.assertEqual(result["outcome"], converter.RunOutcome.STOPPED)
                self.assertEqual(action_file.read_text(encoding="utf-8"), action)
                pid = int(pid_file.read_text(encoding="utf-8"))
                with self.assertRaises(ProcessLookupError):
                    os.kill(pid, 0)

    def test_child_error_and_unexpected_exit_are_reported(self):
        with mock.patch.object(
            converter, "_worker_command", side_effect=_fake_command
        ):
            with self.assertRaisesRegex(RuntimeError, "child boom"):
                converter.run_conversion_isolated(
                    "job_test",
                    {**self.parameters, "test": {"mode": "error"}},
                    self.config,
                    JobControl(),
                    lambda _p, _e: None,
                )
            with self.assertRaisesRegex(RuntimeError, "exit code 7"):
                converter.run_conversion_isolated(
                    "job_test",
                    {**self.parameters, "test": {"mode": "crash"}},
                    self.config,
                    JobControl(),
                    lambda _p, _e: None,
                )

    def test_abort_escalates_to_process_group_and_returns_stopped(self):
        control = JobControl()
        ready_file = self.root / "ready"
        pid_file = self.root / "pid"
        parameters = {
            **self.parameters,
            "test": {
                "mode": "ignore_control",
                "ready_file": str(ready_file),
                "pid_file": str(pid_file),
            },
        }
        result = {}

        def run():
            result["outcome"] = converter.run_conversion_isolated(
                "job_test", parameters, self.config, control, lambda _p, _e: None
            )

        with mock.patch.object(
            converter, "_worker_command", side_effect=_fake_command
        ), mock.patch.object(converter, "_ABORT_GRACE_SECONDS", 0.05), \
                mock.patch.object(converter, "_TERM_GRACE_SECONDS", 0.05), \
                mock.patch.object(converter, "_REAP_SECONDS", 0.5):
            thread = threading.Thread(target=run)
            thread.start()
            wait_until(ready_file.exists)
            started = time.monotonic()
            control.request_cancel()
            thread.join(timeout=5)
            self.assertFalse(thread.is_alive())
            self.assertLess(time.monotonic() - started, 3.0)
        self.assertEqual(result["outcome"], converter.RunOutcome.STOPPED)
        pid = int(pid_file.read_text(encoding="utf-8"))
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def test_pre_requested_stop_does_not_spawn_child(self):
        control = JobControl()
        control.request_suspend()
        with mock.patch.object(
            converter,
            "_worker_command",
            side_effect=AssertionError("must not spawn"),
        ):
            outcome = converter.run_conversion_isolated(
                "job_test", self.parameters, self.config, control, lambda _p, _e: None
            )
        self.assertEqual(outcome, converter.RunOutcome.STOPPED)

    def test_config_round_trip(self):
        rebuilt = _config_from_json(converter._config_to_json(self.config))
        self.assertEqual(rebuilt, self.config)
        self.assertIsInstance(rebuilt.state_dir, Path)
        self.assertIsInstance(rebuilt.model_root, Path)

    def test_real_child_entrypoint_relays_progress_and_receives_config(self):
        marker = self.root / "child_marker.txt"
        progress = []
        command = _real_child_command(
            "    assert isinstance(config.state_dir, Path)\n"
            "    Path(%r).write_text(f'{job_id}|{config.state_dir}', encoding='utf-8')\n"
            "    on_progress(30, 5)\n"
            "    return RunOutcome.COMPLETED" % str(marker)
        )
        with mock.patch.object(converter, "_worker_command", side_effect=command):
            outcome = converter.run_conversion_isolated(
                "job_child",
                self.parameters,
                self.config,
                JobControl(),
                lambda p, e: progress.append((p, e)),
            )
        self.assertEqual(outcome, converter.RunOutcome.COMPLETED)
        self.assertEqual(progress, [(30, 5)])
        self.assertEqual(
            marker.read_text(encoding="utf-8"),
            f"job_child|{self.config.state_dir}",
        )

    def test_real_child_entrypoint_handles_control_commands_and_errors(self):
        for action, method, flag in (
            ("pause", "request_pause", "pause_requested"),
            ("suspend", "request_suspend", "suspend_requested"),
            ("cancel", "request_cancel", "cancel_requested"),
            ("shutdown", "request_shutdown", "shutdown_requested"),
        ):
            with self.subTest(action=action):
                progress_seen = threading.Event()
                command = _real_child_command(
                    "    on_progress(10, None)\n"
                    "    deadline = time.monotonic() + 5\n"
                    "    while time.monotonic() < deadline:\n"
                    f"        if control.{flag}:\n"
                    "            return RunOutcome.STOPPED\n"
                    "        time.sleep(0.01)\n"
                    "    return RunOutcome.STOPPED"
                )
                control = JobControl()
                result = {}

                def run():
                    result["outcome"] = converter.run_conversion_isolated(
                        "job_child",
                        self.parameters,
                        self.config,
                        control,
                        lambda _p, _e: progress_seen.set(),
                    )

                with mock.patch.object(
                    converter, "_worker_command", side_effect=command
                ):
                    thread = threading.Thread(target=run)
                    thread.start()
                    wait_until(progress_seen.is_set)
                    getattr(control, method)()
                    thread.join(timeout=5)
                    self.assertFalse(thread.is_alive())
                self.assertEqual(
                    result["outcome"], converter.RunOutcome.STOPPED
                )

        failing_command = _real_child_command(
            "    raise RuntimeError('child function boom')"
        )
        with mock.patch.object(
            converter, "_worker_command", side_effect=failing_command
        ):
            with self.assertRaisesRegex(RuntimeError, "child function boom"):
                converter.run_conversion_isolated(
                    "job_child",
                    self.parameters,
                    self.config,
                    JobControl(),
                    lambda _p, _e: None,
                )

    def test_default_job_manager_pauses_resumes_and_reaps_children(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = make_config(root)
            mkv = make_mkv(config)
            attempts = root / "attempts.txt"
            pids = root / "pids.txt"
            command = _real_child_command(
                "    count = Path(%r)\n"
                "    attempt = int(count.read_text()) + 1 if count.exists() else 1\n"
                "    count.write_text(str(attempt), encoding='utf-8')\n"
                "    with open(%r, 'a', encoding='utf-8') as handle:\n"
                "        handle.write(str(os.getpid()) + '\\n')\n"
                "    on_progress(20, 10)\n"
                "    if attempt == 1:\n"
                "        deadline = time.monotonic() + 5\n"
                "        while time.monotonic() < deadline and not control.pause_requested:\n"
                "            time.sleep(0.01)\n"
                "        return RunOutcome.STOPPED\n"
                "    return RunOutcome.COMPLETED"
                % (str(attempts), str(pids))
            )
            manager = JobManager(config)
            with mock.patch.object(
                converter, "_worker_command", side_effect=command
            ):
                manager.start()
                try:
                    job = manager.submit(make_submission(mkv))
                    wait_until(
                        lambda: manager.get_job(job["id"])["progress"]["percent"] == 20
                    )
                    paused = manager.pause(job["id"])
                    self.assertEqual(paused["state"], "paused")
                    first_pid = int(
                        pids.read_text(encoding="utf-8").splitlines()[0]
                    )
                    with self.assertRaises(ProcessLookupError):
                        os.kill(first_pid, 0)
                    self.assertFalse(manager.store.work_dir(job["id"]).exists())

                    self.assertEqual(
                        manager.resume(job["id"])["state"], "running"
                    )
                    wait_until(
                        lambda: manager.get_job(job["id"])["state"]
                        == "completed"
                    )
                    pids_list = [
                        int(line)
                        for line in pids.read_text(
                            encoding="utf-8"
                        ).splitlines()
                    ]
                    self.assertEqual(len(pids_list), 2)
                    for pid in pids_list:
                        with self.assertRaises(ProcessLookupError):
                            os.kill(pid, 0)
                finally:
                    manager.close()

    def test_parent_worker_imports_do_not_load_inference_stack(self):
        script = (
            "import sys\n"
            "from enhancia_flashvsrplus.jobs import JobManager\n"
            "from enhancia_flashvsrplus.api import make_server\n"
            "from enhancia_flashvsrplus.converter import run_conversion_isolated\n"
            "heavy = ('torch', 'numpy', 'PIL', 'triton', 'inference', 'models', "
            "'flashvsr_attn', 'enhancia_flashvsrplus.pipeline', "
            "'enhancia_flashvsrplus.model', 'enhancia_flashvsrplus.frames', "
            "'enhancia_flashvsrplus.writer')\n"
            "loaded = [name for name in heavy if name in sys.modules]\n"
            "assert not loaded, loaded\n"
            "print('clean')\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "clean")


if __name__ == "__main__":
    unittest.main()
