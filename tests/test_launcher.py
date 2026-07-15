from __future__ import annotations

from unittest.mock import patch

from zero.launcher import Launcher


class FakeProcess:
    next_pid = 100

    def __init__(self, command, cwd=None, *, return_code=None):
        self.command = command
        self.cwd = cwd
        self.return_code = return_code
        self.terminated = False
        self.killed = False
        self.pid = FakeProcess.next_pid
        FakeProcess.next_pid += 1

    def poll(self):
        if self.terminated or self.killed:
            return -15
        return self.return_code

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        return self.poll()


def test_launcher_starts_one_process_per_selected_service():
    processes = []

    def make_process(command, cwd=None):
        process = FakeProcess(command, cwd)
        processes.append(process)
        return process

    launcher = Launcher(["zero-core", "zero-tts"], shutdown_timeout_s=1)
    with patch("zero.launcher.subprocess.Popen", side_effect=make_process):
        launcher.start()

    assert [process.command[-1] for process in processes] == ["zero.main", "zero.audio.tts_service"]
    assert len({process.pid for process in processes}) == 2
    launcher.stop()
    assert all(process.terminated for process in processes)


def test_child_failure_stops_group_and_propagates_status():
    processes = []

    def make_process(command, cwd=None):
        return_code = 7 if not processes else None
        process = FakeProcess(command, cwd, return_code=return_code)
        processes.append(process)
        return process

    launcher = Launcher(["zero-core", "zero-audio"], shutdown_timeout_s=1)
    with patch("zero.launcher.subprocess.Popen", side_effect=make_process):
        assert launcher.run() == 7

    assert processes[1].terminated


def test_unknown_service_is_rejected():
    try:
        Launcher(["zero-unknown"], shutdown_timeout_s=1)
    except ValueError as error:
        assert "zero-unknown" in str(error)
    else:
        raise AssertionError("unknown service was accepted")
