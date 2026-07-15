"""Launch and supervise Zero's Python runtime services as child processes."""

from __future__ import annotations

import argparse
import logging
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Sequence

from .config import get, path


LOG = logging.getLogger("zero.launcher")

SERVICE_MODULES = {
    "zero-core": "zero.main",
    "zero-audio": "zero.audio.audio_service",
    "zero-tts": "zero.audio.tts_service",
    "zero-vision-service": "zero.vision.vision_service",
    "zero-vision-worker": "zero.vision.vision_worker",
}


@dataclass(slots=True)
class Child:
    name: str
    process: subprocess.Popen[bytes]


class Launcher:
    def __init__(self, service_names: Sequence[str], shutdown_timeout_s: float) -> None:
        unknown = sorted(set(service_names) - SERVICE_MODULES.keys())
        if unknown:
            raise ValueError(f"unknown launcher services: {', '.join(unknown)}")
        self.service_names = list(service_names)
        self.shutdown_timeout_s = shutdown_timeout_s
        self.children: list[Child] = []
        self.stopping = False

    def start(self) -> None:
        project_root = path("installation.project_root")
        for name in self.service_names:
            command = [sys.executable, "-m", SERVICE_MODULES[name]]
            LOG.info("starting %s: %s", name, " ".join(command))
            process = subprocess.Popen(command, cwd=project_root.parent)
            self.children.append(Child(name=name, process=process))

    def request_stop(self, signum: int | None = None, _frame: object = None) -> None:
        if self.stopping:
            return
        self.stopping = True
        if signum is not None:
            LOG.info("received signal %s; stopping children", signum)

    def stop(self) -> None:
        running = [child for child in reversed(self.children) if child.process.poll() is None]
        for child in running:
            LOG.info("terminating %s (pid %s)", child.name, child.process.pid)
            child.process.terminate()

        deadline = time.monotonic() + self.shutdown_timeout_s
        while running and time.monotonic() < deadline:
            running = [child for child in running if child.process.poll() is None]
            if running:
                time.sleep(0.1)

        for child in running:
            LOG.warning("killing unresponsive %s (pid %s)", child.name, child.process.pid)
            child.process.kill()
        for child in self.children:
            try:
                child.process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass

    def run(self) -> int:
        try:
            self.start()
            while not self.stopping:
                for child in self.children:
                    return_code = child.process.poll()
                    if return_code is not None:
                        LOG.error("%s exited unexpectedly with status %s", child.name, return_code)
                        self.stopping = True
                        return return_code if return_code != 0 else 1
                time.sleep(0.25)
            return 0
        finally:
            self.stop()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch Zero's Python service group.")
    parser.add_argument(
        "--service",
        action="append",
        choices=sorted(SERVICE_MODULES),
        help="launch only this service; repeat to select multiple services",
    )
    parser.add_argument(
        "--shutdown-timeout-s",
        type=float,
        default=get("launcher.shutdown_timeout_s"),
    )
    return parser


def main() -> int:
    logging.basicConfig(level=getattr(logging, str(get("launcher.log_level", "INFO")).upper()))
    args = build_parser().parse_args()
    service_names = args.service or get("launcher.services")
    launcher = Launcher(service_names, args.shutdown_timeout_s)
    signal.signal(signal.SIGTERM, launcher.request_stop)
    signal.signal(signal.SIGINT, launcher.request_stop)
    return launcher.run()


if __name__ == "__main__":
    raise SystemExit(main())
