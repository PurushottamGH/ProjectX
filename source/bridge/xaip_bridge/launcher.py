"""One-command daily driver for the two-ring ProjectX stack.

Only the kernel process this launcher starts is ever stopped. An externally
started Ring 0 server is detected first and left untouched. The child is started
with ``-B`` and ``PYTHONDONTWRITEBYTECODE=1`` so no ``__pycache__`` appears under
Ring 0.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from http.client import HTTPConnection, HTTPException
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
RING0_SRC = Path(r"Documents\ProjectX\XAIP_CORE\src")
DEFAULT_BRAIN = ROOT / ".scratch" / "kernel" / "brain"
DEFAULT_LOG = ROOT / ".scratch" / "launcher" / "ring0.log"
CREATE_NO_WINDOW = 0x08000000


class LauncherError(RuntimeError):
    pass


def _validated_port(url: str) -> int:
    parts = urlsplit(url)
    if parts.scheme != "http" or parts.hostname not in {"127.0.0.1", "localhost"}:
        raise LauncherError("Ring 0 must be a loopback http URL")
    return parts.port or 8765


def kernel_reachable(url: str, timeout: float = 1.0) -> bool:
    """True when anything answers /api/status, including an auth 403."""
    try:
        port = _validated_port(url)
    except (LauncherError, ValueError):
        return False
    connection = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request("GET", "/api/status")
        return 200 <= connection.getresponse().status < 500
    except (HTTPException, OSError, ValueError):
        return False
    finally:
        connection.close()


@dataclass
class KernelHandle:
    url: str
    owned_kernel_proc: subprocess.Popen | None = None
    log_path: Path | None = None

    def stop(self, timeout: float = 5.0) -> None:
        process = self.owned_kernel_proc
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=timeout)
        self.owned_kernel_proc = None


class Launcher:
    def __init__(
        self,
        url: str = "http://127.0.0.1:8765",
        brain_dir=None,
        *,
        python_exe=None,
        timeout: float = 10.0,
        probe=None,
        spawn=None,
        poll_interval: float = 0.15,
        log_path=None,
    ):
        self.url = url
        self.port = _validated_port(url)
        self.brain_dir = Path(brain_dir) if brain_dir is not None else DEFAULT_BRAIN
        self.python_exe = python_exe or sys.executable
        self.timeout = max(1.0, float(timeout))
        self.poll_interval = max(0.01, float(poll_interval))
        self._probe = probe or kernel_reachable
        self.log_path = Path(log_path) if log_path is not None else DEFAULT_LOG
        self._spawn = spawn or self._default_spawn
        self._log_handle = None
        self.owned_kernel_proc: subprocess.Popen | None = None

    def _default_spawn(self):
        from xaip_bridge.workspace_policy import overlaps_kernel

        if overlaps_kernel(self.brain_dir) or overlaps_kernel(self.log_path):
            raise LauncherError("Launcher storage must be outside ProjectX")
        self.brain_dir.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        environment = dict(os.environ)
        paths = [str(RING0_SRC)]
        if environment.get("PYTHONPATH"):
            paths.append(environment["PYTHONPATH"])
        environment["PYTHONPATH"] = os.pathsep.join(paths)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        environment["PYTHONHASHSEED"] = "0"
        self._log_handle = open(self.log_path, "a", encoding="utf-8")
        if not (self.brain_dir / "brain.json").exists():
            init_command = [
                self.python_exe,
                "-B",
                "-m",
                "xaip",
                "brain-init",
                str(self.brain_dir),
            ]
            completed = subprocess.run(
                init_command,
                cwd=str(ROOT),
                env=environment,
                stdout=self._log_handle,
                stderr=subprocess.STDOUT,
                creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0,
                timeout=30,
            )
            if completed.returncode != 0:
                self._close_log()
                raise LauncherError(f"Ring 0 brain initialization failed; see {self.log_path}")
        command = [
            self.python_exe,
            "-B",
            "-m",
            "xaip",
            "brain-serve",
            str(self.brain_dir),
            "--port",
            str(self.port),
        ]
        return subprocess.Popen(
            command,
            cwd=str(ROOT),
            env=environment,
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0,
        )

    def ensure(self, *, allow_spawn: bool = True) -> KernelHandle:
        if self._probe(self.url, 1.0):
            self.owned_kernel_proc = None
            return KernelHandle(self.url, None, self.log_path)
        if not allow_spawn:
            raise LauncherError(f"Ring 0 is not reachable at {self.url} and spawning is disabled")
        process = self._spawn()
        self.owned_kernel_proc = process
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            if process.poll() is not None:
                self._close_log()
                raise LauncherError(
                    f"Ring 0 exited before becoming ready; see {self.log_path}"
                )
            if self._probe(self.url, 1.0):
                return KernelHandle(self.url, process, self.log_path)
            time.sleep(self.poll_interval)
        self.stop()
        raise LauncherError(f"Ring 0 did not become ready within {self.timeout:.0f}s")

    def stop(self) -> None:
        if self.owned_kernel_proc is not None:
            handle = KernelHandle(self.url, self.owned_kernel_proc, self.log_path)
            handle.stop()
            self.owned_kernel_proc = None
        self._close_log()

    def _close_log(self) -> None:
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except OSError:
                pass
            self._log_handle = None


def run(argv=None) -> int:
    parser = argparse.ArgumentParser(description="ProjectX v32.1.1 one-command daily driver")
    parser.add_argument("--root", required=True, help="authorized writable workspace root")
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--brain-dir", default=str(DEFAULT_BRAIN))
    parser.add_argument("--mind-dir", default=None)
    parser.add_argument("--watch", action="append", default=None, metavar="NAME=PATH[:ro|:rw|:dev]")
    parser.add_argument("--voice", action="store_true")
    parser.add_argument("--trace-voice", action="store_true")
    parser.add_argument("--speak", action="store_true")
    parser.add_argument(
        "--voice-idle-seconds",
        type=float,
        default=None,
        help="idle timeout in seconds before unloading voice models",
    )
    parser.add_argument(
        "--mode",
        default="native",
        choices=["native", "masked", "snippet", "offline"],
    )
    parser.add_argument("--python", default=None, help="interpreter for a spawned Ring 0")
    parser.add_argument("--no-spawn", action="store_true", help="attach only, never start Ring 0")
    parser.add_argument("--once", default=None)
    parser.add_argument("--tray", action="store_true", help="launch the Win32 tray and dark HUD")
    parser.add_argument("--foreground-tray", action="store_true", help="show HUD window immediately in tray mode")
    parser.add_argument("--hotkey", default=None, help="global HUD hotkey in tray mode")
    parser.add_argument("--allow-clipboard", action="store_true", help="opt-in redacted clipboard in HUD mode")
    parser.add_argument("--smoke-exit-after", type=float, default=None, help="exit tray smoke loop after N seconds")
    args = parser.parse_args(argv)

    launcher = Launcher(
        args.url,
        args.brain_dir,
        python_exe=args.python,
        probe=kernel_reachable,
    )
    live_args: list[str] = ["--root", args.root, "--url", args.url, "--mode", args.mode]
    if args.mind_dir:
        live_args.extend(["--mind-dir", args.mind_dir])
    for spec in args.watch or []:
        live_args.extend(["--watch", spec])
    if args.voice:
        live_args.append("--voice")
    if args.trace_voice:
        live_args.append("--trace-voice")
    if args.speak:
        live_args.append("--speak")
    if args.voice_idle_seconds is not None:
        live_args.extend(["--voice-idle-seconds", str(args.voice_idle_seconds)])
    if args.once:
        live_args.extend(["--once", args.once])

    tray_args: list[str] = [
        "--root",
        args.root,
        "--url",
        args.url,
        "--brain-dir",
        args.brain_dir,
        "--mode",
        args.mode,
    ]
    if args.mind_dir:
        tray_args.extend(["--mind-dir", args.mind_dir])
    for spec in args.watch or []:
        tray_args.extend(["--watch", spec])
    if args.hotkey:
        tray_args.extend(["--hotkey", args.hotkey])
    if args.voice:
        tray_args.append("--voice")
    if args.speak:
        tray_args.append("--speak")
    if args.voice_idle_seconds is not None:
        tray_args.extend(["--voice-idle-seconds", str(args.voice_idle_seconds)])
    if args.allow_clipboard:
        tray_args.append("--allow-clipboard")
    if args.smoke_exit_after is not None:
        tray_args.extend(["--smoke-exit-after", str(args.smoke_exit_after)])
    if args.foreground_tray:
        tray_args.append("--foreground")
    tray_args.append("--no-spawn")

    exit_code = 0
    try:
        handle = launcher.ensure(allow_spawn=not args.no_spawn)
        if handle.owned_kernel_proc is not None:
            print(f"Ring 0 started by this launcher (pid {handle.owned_kernel_proc.pid}).")
        else:
            print(f"Ring 0 already running at {args.url}; leaving it untouched.")
        if args.tray:
            from xaip_bridge import hud_app

            exit_code = hud_app.main(tray_args)
        else:
            from xaip_bridge import live_chat

            exit_code = live_chat.main(live_args)
    except LauncherError as error:
        print(f"launcher: {error}")
        exit_code = 3
    except SystemExit as error:
        exit_code = int(error.code or 0)
    except KeyboardInterrupt:
        exit_code = 130
    finally:
        launcher.stop()
    return exit_code


def main(argv=None) -> int:
    return run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
