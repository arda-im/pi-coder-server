# © 2025 Arda Tezjon <coder@arda.im>
"""Supervise the mlx_vlm.server process: start (detached), stop, status, serve.

ollama-style: `start` spawns a detached background server that outlives this
shell; `serve` runs it in the foreground. A health check hits /v1/models.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

from .config import BOOT_LOG, CONFIG, LOG_FILE, PID_FILE, STATE_DIR


def _argv() -> list[str]:
    """Launch our mlx_vlm.server wrapper (memory guard + rotating log).
    Sampling is not passed — mlx-vlm reads it from the model's config."""
    return [sys.executable, "-m", "pi_coder_server.vlm_server"]


def is_up(timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"{CONFIG.base_url}/models", timeout=timeout) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError):
        return False


def _read_pid() -> int | None:
    try:
        pid = int(PID_FILE.read_text().strip())
    except (FileNotFoundError, ValueError):
        return None
    try:
        os.kill(pid, 0)  # probe: does the process exist?
    except OSError:
        return None
    return pid


def _wait_until_up(timeout: float = 300.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if is_up():
            return True
        time.sleep(1.0)
    return False


def start() -> int:
    """Spawn a detached background server (no-op if already up)."""
    if is_up():
        print(f"already up at {CONFIG.base_url}")
        return 0
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    # Raw stdout/stderr (crashes/import errors) -> boot log, truncated each start.
    # Real logs go to LOG_FILE via the rotating handler in vlm_server.py.
    boot = open(BOOT_LOG, "w")
    proc = subprocess.Popen(
        _argv(), stdout=boot, stderr=boot, start_new_session=True
    )
    PID_FILE.write_text(str(proc.pid))
    print(f"starting {CONFIG.model} on {CONFIG.base_url} (pid {proc.pid})")
    print(f"loading weights — waiting for health... (logs: {LOG_FILE})")
    if _wait_until_up():
        print(f"ready at {CONFIG.base_url}")
        return 0
    print("server did not become healthy in time; check the log", file=sys.stderr)
    return 1


def stop() -> int:
    pid = _read_pid()
    if pid is None:
        print("not running")
        PID_FILE.unlink(missing_ok=True)
        return 0
    os.kill(pid, signal.SIGTERM)
    print(f"stopped (pid {pid})")
    PID_FILE.unlink(missing_ok=True)
    return 0


def status() -> int:
    pid = _read_pid()
    up = is_up()
    print(f"model:   {CONFIG.model}")
    print(f"url:     {CONFIG.base_url}")
    print(f"sampling: temp={CONFIG.temp} top_p={CONFIG.top_p} top_k={CONFIG.top_k} (coding; server-side default)")
    print(f"thinking: {'on' if CONFIG.enable_thinking else 'off'}  max_tokens: {CONFIG.max_tokens}")
    print(f"pid:     {pid if pid else '-'}")
    print(f"health:  {'UP' if up else 'down'}")
    return 0 if up else 1


def serve() -> int:
    """Run in the foreground (Ctrl-C to stop)."""
    print(f"serving {CONFIG.model} on {CONFIG.base_url} (Ctrl-C to stop)")
    try:
        return subprocess.call(_argv())
    except KeyboardInterrupt:
        return 0
