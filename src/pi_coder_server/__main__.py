# © 2025 Arda Tezjon <coder@arda.im>
"""CLI: pi-coder-server [--gate] {start|stop|restart|status|serve|logs}.

--gate = the REVIEW-GATE profile: a second, independent instance serving the
mark6 LoRA reviewer (base model + gate adapter) with the measured gate knobs —
temp 0.3, thinking OFF, 1024-token cap — on port 8776 with its own state dir
(~/.pi-gate-server), so the writer (:8775) and the reviewer (:8776) coexist.
The profile only fills env vars that are not already set, so explicit
PI_CODER_* overrides still win. It must apply BEFORE .config is imported
(Config freezes at import time), hence the argv peek ahead of the package
imports below. The spawned background server inherits the env, so `start`
carries the profile into the detached process too.

The gate is a REVIEWER, not a chat model: a real read sends the gate system
prompt and the code alone. The profile's server-side defaults make ad-hoc API
calls land on the measured config even when the client sends no sampling
fields. The profile ships no adapter path — set PI_CODER_ADAPTER to the
review-gate LoRA directory before starting (see README).
"""

from __future__ import annotations

import os
import sys

GATE_PROFILE = {
    "PI_CODER_PORT": "8776",
    "PI_CODER_STATE_DIR": os.path.expanduser("~/.pi-gate-server"),
    "PI_CODER_TEMP": "0.3",
    "PI_CODER_THINKING": "0",
    "PI_CODER_MAX_TOKENS": "1024",
    # The gate reads one code artifact at a time — no long-context need.
    "PI_CODER_MAX_KV_SIZE": "32768",
}

if "--gate" in sys.argv:
    sys.argv.remove("--gate")
    for _k, _v in GATE_PROFILE.items():
        os.environ.setdefault(_k, _v)
    if not os.environ.get("PI_CODER_ADAPTER") and any(
        c in sys.argv for c in ("start", "restart", "serve")
    ):
        sys.exit(
            "pi-coder-server --gate: PI_CODER_ADAPTER is not set. Point it at "
            "the review-gate LoRA adapter directory (see README)."
        )

import argparse
import subprocess

from . import manager
from .config import CONFIG, LOG_FILE


def main() -> None:
    ap = argparse.ArgumentParser(prog="pi-coder-server")
    ap.add_argument("--gate", action="store_true",
                    help="review-gate profile (mark6 LoRA on :8776; see module docstring)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("start", help="spawn a detached background server")
    sub.add_parser("stop", help="stop the background server")
    sub.add_parser("restart", help="stop then start")
    sub.add_parser("status", help="show config + health")
    sub.add_parser("serve", help="run in the foreground (Ctrl-C to stop)")
    sub.add_parser("logs", help="tail the server log")
    args = ap.parse_args()

    if CONFIG.adapter and args.cmd in ("start", "restart", "serve", "status"):
        print(f"[gate] adapter: {CONFIG.adapter}")

    if args.cmd == "start":
        sys.exit(manager.start())
    elif args.cmd == "stop":
        sys.exit(manager.stop())
    elif args.cmd == "restart":
        manager.stop()
        sys.exit(manager.start())
    elif args.cmd == "status":
        sys.exit(manager.status())
    elif args.cmd == "serve":
        sys.exit(manager.serve())
    elif args.cmd == "logs":
        sys.exit(subprocess.call(["tail", "-f", str(LOG_FILE)]))


if __name__ == "__main__":
    main()
