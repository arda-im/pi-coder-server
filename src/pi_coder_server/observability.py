# © 2025 Arda Tezjon <coder@arda.im>
r"""Transparency logging for tool calls — the lens mlx-vlm doesn't provide.

mlx-vlm logs HTTP access + model load, but NOTHING about tool calls, and its
gemma4 parser silently swallows malformed calls (`except: return text`). That's
exactly the blind spot that hid the edit-tool `oldText` bug before. We restore
visibility by wrapping the one chokepoint every tool call flows through —
`mlx_vlm.tool_parsers.gemma4.parse_tool_call` — and emit one greppable line per
call, per parse failure, and on a detected loop:

    REQ 🔧 edit({"file_path":"x.ts", ...})
    REQ ❌ TOOLCALL PARSE FAIL (JSONDecodeError: ...) raw='...'
    REQ ⚠ POSSIBLE LOOP: read(...) repeated 3× consecutively

    grep "🔧\|❌\|⚠" ~/.pi-coder-server/server.log

All logging is best-effort: a logging error never affects generation.
"""

from __future__ import annotations

import collections
import json
import logging

from .config import CONFIG

_log = logging.getLogger("pi-coder-server.tools")
# Recent call signatures, for cheap consecutive-repeat loop detection.
_recent: "collections.deque[str]" = collections.deque(maxlen=16)


def _sig(parsed) -> list[str]:
    out = []
    calls = parsed if isinstance(parsed, list) else [parsed]
    for c in calls:
        if not isinstance(c, dict):
            continue
        name = (c.get("name") or "?").strip()
        args = c.get("arguments")
        args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
        out.append(f"{name}({args_str})")
    return out


def install_tool_logging() -> None:
    """Wrap gemma4.parse_tool_call to log every call + parse failure + loops."""
    if not CONFIG.debug_log:
        return
    import mlx_vlm.tool_parsers.gemma4 as g4

    orig = g4.parse_tool_call

    def logged_parse(text, tools=None):
        try:
            parsed = orig(text, tools)
        except Exception as e:  # parser raised — log raw text then re-raise
            _log.warning(
                "❌ TOOLCALL PARSE FAIL (%s: %s) raw=%r", type(e).__name__, e, text[:300]
            )
            raise
        try:
            for sig in _sig(parsed):
                _log.info("🔧 %s", sig)
                _recent.append(sig)
                repeats = 1
                for prev in list(_recent)[-2::-1]:
                    if prev == sig:
                        repeats += 1
                    else:
                        break
                if repeats >= 3:
                    name = sig.split("(", 1)[0]
                    _log.warning("⚠ POSSIBLE LOOP: %s(...) repeated %d× consecutively", name, repeats)
        except Exception as e:
            _log.warning("tool log error: %s", e)
        return parsed

    g4.parse_tool_call = logged_parse
    _log.info("tool-call logging installed (wrapping gemma4.parse_tool_call)")
