# © 2025 Arda Tezjon <coder@arda.im>
"""Memory-safety layer for the local MLX server.

Background (verified 2026-06-29, mlx 0.31.2 + mlx-vlm):
  * The 2026-06-19 kernel panic was `completeMemory() prepare count underflow
    @IOGPUMemory.cpp:550` — an Apple GPU-driver bug. It fires because mlx WIRES
    the full ~115 GB recommended working set during generation (mlx-vlm does this
    in `generate/common.wired_limit`), so wired memory can't be reclaimed and
    macOS's OOM killer is bypassed: the driver panics instead of the process
    being killed.
  * `mx.set_memory_limit` is a SOFT guideline — empirically it lets allocation
    sail past the limit and only raises at true RAM exhaustion. So it does NOT by
    itself convert the panic into an exception. (This corrects the old shim's
    assumption.)

So the real lever is the WIRED LIMIT. We clamp it low enough that anything above
stays pageable → macOS applies pressure and OOM-kills THIS PROCESS rather than
letting the driver panic. That is the goal: ideally a caught 500 (see
`install_catch_layer`), worst case our process dies, NEVER the kernel.

You can NOT make MLX 100% panic-proof (a single huge contiguous allocation can
corrupt driver state even with headroom — mlx#3186); that's mitigated by
mlx-vlm's chunked prefill (--prefill-step-size) and our max_kv_size. The only
by-construction immunity is a fixed-KV engine (llama.cpp). See docs/.
"""

from __future__ import annotations

import json
import logging

import mlx.core as mx

from .config import CONFIG

_log = logging.getLogger("pi-coder-server.safety")


def install_memory_safety() -> None:
    """Apply the memory guards. Call BEFORE the model loads."""
    # 1. Clamp the wired limit (the panic→crash converter). mlx-vlm's per-
    #    generation wired_limit() raises it to ~115 GB; we cap every call so the
    #    OS keeps the ability to reclaim and OOM-kill us instead of panicking.
    cap = CONFIG.wired_limit_bytes
    _real_set_wired = mx.set_wired_limit

    def _clamped_set_wired(limit: int) -> int:
        return _real_set_wired(min(int(limit), cap))

    mx.set_wired_limit = _clamped_set_wired
    if hasattr(mx, "metal") and hasattr(mx.metal, "set_wired_limit"):
        mx.metal.set_wired_limit = _clamped_set_wired  # deprecated alias, patch too

    # 2. Soft memory backstop (raises only at true OOM; cheap to keep).
    prev = mx.set_memory_limit(CONFIG.memory_limit_bytes)

    # 3. Optional buffer-cache cap (0 = leave mlx default).
    if CONFIG.cache_limit_bytes > 0 and hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(CONFIG.cache_limit_bytes)

    _log.warning(
        "memory safety: wired clamp -> %.0f GB | memory_limit -> %.0f GB (soft, was %.0f) | "
        "cache_limit -> %s | max_kv_size -> %s",
        cap / 1e9,
        CONFIG.memory_limit_bytes / 1e9,
        prev / 1e9,
        f"{CONFIG.cache_limit_bytes / 1e9:.0f} GB" if CONFIG.cache_limit_bytes else "default",
        CONFIG.max_kv_size or "unbounded",
    )


def install_catch_layer(app) -> None:
    """Register a global exception handler so a failed generation frees the GPU
    cache and returns a clean 500 to pi (server stays up). For a STREAMING
    response the 200 headers are already sent, so we can't change the status —
    but the handler still frees the cache, logs the error, and the server
    survives. Best case: a clean 500; either way, no crash."""
    from fastapi import Request
    from fastapi.responses import JSONResponse

    async def _handler(request: Request, exc: Exception):
        try:
            mx.clear_cache()
        except Exception:
            pass
        _log.warning("REQUEST FAILED %s: %s", type(exc).__name__, str(exc)[:300])
        msg = str(exc)
        is_mem = any(
            m in msg.lower()
            for m in ("metal", "out of memory", "insufficient memory", "memory limit")
        )
        payload = {
            "error": {
                "message": (
                    f"local server error ({type(exc).__name__}): {msg[:300]}"
                    if not is_mem
                    else f"context_length_exceeded: GPU memory budget hit; compact and retry. ({msg[:200]})"
                ),
                "type": "context_length_exceeded" if is_mem else "server_error",
                "code": "context_length_exceeded" if is_mem else "server_error",
            }
        }
        return JSONResponse(status_code=500, content=payload)

    app.add_exception_handler(Exception, _handler)
    _log.info("catch layer installed (failed request -> clear_cache + 500, server stays up)")
