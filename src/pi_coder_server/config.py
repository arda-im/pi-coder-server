# © 2025 Arda Tezjon <coder@arda.im>
"""Server + model configuration.

Backend is **mlx-vlm** (`mlx_vlm.server`): the Gemma 4 26B-A4B model is
multimodal (image-text-to-text), which `mlx_lm.server` cannot load.

Sampling: mlx-vlm would otherwise read Gemma 4's params (temp 1.0, top_p 0.95,
top_k 64) from the model's `generation_config.json`, since pi (OpenAI client)
sends no sampling fields. We lower temperature to 0.6 (better for coding than
the stock 1.0, without going so low it degenerates a thinking model). mlx-vlm
has no CLI/env knob for this, so `vlm_server.py` applies temp/top_p/top_k below
as server-side defaults via one small, documented patch of mlx-vlm's model-config
default resolver. An explicit client value still wins, so these are purely defaults.

Override any field via environment variables, e.g. PI_CODER_PORT=8800.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

STATE_DIR = Path(os.environ.get("PI_CODER_STATE_DIR", Path.home() / ".pi-coder-server"))
PID_FILE = STATE_DIR / "server.pid"
LOG_FILE = STATE_DIR / "server.log"
# Raw stdout/stderr (crashes, import errors) — truncated each start, kept tiny.
# The real logs go to LOG_FILE via a rotating handler (see vlm_server.py).
BOOT_LOG = STATE_DIR / "server.boot.log"


@dataclass(frozen=True)
class Config:
    model: str = os.environ.get(
        "PI_CODER_MODEL", "mlx-community/gemma-4-26B-A4B-it-qat-8bit"
    )
    # Optional LoRA adapter dir, passed to mlx_vlm.server --adapter-path (native
    # support: the server preloads base+adapter and requests for the same model
    # id inherit it). Used by the --gate profile (__main__.py) to serve the
    # mark6 review-gate adapter as a second instance.
    adapter: str = os.environ.get("PI_CODER_ADAPTER", "")
    host: str = os.environ.get("PI_CODER_HOST", "127.0.0.1")
    port: int = int(os.environ.get("PI_CODER_PORT", "8775"))
    # Coding sampling defaults (applied server-side by vlm_server.py; see module
    # docstring). temp 0.6 = our measured writer config (quality is a plateau
    # across 0.4-0.8 on this model; 0.6 is the shipped point — supersedes the
    # earlier hand-picked 0.7). top_p/top_k at Gemma's spec.
    temp: float = float(os.environ.get("PI_CODER_TEMP", "0.6"))
    top_p: float = float(os.environ.get("PI_CODER_TOP_P", "0.95"))
    top_k: int = int(os.environ.get("PI_CODER_TOP_K", "64"))
    # Cap generation so a thinking model can't run away over-deliberating, while
    # leaving plenty of room for real work. (Earlier 3072 truncated; 8192 is the
    # researched sweet spot for this model + coding.)
    max_tokens: int = int(os.environ.get("PI_CODER_MAX_TOKENS", "8192"))
    # Gemma 4 ships visible thinking; enable it as the server default for any
    # request that doesn't set enable_thinking itself.
    enable_thinking: bool = os.environ.get("PI_CODER_THINKING", "1").lower() in (
        "1", "true", "yes", "on",
    )
    # Generous KV-cache token bound (mlx-vlm native --max-kv-size → RotatingKVCache).
    # 0 = unbounded. 200k sits just under the 262k context window: normal coding
    # (with pi compaction) never reaches it, but a runaway single sequence can't
    # grow KV without bound. ~9.6 GB KV at the cap. See safety.py.
    max_kv_size: int = int(os.environ.get("PI_CODER_MAX_KV_SIZE", "200000"))
    # --- memory safety: layered defense (see docs/kernel-panic-findings.md) ------
    # Root cause of the 2026-06-19 panic: mlx WIRES the full ~115.4 GB working set
    # during generation (mlx-vlm does this too, in generate/common.wired_limit), so
    # macOS's OOM killer can't reclaim → the GPU driver panics instead of the
    # process dying. All three knobs below are applied by safety.py BEFORE load.
    #
    # 1. WIRED-LIMIT CLAMP — the panic→crash converter. We clamp every
    #    set_wired_limit call to this, so memory above it stays pageable and macOS
    #    can OOM-KILL THIS PROCESS instead of kernel-panicking. Must exceed real
    #    usage (26 GB weights + ~13 GB KV ≈ 39 GB) with headroom; well below 115 GB.
    wired_limit_bytes: int = int(
        os.environ.get("PI_CODER_WIRED_LIMIT_BYTES", str(80 * 1024**3))  # 80 GiB
    )
    # 2. SOFT memory backstop. NOTE: mlx's set_memory_limit is a GUIDELINE — it only
    #    raises at true RAM exhaustion (incl. swap), NOT at this value (verified
    #    empirically). So it does NOT by itself stop the panic; it's the last-ditch
    #    catch once the wired clamp has let the OS apply pressure. Kept for that.
    memory_limit_bytes: int = int(
        os.environ.get("PI_CODER_MEMORY_LIMIT_BYTES", str(95 * 1024**3))  # 95 GiB
    )
    # 3. Buffer-cache cap. 0 = leave mlx's default (bounding it too low thrashes
    #    alloc/free). Available if cache hoarding is ever observed.
    cache_limit_bytes: int = int(os.environ.get("PI_CODER_CACHE_LIMIT_BYTES", "0"))
    # Verbose transparency logging (tool calls + parse failures + loop detection).
    # This is how we caught the edit-tool oldText bug; mlx-vlm logs none of it.
    # See observability.py. Force off with PI_CODER_DEBUG_LOG=0.
    debug_log: bool = os.environ.get("PI_CODER_DEBUG_LOG", "1").lower() in (
        "1", "true", "yes", "on",
    )

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"


CONFIG = Config()
