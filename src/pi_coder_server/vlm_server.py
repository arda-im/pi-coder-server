# © 2025 Arda Tezjon <coder@arda.im>
"""Launch `mlx_vlm.server` with the things it can't do for itself, applied in the
right order around the model load. Four concerns, four small modules:

  1. Memory safety (safety.install_memory_safety) — clamp the wired limit so a
     memory blowup OOM-kills THIS PROCESS instead of kernel-panicking, plus soft
     backstops. MUST run before the model loads. See safety.py + docs/.
  2. Coding sampling default (CONFIG.temp etc.) — mlx-vlm has no CLI/env knob; we
     override its model-config default resolver (one documented patch).
  3. Tool-call transparency (observability.install_tool_logging) — restore the
     per-tool-call + parse-failure logging mlx-vlm lacks.
  4. A catch layer (safety.install_catch_layer) — failed request → clear_cache +
     clean 500 to pi, server stays up.

(2)-(4) need mlx-vlm's app module imported first; uvicorn runs single-process
(workers=1, no reload), so everything patched here applies to the served app.

Run instead of `python -m mlx_vlm.server`; we build its argv from CONFIG.
"""

from __future__ import annotations

import importlib
import logging
import sys
from logging.handlers import TimedRotatingFileHandler

from .config import CONFIG, LOG_FILE, STATE_DIR
from .safety import install_catch_layer, install_memory_safety
from .observability import install_tool_logging


def _install_rotating_log() -> None:
    """Own LOG_FILE via a daily rotating handler on the root logger (3 days
    kept). Installed before mlx-vlm's logging.basicConfig() in cli.main(), which
    then no-ops (no force=True) — so there's no second handler fighting over the
    file. Stdlib only; no extra dependency."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    handler = TimedRotatingFileHandler(
        LOG_FILE, when="midnight", interval=1, backupCount=3, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    root.addHandler(handler)


def _argv() -> list[str]:
    """mlx_vlm.server flags built from CONFIG. Sampling is intentionally absent:
    mlx-vlm pulls it from the model's generation_config.json."""
    argv = [
        "mlx_vlm.server",
        "--model", CONFIG.model,
        "--host", CONFIG.host,
        "--port", str(CONFIG.port),
        "--max-tokens", str(CONFIG.max_tokens),
    ]
    if CONFIG.adapter:
        argv += ["--adapter-path", CONFIG.adapter]
    if CONFIG.enable_thinking:
        argv.append("--enable-thinking")
    if CONFIG.max_kv_size > 0:
        argv += ["--max-kv-size", str(CONFIG.max_kv_size)]
    return argv


def _install_sampling_defaults(app_mod) -> None:
    """Force our coding sampling (CONFIG.temp / top_p / top_k) as the
    server-side default. mlx-vlm has no CLI/env for this: `_build_gen_args`
    resolves a missing sampling field from the model's generation_config via
    `_model_config_field_or_default`. We wrap that resolver so OUR values are the
    default. An explicit client value still wins — `_request_field_or_default`
    only falls back to this when the field isn't in the request's
    `model_fields_set`, which for pi it never is.

    `app_mod` is the imported `mlx_vlm.server.app` *module* (note: the
    `mlx_vlm.server.app` attribute is the FastAPI instance, so the caller imports
    the module by name via importlib)."""
    overrides = {
        "temperature": CONFIG.temp,
        "top_p": CONFIG.top_p,
        "top_k": CONFIG.top_k,
    }
    orig = app_mod._model_config_field_or_default

    def resolver(processor, field_name, default):
        if field_name in overrides:
            return overrides[field_name]
        return orig(processor, field_name, default)

    app_mod._model_config_field_or_default = resolver
    logging.getLogger("pi-coder-server.sampling").warning(
        f"sampling defaults -> temp={CONFIG.temp} top_p={CONFIG.top_p} "
        f"top_k={CONFIG.top_k} (model generation_config overridden for coding)"
    )


def main() -> None:
    _install_rotating_log()

    # 1. Memory safety — MUST precede the model load (happens in this process).
    install_memory_safety()

    # Import the app module (defines routes + the FastAPI `app`; does NOT load the
    # model — that's uvicorn's lifespan) so we can patch it before serving.
    app_mod = importlib.import_module("mlx_vlm.server.app")

    # 2. Coding sampling default, 3. tool-call logging, 4. catch layer.
    _install_sampling_defaults(app_mod)
    install_tool_logging()
    install_catch_layer(app_mod.app)

    from mlx_vlm.server.cli import main as vlm_main

    sys.argv = _argv()
    vlm_main()


if __name__ == "__main__":
    main()
