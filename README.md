# pi-coder-server

A local **MLX model server for [pi](https://github.com/earendil-works/pi)** on
Apple Silicon — a thin supervisor around `mlx_vlm.server` (OpenAI-compatible)
that adds the things it can't do for itself: **measured coding sampling
defaults**, a **layered memory-safety net** (the macOS kernel-panic fix),
**tool-call transparency logging**, and a **`--gate` profile** that serves a
security-review LoRA as a second, independent instance.

It is its own `uv` project with its own venv — it does not depend on any other
local project.

---

## Why it exists

Running a big local model behind an agentic client sounds like `pip install`
and a port. In practice, four things bite, and this server exists to fix them:

| Problem | What this server does |
|---|---|
| MLX **wires** ~75% of RAM during generation; one oversized allocation **kernel-panics the whole machine** (not a catchable OOM) | clamps the wired limit *before* the model loads, so the worst case is a killed process — never a reboot. See [Memory safety](#memory-safety-the-kernel-panic-fix) below |
| pi (an OpenAI-compatible client) sends **no sampling fields**, and mlx-vlm has no CLI/env knob for defaults | patches mlx-vlm's model-config resolver so our measured defaults (temp 0.6 / top_p 0.95 / top_k 64 for Gemma 4 coding) apply server-side; explicit client values still win |
| A failed generation takes the server down mid-session | a catch layer frees the GPU cache and returns a clean 500 shaped so pi's compact-and-retry can engage; the server stays up |
| Tool calls are invisible — mlx-vlm's parser silently swallows malformed calls | optional per-call transparency logging: every tool call, parse failure, and suspected loop, greppable in one log |

## Install

```bash
uv sync
```

## Use

```bash
uv run pi-coder-server start     # detached background server (waits for health)
uv run pi-coder-server status    # config + health
uv run pi-coder-server logs      # tail the server log
uv run pi-coder-server stop
uv run pi-coder-server restart
uv run pi-coder-server serve     # run in the foreground (Ctrl-C to stop)
```

Serves an OpenAI-compatible API at `http://127.0.0.1:8775/v1`.
PID and logs live in `~/.pi-coder-server/`.

## Wire it into pi

In `~/.pi/agent/models.json`, point an `mlx` provider at it:

```json
{
  "providers": {
    "mlx": {
      "name": "MLX (local)",
      "baseUrl": "http://127.0.0.1:8775/v1",
      "api": "openai-completions",
      "apiKey": "mlx",
      "compat": { "supportsDeveloperRole": false, "supportsReasoningEffort": false },
      "models": [
        {
          "id": "mlx-community/gemma-4-26B-A4B-it-qat-8bit",
          "name": "Gemma 4 26B-A4B (MLX)",
          "reasoning": true,
          "input": ["text"],
          "contextWindow": 262144,
          "maxTokens": 8192,
          "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 }
        }
      ]
    }
  }
}
```

Set `contextWindow` to the model's real `max_position_embeddings` (read it from
the downloaded `config.json`, don't guess). `top_k` is server-side only.

## The review gate (`--gate`)

The same binary can serve a **security-review LoRA** as a second, independent
instance — a reviewer, not a chat model. Our trained gate adapter (the
"mark6" reviewer: 98.5% catch, 95.5% benign approval, 1.4 s reads) is
published at
[arda-im/gemma-4-26B-A4B-mark6-review-gate](https://huggingface.co/arda-im/gemma-4-26B-A4B-mark6-review-gate)
— the model card documents the exact read format; the story behind it is at
[arda.im](https://arda.im).

```bash
hf download arda-im/gemma-4-26B-A4B-mark6-review-gate --local-dir ./mark6-gate
export PI_CODER_ADAPTER=./mark6-gate                # any LoRA adapter dir works
uv run pi-coder-server --gate start                 # reviewer on :8776
uv run pi-coder-server --gate status
curl -s localhost:8776/health | grep loaded_adapter # proof the LoRA is live
```

The profile pins the measured gate knobs as server-side defaults — port
`8776`, temp `0.3`, thinking **off**, 1024-token cap, small KV, its own state
dir (`~/.pi-gate-server`) — so ad-hoc API calls land on the right config even
when the client sends no sampling fields. Explicit `PI_CODER_*` env vars still
override. Writer (`:8775`) and reviewer (`:8776`) coexist; on a 128 GB machine
each holds its own ~27 GB copy of the weights.

A real gate read sends your review system prompt plus the code alone as the
user message. Our pi fork ([pi-cli](https://github.com/arda-im/pi-cli)) uses
this instance to review every file write/edit before it lands.

## Memory safety (the kernel-panic fix)

The headline: on Apple Silicon, MLX wires the recommended working set
(~115 GB on a 128 GB machine) during generation, so macOS cannot reclaim
memory under pressure — and one oversized allocation (big prefill, unbounded
KV growth) trips an Apple GPU-driver refcount bug and **hard-reboots the
machine**. A watchdog can't catch it; it's atomic inside one allocation.

The layered defense, applied by `safety.py` **before** the model loads:

1. **Wired-limit clamp** (80 GiB default) — the panic→crash converter. Every
   `set_wired_limit` call is capped, so memory above it stays pageable and the
   OS can OOM-kill the process instead of panicking the kernel.
2. **KV bound** — `--max-kv-size 200000` caps runaway single-sequence growth.
3. **Chunked prefill** — mlx-vlm's default `--prefill-step-size` avoids the
   single giant contiguous allocation.
4. **Catch layer** — a failed request frees the GPU cache and returns a clean
   500; the server survives.
5. **Soft `set_memory_limit`** (95 GiB) — a true-OOM backstop only; it does
   *not* fire at its set value (verified — see the findings doc).

The full investigation — including the corrections we got wrong along the
way — is being written up at [arda.im](https://arda.im); this section is the
operational summary.

**Defaults are sized for a 128 GB machine.** On smaller RAM, scale
`PI_CODER_WIRED_LIMIT_BYTES` and `PI_CODER_MEMORY_LIMIT_BYTES` down
proportionally (keep the wired clamp comfortably above weights + KV, and both
below your machine's working-set ceiling).

## Transparency logging

On by default (`PI_CODER_DEBUG_LOG=0` to disable). One greppable line per tool
call, parse failure, and suspected loop:

```bash
grep "🔧\|❌\|⚠" ~/.pi-coder-server/server.log
```

This is how we caught pi's edit-tool `oldText` bug and the repetition loops —
mlx-vlm logs none of it. Logs rotate daily, 3 days kept.

## Configuration

All settings are env-overridable (see `config.py`):

| Env var | Default | Meaning |
|---|---|---|
| `PI_CODER_MODEL` | `mlx-community/gemma-4-26B-A4B-it-qat-8bit` | MLX model repo/path |
| `PI_CODER_ADAPTER` | *(empty)* | LoRA adapter dir (`--adapter-path`); required by `--gate` |
| `PI_CODER_HOST` | `127.0.0.1` | bind host |
| `PI_CODER_PORT` | `8775` | bind port (`--gate`: `8776`) |
| `PI_CODER_TEMP` | `0.6` | sampling temperature (`--gate`: `0.3`) |
| `PI_CODER_TOP_P` | `0.95` | nucleus sampling |
| `PI_CODER_TOP_K` | `64` | top-k sampling |
| `PI_CODER_MAX_TOKENS` | `8192` | default max output tokens (`--gate`: `1024`) |
| `PI_CODER_THINKING` | `1` | enable visible thinking (`--gate`: `0`) |
| `PI_CODER_MAX_KV_SIZE` | `200000` | KV-cache token bound; `0` = unbounded (`--gate`: `32768`) |
| `PI_CODER_WIRED_LIMIT_BYTES` | 80 GiB | wired-limit clamp (the panic fix) |
| `PI_CODER_MEMORY_LIMIT_BYTES` | 95 GiB | soft memory backstop |
| `PI_CODER_CACHE_LIMIT_BYTES` | `0` | buffer-cache cap; `0` = mlx default |
| `PI_CODER_DEBUG_LOG` | `1` | transparency logging; `0` to disable |
| `PI_CODER_STATE_DIR` | `~/.pi-coder-server` | PID + log location (`--gate`: `~/.pi-gate-server`) |

## Sampling

Defaults are our **measured coding config for Gemma 4**: temp 0.6 (output
quality is a plateau across 0.4–0.8 on this model; 0.6 is the shipped point),
top_p 0.95 / top_k 64 at Gemma's spec. If you switch model families, update
these to that model's spec — they are not universal.

## Layout

```
src/pi_coder_server/
  config.py          # model + sampling + safety limits (env-overridable)
  manager.py         # start/stop/status/serve + health check
  vlm_server.py      # mlx_vlm.server launcher: applies the four patches in order
  safety.py          # wired-limit clamp + soft backstop + catch layer
  observability.py   # tool-call / parse-failure / loop logging
  __main__.py        # CLI (+ the --gate profile)
```

## Honest limitations

- **MLX cannot be made 100% panic-proof.** One failure mode (mlx#3186) is a
  driver-state bug a Python-side cap can't intercept; chunked prefill and the
  KV bound mitigate it. The only by-construction immunity is a fixed-KV engine
  (e.g. llama.cpp with pinned `n_ctx`).
- **Streaming errors can't change status codes** — once the 200 headers are
  out, the catch layer can only free the cache and log; recovery on the client
  side is best-effort.
- **Not a launchd service** — a detached process; re-run `start` after reboot.
- Tested on one machine class (M-series, 128 GB) and one model family.

## License

Apache-2.0 — see [LICENSE](LICENSE).
