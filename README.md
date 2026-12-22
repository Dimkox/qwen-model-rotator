# qwen-model-rotator

Model rotator for Qwen Code (`qwen`).

- `rotate.py` switches `~/.qwen/settings.json` to the next model from `models.txt` after 999k tokens (hooks + `qwen-rotate.timer` + `qwen-rot` wrapper that resumes the session on the new model).
- Token-threshold rotation applies only to DashScope models (their free quota is per token). OpenRouter free models are limited per request, so they switch only via the failover proxy on errors.
- The wrapper starts qwen with `--yolo` unless you pass `-y/--yolo/--approval-mode` yourself or set `QWEN_ROT_YOLO=0`.
- On restart the wrapper kills the whole qwen process tree (cli-entry.js and cli.js) and waits for every process, so no orphaned qwen keeps drawing on the terminal.
- The wrapper handles SIGHUP (terminal/SSH closed), SIGTERM and SIGINT by stopping the whole qwen tree, and always cleans up on exit. Every process it starts carries `QWEN_ROT_WRAPPER_PID=<pid>` (+ `QWEN_ROT_WRAPPER_PID_START`, the wrapper's start time, against pid reuse) in its environment; at start the wrapper kills (SIGTERM, then SIGKILL) only your processes whose wrapper is no longer alive (leftovers of a wrapper killed with SIGKILL) and logs `CLEAN ...`. Note: this includes background processes that qwen itself started from that session.
- CPU: the wrapper checks the child once a second and the token usage only for token-limited (DashScope) models, every `QWEN_ROT_POLL` seconds (default 15); chat logs are read incrementally (only bytes appended since the last check). For OpenRouter models no logs are parsed at all (also not in hooks).
- Model IDs containing `/` go to OpenRouter, others to Alibaba DashScope; endpoints and env keys come from `providers.json` (copy `providers.example.json`).
- `failover_proxy.py` (`qwen-rot-proxy.service`, 127.0.0.1:18790) sits between Qwen Code and OpenRouter. Every request is tried on the models in `models.txt` order **from the top** (best first), skipping models on cooldown; the model qwen asks for does not change the order (a model not in the list is only a last resort). On 400/403/404/408/429/5xx, a connect error, or no real data within `QWEN_ROT_TTFB` seconds (default 90; SSE keepalive comments do not count) it retries on the next model and puts the failed one on a 10 min cooldown (`QWEN_ROT_COOLDOWN`). The model that answered is written to settings, so settings go back to a better model when its cooldown ends. The daily free limit (`free-models-per-day`), 401 and 402 are returned as-is.
- OpenRouter often answers HTTP 200 and reports the failure inside the body (e.g. `data: {"error":{"message":"Upstream error from Nvidia: Service temporarily overloaded"}}`, a choice with `finish_reason: "error"`, a stream with no content at all, or a non-streaming 200 JSON with `error` / without `choices`). The proxy holds the response back until the first event with real content (delta content / reasoning / tool_calls; keepalives and role-only deltas do not count) and treats such errors as a failed model (`FAIL <model> in-stream|in-200 ...`, cooldown, next model); `free-models-per-day`, 401 and 402 stay fatal. If all models fail, the client gets the last error with its status code. `QWEN_ROT_TTFB` is the time to the first real content.
- An error event that arrives after content was already forwarded is passed through (logged as `MIDERR`, model cooled down).
- Once streaming has started a transparent failover is impossible: if upstream sends no real data for `QWEN_ROT_IDLE` seconds (default 120) the proxy ends the client stream with an SSE error event (qwen shows an error, retry), logs `STALL` and cools the model down.
- Proxy log: one `REQ #n <asked model> msgs=<count> <size>KB stream=<0|1> active=<n>` line when a request arrives and one `END #n <status> <model> <secs> ttfb=<secs> fails=<n>` line when it finishes, plus `FAIL`/`STALL`/`SWITCH` lines, so a hang is visible as a REQ without END.
- `models.txt` - tested free OpenRouter models, best first, `openrouter/free` last; `models-dashscope.txt` - Alibaba list; `models-openrouter.txt` - all free tool-capable OpenRouter models.
- Removed from `models.txt` (2026-10-01): `nvidia/nemotron-3.5-lightning:free`, `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`, `poolside/laguna-xs-2.1:free`, `liquid/lfm-2.5-2.6b:free`. They are too small for a long agentic context (a 115k-token session took nemotron-3.5-lightning over 3 minutes and produced garbage), and the proxy used to get stuck on them after 429s on the better models.

Localhost must bypass any HTTP proxy (`NO_PROXY=127.0.0.1,localhost`); `rotate.py` sets this for the wrapper.

## Getzilla Factory: refresh free models on installation and update

The checked-in lists are initial seeds and policy, not a live OpenRouter catalog. After installing or updating the rotator (before publishing the staged update), copy the last working `models.txt` and `models-openrouter.txt` into the existing staging directory, together with the versioned `models-deny.txt`. For a first installation use the repository seeds. Then run exactly once:

```sh
python3 /path/to/updated/sync_free_models.py --root /path/to/staged/model-cache
```

This queries the public OpenRouter model catalog (no API key or inference), filters for `:free` IDs with zero prompt/completion pricing, tool support and at least 32768 context tokens, preserves existing eligible preference order, excludes the deny list, appends new eligible models, and removes unavailable managed models. On HTTP/invalid/too-small results it exits nonzero and keeps the previous lists; the installer must not publish the failed staged cache or overwrite the live one. On success publish the staged files via the normal installation/update procedure. Do not commit the generated model list back to Git. Factory does not enable `qwen-sync-free.timer`; the legacy user timer remains available for a standalone Qwen installation only.

Tests: `python3 -m pytest -q` (fake upstream, no network).

## Logs

Both parts write to one file, `rotator.log`, each line tagged `[rotator]` or `[proxy]`.
It rotates at 10 MB with 4 backups (50 MB max; `QWEN_ROT_LOG_MAX_BYTES`, `QWEN_ROT_LOG_BACKUPS`, path `QWEN_ROT_LOG`);
writes from different processes are serialized with flock.

    python3 rotate.py log                         # last 50 lines, both sources
    python3 rotate.py log --source proxy          # only proxy lines
    python3 rotate.py log --source rotator -n 0   # all rotator lines, across rotated files
