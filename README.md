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

### Optional strict Factory rotator

Ordinary Qwen mode is unchanged. For a dedicated Factory inference slot, the
existing staged update can additionally generate a private canonical model
snapshot from the same freshly resolved eligible set and preference order:

```sh
python3 /path/to/updated/sync_free_models.py --root /path/to/staged/model-cache --factory-free-snapshot
```

This stages `factory-free-models.txt` alongside the ordinary files. The snapshot
contains only qualified canonical `provider/model:free` IDs; unmanaged aliases
(including `openrouter/free`), paid IDs and stale or denied candidates never enter
it. A failed stage preserves all previous files; do not activate an unsuccessful
update. No inference or credentials are required to refresh the public catalog.

Use the actual successfully updated snapshot (not a committed or hand-written
model list) for a distinct, explicitly configured rotator process. Set
`QWEN_ROT_FACTORY_FREE_SNAPSHOT` to its absolute private mode-0600 path and use a
separate local port for the approved model proxy. The strict snapshot path
must have no symlink ancestry and only trusted owner-controlled directories.
By default the strict instance connects directly; where the existing approved
local HTTPS route is required, explicitly set
`QWEN_ROT_FACTORY_HTTPS_PROXY=http://127.0.0.1:11080` for that service only.
No other value is allowed, and inherited HTTP/HTTPS proxy variables are
ignored in strict mode. If an explicit route would be bypassed by NO_PROXY,
the strict instance refuses rather than silently changing to direct access.
The ordinary Qwen service and its proxy environment are unchanged.

Strict mode accepts only the OpenRouter HTTPS API origin/path, exact chat-completions routes, canonical model
IDs in that snapshot, and the current Factory text-chat request fields. It
rejects alternate models, routing overrides, plugins, raw/unstructured
requests and other routes before forwarding. It never follows redirects or
changes Qwen settings. The generic Qwen process remains untouched.

The strict profile loads the snapshot exactly once at startup and retries only
its frozen candidates. A consumer must use the same qualified list, request a
model in it, and keep its existing per-slot proxy/socket/lock/journal. During
the normal update, replace the staged catalog and restart the dedicated rotator
and its consumers together at a safe boundary. Do not silently reuse the old
snapshot as a new qualification, append an unqualified model to avoid a refusal,
or enable the strict profile for a legacy client whose fixed requested ID is
absent from the snapshot. No additional key, paid fallback, or alternate
upstream is required.

The dedicated strict Factory request has a single adaptive monotonic
upstream budget: 300 seconds for up to 32 KiB of admitted request bytes,
plus 30 seconds for each additional started 32 KiB, capped at 540 seconds.
The strict-only `QWEN_ROT_FACTORY_TOTAL_SECONDS` setting optionally lowers
the ceiling to an integer in 300..540 (default 540). The budget applies
across all candidates, connection/TLS negotiation, response headers and body. A slow drip cannot extend the budget. No new candidate is
attempted after expiry or client disconnect. A DNS lookup that outlives the
budget occupies at most one resolver slot; subsequent lookups fail closed until
it returns. A pre-response deadline returns HTTP 504 with
`factory_deadline_exceeded`; a started stream is terminated, never retried.
Strict non-streaming generation can use the remaining budget for its first
response; streaming retains its existing TTFB and IDLE caps.
Ordinary Qwen TTFB/IDLE settings are unchanged.

Tests: `python3 -m pytest -q` (fake upstream and local loopback; no provider calls).

## Logs

Both parts write to one file, `rotator.log`, each line tagged `[rotator]` or `[proxy]`.
It rotates at 10 MB with 4 backups (50 MB max; `QWEN_ROT_LOG_MAX_BYTES`, `QWEN_ROT_LOG_BACKUPS`, path `QWEN_ROT_LOG`);
writes from different processes are serialized with flock.

    python3 rotate.py log                         # last 50 lines, both sources
    python3 rotate.py log --source proxy          # only proxy lines
    python3 rotate.py log --source rotator -n 0   # all rotator lines, across rotated files

### Factory packet selector (disabled by default)

The strict Factory profile can optionally accept the existing packet writer's
logical request selector, `recursive/flint-v1.1:free`, by setting
`QWEN_ROT_FACTORY_PACKET_SELECTOR=1` together with the qualified free snapshot.
This only admits the logical request: every upstream attempt still uses an ID
from the immutable qualified snapshot. An unqualified ID, including the nominal
selector when absent from the snapshot, is never added or sent to OpenRouter.
All other unqualified selectors remain rejected. The response identity is not
rewritten. This opt-in is not a pricing or usage attestation; do not activate
it in Factory until the actual-model accounting path is separately qualified.

### Native exact model selection (disabled by default)

For an explicitly qualified native writer whose accounting binds the returned
model to its requested ID, set `QWEN_ROT_FACTORY_NATIVE_EXACT=1` only together
with the strict qualified free snapshot. A listed request uses precisely that
model; a failed request is returned as a failure, not silently replaced by
another model. An unlisted or paid model remains refused. There is no response
identity rewriting and no new model source or route.

When the separate packet selector is enabled, its reserved logical Flint
selector continues to rotate over the same qualified free snapshot; select a
different actual model ID for the native profile in mixed mode. Without the
native exact opt-in the existing rotation order is unchanged. This option is
not a live qualification or authorization; activate only after exact review,
model usage compatibility and the normal deployment gates.
