# qwen-model-rotator

Model rotator for Qwen Code (`qwen`).

- `rotate.py` switches `~/.qwen/settings.json` to the next model from `models.txt` after 999k tokens (hooks + `qwen-rotate.timer` + `qwen-rot` wrapper that resumes the session on the new model).
- Token-threshold rotation applies only to DashScope models (their free quota is per token). OpenRouter free models are limited per request, so they switch only via the failover proxy on errors.
- The wrapper starts qwen with `--yolo` unless you pass `-y/--yolo/--approval-mode` yourself or set `QWEN_ROT_YOLO=0`.
- On restart the wrapper kills the whole qwen process tree (cli-entry.js and cli.js) and waits for every process, so no orphaned qwen keeps drawing on the terminal.
- Model IDs containing `/` go to OpenRouter, others to Alibaba DashScope; endpoints and env keys come from `providers.json` (copy `providers.example.json`).
- `failover_proxy.py` (`qwen-rot-proxy.service`, 127.0.0.1:18790) sits between Qwen Code and OpenRouter: on 400/403/404/408/429/5xx or a timeout before the response starts, it retries the same request on the next model, puts the failed model on a 10 min cooldown and switches settings to the model that answered. The daily free limit (`free-models-per-day`), 401 and 402 are returned as-is.
- `models.txt` ? tested free OpenRouter models; `models-dashscope.txt` ? Alibaba list; `models-openrouter.txt` ? all free tool-capable OpenRouter models.

Localhost must bypass any HTTP proxy (`NO_PROXY=127.0.0.1,localhost`); `rotate.py` sets this for the wrapper.

Tests: `python3 -m pytest -q` (fake upstream, no network).

## Logs

Both parts write to one file, `rotator.log`, each line tagged `[rotator]` or `[proxy]`.
It rotates at 10 MB with 4 backups (50 MB max; `QWEN_ROT_LOG_MAX_BYTES`, `QWEN_ROT_LOG_BACKUPS`, path `QWEN_ROT_LOG`);
writes from different processes are serialized with flock.

    python3 rotate.py log                         # last 50 lines, both sources
    python3 rotate.py log --source proxy          # only proxy lines
    python3 rotate.py log --source rotator -n 0   # all rotator lines, across rotated files
