# qwen-model-rotator

Model rotator for Qwen Code (`qwen`).

- `rotate.py` switches `~/.qwen/settings.json` to the next model from `models.txt` after 999k tokens (hooks + `qwen-rotate.timer` + `qwen-rot` wrapper that resumes the session on the new model).
- Model IDs containing `/` go to OpenRouter, others to Alibaba DashScope; endpoints and env keys come from `providers.json` (copy `providers.example.json`).
- `failover_proxy.py` (`qwen-rot-proxy.service`, 127.0.0.1:18790) sits between Qwen Code and OpenRouter: on 400/403/404/408/429/5xx or a timeout before the response starts, it retries the same request on the next model, puts the failed model on a 10 min cooldown and switches settings to the model that answered. The daily free limit (`free-models-per-day`), 401 and 402 are returned as-is. Log: `failover.log`, rotated at 10 MB with 4 backups (50 MB max; `QWEN_ROT_LOG_MAX_BYTES`, `QWEN_ROT_LOG_BACKUPS`).
- `models.txt` ? tested free OpenRouter models; `models-dashscope.txt` ? Alibaba list; `models-openrouter.txt` ? all free tool-capable OpenRouter models.

Localhost must bypass any HTTP proxy (`NO_PROXY=127.0.0.1,localhost`); `rotate.py` sets this for the wrapper.

Tests: `python3 -m pytest -q` (fake upstream, no network).
