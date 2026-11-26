#!/bin/zsh
# Daily driver for the rate-limited runs. Safe to run any number of times:
# every stage resumes from its saved rows and exits cleanly at Groq's daily cap.
set -u
cd "$HOME/Projects/AdaptiveLLM" || exit 1
echo "=== $(date '+%Y-%m-%d %H:%M:%S') daily run"
if [ ! -f bench/pipeline.py ]; then
  echo "pipeline not built yet; nothing to do"
  exit 0
fi
set -a; . ./.env; set +a
open -ga OrbStack
for i in {1..30}; do docker info >/dev/null 2>&1 && break; sleep 2; done
docker compose up -d litellm-proxy >/dev/null 2>&1
for i in {1..30}; do curl -sf localhost:4000/health/liveliness >/dev/null && break; sleep 2; done
.venv/bin/python -m bench.pipeline
