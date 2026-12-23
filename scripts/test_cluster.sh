#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
docker compose exec -T -e KODOKU_RUN_CLUSTER=1 -e DISPLAY= -e OMP_NUM_THREADS=1 rayrl \
    python -m pytest -q kodoku_samples/tests/integration
