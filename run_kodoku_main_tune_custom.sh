#!/bin/sh
set -eu

cd "$(dirname "$0")"
exec ./scripts/run_python.sh ./kodoku_samples/main_tune_custom.py "$@"
