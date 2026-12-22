#!/bin/sh
set -eu

cd "$(dirname "$0")/.."
if [ -t 0 ] && [ -t 1 ]; then
    exec docker compose exec rayrl python "$@"
fi
exec docker compose exec -T rayrl python "$@"
