#!/bin/sh
set -eu

cd "$(dirname "$0")"

# Pass a filename relative to ray_examples, followed by optional arguments.
example=${1:-self_play_league_based_with_open_spiel.py}
if [ "$#" -gt 0 ]; then
    shift
fi
exec ./scripts/run_python.sh "./ray_examples/$example" "$@"
