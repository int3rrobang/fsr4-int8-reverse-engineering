#!/bin/sh
# SPDX-License-Identifier: MIT
# omp /autoresearch correctness gate: checks every available fixture.
# Exits nonzero when any fixture mismatches (eval.py --omp-metrics fails closed).
#
# Environment overrides:
#   BASELINE, CANDIDATE  chain template JSON paths
#   FIXTURES_DIR         directory produced by prepare_fixtures.py
#   ADAPTER              optional DXGI adapter substring (forwarded to chain_bench)
#   ITERS                chain_bench iteration count
#   EXTRA_ARGS           additional eval.py arguments (word-split)
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PYTHON="${PYTHON:-python}"
EVAL="${EVAL:-$SCRIPT_DIR/eval.py}"

BASELINE="${BASELINE:-$SCRIPT_DIR/tracks/lite_1080_exact/chain.template.json}"
CANDIDATE="${CANDIDATE:-$BASELINE}"
FIXTURES_DIR="${FIXTURES_DIR:-$SCRIPT_DIR/fixtures}"

set -- --baseline "$BASELINE" --candidate "$CANDIDATE" \
    --fixtures-dir "$FIXTURES_DIR" --all-fixtures --correctness-only --omp-metrics

[ -n "${ADAPTER:-}" ] && set -- "$@" --adapter "$ADAPTER"
[ -n "${ITERS:-}" ] && set -- "$@" --iters "$ITERS"

# shellcheck disable=SC2086
exec "$PYTHON" "$EVAL" "$@" ${EXTRA_ARGS:-}
