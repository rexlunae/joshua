#!/usr/bin/env bash
# Local pre-push quality gate for the Joshua workspace.
#
# Runs, in order:
#   1. cargo fmt --check (informational) and rustfmt --check on Rust files
#      changed since origin/main (strict)
#   2. cargo clippy --all-targets --no-deps
#   3. cargo test --lib              (fast subset; --full runs cargo test --tests)
#   4. python3 -m unittest discover -s scripts -p 'test_regression_gate.py' -v
#      (when scripts/test_regression_gate.py is present)
#   5. cargo audit                   (when cargo-audit is on PATH, else SKIP)
#
# Formatting policy (docs/SPEC.md: the CI `lint` job is non-blocking because
# `origin/main` carries pre-existing rustfmt drift and clippy findings): a
# tree-wide `cargo fmt --check` cannot gate yet, so the gate reports it and
# strictly checks only the Rust files changed since origin/main. Do not
# reformat unrelated files to satisfy it.
#
# Clippy policy: `cargo clippy --all-targets -- -D warnings` is blocked on
# `origin/main` by pre-existing findings (vendored candle-core lints and
# warnings in joshua's own sources under newer toolchains, plus the known
# `src/distributed/shard.rs` clippy error noted in docs/SPEC.md). The gate
# therefore runs the scoped variant below: it lints the default workspace
# packages without linting dependencies, reports pre-existing warnings, and
# still fails on clippy errors or a broken build.
#
# The Python regression-gate unit tests live in scripts/test_regression_gate.py
# on the correctness/perf-gates branch; on bases without that file the step is
# skipped (unittest discover exits 5 when it matches zero tests).
#
# Usage:
#   scripts/pre-push-check.sh [--full]
#
# Set PRE_PUSH_BASE to compare changed Rust files against another base ref.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

FULL=0

usage() {
    cat <<'EOF'
Usage: scripts/pre-push-check.sh [--full]

  --full   run all test targets (cargo test --tests) instead of cargo test --lib
  -h, --help
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --full) FULL=1 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

# C compilers and rustfmt write temporary files through TMPDIR. If the default
# temp filesystem rejects writes (for example a full or quota-limited tmpfs),
# fall back to a scratch directory under the gitignored target directory.
ensure_writable_tmpdir() {
    local probe
    probe="$(mktemp 2>/dev/null || true)"
    if [ -n "$probe" ] && (printf 'x' > "$probe") 2>/dev/null; then
        rm -f "$probe"
        return 0
    fi
    [ -n "$probe" ] && rm -f "$probe"
    mkdir -p "$ROOT/target/.tmp"
    export TMPDIR="$ROOT/target/.tmp"
    echo "note: default temp directory is not writable; using TMPDIR=$TMPDIR"
}
ensure_writable_tmpdir

echo "==> cargo fmt --check"
if cargo fmt --check >/dev/null 2>&1; then
    echo "    PASS: workspace is rustfmt-clean"
else
    echo "    NOTE: pre-existing rustfmt drift in the tree; checking changed Rust files only"
fi

BASE_REF="${PRE_PUSH_BASE:-origin/main}"
if ! git rev-parse --verify --quiet "${BASE_REF}^{commit}" >/dev/null; then
    BASE_REF="HEAD"
fi

FMT_FILES=()
while IFS= read -r file; do
    if [ -n "$file" ]; then
        FMT_FILES+=("$file")
    fi
done < <(
    {
        git diff --name-only --diff-filter=ACMR "$BASE_REF" -- '*.rs'
        git ls-files --others --exclude-standard -- '*.rs'
    } | sort -u
)

if [ "${#FMT_FILES[@]}" -eq 0 ]; then
    echo "    no Rust files changed since $BASE_REF"
else
    echo "==> rustfmt --edition 2021 --check (changed Rust files since $BASE_REF)"
    rustfmt --edition 2021 --check --config skip_children=true "${FMT_FILES[@]}"
fi

echo "==> cargo clippy --all-targets --no-deps"
echo "    (pre-existing warnings reported; errors fail)"
cargo clippy --all-targets --no-deps

if [ "$FULL" = "1" ]; then
    echo "==> cargo test --tests"
    cargo test --tests
else
    echo "==> cargo test --lib"
    cargo test --lib
fi

echo "==> python3 -m unittest discover -s scripts -p 'test_regression_gate.py' -v"
if [ -f scripts/test_regression_gate.py ]; then
    python3 -m unittest discover -s scripts -p 'test_regression_gate.py' -v
else
    echo "    SKIP: scripts/test_regression_gate.py is not present on this base"
fi

echo "==> cargo audit"
if command -v cargo-audit >/dev/null 2>&1; then
    cargo audit
else
    echo "    SKIP: cargo-audit is not installed (follow-up: cargo install cargo-audit)"
fi

echo "Pre-push check: PASSED"
