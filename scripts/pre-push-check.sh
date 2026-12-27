#!/usr/bin/env bash
# Local pre-push quality gate for the Joshua workspace.
#
# Runs, in order:
#   1. cargo fmt --check (informational) and rustfmt --check on Rust files
#      changed since the merge base with origin/main, using the edition from
#      each file's owning Cargo.toml (strict)
#   2. cargo clippy --all-targets --no-deps
#   3. cargo test --lib              (fast subset; --full runs cargo test --tests)
#   4. python3 -m unittest discover -s scripts -p 'test_regression_gate.py' -v
#      (when scripts/test_regression_gate.py is present)
#   5. scripts/test_pre_push_check.sh (focused tests for this gate and hook)
#   6. cargo audit                   (when cargo-audit is on PATH, else SKIP)
#
# Formatting policy (docs/SPEC.md: the CI `lint` job is non-blocking because
# `origin/main` carries pre-existing rustfmt drift and clippy findings): a
# tree-wide `cargo fmt --check` cannot gate yet, so the gate reports it and
# strictly checks only the Rust files changed since the merge base with
# origin/main, formatting each with its owning Cargo.toml's edition. Do not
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

# Print the Rust edition declared by a Cargo.toml: the [package] edition, or
# the [workspace.package] edition for an inherited `edition.workspace = true`.
cargo_toml_edition() {
    local manifest="$1"
    local section_query="$2"
    awk -v wanted="$section_query" '
        /^[[:space:]]*\[/ {
            section = $0
            sub(/^[[:space:]]*\[/, "", section)
            sub(/\][[:space:]]*(#.*)?$/, "", section)
            next
        }
        section == wanted && $0 ~ /^[[:space:]]*edition[[:space:]]*=/ {
            line = $0
            sub(/^[^=]*=[[:space:]]*/, "", line)
            sub(/[[:space:]]*#.*$/, "", line)
            gsub(/["[:space:]]/, "", line)
            print line
            exit
        }
    ' "$manifest"
}

# Derive the edition from the Rust file's owning Cargo.toml (nearest ancestor
# manifest), so standalone crates such as kernels-cubecl keep their edition.
rust_edition_for_file() {
    local file="$1"
    local dir manifest edition workspace_dir
    dir="$(dirname "$file")"
    manifest=""
    while :; do
        if [ -f "$dir/Cargo.toml" ]; then
            manifest="$dir/Cargo.toml"
            break
        fi
        [ "$dir" = "." ] && break
        dir="$(dirname "$dir")"
    done

    if [ -n "$manifest" ]; then
        edition="$(cargo_toml_edition "$manifest" package)"
        if [ -n "$edition" ]; then
            printf '%s\n' "$edition"
            return 0
        fi
        workspace_dir="$dir"
        while :; do
            if [ -f "$workspace_dir/Cargo.toml" ] &&
                grep -Eq '^[[:space:]]*\[workspace\]' "$workspace_dir/Cargo.toml"; then
                edition="$(cargo_toml_edition "$workspace_dir/Cargo.toml" workspace.package)"
                if [ -n "$edition" ]; then
                    printf '%s\n' "$edition"
                    return 0
                fi
            fi
            [ "$workspace_dir" = "." ] && break
            workspace_dir="$(dirname "$workspace_dir")"
        done
    fi

    # Cargo's default when the owning manifest omits `edition`.
    printf '2015\n'
}

BASE_REF="${PRE_PUSH_BASE:-origin/main}"
if ! git rev-parse --verify --quiet "${BASE_REF}^{commit}" >/dev/null; then
    BASE_REF="HEAD"
fi
# Compare against the merge base, not a two-dot diff: when origin/main advances
# with upstream-only Rust files, a two-dot diff selects those files too.
if ! MERGE_BASE="$(git merge-base "$BASE_REF" HEAD 2>/dev/null)"; then
    MERGE_BASE="$(git rev-parse --verify "${BASE_REF}^{commit}")"
fi

FMT_FILES=()
while IFS= read -r file; do
    if [ -n "$file" ]; then
        FMT_FILES+=("$file")
    fi
done < <(
    {
        git diff --name-only --diff-filter=ACMR "$MERGE_BASE" -- '*.rs'
        git ls-files --others --exclude-standard -- '*.rs'
    } | sort -u
)

if [ "${#FMT_FILES[@]}" -eq 0 ]; then
    echo "    no Rust files changed since $BASE_REF"
else
    FMT_EDITIONS=()
    FMT_FILE_EDITIONS=()
    for file in "${FMT_FILES[@]}"; do
        edition="$(rust_edition_for_file "$file")"
        FMT_FILE_EDITIONS+=("$edition")
        seen=0
        for existing in "${FMT_EDITIONS[@]+"${FMT_EDITIONS[@]}"}"; do
            if [ "$existing" = "$edition" ]; then
                seen=1
                break
            fi
        done
        if [ "$seen" -eq 0 ]; then
            FMT_EDITIONS+=("$edition")
        fi
    done

    for edition in "${FMT_EDITIONS[@]}"; do
        edition_files=()
        for i in "${!FMT_FILES[@]}"; do
            if [ "${FMT_FILE_EDITIONS[$i]}" = "$edition" ]; then
                edition_files+=("${FMT_FILES[$i]}")
            fi
        done
        echo "==> rustfmt --edition $edition --check (changed Rust files since $BASE_REF)"
        rustfmt --edition "$edition" --check --config skip_children=true "${edition_files[@]}"
    done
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

echo "==> scripts/test_pre_push_check.sh"
if [ -f scripts/test_pre_push_check.sh ]; then
    bash scripts/test_pre_push_check.sh
else
    echo "    SKIP: scripts/test_pre_push_check.sh is not present"
fi

echo "==> cargo audit"
if command -v cargo-audit >/dev/null 2>&1; then
    cargo audit
else
    echo "    SKIP: cargo-audit is not installed (follow-up: cargo install cargo-audit)"
fi

echo "Pre-push check: PASSED"
