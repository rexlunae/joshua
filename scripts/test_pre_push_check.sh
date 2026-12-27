#!/usr/bin/env bash
# Focused tests for scripts/pre-push-check.sh and .githooks/pre-push.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

fail() {
    echo "FAIL: $*" >&2
    exit 1
}

# An exported GIT_DIR (or GIT_WORK_TREE, GIT_CONFIG_*, etc.) redirects git
# repository discovery even when git -C changes directories. Clear those
# variables for the fixture and every subprocess operating on the fixture so
# the self-test can never read or write the developer's repository.
clean_git_env() {
    local var
    for var in $(compgen -e); do
        case "$var" in
            GIT_*) unset "$var" ;;
        esac
    done
}

repo_git() {
    local dir="$1"
    shift
    (
        clean_git_env
        git -C "$dir" "$@"
    )
}

fixture_git() {
    repo_git "$REPO" "$@"
}

isolated_env() {
    (
        clean_git_env
        exec "$@"
    )
}

REPO="$TMP/repo"
mkdir -p "$REPO/scripts" "$REPO/.githooks" "$REPO/src" \
    "$REPO/kernels-cubecl/src" "$REPO/kernels-cubecl/tests"
fixture_git init -q
fixture_git config --local user.email test@example.com
fixture_git config --local user.name test
fixture_git config --local commit.gpgsign false
fixture_git config --local tag.gpgSign false
fixture_git config --local core.hooksPath "$REPO/.git/disabled-hooks"

cp "$ROOT/scripts/pre-push-check.sh" "$REPO/scripts/pre-push-check.sh"
cp "$ROOT/.githooks/pre-push" "$REPO/.githooks/pre-push"
chmod +x "$REPO/scripts/pre-push-check.sh" "$REPO/.githooks/pre-push"

cat > "$REPO/Cargo.toml" <<'EOF'
[package]
name = "fixture"
version = "0.1.0"
edition = "2021"
EOF
cat > "$REPO/kernels-cubecl/Cargo.toml" <<'EOF'
[package]
name = "fixture-cubecl"
version = "0.1.0"
edition = "2024"

[workspace]
EOF
printf 'fn base() {}\n' > "$REPO/src/lib.rs"
printf 'fn cube() {}\n' > "$REPO/kernels-cubecl/src/lib.rs"
printf 'fn gemv() {}\n' > "$REPO/kernels-cubecl/tests/gemv.rs"
fixture_git add .
fixture_git commit -qm base
fixture_git branch -M main
fixture_git update-ref refs/remotes/origin/main "$(fixture_git rev-parse main)"

fixture_git checkout -qb feature
printf 'fn local() {}\n' > "$REPO/src/local_changed.rs"
printf 'fn cube_local() {}\n' > "$REPO/kernels-cubecl/src/local_changed.rs"
printf 'fn gemv_changed() {}\n' > "$REPO/kernels-cubecl/tests/gemv.rs"
fixture_git add .
fixture_git commit -qm local

# Advance origin/main with upstream-only Rust files. A two-dot diff would
# select these even though the feature branch never touched them.
fixture_git checkout -q main
printf 'fn upstream() {}\n' > "$REPO/src/upstream_only.rs"
printf 'fn cube_upstream() {}\n' > "$REPO/kernels-cubecl/tests/upstream_only.rs"
fixture_git add .
fixture_git commit -qm upstream
fixture_git update-ref refs/remotes/origin/main "$(fixture_git rev-parse main)"
fixture_git checkout -q feature

FAKEBIN="$TMP/bin"
mkdir -p "$FAKEBIN"
FMT_LOG="$TMP/rustfmt.log"
CARGO_LOG="$TMP/cargo.log"
cat > "$FAKEBIN/cargo" <<EOF
#!/usr/bin/env bash
printf '%s\n' "\$*" >> "$CARGO_LOG"
exit 0
EOF
cat > "$FAKEBIN/rustfmt" <<EOF
#!/usr/bin/env bash
printf '%s\n' "\$*" >> "$FMT_LOG"
exit 0
EOF
cat > "$FAKEBIN/cargo-audit" <<EOF
#!/usr/bin/env bash
printf '%s\n' "\$*" >> "$TMP/cargo-audit.log"
exit 0
EOF
chmod +x "$FAKEBIN/cargo" "$FAKEBIN/rustfmt" "$FAKEBIN/cargo-audit"

if ! (
    cd "$REPO"
    PATH="$FAKEBIN:$PATH" PRE_PUSH_BASE=origin/main \
        isolated_env bash scripts/pre-push-check.sh
) > "$TMP/gate.out" 2>&1; then
    cat "$TMP/gate.out" >&2
    fail "pre-push-check.sh exited nonzero"
fi

if grep -q 'upstream_only.rs' "$FMT_LOG"; then
    cat "$FMT_LOG" >&2
    fail "two-dot diff selected upstream-only Rust files"
fi

line2021="$(grep -E -- '--edition 2021( |$)' "$FMT_LOG" || true)"
line2024="$(grep -E -- '--edition 2024( |$)' "$FMT_LOG" || true)"
[ -n "$line2021" ] || fail "no rustfmt invocation with root edition 2021"
[ -n "$line2024" ] || fail "no rustfmt invocation with kernels-cubecl edition 2024"

grep -Eq -- '(^| )src/local_changed.rs' <<< "$line2021" ||
    fail "2021 invocation did not include src/local_changed.rs"
if grep -Eq -- '(^| )kernels-cubecl/' <<< "$line2021"; then
    fail "2021 invocation included a kernels-cubecl file"
fi
grep -Eq -- '(^| )kernels-cubecl/src/local_changed.rs' <<< "$line2024" ||
    fail "2024 invocation did not include kernels-cubecl/src/local_changed.rs"
grep -Eq -- '(^| )kernels-cubecl/tests/gemv.rs' <<< "$line2024" ||
    fail "2024 invocation did not include kernels-cubecl/tests/gemv.rs"
if grep -Eq -- '(^| )src/local_changed.rs' <<< "$line2024"; then
    fail "2024 invocation included a root-crate file"
fi
echo "PASS: merge-base selection and per-manifest edition derivation"

# Hook checks use a stub gate so we can observe whether it runs.
cat > "$REPO/scripts/pre-push-check.sh" <<EOF
#!/usr/bin/env bash
printf 'gate-ran\n' >> "$TMP/gate.calls"
EOF
chmod +x "$REPO/scripts/pre-push-check.sh"
fixture_git add scripts/pre-push-check.sh
fixture_git commit -qm "stub gate"

HOOK_OUT="$TMP/hook.out"
run_hook() {
    local input="$1" expected="$2" label="$3" status
    rm -f "$TMP/gate.calls"
    : > "$HOOK_OUT"
    set +e
    (
        cd "$REPO"
        printf '%s' "$input" | isolated_env bash .githooks/pre-push origin "$REPO"
    ) > "$HOOK_OUT" 2>&1
    status=$?
    set -e
    if [ "$status" -ne "$expected" ]; then
        cat "$HOOK_OUT" >&2
        fail "$label: expected exit $expected, got $status"
    fi
}

HEAD_SHA="$(fixture_git rev-parse HEAD)"
OLD_SHA="$(fixture_git rev-parse HEAD~1)"
ZERO_SHA="0000000000000000000000000000000000000000"

run_hook "refs/heads/feature $HEAD_SHA refs/heads/feature $ZERO_SHA"$'\n' 0 \
    "matching HEAD with clean tree"
[ -f "$TMP/gate.calls" ] || fail "gate did not run for matching clean HEAD"

ANNOTATED_TAG_SHA="$(fixture_git tag -a -m release v1.0 "$HEAD_SHA" &&
    fixture_git rev-parse refs/tags/v1.0)"
[ "$ANNOTATED_TAG_SHA" != "$HEAD_SHA" ] || fail "expected annotated tag object"
run_hook "refs/tags/v1.0 $ANNOTATED_TAG_SHA refs/tags/v1.0 $ZERO_SHA"$'\n' 0 \
    "annotated tag pointing at HEAD"
[ -f "$TMP/gate.calls" ] || fail "gate did not run for annotated tag at HEAD"

run_hook "refs/heads/feature $OLD_SHA refs/heads/feature $ZERO_SHA"$'\n' 1 \
    "pushed SHA differs from HEAD"
[ ! -e "$TMP/gate.calls" ] || fail "gate ran for a pushed SHA other than HEAD"
grep -q 'refusing to push' "$HOOK_OUT" || fail "missing mismatch error message"

printf '// dirty\n' >> "$REPO/src/lib.rs"
run_hook "refs/heads/feature $HEAD_SHA refs/heads/feature $ZERO_SHA"$'\n' 1 \
    "tracked dirty tree"
[ ! -e "$TMP/gate.calls" ] || fail "gate ran with a dirty tracked file"
grep -q 'dirty working tree' "$HOOK_OUT" || fail "missing dirty tree message"
fixture_git checkout -- src/lib.rs

printf 'fn untracked() {}\n' > "$REPO/src/untracked.rs"
run_hook "refs/heads/feature $HEAD_SHA refs/heads/feature $ZERO_SHA"$'\n' 1 \
    "untracked dirty tree"
[ ! -e "$TMP/gate.calls" ] || fail "gate ran with an untracked file"
rm -f "$REPO/src/untracked.rs"

run_hook "(delete) $ZERO_SHA refs/heads/old $HEAD_SHA"$'\n' 0 \
    "deletion-only push"
[ ! -e "$TMP/gate.calls" ] || fail "gate ran for a deletion-only push"

run_hook "" 0 "empty stdin validates clean HEAD"
[ -f "$TMP/gate.calls" ] || fail "gate did not run for manual invocation"
echo "PASS: hook validates stdin SHA, dirty trees, deletions, and invokes gate"

# Regression: an exported GIT_DIR (for example from a calling git hook) must
# not redirect fixture git commands at the caller's repository.
if [ -z "${PRE_PUSH_TEST_NO_GITDIR_REGRESSION:-}" ]; then
    SENTINEL="$TMP/sentinel"
    mkdir -p "$SENTINEL"
    repo_git "$SENTINEL" init -q
    repo_git "$SENTINEL" config --local user.name sentinel-user
    repo_git "$SENTINEL" config --local user.email sentinel@example.com
    repo_git "$SENTINEL" config --local commit.gpgsign true
    repo_git "$SENTINEL" config --local core.hooksPath "$SENTINEL/sentinel-hooks"

    set +e
    env \
        PRE_PUSH_TEST_NO_GITDIR_REGRESSION=1 \
        GIT_DIR="$SENTINEL/.git" \
        GIT_WORK_TREE="$SENTINEL" \
        GIT_INDEX_FILE="$SENTINEL/.git/index" \
        bash "$ROOT/scripts/test_pre_push_check.sh" \
        > "$TMP/gitdir-isolation.out" 2>&1
    status=$?
    set -e
    if [ "$status" -ne 0 ]; then
        cat "$TMP/gitdir-isolation.out" >&2
        fail "nested self-test failed with GIT_DIR exported"
    fi

    [ "$(repo_git "$SENTINEL" config --local --get user.name)" = "sentinel-user" ] ||
        fail "GIT_DIR isolation overwrote sentinel user.name"
    [ "$(repo_git "$SENTINEL" config --local --get user.email)" = "sentinel@example.com" ] ||
        fail "GIT_DIR isolation overwrote sentinel user.email"
    [ "$(repo_git "$SENTINEL" config --local --get commit.gpgsign)" = "true" ] ||
        fail "GIT_DIR isolation overwrote sentinel commit.gpgsign"
    [ "$(repo_git "$SENTINEL" config --local --get core.hooksPath)" = "$SENTINEL/sentinel-hooks" ] ||
        fail "GIT_DIR isolation overwrote sentinel core.hooksPath"
    echo "PASS: exported GIT_DIR cannot redirect fixture git commands to another repo"
fi
