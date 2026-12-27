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

REPO="$TMP/repo"
mkdir -p "$REPO/scripts" "$REPO/.githooks" "$REPO/src" \
    "$REPO/kernels-cubecl/src" "$REPO/kernels-cubecl/tests"
git -C "$REPO" init -q
git -C "$REPO" config user.email test@example.com
git -C "$REPO" config user.name test
git -C "$REPO" config commit.gpgsign false
git -C "$REPO" config core.hooksPath "$REPO/.git/disabled-hooks"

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
git -C "$REPO" add .
git -C "$REPO" commit -qm base
git -C "$REPO" branch -M main
git -C "$REPO" update-ref refs/remotes/origin/main "$(git -C "$REPO" rev-parse main)"

git -C "$REPO" checkout -qb feature
printf 'fn local() {}\n' > "$REPO/src/local_changed.rs"
printf 'fn cube_local() {}\n' > "$REPO/kernels-cubecl/src/local_changed.rs"
printf 'fn gemv_changed() {}\n' > "$REPO/kernels-cubecl/tests/gemv.rs"
git -C "$REPO" add .
git -C "$REPO" commit -qm local

# Advance origin/main with upstream-only Rust files. A two-dot diff would
# select these even though the feature branch never touched them.
git -C "$REPO" checkout -q main
printf 'fn upstream() {}\n' > "$REPO/src/upstream_only.rs"
printf 'fn cube_upstream() {}\n' > "$REPO/kernels-cubecl/tests/upstream_only.rs"
git -C "$REPO" add .
git -C "$REPO" commit -qm upstream
git -C "$REPO" update-ref refs/remotes/origin/main "$(git -C "$REPO" rev-parse main)"
git -C "$REPO" checkout -q feature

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
        bash scripts/pre-push-check.sh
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
git -C "$REPO" add scripts/pre-push-check.sh
git -C "$REPO" commit -qm "stub gate"

HOOK_OUT="$TMP/hook.out"
run_hook() {
    local input="$1" expected="$2" label="$3" status
    rm -f "$TMP/gate.calls"
    : > "$HOOK_OUT"
    set +e
    (
        cd "$REPO"
        printf '%s' "$input" | bash .githooks/pre-push origin "$REPO"
    ) > "$HOOK_OUT" 2>&1
    status=$?
    set -e
    if [ "$status" -ne "$expected" ]; then
        cat "$HOOK_OUT" >&2
        fail "$label: expected exit $expected, got $status"
    fi
}

HEAD_SHA="$(git -C "$REPO" rev-parse HEAD)"
OLD_SHA="$(git -C "$REPO" rev-parse HEAD~1)"
ZERO_SHA="0000000000000000000000000000000000000000"

run_hook "refs/heads/feature $HEAD_SHA refs/heads/feature $ZERO_SHA"$'\n' 0 \
    "matching HEAD with clean tree"
[ -f "$TMP/gate.calls" ] || fail "gate did not run for matching clean HEAD"

run_hook "refs/heads/feature $OLD_SHA refs/heads/feature $ZERO_SHA"$'\n' 1 \
    "pushed SHA differs from HEAD"
[ ! -e "$TMP/gate.calls" ] || fail "gate ran for a pushed SHA other than HEAD"
grep -q 'refusing to push' "$HOOK_OUT" || fail "missing mismatch error message"

printf '// dirty\n' >> "$REPO/src/lib.rs"
run_hook "refs/heads/feature $HEAD_SHA refs/heads/feature $ZERO_SHA"$'\n' 1 \
    "tracked dirty tree"
[ ! -e "$TMP/gate.calls" ] || fail "gate ran with a dirty tracked file"
grep -q 'dirty working tree' "$HOOK_OUT" || fail "missing dirty tree message"
git -C "$REPO" checkout -- src/lib.rs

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
