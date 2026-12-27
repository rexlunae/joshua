set shell := ["bash", "-euo", "pipefail", "-c"]

# Run the local pre-push gate: scoped fmt, clippy, fast lib tests, optional audit.
check:
    scripts/pre-push-check.sh

# Run the heavier gate: scoped fmt, clippy, all test targets, optional audit.
check-full:
    scripts/pre-push-check.sh --full
