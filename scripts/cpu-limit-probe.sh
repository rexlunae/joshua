#!/usr/bin/env bash
# Where does CPU decode GEMV bandwidth top out on this host, and why?
# Runs (1) scripts/membw.rs: plain read bandwidth per thread count and page
# backing, including a file mmap of a model GGUF, and (2) the bench_cpu_gemv
# example: joshua's fused m=1 kernels per thread count. Read-only, ~3 min after
# the build. Usage: scripts/cpu-limit-probe.sh [model.gguf] > probe.txt
set -euo pipefail
cd "$(dirname "$0")/.."
model="${1:-}"
echo "## host"; uname -r; lscpu | grep -E "Model name|^CPU\(s\)|Thread|MHz"; free -g | head -2
command -v dmidecode >/dev/null && sudo -n dmidecode -t memory 2>/dev/null | grep -E "Configured Memory Speed|^\s+Size: [0-9]" | sort | uniq -c || true
[ -n "$model" ] && { echo "model: $model"; df -T "$model" | tail -1; }
mkdir -p target
rustc --edition 2021 -C opt-level=3 -C target-cpu=native scripts/membw.rs -o target/membw
cargo build --release --example bench_cpu_gemv 2>&1 | tail -1
echo "## membw (4 GiB anon + model mmap)"
target/membw 4 ${model:+"$model"}
echo "## bench_cpu_gemv (1 GiB per case)"
for t in 1 2 4 8 16 32; do JOSHUA_THREADS=$t target/release/examples/bench_cpu_gemv 1024; done
