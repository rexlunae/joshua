//! CPU decode GEMV bandwidth probe: how many GB/s of quantized weights do
//! joshua's fused `m == 1` kernels stream, per thread count and per page
//! backing?
//!
//! Qwen4's large CPU matmuls all level off at ~24-27 GB/s on a Ryzen 9950X.
//! This separates the two explanations: if the kernels reach that rate on
//! anonymous memory with one thread per core while a plain read loop
//! (perf/membw) streams far faster, the kernels are compute- or
//! latency-bound; if the page backing changes the number, it is the TLB.
//!
//!   JOSHUA_THREADS=16 cargo run --release --example bench_cpu_gemv -- [MiB=1024]
//!
//! Weights are synthetic (block scales pinned to 1.0 so no subnormals);
//! speed does not depend on the values.

use std::time::Instant;

use candle_core::quantized::GgmlDType;

/// (label, dtype, block bytes, rows n, inner k) — shapes from Qwen4-35B-A3B
/// decode; n is overridden to fill the requested buffer size.
const CASES: &[(&str, GgmlDType, usize, usize)] = &[
    ("Q4_K k=2048", GgmlDType::Q4K, 144, 2048),
    ("Q6_K k=2048", GgmlDType::Q6K, 210, 2048),
    ("Q8_0 k=2048", GgmlDType::Q8_0, 34, 2048),
];

#[derive(Clone, Copy, Debug)]
enum Backing {
    /// `Vec<u8>`: anonymous memory, THP only if the system default is `always`.
    Vec,
    /// Anonymous mmap with `MADV_NOHUGEPAGE` (4 KiB pages, like a ZFS file mmap).
    Anon4k,
    /// Anonymous mmap with `MADV_HUGEPAGE`.
    AnonThp,
}

fn fill(bytes: &mut [u8], dtype: GgmlDType, block: usize) {
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = (i.wrapping_mul(2654435761) >> 13) as u8;
    }
    // f16 1.0 = 0x3c00 (little endian 00 3c) in every scale field.
    let one = [0x00u8, 0x3c];
    for blk in bytes.chunks_exact_mut(block) {
        match dtype {
            GgmlDType::Q4K => {
                blk[0..2].copy_from_slice(&one);
                blk[2..4].copy_from_slice(&one);
            }
            GgmlDType::Q6K => blk[208..210].copy_from_slice(&one),
            GgmlDType::Q8_0 => blk[0..2].copy_from_slice(&one),
            _ => unreachable!(),
        }
    }
}

enum Buf {
    Vec(Vec<u8>),
    Map(memmap2::MmapMut),
}

impl Buf {
    fn new(len: usize, backing: Backing) -> Self {
        match backing {
            Backing::Vec => Buf::Vec(vec![0u8; len]),
            Backing::Anon4k | Backing::AnonThp => {
                let m = memmap2::MmapMut::map_anon(len).expect("anonymous mmap");
                #[cfg(target_os = "linux")]
                {
                    let advice = if matches!(backing, Backing::AnonThp) {
                        memmap2::Advice::HugePage
                    } else {
                        memmap2::Advice::NoHugePage
                    };
                    m.advise(advice).expect("madvise");
                }
                Buf::Map(m)
            }
        }
    }
    fn bytes(&mut self) -> &mut [u8] {
        match self {
            Buf::Vec(v) => v,
            Buf::Map(m) => m,
        }
    }
}

fn main() {
    let mib: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1024);
    println!(
        "pool threads {}, simd {:?}, buffer {mib} MiB per case",
        joshua::simd::pool_threads(),
        joshua::simd::simd_level()
    );
    for &(label, dtype, block, k) in CASES {
        let row_bytes = k / 256 * block * if dtype == GgmlDType::Q8_0 { 8 } else { 1 };
        let n = (mib << 20) / row_bytes;
        let len = n * row_bytes;
        let lhs: Vec<f32> = (0..k).map(|i| ((i % 17) as f32 - 8.0) * 0.01).collect();
        let mut dst = vec![0f32; n];
        for backing in [Backing::Vec, Backing::Anon4k, Backing::AnonThp] {
            let mut buf = Buf::new(len, backing);
            fill(buf.bytes(), dtype, block);
            let w = &buf.bytes()[..];
            // Not every SIMD level has a fused kernel for every dtype (NEON
            // has no Q6_K); skip those instead of aborting the sweep.
            if !joshua::kquant_dot::try_matmul_fused(dtype, (1, k, n), &lhs, w, &mut dst, false) {
                println!("{label:<12} no fused kernel at this SIMD level, skipped");
                break;
            }
            let mut run = |parallel: bool, iters: usize| {
                joshua::kquant_dot::try_matmul_fused(dtype, (1, k, n), &lhs, w, &mut dst, parallel);
                let t = Instant::now();
                for _ in 0..iters {
                    joshua::kquant_dot::try_matmul_fused(dtype, (1, k, n), &lhs, w, &mut dst, parallel);
                }
                (len * iters) as f64 / t.elapsed().as_secs_f64() / 1e9
            };
            let serial = run(false, 2);
            let parallel = run(true, 10);
            println!(
                "{label:<12} {:<8} n={n:<7} 1 thread {serial:6.1} GB/s | pool {parallel:6.1} GB/s",
                format!("{backing:?}")
            );
        }
    }
}
