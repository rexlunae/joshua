//! Startup micro-benchmark that picks the dense-set placement automatically.
//! A full-model-qualified B50 Qwen profile takes precedence within its tested
//! context and prefill bounds; other workloads use this startup probe.
//!
//! The right place to run the dense set depends on the *actual hardware*, so an
//! `Auto` dense-placement (the default) probes the accelerator once, briefly,
//! before loading the model.  It measures the throughput of the CPU versus the
//! requested compute device on the operation that dominates a quantized
//! transformer — a block-quantized weight matrix (Q4_K here, the most common
//! GGUF dtype) applied to f32 activations — on the two shapes that matter:
//!
//! * **decode** — `(1, H) · Wᵀ`, one token's dense projections; and
//! * **prefill** — `(B, H) · Wᵀ`, a chunk of prompt tokens.
//!
//! Probing the quantized matmul rather than an f32 GEMM is deliberate: it is
//! what the loaders actually run (the CPU's SIMD `k_quants` kernels against
//! the device's dequantize-in-kernel GEMV / tiled GEMM), and on an iGPU that
//! shares DRAM with the CPU the difference between streaming 4-bit blocks and
//! streaming f32 weights *is* the whole result.
//!
//! If the device is faster than the CPU by a usable margin it is worth
//! offloading the dense set; if not (a weak iGPU or a software OpenCL/Vulkan
//! path), the dense set should stay on the CPU.  Because the rule is a
//! measured *ratio* it adapts automatically to every kind of card: a big
//! discrete GPU scores high and keeps dense on-device, a weak iGPU scores low
//! and keeps it on CPU, with no operator guesswork.
//!
//! The probe is bounded (see [`BENCH_H`]/[`BENCH_B`] and the deadline) so
//! startup stays fast, but it runs at a real projection width over more
//! weight than a CPU cache holds: the ratio is *not* stable across widths.
//! A small probe matrix lives in the CPU's cache while a discrete GPU spends
//! the whole GEMV on launch latency, which inverted the decision on an Arc
//! Pro B50 (#164).

use candle_core::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
use candle_core::{Device, Module, Tensor};

use crate::placement::{DensePlacement, ResolvedDense};

/// Full-model qualification, narrower than a generic projection probe.
/// B50 results: benchmarks/backend-logit-isolation-b50-20261023.json.
/// Longer contexts and larger prefill chunks retain the measured startup policy.
#[cfg(any(feature = "sycl", test))]
pub(crate) fn validated_b50_qwen_shape(
    raw: &crate::gguf_ext::GgufHeader,
    context: usize,
    prefill_chunk: usize,
) -> bool {
    if context == 0 || context > 254 || prefill_chunk == 0 || prefill_chunk > 32 {
        return false;
    }
    let general = crate::gguf_meta::Meta::new(&raw.metadata, "general");
    let model = crate::gguf_meta::Meta::new(&raw.metadata, "qwen3");
    if general.string("architecture").as_deref() != Some("qwen3")
        || general.u32("file_type").ok() != Some(15) // Q4_K_M
        || [
            ("block_count", 36), ("context_length", 40960), ("embedding_length", 4096),
            ("feed_forward_length", 12288), ("attention.head_count", 32),
            ("attention.head_count_kv", 8), ("attention.key_length", 128),
            ("attention.value_length", 128),
        ].iter().any(|&(key, value)| model.u32(key).ok() != Some(value))
        || model.f32("rope.freq_base").ok() != Some(1_000_000.)
        || model.f32("attention.layer_norm_rms_epsilon").ok() != Some(1e-6)
        || model.contains("rope.scaling.type") || model.contains("rope.scaling.factor")
        || model.u32_opt("rope.dimension_count").is_some_and(|n| n != 128)
        || !raw.tensors.values().all(|t| matches!(t.dtype, 0 | 12 | 14))
    {
        return false;
    }
    [("token_embd.weight", 12), ("output.weight", 14)]
        .iter()
        .all(|&(name, dtype)| {
            raw.tensors
                .get(name)
                .is_some_and(|t| t.dtype == dtype && t.dims == [151936, 4096])
        })
}

/// Reference hidden width for the probe GEMMs: a real dense projection
/// (4096 is the hidden size of most 7B-class and the DeepSeek-V4 models).
/// At 1024 the decode GEMV is ~2 MFLOP, which a discrete GPU finishes faster
/// than one launch-and-sync round trip and which a desktop CPU serves from
/// its L2: the probe then measured launch latency against cache bandwidth
/// and read 0.2-0.3x for an Arc B50 against a Ryzen 9950X (#164).
const BENCH_H: usize = 4096;
/// Distinct weight matrices the decode probe cycles through, launched back to
/// back with one sync at the end, as a layer's projections are.  At ~9 MiB of
/// Q4_K each, eight (~72 MiB) exceed any desktop CPU's last-level cache, so
/// the CPU streams weights from DRAM as it does on a real model, and the
/// device's per-launch overhead is amortized the way a decode step does.
const BENCH_DECODE_MATS: usize = 8;
/// Distinct matrices for the prefill probe.  A prompt chunk reuses each weight
/// across its rows, so the prefill shape is compute-bound and one matrix
/// measures it; more would only lengthen the probe on a weak GPU.
const BENCH_PREFILL_MATS: usize = 1;
/// Prompt-chunk length for the prefill probe (small on purpose so the probe
/// never trips a weak GPU's ring-timeout watchdog).
const BENCH_B: usize = 32;
/// How many timed passes per shape per device.
const BENCH_ITERS: usize = 3;
/// Timed passes stop early once one shape has spent this long, so a slow
/// device gives one or two samples instead of `BENCH_ITERS`.
const BENCH_SHAPE_BUDGET: std::time::Duration = std::time::Duration::from_millis(250);
/// Total wall-clock budget for the whole probe (all shapes, both devices); the
/// CPU may use at most half of it, the accelerator the rest.
const BENCH_DEADLINE: std::time::Duration = std::time::Duration::from_secs(8);

/// Measured quantized-matmul throughput of the CPU vs an accelerator.
#[derive(Debug, Clone, Copy)]
pub struct DenseBench {
    /// Accelerator decode `(1,H)` GFLOPS (0 when the device could not be probed).
    pub dev_decode_gflops: f64,
    /// Accelerator prefill `(B,H)` GFLOPS.
    pub dev_prefill_gflops: f64,
    /// CPU-BLAS decode `(1,H)` GFLOPS.
    pub cpu_decode_gflops: f64,
    /// CPU-BLAS prefill `(B,H)` GFLOPS.
    pub cpu_prefill_gflops: f64,
}

impl DenseBench {
    /// Device-to-CPU speedup on the decode shape (the common single-token path).
    pub fn decode_speedup(&self) -> f64 {
        if self.cpu_decode_gflops > 0.0 {
            self.dev_decode_gflops / self.cpu_decode_gflops
        } else {
            0.0
        }
    }

    /// Device-to-CPU speedup on the prefill shape.
    pub fn prefill_speedup(&self) -> f64 {
        if self.cpu_prefill_gflops > 0.0 {
            self.dev_prefill_gflops / self.cpu_prefill_gflops
        } else {
            0.0
        }
    }

    /// The speedup that decides dense placement: the **decode** ratio.
    ///
    /// Decode is the phase where keeping dense on the device costs the most —
    /// one host<->device round trip per layer, paid on the critical path of
    /// every generated token. Prefill feeds many tokens per copy, so a device
    /// that is excellent at prefill and poor at decode still amortises the
    /// transfers well there.
    ///
    /// Taking the best of the two (the old behaviour) let a prefill-only win
    /// qualify dense for the device. Measured on an Intel Arc Pro B50 with
    /// DeepSeek-V4-Flash (experts in host RAM): the device probed at
    /// **0.46x** CPU-BLAS on decode but **1.68x** on prefill, so `max()` read
    /// 1.68 and placed dense on the GPU — making decode *slower* than leaving
    /// dense on the CPU (1.7 vs 2.0 tok/s). Decode is the tighter constraint,
    /// so it is the one that gates.
    fn best_speedup(&self) -> f64 {
        self.decode_speedup()
    }
}

/// Rows of the probe weight that are actually quantized; the rest of the
/// matrix repeats them.  Quantizing a full 4096x4096 Q4_K matrix takes a
/// large fraction of a second, which startup should not pay, and the matmul
/// cost does not depend on the values.
const PROBE_QUANT_ROWS: usize = 64;

/// The probe weight `[BENCH_H, BENCH_H]` as raw Q4_K blocks, starting at a
/// 2-byte boundary (the block's `f16` alignment, which the CPU storage
/// checks).  Returns the backing buffer and the range of the blocks in it.
fn probe_weight_bytes() -> Option<(Vec<u8>, std::ops::Range<usize>)> {
    let h = BENCH_H;
    let w: Vec<f32> = (0..PROBE_QUANT_ROWS * h)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.25)
        .collect();
    let w = Tensor::from_vec(w, (PROBE_QUANT_ROWS, h), &Device::Cpu).ok()?;
    let slab = QTensor::quantize(&w, GgmlDType::Q4K).ok()?;
    let slab = slab.data().ok()?;
    let len = slab.len() * (h / PROBE_QUANT_ROWS);
    let mut buf = vec![0u8; len + 1];
    let off = buf.as_ptr() as usize % 2;
    for chunk in buf[off..off + len].chunks_exact_mut(slab.len()) {
        chunk.copy_from_slice(&slab);
    }
    Some((buf, off..off + len))
}

/// `count` separate copies of the probe weight as `QMatMul`s on `device`.
fn probe_matmuls(device: &Device, weight: &[u8], count: usize) -> Option<Vec<QMatMul>> {
    (0..count)
        .map(|_| {
            let storage =
                QStorage::from_data(std::borrow::Cow::Borrowed(weight), device, GgmlDType::Q4K)
                    .ok()?;
            let q = QTensor::new(storage, (BENCH_H, BENCH_H)).ok()?;
            QMatMul::from_qtensor(q).ok()
        })
        .collect()
}

/// Measure the quantized-matmul throughput (in f32-equivalent GFLOPS) for
/// shape `(m, H) · Wᵀ` on `device`, over `mats` distinct weights launched back
/// to back with one sync per pass, bailing with `None` (as "unmeasurable") if
/// `deadline` passes — a cooperative guard so a wedged GPU cannot hang startup
/// forever.
fn measure_gemm(
    device: &Device,
    weight: &[u8],
    m: usize,
    mats: usize,
    deadline: std::time::Instant,
) -> Option<f64> {
    let h = BENCH_H;
    let a: Vec<f32> = (0..m * h).map(|i| ((i % 17) as f32 - 8.0) * 0.5).collect();
    let a = Tensor::from_vec(a, (m, h), device).ok()?;
    let ws = probe_matmuls(device, weight, mats)?;

    // Warm-up (best-effort; a failure here means "can't probe", not 0 GFLOPS).
    // On a device this also compiles the kernels, which must not be timed,
    // and faults every weight page in on the CPU.
    for w in &ws {
        w.forward(&a).ok()?;
    }
    let _ = candle_core::Device::synchronize(device).ok();
    let mut samples = 0usize;
    let mut total_secs = 0.0f64;
    'passes: for _ in 0..BENCH_ITERS {
        if std::time::Instant::now() >= deadline
            || (samples > 0 && total_secs >= BENCH_SHAPE_BUDGET.as_secs_f64())
        {
            break;
        }
        let start = std::time::Instant::now();
        let mut outs = Vec::with_capacity(ws.len());
        for w in &ws {
            match w.forward(&a) {
                Ok(c) => outs.push(c),
                Err(_) => break 'passes,
            }
        }
        if candle_core::Device::synchronize(device).is_err() {
            break;
        }
        total_secs += start.elapsed().as_secs_f64();
        samples += 1;
        drop(outs);
    }
    if samples == 0 || total_secs <= 0.0 {
        return None;
    }
    let secs = total_secs / samples as f64;
    Some(2.0 * (m * mats) as f64 * h as f64 * h as f64 / secs / 1e9)
}

/// Run the quick probe: time the CPU and the accelerator on decode + prefill
/// shapes and return the measured throughput.  A device that cannot be probed
/// (fails or runs past the deadline) yields `0.0` for its figures, which the
/// decision logic treats as "no faster than CPU".
pub fn benchmark(device: &Device) -> DenseBench {
    let cpu = Device::Cpu;
    let Some((buf, range)) = probe_weight_bytes() else {
        return DenseBench {
            dev_decode_gflops: 0.0,
            dev_prefill_gflops: 0.0,
            cpu_decode_gflops: 0.0,
            cpu_prefill_gflops: 0.0,
        };
    };
    let weight = &buf[range];
    // The CPU is capped at half the budget, so a slow CPU cannot use up the
    // time the accelerator needs and leave it unmeasured (read as 0).  The
    // accelerator gets whatever remains of the whole budget, and at least the
    // other half: its kernel compile and weight upload come out of it too.
    let start = std::time::Instant::now();
    let half = BENCH_DEADLINE / 2;
    let measure = |dev: &Device, m: usize, mats: usize, deadline| {
        measure_gemm(dev, weight, m, mats, deadline).unwrap_or(0.0)
    };
    let (cpu_dec, cpu_pre) = if device.is_cpu() {
        (0.0, 0.0)
    } else {
        let deadline = start + half;
        (
            measure(&cpu, 1, BENCH_DECODE_MATS, deadline),
            measure(&cpu, BENCH_B, BENCH_PREFILL_MATS, deadline),
        )
    };
    let deadline = (start + BENCH_DEADLINE).max(std::time::Instant::now() + half);
    let (dev_dec, dev_pre) = (
        measure(device, 1, BENCH_DECODE_MATS, deadline),
        measure(device, BENCH_B, BENCH_PREFILL_MATS, deadline),
    );
    DenseBench {
        dev_decode_gflops: dev_dec,
        dev_prefill_gflops: dev_pre,
        cpu_decode_gflops: cpu_dec,
        cpu_prefill_gflops: cpu_pre,
    }
}

/// Pure decision: given the measured bench and the operator's request, resolve
/// where the dense set should live.  Unit-testable (benchmarking is the only
/// part that touches a device).
///
/// * An explicit `Device` / `Cpu` request wins (the operator overrides Auto).
/// * `Auto` first checks feasibility: a dense set the device cannot hold is
///   never chosen, however fast the device measures, because the load would
///   be refused outright (#176).  `dense_fits` is that gate.
/// * `Auto` keeps dense on the accelerator when it is at least
///   [`MIN_DEVICE_SPEEDUP`] faster than CPU-BLAS on the **decode** shape, and
///   moves it to CPU-BLAS otherwise.  Decode is the gating phase because it is
///   where the per-layer host<->device round trip sits on the critical path; a
///   device that only wins at prefill does not qualify (see [`DenseBench`]).
///   An unmeasurable device (0 GFLOPS) counts as "no faster" and dense goes to
///   CPU.
/// * On the CPU device, `Auto` is CPU.
pub fn recommend_dense(
    requested: DensePlacement,
    bench: &DenseBench,
    is_cpu_device: bool,
    dense_fits: bool,
) -> ResolvedDense {
    match requested {
        DensePlacement::Device => ResolvedDense::Device,
        DensePlacement::Cpu => ResolvedDense::Cpu,
        DensePlacement::Auto => {
            if is_cpu_device || !dense_fits {
                return ResolvedDense::Cpu;
            }
            if bench.best_speedup() >= MIN_DEVICE_SPEEDUP {
                ResolvedDense::Device
            } else {
                ResolvedDense::Cpu
            }
        }
    }
}

/// The same decision without a measurement, for a startup that skips the
/// probe (`JOSHUA_SKIP_PLACEMENT_BENCH`).  `Auto` keeps its historical
/// on-device default, but the feasibility gate still applies: a dense set
/// that does not fit the device can only fail the load (#176).  An explicit
/// request is honoured as-is, so `--dense-placement device` still gets the
/// error that explains why the model does not fit.
pub fn resolve_dense_without_probe(
    requested: DensePlacement,
    is_cpu_device: bool,
    dense_fits: bool,
) -> ResolvedDense {
    match crate::placement::resolve_dense_placement(requested, is_cpu_device) {
        ResolvedDense::Device if requested == DensePlacement::Auto && !dense_fits => {
            ResolvedDense::Cpu
        }
        other => other,
    }
}

/// The minimum device-vs-CPU GEMM speedup for `Auto` to keep the dense set on
/// the accelerator.  Below this the bus + driver overhead of offloading is not
/// worth it and CPU-BLAS is the safer choice.  (1.5x leaves headroom for the
/// copy cost on each layer; a real GPU scores far above this, a weak iGPU far
/// below.)
pub const MIN_DEVICE_SPEEDUP: f64 = 1.5;

/// Whether to run the probe at startup.  `skip` (the engine option
/// `--skip-placement-bench` sets) decides when it is set, `false` included;
/// left unset, `JOSHUA_SKIP_PLACEMENT_BENCH=1` skips it, as it always has,
/// for fast startup.  `Auto` then falls back to the historical default
/// (dense on the device) without measuring.
pub fn probe_enabled(skip: Option<bool>) -> bool {
    match skip {
        Some(skip) => !skip,
        None => !matches!(
            std::env::var("JOSHUA_SKIP_PLACEMENT_BENCH"),
            Ok(s) if !s.is_empty() && s != "0"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_set_skip_value_wins_over_the_environment() {
        // Whatever JOSHUA_SKIP_PLACEMENT_BENCH holds, a resolved setting
        // decides.
        assert!(probe_enabled(Some(false)));
        assert!(!probe_enabled(Some(true)));
    }

    #[test]
    fn full_model_profile_rejects_unmeasured_shapes_and_formats() {
        use crate::gguf_ext::{GgufHeader, RawTensorInfo};
        use candle_core::quantized::gguf_file::Value;
        let mut raw = GgufHeader {
            version: 3,
            metadata: Default::default(),
            tensors: Default::default(),
            tensor_data_offset: 0,
        };
        raw.metadata
            .insert("general.architecture".into(), Value::String("qwen3".into()));
        raw.metadata
            .insert("general.file_type".into(), Value::U32(15));
        for (key, value) in [
            ("block_count", 36),
            ("context_length", 40960),
            ("embedding_length", 4096),
            ("feed_forward_length", 12288),
            ("attention.head_count", 32),
            ("attention.head_count_kv", 8),
            ("attention.key_length", 128),
            ("attention.value_length", 128),
        ] {
            raw.metadata
                .insert(format!("qwen3.{key}"), Value::U32(value));
        }
        raw.metadata
            .insert("qwen3.rope.freq_base".into(), Value::F32(1_000_000.));
        raw.metadata.insert(
            "qwen3.attention.layer_norm_rms_epsilon".into(),
            Value::F32(1e-6),
        );
        for (name, dtype) in [("token_embd.weight", 12), ("output.weight", 14)] {
            raw.tensors.insert(
                name.into(),
                RawTensorInfo {
                    dtype,
                    dims: vec![151936, 4096],
                    offset: 0,
                },
            );
        }
        assert!(validated_b50_qwen_shape(&raw, 254, 32));
        for (ctx, chunk) in [(255, 32), (254, 33), (0, 32), (254, 0)] {
            assert!(!validated_b50_qwen_shape(&raw, ctx, chunk));
        }
        for (key, value) in [
            ("general.architecture", Value::String("deepseek41".into())),
            ("general.file_type", Value::U32(14)),
            ("qwen3.embedding_length", Value::U32(5120)),
            ("qwen3.rope.scaling.type", Value::String("yarn".into())),
        ] {
            let mut changed = raw.clone();
            changed.metadata.insert(key.into(), value);
            assert!(!validated_b50_qwen_shape(&changed, 254, 32), "{key}");
        }
        raw.tensors.get_mut("output.weight").unwrap().dtype = 8;
        assert!(!validated_b50_qwen_shape(&raw, 254, 32));
    }

    fn bench(dev_dec: f64, dev_pre: f64, cpu_dec: f64, cpu_pre: f64) -> DenseBench {
        DenseBench {
            dev_decode_gflops: dev_dec,
            dev_prefill_gflops: dev_pre,
            cpu_decode_gflops: cpu_dec,
            cpu_prefill_gflops: cpu_pre,
        }
    }

    #[test]
    fn probe_weight_is_a_full_aligned_q4k_matrix() {
        let (buf, range) = probe_weight_bytes().expect("probe weight");
        assert_eq!(range.start % 2, 0, "Q4_K blocks need f16 alignment");
        assert_eq!(
            range.len(),
            BENCH_H * BENCH_H / 256 * GgmlDType::Q4K.type_size()
        );
        // The CPU storage accepts it (it asserts the alignment) and every
        // copy is a separate allocation, so the decode probe really streams
        // `BENCH_DECODE_MATS` matrices' worth of weight.
        let ws = probe_matmuls(&Device::Cpu, &buf[range], 2).expect("cpu matmuls");
        assert_eq!(ws.len(), 2);
    }

    /// Wall-clock allowance this test gives the CPU probe.
    ///
    /// The probe's *work* is fixed — `BENCH_DEADLINE` on the 16-core reference
    /// host, i.e. ~128 core-seconds of debug-build Q4_K GEMV/GEMM — but the
    /// wall-clock time it takes is not: it is that work divided by the share of
    /// the machine this process actually gets. A flat `BENCH_DEADLINE` bound
    /// assumes an idle 16-core host, and fails on a shared runner whenever a
    /// neighbour is busy (measured here on 16 cores: 9.1 s at load 8, and
    /// 61.7 s with 64 competing spinners, ~7x the idle cost), or on a host
    /// with fewer cores to parallelise over. Scale by both, with headroom for
    /// a spike that lands mid-probe and a finite ceiling, so a probe whose work
    /// blew up — or a wedged one — still fails the test.
    fn probe_allowance() -> std::time::Duration {
        probe_allowance_for(host_load(), available_cores())
    }

    /// [`probe_allowance`] with the host readings injected: `load` is
    /// [`host_load`] (`None` where unavailable) and `cores` the CPUs this
    /// process may run on.
    fn probe_allowance_for(load: Option<f64>, cores: usize) -> std::time::Duration {
        /// Cores `BENCH_DEADLINE` is calibrated against.
        const REFERENCE_CORES: f64 = 16.0;
        /// Headroom over the model: the load is sampled once, before the
        /// probe, and a spike that arrives mid-probe must not fail it.
        const HEADROOM: f64 = 3.0;
        /// Floor (2x the startup budget) and ceiling on the scaling; the
        /// ceiling keeps a wedged probe bounded.
        const MIN_FACTOR: f64 = 2.0;
        const MAX_FACTOR: f64 = 32.0;
        let cores = cores.max(1) as f64;
        // Fewer cores than the reference → proportionally less parallelism.
        let parallelism = REFERENCE_CORES / cores;
        // Load above the core count → every thread runs `load / cores` slower,
        // because the scheduler splits each core between more runnable tasks.
        let contention = load.unwrap_or(cores).max(cores) / cores;
        let factor = (HEADROOM * parallelism * contention).clamp(MIN_FACTOR, MAX_FACTOR);
        BENCH_DEADLINE.mul_f64(factor)
    }

    /// How loaded the host is: `/proc/loadavg`'s larger of the 1- and 5-minute
    /// runnable-task averages and its instantaneous `running/total` count
    /// (`None` where the kernel does not publish them, i.e. off Linux). The
    /// 1-minute figure can already have decayed while the jobs that slowed the
    /// probe are still queued, and the runnable count catches a load that only
    /// arrived moments ago, before any average has moved.
    #[cfg(target_os = "linux")]
    fn host_load() -> Option<f64> {
        let text = std::fs::read_to_string("/proc/loadavg").ok()?;
        let mut fields = text.split_whitespace();
        let mut load = fields
            .by_ref()
            .take(2)
            .filter_map(|field| field.parse::<f64>().ok())
            .reduce(f64::max)?;
        if let Some(running) = fields
            .next()
            .and_then(|field| field.split('/').next())
            .and_then(|count| count.parse::<f64>().ok())
        {
            load = load.max(running);
        }
        Some(load)
    }

    #[cfg(not(target_os = "linux"))]
    fn host_load() -> Option<f64> {
        None
    }

    /// CPUs this process may run on (respects cgroup / `taskset` quotas).
    fn available_cores() -> usize {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    }

    #[test]
    fn probe_allowance_scales_with_host_load_and_stays_bounded() {
        // The idle reference host (or one where the load is unreadable) gets
        // headroom over the startup budget, never less than it.
        assert_eq!(probe_allowance_for(None, 16), BENCH_DEADLINE * 3);
        assert_eq!(probe_allowance_for(Some(4.0), 16), BENCH_DEADLINE * 3);
        // A saturated reference host stretches the bound by its oversubscription.
        assert_eq!(probe_allowance_for(Some(96.0), 16), BENCH_DEADLINE * 18);
        // A host with fewer cores parallelises the probe less, so is allowed more.
        assert_eq!(probe_allowance_for(Some(4.0), 4), BENCH_DEADLINE * 12);
        // More cores than the reference is still floored at the budget, not below.
        assert_eq!(probe_allowance_for(Some(8.0), 64), BENCH_DEADLINE * 2);
        // ... and no amount of load removes the ceiling: the probe stays bounded.
        assert_eq!(probe_allowance_for(Some(1e9), 16), BENCH_DEADLINE * 32);
        // A zero core count must not divide by zero.
        assert_eq!(probe_allowance_for(Some(0.5), 0), BENCH_DEADLINE * 32);
    }

    #[test]
    fn cpu_probe_measures_both_shapes_within_the_deadline() {
        let (buf, range) = probe_weight_bytes().expect("probe weight");
        let allowance = probe_allowance();
        let start = std::time::Instant::now();
        // The probe's cooperative bail gets the same scaled bound, so a busy
        // host does not read as an unmeasurable probe below.
        let deadline = start + allowance;
        let dec = measure_gemm(
            &Device::Cpu,
            &buf[range.clone()],
            1,
            BENCH_DECODE_MATS,
            deadline,
        );
        let pre = measure_gemm(
            &Device::Cpu,
            &buf[range],
            BENCH_B,
            BENCH_PREFILL_MATS,
            deadline,
        );
        assert!(dec.is_some_and(|g| g.is_finite() && g > 0.0), "{dec:?}");
        assert!(pre.is_some_and(|g| g.is_finite() && g > 0.0), "{pre:?}");
        let elapsed = start.elapsed();
        assert!(
            elapsed < allowance,
            "CPU probe took {elapsed:?}, past its {allowance:?} allowance (host load {:?}, cores {})",
            host_load(),
            available_cores()
        );
    }

    #[test]
    fn auto_keeps_dense_when_device_is_much_faster() {
        // A8070-class device: ~30x faster decode, ~15x faster prefill.
        let b = bench(1200.0, 900.0, 40.0, 60.0);
        assert_eq!(
            recommend_dense(DensePlacement::Auto, &b, false, true),
            ResolvedDense::Device
        );
    }

    #[test]
    fn auto_moves_dense_to_cpu_on_weak_igpu() {
        // Renoir-class device: far slower than CPU-BLAS.
        let b = bench(5.0, 8.0, 40.0, 120.0);
        assert_eq!(
            recommend_dense(DensePlacement::Auto, &b, false, true),
            ResolvedDense::Cpu
        );
    }

    #[test]
    fn auto_is_cpu_on_cpu_device() {
        let b = bench(0.0, 0.0, 40.0, 120.0);
        assert_eq!(
            recommend_dense(DensePlacement::Auto, &b, true, true),
            ResolvedDense::Cpu
        );
    }

    #[test]
    fn unmeasurable_device_falls_back_to_cpu() {
        let b = bench(0.0, 0.0, 40.0, 120.0);
        assert_eq!(
            recommend_dense(DensePlacement::Auto, &b, false, true),
            ResolvedDense::Cpu
        );
    }

    #[test]
    fn prefill_only_win_does_not_qualify_dense_for_the_device() {
        // The measured Intel Arc Pro B50 profile: prefill is clearly faster
        // than CPU-BLAS, decode is clearly slower. A prefill-only win used to
        // place dense on the GPU and cost decode throughput.
        let b = bench(18.4, 235.4, 40.0, 140.1); // 0.46x decode, 1.68x prefill
        assert!(
            b.prefill_speedup() >= MIN_DEVICE_SPEEDUP,
            "fixture must be a prefill win, else it tests nothing"
        );
        assert!(b.decode_speedup() < MIN_DEVICE_SPEEDUP);
        assert_eq!(
            recommend_dense(DensePlacement::Auto, &b, false, true),
            ResolvedDense::Cpu
        );
    }

    #[test]
    fn decode_win_still_qualifies_dense_for_the_device() {
        // The complementary case: fast at decode clears the bar on its own,
        // even with a prefill ratio below the threshold.
        let b = bench(200.0, 60.0, 40.0, 120.0); // 5.0x decode, 0.5x prefill
        assert_eq!(
            recommend_dense(DensePlacement::Auto, &b, false, true),
            ResolvedDense::Device
        );
    }

    #[test]
    fn explicit_requests_win() {
        let weak = bench(5.0, 8.0, 40.0, 120.0);
        // Operator can still force the device even when Auto would pick CPU.
        assert_eq!(
            recommend_dense(DensePlacement::Device, &weak, false, true),
            ResolvedDense::Device
        );
        let strong = bench(1200.0, 900.0, 40.0, 60.0);
        assert_eq!(
            recommend_dense(DensePlacement::Cpu, &strong, false, true),
            ResolvedDense::Cpu
        );
    }

    #[test]
    fn boundary_is_min_speedup() {
        // Exactly at the threshold keeps dense on the device.
        let b = bench(MIN_DEVICE_SPEEDUP * 40.0, 1.0, 40.0, 120.0);
        assert_eq!(
            recommend_dense(DensePlacement::Auto, &b, false, true),
            ResolvedDense::Device
        );
        // Just under the threshold on every shape moves dense to CPU.
        let b = bench(MIN_DEVICE_SPEEDUP * 40.0 - 1.0, 1.0, 40.0, 120.0);
        assert_eq!(
            recommend_dense(DensePlacement::Auto, &b, false, true),
            ResolvedDense::Cpu
        );
    }

    #[test]
    fn dense_that_does_not_fit_never_goes_on_the_device() {
        // #176: a fast card with too little free memory cannot hold the dense
        // set.  Measuring faster than CPU is irrelevant when the load would be
        // refused, so Auto must fall back instead of picking `Device`.
        let b = bench(1200.0, 900.0, 40.0, 60.0);
        assert_eq!(
            recommend_dense(DensePlacement::Auto, &b, false, false),
            ResolvedDense::Cpu
        );
        // ...and without a probe.
        assert_eq!(
            resolve_dense_without_probe(DensePlacement::Auto, false, false),
            ResolvedDense::Cpu
        );
        // A set that fits keeps the measured answer.
        assert_eq!(
            resolve_dense_without_probe(DensePlacement::Auto, false, true),
            ResolvedDense::Device
        );
    }

    #[test]
    fn explicit_dense_request_ignores_the_fit_gate() {
        // The operator's explicit choice wins so the load fails with the
        // error that states the numbers, rather than silently running on CPU.
        assert_eq!(
            recommend_dense(
                DensePlacement::Device,
                &bench(0.0, 0.0, 40.0, 120.0),
                false,
                false
            ),
            ResolvedDense::Device
        );
        assert_eq!(
            resolve_dense_without_probe(DensePlacement::Device, false, false),
            ResolvedDense::Device
        );
        assert_eq!(
            resolve_dense_without_probe(DensePlacement::Cpu, false, true),
            ResolvedDense::Cpu
        );
    }
}
