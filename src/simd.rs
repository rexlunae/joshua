//! SIMD-accelerated f32 dot kernels (x86_64 AVX-512 and AVX2/FMA, aarch64
//! NEON) with runtime dispatch.
//!
//! llama.cpp reaches ~10x the throughput of joshua's original scalar matmuls
//! on the same CPU; the two levers this module pulls are the same ones
//! llama.cpp's `ggml-cpu` backend uses:
//!
//!   1. **SIMD vectorization** — the inner dot product runs 8 f32 lanes per
//!      instruction on x86_64 (`vfmadd231ps`), or 4 f32 lanes on aarch64
//!      (`fmla`), so one FMA replaces 16 (8) scalar multiply-adds — 16 lanes
//!      with AVX-512 (`zmm` registers, masked loads for tails).  On x86_64
//!      runtime detection via `is_x86_feature_detected!` keeps the crate
//!      portable: the kernels are only called when the CPU actually has the
//!      ISA, and every path has a scalar fallback.  On aarch64 NEON is part
//!      of the base architecture, so the kernels are always eligible.  One
//!      [`SimdLevel`] is picked per process (see [`simd_level`]) and every
//!      dispatcher follows it.
//!   2. **Row-parallelism** — the output rows of a quantized matmul are
//!      independent, so the work is spread across the rayon global pool
//!      (which CachyOS-sized machines get from `available_parallelism`).
//!      Row-splitting is deterministic: each row is computed by exactly one
//!      task with identical per-element operations, so the result is
//!      bit-identical regardless of thread count.
//!
//! # Safety model for parallel writes
//!
//! The kernels write their output through [`DstPtr`], a `&mut [f32]`
//! downgraded to a raw pointer so the rayon closures (which only capture
//! shared references) can write disjoint elements.  Soundness rests on the
//! row-splitting contract: **row `r` of a `(m, k, n)` matmul writes exactly
//! `dst[i*n + r]` for `i in 0..m`** — a set that is disjoint between rows.
//! Each row is handled by a single task, so no element is ever written
//! twice or read-modify-written concurrently.  All callers of [`DstPtr`]
//! must uphold this contract.

use std::marker::PhantomData;
use std::ops::Range;
use std::sync::LazyLock;

use rayon::prelude::*;
use rayon::ThreadPool;

/// Whether the AVX2+FMA kernels should be used on this CPU.
///
/// All AVX2-capable x86_64 CPUs from Haswell onwards also implement FMA, but
/// the two are checked independently so the kernels are only ever reached
/// when both instruction sets are actually present.
pub fn avx2_fma_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Whether this CPU has the AVX-512 subset the 16-lane kernels use: F
/// (the 512-bit f32/i32 core), BW and VL (byte ops and 256-bit forms of
/// them), DQ (256-bit lane inserts), F16C (hardware f16 scale loads), plus
/// AVX2+FMA.  Every AVX-512 CPU since Skylake-SP implements all of these.
pub fn avx512_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::is_x86_feature_detected as has;
        avx2_fma_available()
            && has!("avx512f")
            && has!("avx512bw")
            && has!("avx512vl")
            && has!("avx512dq")
            && has!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Whether this CPU also has AVX-512 VNNI (`vpdpbusd`) on top of the
/// baseline AVX-512 subset required by [`avx512_available`].
pub fn avx512_vnni_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        avx512_available() && std::arch::is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// A SIMD instruction set the kernels are written for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SimdLevel {
    Scalar,
    /// aarch64, 4 f32 lanes.
    Neon,
    /// aarch64 NEON + DotProd (`sdot`), 8-bit integer dot products.
    NeonDotProd,
    /// aarch64 NEON + I8MM (`smmla`), 2×2 8-bit matrix multiply-accumulate.
    NeonI8mm,
    /// aarch64 ARMv9 SME (`fmopa`), streaming outer-product matrix engine.
    Sme,
    /// x86_64 AVX2 + FMA, 8 f32 lanes.
    Avx2,
    /// x86_64 AVX-512 (F/BW/VL/DQ), 16 f32 lanes (exact F32 activations).
    Avx512,
    /// x86_64 AVX-512 + VNNI (`vpdpbusd`), Q8_0 activation dot products for
    /// weight matrices with `k >= 512, n >= 512` (independent of `m`); exact
    /// F32 AVX-512 below that threshold.
    Avx512Vnni,
}

impl SimdLevel {
    /// Whether `self` uses the 512-bit AVX-512 kernel family (`Avx512` or `Avx512Vnni`).
    #[inline]
    pub fn is_avx512(self) -> bool {
        matches!(self, Self::Avx512 | Self::Avx512Vnni)
    }

    /// The widest level this CPU supports.
    pub fn detect() -> Self {
        if avx512_vnni_available() {
            Self::Avx512Vnni
        } else if avx512_available() {
            Self::Avx512
        } else if avx2_fma_available() {
            Self::Avx2
        } else if sme_available() {
            Self::Sme
        } else if neon_i8mm_available() {
            Self::NeonI8mm
        } else if neon_dotprod_available() {
            Self::NeonDotProd
        } else if neon_available() {
            Self::Neon
        } else {
            Self::Scalar
        }
    }

    /// Whether this CPU can run the kernels of `self`.
    pub fn supported(self) -> bool {
        match self {
            Self::Scalar => true,
            Self::Neon => neon_available(),
            Self::NeonDotProd => neon_dotprod_available(),
            Self::NeonI8mm => neon_i8mm_available(),
            Self::Sme => sme_available(),
            Self::Avx2 => avx2_fma_available(),
            Self::Avx512 => avx512_available(),
            Self::Avx512Vnni => avx512_vnni_available(),
        }
    }

    fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "scalar" | "none" => Self::Scalar,
            "neon" => Self::Neon,
            "dotprod" | "neon-dotprod" => Self::NeonDotProd,
            "i8mm" | "neon-i8mm" => Self::NeonI8mm,
            "sme" => Self::Sme,
            "avx2" => Self::Avx2,
            "avx512" | "avx-512" => Self::Avx512,
            "avx512vnni" | "avx512-vnni" | "avx-512-vnni" => Self::Avx512Vnni,
            _ => return None,
        })
    }
}

static LEVEL: LazyLock<SimdLevel> = LazyLock::new(|| {
    let detected = SimdLevel::detect();
    match std::env::var("JOSHUA_SIMD") {
        Ok(v) => match SimdLevel::parse(&v) {
            Some(level) if level.supported() => level,
            Some(level) => {
                tracing::warn!("JOSHUA_SIMD={v}: {level:?} is not supported on this CPU; using {detected:?}");
                detected
            }
            None => {
                tracing::warn!("JOSHUA_SIMD={v} is not one of scalar/neon/dotprod/i8mm/sme/avx2/avx512/avx512vnni; using {detected:?}");
                detected
            }
        },
        Err(_) => detected,
    }
});

/// The SIMD level every kernel dispatcher uses: the widest one this CPU
/// supports, or the one `JOSHUA_SIMD` (`scalar` / `neon` / `dotprod` /
/// `i8mm` / `sme` / `avx2` / `avx512` / `avx512vnni`) names when the CPU
/// supports it — for bisecting a numerical difference or a slowdown to one
/// kernel family. Fixed for the process.
pub fn simd_level() -> SimdLevel {
    *LEVEL
}

/// Whether the NEON kernels should be used on this CPU.
///
/// NEON (AArch64 SIMD) is part of the base ARMv8 architecture, so on aarch64
/// this is always true and no runtime detection is needed.  Kept as a
/// function so the dispatch in `kquant_dot`/`quant_matmul` reads the same on
/// both architectures.
pub fn neon_available() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        true
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// Whether AArch64 `dotprod` + `fp16` (`vdotq_s32`) kernels are supported.
pub fn neon_dotprod_available() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("dotprod")
            && std::arch::is_aarch64_feature_detected!("fp16")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// Whether AArch64 `i8mm` + `dotprod` + `fp16` (`smmla`) kernels are supported.
pub fn neon_i8mm_available() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("i8mm")
            && neon_dotprod_available()
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// Whether ARMv9 `FEAT_SME` (`fmopa` outer-product streaming matrix engine) is supported.
pub fn sme_available() -> bool {
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    {
        // Linux arch/arm64/include/uapi/asm/hwcap.h: HWCAP2_SME = (1 << 23).
        const HWCAP2_SME: libc::c_ulong = 1 << 23;
        // Avoid unstable `stdarch_aarch64_feature_detection` for `"sme"`.
        unsafe { libc::getauxval(libc::AT_HWCAP2) & HWCAP2_SME != 0 }
    }
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        let mut val: libc::c_int = 0;
        let mut size = std::mem::size_of::<libc::c_int>();
        let ret = unsafe {
            libc::sysctlbyname(
                c"hw.optional.arm.FEAT_SME".as_ptr(),
                (&mut val as *mut libc::c_int).cast(),
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        ret == 0 && val != 0
    }
    #[cfg(not(all(target_arch = "aarch64", any(target_os = "linux", target_os = "macos"))))]
    {
        false
    }
}

/// Default thread count for Joshua's matmul pool.
///
/// Prefers explicit `JOSHUA_THREADS` / `RAYON_NUM_THREADS` overrides, then
/// physical core count on SMT hosts (bounded by `available_parallelism()` so
/// cgroup / `taskset` quotas are respected).  Running 1 worker per physical
/// core avoids two SMT siblings competing for the same L1D cache (where the
/// tiled GEMM panel lives), FMA pipes, and DRAM streams.
fn default_pool_threads() -> usize {
    for var in ["JOSHUA_THREADS", "RAYON_NUM_THREADS"] {
        if let Ok(v) = std::env::var(var) {
            if let Ok(n) = v.trim().parse::<usize>() {
                if n >= 1 {
                    return n;
                }
            }
        }
    }
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    #[cfg(target_os = "linux")]
    if let Some(phys) = linux_physical_cores() {
        return phys.min(avail).max(1);
    }
    avail
}

#[cfg(target_os = "linux")]
fn linux_physical_cores() -> Option<usize> {
    use std::collections::HashSet;
    let mut cores: HashSet<(u32, u32)> = HashSet::new();
    let entries = std::fs::read_dir("/sys/devices/system/cpu").ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(s) = name.to_str() else { continue };
        let Some(rest) = s.strip_prefix("cpu") else { continue };
        if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let dir = entry.path();
        if let Ok(online) = std::fs::read_to_string(dir.join("online")) {
            if online.trim() == "0" {
                continue;
            }
        }
        let topo = dir.join("topology");
        let Ok(pkg) = std::fs::read_to_string(topo.join("physical_package_id")) else {
            continue;
        };
        let Ok(core) = std::fs::read_to_string(topo.join("core_id")) else {
            continue;
        };
        if let (Ok(p), Ok(c)) = (pkg.trim().parse::<u32>(), core.trim().parse::<u32>()) {
            cores.insert((p, c));
        }
    }
    (!cores.is_empty()).then_some(cores.len())
}

/// The rayon pool used for row-parallel matmuls.
static POOL: LazyLock<ThreadPool> = LazyLock::new(|| {
    let threads = default_pool_threads();
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("joshua-matmul-{i}"))
        .start_handler(crate::numa::pin_worker)
        .build()
        .expect("failed to build the joshua matmul thread pool")
});

/// Cache-line-aligned per-worker control slot for [`MatmulBarrierPool`].
#[repr(C, align(64))]
struct BarrierSlot {
    go: std::sync::atomic::AtomicUsize,
    done: std::sync::atomic::AtomicUsize,
}

struct BarrierWorkDesc {
    trampoline: unsafe fn(*const (), usize),
    data: *const (),
}

struct BarrierPoolInner {
    slots: Box<[BarrierSlot]>,
    handles: std::sync::OnceLock<Box<[std::thread::Thread]>>,
    work: std::cell::UnsafeCell<BarrierWorkDesc>,
    stop: std::sync::atomic::AtomicBool,
    panic_payload: std::sync::Mutex<Option<Box<dyn std::any::Any + Send>>>,
}

// SAFETY: `work` is written only under `call_lock` before Release stores to
// `slot.go` and read by workers only after matching Acquire loads before
// signalling `slot.done`.
unsafe impl Sync for BarrierPoolInner {}
unsafe impl Send for BarrierPoolInner {}

/// Persistent spin-wait barrier pool for low-latency CPU matmul, attention,
/// and norm dispatches (mirrors `candle_core::utils::BarrierPool` with a
/// longer spin window to avoid futex wakeups between layers in a token).
struct MatmulBarrierPool {
    inner: std::sync::Arc<BarrierPoolInner>,
    n_workers: usize,
    _threads: Vec<std::thread::JoinHandle<()>>,
    call_lock: std::sync::Mutex<usize>,
}

unsafe impl Sync for MatmulBarrierPool {}
unsafe impl Send for MatmulBarrierPool {}

std::thread_local! {
    static IN_BARRIER_POOL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct InBarrierGuard(bool);

impl InBarrierGuard {
    #[inline(always)]
    fn enter() -> Self {
        let prev = IN_BARRIER_POOL.with(|c| c.replace(true));
        Self(prev)
    }
}

impl Drop for InBarrierGuard {
    #[inline(always)]
    fn drop(&mut self) {
        IN_BARRIER_POOL.with(|c| c.set(self.0));
    }
}

unsafe fn barrier_trampoline<F: Fn(usize) + Sync>(data: *const (), tid: usize) {
    (*(data as *const F))(tid);
}

struct BarrierGuard<'a> {
    inner: &'a BarrierPoolInner,
    n_workers: usize,
    gen: usize,
}

impl Drop for BarrierGuard<'_> {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering;
        for slot in &self.inner.slots[..self.n_workers] {
            while slot.done.load(Ordering::Acquire) != self.gen {
                std::hint::spin_loop();
            }
        }
        let payload = self
            .inner
            .panic_payload
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if !std::thread::panicking() {
            if let Some(p) = payload {
                std::panic::resume_unwind(p);
            }
        }
    }
}

impl MatmulBarrierPool {
    fn try_new(n_workers: usize) -> Option<Self> {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::Arc;
        if n_workers == 0 {
            return None;
        }
        let inner = Arc::new(BarrierPoolInner {
            slots: (0..n_workers)
                .map(|_| BarrierSlot {
                    go: AtomicUsize::new(0),
                    done: AtomicUsize::new(0),
                })
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            handles: std::sync::OnceLock::new(),
            work: std::cell::UnsafeCell::new(BarrierWorkDesc {
                trampoline: |_, _| {},
                data: std::ptr::null(),
            }),
            stop: AtomicBool::new(false),
            panic_payload: std::sync::Mutex::new(None),
        });
        let mut threads = Vec::with_capacity(n_workers);
        for tid in 0..n_workers {
            let worker_inner = Arc::clone(&inner);
            let spawned = std::thread::Builder::new()
                .name(format!("joshua-bp-{tid}"))
                .spawn(move || {
                    crate::numa::pin_worker(tid);
                    let slot = &worker_inner.slots[tid];
                    let mut gen = 0usize;
                    const SPIN_LIMIT: u32 = 50_000;
                    loop {
                        let mut spins = 0u32;
                        loop {
                            let g = slot.go.load(Ordering::Acquire);
                            if g != gen {
                                gen = g;
                                break;
                            }
                            if worker_inner.stop.load(Ordering::Relaxed) {
                                return;
                            }
                            spins += 1;
                            if spins < SPIN_LIMIT {
                                std::hint::spin_loop();
                            } else {
                                std::thread::park();
                                spins = 0;
                            }
                        }
                        if worker_inner.stop.load(Ordering::Relaxed) {
                            return;
                        }
                        let _in = InBarrierGuard::enter();
                        if let Err(payload) =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                let work = unsafe { &*worker_inner.work.get() };
                                unsafe { (work.trampoline)(work.data, tid) };
                            }))
                        {
                            let mut p = worker_inner
                                .panic_payload
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            if p.is_none() {
                                *p = Some(payload);
                            }
                        }
                        slot.done.store(gen, Ordering::Release);
                    }
                });
            match spawned {
                Ok(jh) => threads.push(jh),
                Err(err) => {
                    tracing::warn!(
                        tid,
                        n_workers,
                        %err,
                        "barrier pool worker spawn failed; falling back to rayon pool"
                    );
                    inner.stop.store(true, Ordering::Release);
                    for jh in &threads {
                        jh.thread().unpark();
                    }
                    for jh in threads {
                        let _ = jh.join();
                    }
                    return None;
                }
            }
        }
        inner
            .handles
            .set(
                threads
                    .iter()
                    .map(|jh| jh.thread().clone())
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            )
            .ok();
        Some(Self {
            inner,
            n_workers,
            _threads: threads,
            call_lock: std::sync::Mutex::new(0),
        })
    }

    #[inline]
    fn try_execute<F: Fn(usize) + Sync>(&self, f: F) -> bool {
        use std::sync::atomic::Ordering;
        if self.n_workers == 0 || IN_BARRIER_POOL.with(|c| c.get()) {
            return false;
        }
        let Ok(mut guard) = self.call_lock.try_lock() else {
            return false;
        };
        let new_gen = guard.wrapping_add(1);
        // Generation 0 is the initial state, so skip wrapping back to 0.
        let new_gen = if new_gen == 0 { 1 } else { new_gen };
        *guard = new_gen;
        unsafe {
            let work = &mut *self.inner.work.get();
            work.trampoline = barrier_trampoline::<F>;
            work.data = &f as *const F as *const ();
        }
        let handles = self.inner.handles.get().expect("handles initialized");
        for (i, slot) in self.inner.slots.iter().enumerate() {
            slot.go.store(new_gen, Ordering::Release);
            handles[i].unpark();
        }
        let _guard = BarrierGuard {
            inner: &self.inner,
            n_workers: self.n_workers,
            gen: new_gen,
        };
        let _in = InBarrierGuard::enter();
        f(self.n_workers);
        true
    }
}

static BARRIER_POOL: LazyLock<Option<MatmulBarrierPool>> =
    LazyLock::new(|| MatmulBarrierPool::try_new(default_pool_threads().saturating_sub(1)));

/// Execute `f(idx)` for every `idx in 0..count` across the low-latency
/// spin-wait [`BARRIER_POOL`] with zero heap allocation, dynamically stealing
/// indices via an `AtomicUsize` cursor.
///
/// Falls back cleanly without blocking or oversubscribing:
/// - Inside a barrier-pool worker (`IN_BARRIER_POOL`): runs serially.
/// - Inside a Rayon worker (`in_matmul_pool`), if barrier workers could not
///   spawn, or when another thread holds `BARRIER_POOL`: dispatches on `POOL`.
pub(crate) fn dispatch_indexed(count: usize, f: impl Fn(usize) + Send + Sync) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    if count == 0 {
        return;
    }
    if count == 1 || IN_BARRIER_POOL.with(|c| c.get()) {
        for idx in 0..count {
            f(idx);
        }
        return;
    }
    let pool_threads = pool_threads();
    if pool_threads <= 1 {
        for idx in 0..count {
            f(idx);
        }
        return;
    }
    // Avoid hijacking the barrier pool from inside a Rayon `in_matmul_pool`
    // fan-out (e.g. concurrent MoE experts).
    if rayon::current_thread_index().is_some() {
        POOL.install(|| {
            (0..count).into_par_iter().for_each(&f);
        });
        return;
    }
    let next = AtomicUsize::new(0);
    let work = |_tid: usize| loop {
        let idx = next.fetch_add(1, Ordering::Relaxed);
        if idx >= count {
            break;
        }
        f(idx);
    };
    let ran = BARRIER_POOL
        .as_ref()
        .is_some_and(|bp| bp.try_execute(work));
    if !ran {
        POOL.install(|| {
            (0..count).into_par_iter().for_each(&f);
        });
    }
}

/// Route candle's worker-pool thread starts through [`crate::numa::pin_worker`]
/// so `JOSHUA_NUMA=distribute` pins those workers too.  Call before the first
/// tensor op; a no-op unless that mode is active.
pub fn register_worker_start_hook() {
    if crate::numa::mode() == crate::numa::NumaMode::Distribute {
        candle_core::utils::set_worker_start_hook(crate::numa::pin_worker);
    }
}

/// Number of worker threads in Joshua's row-parallel matmul pool.
pub fn pool_threads() -> usize {
    POOL.current_num_threads()
}

/// Let independent projections share the same workers as their row kernels.
pub(crate) fn in_matmul_pool<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    POOL.install(f)
}

/// Run `f(row)` for every row in `0..n`, in parallel across the global pool
/// when there is enough work to amortize the dispatch cost.
pub fn for_each_row(n: usize, f: impl Fn(usize) + Send + Sync) {
    let threads = pool_threads();
    if is_serial(threads, n) {
        for row in 0..n {
            f(row);
        }
        return;
    }
    dispatch_indexed(chunk_count(n, threads), |c| {
        for row in chunk_rows(n, threads, c) {
            f(row);
        }
    });
}

/// Run `f(rows)` for each contiguous run of row indices covering `0..n`.
///
/// Chunked variant for workers that want to allocate one scratch buffer per
/// task (e.g. a dequantized weight row) instead of per output row.
///
/// `rows` is the half-open [`Range`] of row indices owned by this task:
/// visiting it visits those rows exactly once in ascending order, and the
/// ranges handed to `f` over one call are disjoint and cover `0..n` exactly.
/// A range (rather than a `&[usize]`) keeps the chunking allocation-free —
/// rayon materialises a `Vec` per chunk for `chunks()`, once per call on
/// every quantized matmul — while still costing one `f` call (hence one
/// scratch buffer) per chunk.
pub fn for_each_row_chunks(n: usize, f: impl Fn(Range<usize>) + Send + Sync) {
    let threads = pool_threads();
    if is_serial(threads, n) {
        f(0..n);
        return;
    }
    dispatch_indexed(chunk_count(n, threads), |c| {
        f(chunk_rows(n, threads, c));
    });
}

/// Same as [`for_each_row`] but with an explicit thread count — used by the
/// determinism tests to prove the parallel path is bit-identical to serial.
#[cfg(test)]
pub fn for_each_row_with_threads(threads: usize, n: usize, f: impl Fn(usize) + Send + Sync) {
    for_each_row_chunks_with_threads(threads, n, |rows| {
        for row in rows {
            f(row);
        }
    });
}

/// Same as [`for_each_row_chunks`] but with an explicit thread count — used by
/// the chunking tests to pin down the split for a given `threads`.
#[cfg(test)]
pub fn for_each_row_chunks_with_threads(
    threads: usize,
    n: usize,
    f: impl Fn(Range<usize>) + Send + Sync,
) {
    if is_serial(threads, n) {
        // Same serial fast path `run_chunks` takes, without building a pool.
        f(0..n);
        return;
    }
    let pool = test_pool(threads);
    run_chunks(&pool, threads, n, f);
}

/// A throwaway pool for the explicit-thread-count test hooks.
#[cfg(test)]
fn test_pool(threads: usize) -> ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("test thread pool")
}

/// Visit `f(rows)` over contiguous chunks of `0..n`, in parallel on `pool`.
///
/// Chunk size, chunk count and the number of `f` calls are all deterministic
/// functions of `(n, threads)` — see [`chunk_size`] / [`chunk_rows`] — so the
/// split is reproducible and each task still gets exactly one scratch buffer.
/// The parallel fast path iterates the chunk *indices* and derives each row
/// range from its index, which is the whole point of threading a [`Range`]
/// through: the obvious `chunks(chunk)` iterator materialises a `Vec<usize>`
/// per chunk, and this runs on every quantized matmul.  (A `with_min_len`
/// split over individual rows would allocate nothing either, but would hand
/// `f` one row at a time and turn its per-task scratch back into a per-row
/// allocation.)
#[cfg(test)]
fn run_chunks(
    pool: &ThreadPool,
    threads: usize,
    n: usize,
    f: impl Fn(Range<usize>) + Send + Sync,
) {
    if is_serial(threads, n) {
        f(0..n);
        return;
    }
    pool.install(|| {
        (0..chunk_count(n, threads)).into_par_iter().for_each(|c| {
            f(chunk_rows(n, threads, c));
        });
    });
}

/// Below this row count the split is not worth the rayon dispatch, so the work
/// runs on the calling thread in a single `f(0..n)` call.
fn is_serial(threads: usize, n: usize) -> bool {
    threads <= 1 || n < 8
}

/// Rows per chunk for `n` rows across `threads` workers: up to ~4 chunks per
/// thread keeps the pool busy while bounding the per-task dispatch overhead
/// for small `n`.
fn chunk_size(n: usize, threads: usize) -> usize {
    (n / (threads * 4)).max(1)
}

/// How many chunks `n` rows split into — i.e. how many times `run_chunks`
/// calls `f`, and hence how many scratch buffers the chunked caller allocates.
fn chunk_count(n: usize, threads: usize) -> usize {
    n.div_ceil(chunk_size(n, threads))
}

/// The half-open row range owned by chunk `c`; chunks are contiguous, in
/// ascending order, and chunk `chunk_count - 1` is the (possibly short) tail.
fn chunk_rows(n: usize, threads: usize, c: usize) -> Range<usize> {
    let chunk = chunk_size(n, threads);
    let start = (c * chunk).min(n);
    start..start.saturating_add(chunk).min(n)
}

/// A `&mut [f32]` downgraded to a raw pointer so parallel row workers can
/// write disjoint elements through shared references.
///
/// See the module-level safety model: callers must write only the elements
/// owned by the row they were assigned, and no element may be written by two
/// workers.
pub struct DstPtr<'a> {
    ptr: *mut f32,
    _marker: PhantomData<&'a mut [f32]>,
}

// SAFETY: `DstPtr` is only ever used to write disjoint elements (the
// row-splitting contract above), never to alias a `&mut [f32]` that is
// concurrently accessed through its original reference, and the lifetime
// guard prevents outliving the buffer it points into.
unsafe impl Send for DstPtr<'_> {}
unsafe impl Sync for DstPtr<'_> {}

impl<'a> DstPtr<'a> {
    pub fn new(dst: &'a mut [f32]) -> Self {
        Self {
            ptr: dst.as_mut_ptr(),
            _marker: PhantomData,
        }
    }

    /// Write `val` at `dst[idx]`.
    ///
    /// # Safety
    /// `idx` must be in bounds, and no other worker may be writing `idx`
    /// concurrently (the row-splitting contract).
    #[inline(always)]
    pub unsafe fn write(&self, idx: usize, val: f32) {
        *self.ptr.add(idx) = val;
    }

    /// Raw pointer to `dst[offset]`.
    ///
    /// # Safety
    /// Same disjoint-column contract as [`DstPtr::write`].
    #[inline(always)]
    pub(crate) unsafe fn ptr_at(&self, offset: usize) -> *mut f32 {
        self.ptr.add(offset)
    }

    /// Rebase writes onto an activation tile's first output row.
    ///
    /// # Safety
    /// `offset` and every subsequent write must stay within the original
    /// destination. The caller must preserve the disjoint-worker contract.
    #[inline(always)]
    pub(crate) unsafe fn offset(&self, offset: usize) -> Self {
        Self { ptr: self.ptr.add(offset), _marker: PhantomData }
    }

    /// The `len` elements from `dst[start]` as a slice, for a worker that
    /// owns that whole run.
    ///
    /// # Safety
    /// The run must lie within the original destination, and no other
    /// worker may touch it while the slice lives (the row-splitting
    /// contract).
    #[inline(always)]
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn slice_mut(&self, start: usize, len: usize) -> &mut [f32] {
        std::slice::from_raw_parts_mut(self.ptr.add(start), len)
    }

    /// Accumulate: `dst[idx] += val` (read-modify-write).
    ///
    /// # Safety
    /// Same as [`DstPtr::write`], plus: the element must already have been
    /// initialized (e.g. the buffer was zero-filled) and must not be touched
    /// by any other worker.
    #[inline(always)]
    pub unsafe fn add(&self, idx: usize, val: f32) {
        *self.ptr.add(idx) += val;
    }
}

/// Horizontal sum of an 8-lane f32 vector (x86_64).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn hsum256(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ps(s, _mm_shuffle_ps(s, s, 1));
    _mm_cvtss_f32(s)
}

/// Convert an IEEE-754 little-endian f16 byte pair to f32 via hardware F16C
/// (`vcvtph2ps`).  Bit-identical to `half::f16::from_le_bytes(b).to_f32()`,
/// without per-call runtime CPUID checks or software fallback code in hot loops.
///
/// # Safety
/// The CPU must support `f16c` (checked by [`avx512_available`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
#[inline]
pub(crate) unsafe fn f16_to_f32_f16c(bytes: [u8; 2]) -> f32 {
    use std::arch::x86_64::*;
    let bits = u16::from_le_bytes(bytes) as i32;
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)))
}

/// Horizontal sum of a 16-lane f32 vector (x86_64 AVX-512).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
pub(crate) unsafe fn hsum512(v: std::arch::x86_64::__m512) -> f32 {
    std::arch::x86_64::_mm512_reduce_add_ps(v)
}

/// Activation rows per AVX-512 m-tile.
#[cfg(target_arch = "x86_64")]
pub(crate) const MTILE_AVX512: usize = 8;

/// Accumulate the dequantized weight vectors `w` (16 lanes each, covering
/// `w.len() * 16` consecutive columns from `col`) into each live row of the
/// m-tile.
///
/// # Safety
/// AVX-512 must be available; `lhs` must hold `col + 16 * w.len()` columns
/// for every row `m0..m0+mcnt`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c")]
#[inline]
pub(crate) unsafe fn fma_tile_avx512<const M: usize>(
    acc: &mut [std::arch::x86_64::__m512; M],
    lhs: &[f32],
    k: usize,
    m0: usize,
    mcnt: usize,
    col: usize,
    w: &[std::arch::x86_64::__m512],
) {
    use std::arch::x86_64::*;
    for (i, a) in acc.iter_mut().enumerate().take(mcnt) {
        let p = lhs.as_ptr().add((m0 + i) * k + col);
        for (j, wj) in w.iter().enumerate() {
            *a = _mm512_fmadd_ps(_mm512_loadu_ps(p.add(16 * j)), *wj, *a);
        }
    }
}

/// `a · b` over the common length, with the widest SIMD kernel
/// [`simd_level`] allows (FMA accumulation in lanes, then a horizontal sum).
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    dot_fn()(a, b)
}

/// [`dot`]'s kernel for this process, resolved once so hot loops can hoist
/// the dispatch out of their inner iterations.
pub fn dot_fn() -> fn(&[f32], &[f32]) -> f32 {
    match simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 | SimdLevel::Avx512Vnni => |a, b| {
            let n = a.len().min(b.len());
            // SAFETY: `simd_level` only reports levels this CPU supports.
            unsafe { dot_avx512(&a[..n], &b[..n]) }
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => |a, b| {
            let n = a.len().min(b.len());
            // SAFETY: as above.
            unsafe { dot_avx2(&a[..n], &b[..n]) }
        },
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon | SimdLevel::NeonDotProd | SimdLevel::NeonI8mm | SimdLevel::Sme => |a, b| {
            let n = a.len().min(b.len());
            // SAFETY: NEON is baseline on aarch64.
            unsafe { dot_neon(&a[..n], &b[..n]) }
        },
        _ => |a, b| a.iter().zip(b).map(|(x, y)| x * y).sum(),
    }
}

/// # Safety
/// The CPU must support AVX-512 (see [`avx512_available`]); `a.len() == b.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_avx512(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let mut acc = _mm512_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a.as_ptr().add(i)), _mm512_loadu_ps(b.as_ptr().add(i)), acc);
        i += 16;
    }
    if i < n {
        // Masked tail: the unused lanes load as zero.
        let mask: __mmask16 = (1u32 << (n - i)) as u16 - 1;
        let x = _mm512_maskz_loadu_ps(mask, a.as_ptr().add(i));
        let y = _mm512_maskz_loadu_ps(mask, b.as_ptr().add(i));
        acc = _mm512_fmadd_ps(x, y, acc);
    }
    _mm512_reduce_add_ps(acc)
}

/// # Safety
/// The CPU must support AVX2+FMA; `a.len() == b.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i)), _mm256_loadu_ps(b.as_ptr().add(i)), acc);
        i += 8;
    }
    let mut s = hsum256(acc);
    for j in i..n {
        s = a[j].mul_add(b[j], s);
    }
    s
}

/// # Safety
/// `a.len() == b.len()` (NEON is baseline on aarch64).
#[cfg(target_arch = "aarch64")]
unsafe fn dot_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = a.len();
    let mut acc = vdupq_n_f32(0.0);
    let mut i = 0;
    while i + 4 <= n {
        acc = vfmaq_f32(acc, vld1q_f32(a.as_ptr().add(i)), vld1q_f32(b.as_ptr().add(i)));
        i += 4;
    }
    let mut s = hsum128(acc);
    for j in i..n {
        s = a[j].mul_add(b[j], s);
    }
    s
}

/// Horizontal sum of a 4-lane f32 vector (aarch64 NEON).
///
/// `vaddvq_f32` is a single A64 instruction (ADDV), so this needs no
/// shuffle chain like the AVX2 version.
#[cfg(target_arch = "aarch64")]
pub(crate) unsafe fn hsum128(v: std::arch::aarch64::float32x4_t) -> f32 {
    std::arch::aarch64::vaddvq_f32(v)
}

// ─── Shared L1-tiled F32 GEMM microkernels (prefill) ──────────────────────
//
// For prefill batches (`m >= 16`, `n >= 32`), re-dequantizing each weight
// block for every small M-tile wastes most cycles on dequantization and hits
// 4 KiB L1D set-conflict aliasing on power-of-two/multiple-of-1024 hidden
// dims.  Instead, each worker dequantizes one compact `[NR, K_PANEL]` tile
// (`NR = 32` on AVX-512, `16` on AVX2/NEON; `K_PANEL <= 256`, <= 32 KiB
// total) into a stack buffer once, transposes it into `[K_PANEL, NR]`
// column-panel order, and runs a pure F32 outer-product FMA microkernel over
// all `m` activation rows.
//
// * Zero persistent memory (stack scratch only, bounded at <= 64 KiB/thread).
// * Exact F32 activations (no activation quantization).
// * Each column panel `n0..n0+nr` is independent and deterministic, so
//   parallel and serial execution agree bit for bit.

/// Minimum activation rows (`m`) where the tiled outer-product GEMM engages.
/// Below this (decode, speculative verify, tiny MoE batches), the fused
/// inner-dot kernels avoid transpose overhead and preserve decode parity.
pub(crate) const TILED_GEMM_MIN_M: usize = 16;

/// Minimum output columns (`n`) where the tiled outer-product GEMM engages.
pub(crate) const TILED_GEMM_MIN_N: usize = 32;

/// Maximum K columns per L1-resident weight panel.
pub(crate) const TILED_GEMM_K_PANEL: usize = 256;

/// Visit `f(n0, nr)` over contiguous output-column panels of width `nr_max`
/// covering `0..n` (the last panel may have `nr < nr_max`).  Each panel is
/// processed independently so parallel and serial runs are bit-identical.
pub(crate) fn for_each_panel(
    n: usize,
    nr_max: usize,
    parallel: bool,
    f: impl Fn(usize, usize) + Send + Sync,
) {
    let n_panels = n.div_ceil(nr_max);
    let run_panel = |p: usize| {
        let n0 = p * nr_max;
        let nr = (n - n0).min(nr_max);
        f(n0, nr);
    };
    if !parallel || n_panels <= 1 || pool_threads() <= 1 {
        for p in 0..n_panels {
            run_panel(p);
        }
        return;
    }
    dispatch_indexed(n_panels, run_panel);
}

/// Transpose `nr` rows of length `k_len` (`src[r][k]`, row stride `TILED_GEMM_K_PANEL`)
/// into `panel[k * NR + r]` (zero-filling unused lanes `nr..NR`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transpose_to_panel_avx2<const NR: usize>(
    src: &[[f32; TILED_GEMM_K_PANEL]; NR],
    nr: usize,
    k_len: usize,
    panel: &mut [f32],
) {
    use std::arch::x86_64::*;
    let full_r = nr & !7;
    let full_k = k_len & !7;
    let mut r = 0;
    while r < full_r {
        let mut kk = 0;
        while kk < full_k {
            let r0 = _mm256_loadu_ps(src[r].as_ptr().add(kk));
            let r1 = _mm256_loadu_ps(src[r + 1].as_ptr().add(kk));
            let r2 = _mm256_loadu_ps(src[r + 2].as_ptr().add(kk));
            let r3 = _mm256_loadu_ps(src[r + 3].as_ptr().add(kk));
            let r4 = _mm256_loadu_ps(src[r + 4].as_ptr().add(kk));
            let r5 = _mm256_loadu_ps(src[r + 5].as_ptr().add(kk));
            let r6 = _mm256_loadu_ps(src[r + 6].as_ptr().add(kk));
            let r7 = _mm256_loadu_ps(src[r + 7].as_ptr().add(kk));

            let t0 = _mm256_unpacklo_ps(r0, r1);
            let t1 = _mm256_unpackhi_ps(r0, r1);
            let t2 = _mm256_unpacklo_ps(r2, r3);
            let t3 = _mm256_unpackhi_ps(r2, r3);
            let t4 = _mm256_unpacklo_ps(r4, r5);
            let t5 = _mm256_unpackhi_ps(r4, r5);
            let t6 = _mm256_unpacklo_ps(r6, r7);
            let t7 = _mm256_unpackhi_ps(r6, r7);

            let s0 = _mm256_shuffle_ps(t0, t2, 0x44);
            let s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
            let s2 = _mm256_shuffle_ps(t1, t3, 0x44);
            let s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
            let s4 = _mm256_shuffle_ps(t4, t6, 0x44);
            let s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
            let s6 = _mm256_shuffle_ps(t5, t7, 0x44);
            let s7 = _mm256_shuffle_ps(t5, t7, 0xEE);

            let p = panel.as_mut_ptr().add(kk * NR + r);
            _mm256_storeu_ps(p, _mm256_permute2f128_ps(s0, s4, 0x20));
            _mm256_storeu_ps(p.add(NR), _mm256_permute2f128_ps(s1, s5, 0x20));
            _mm256_storeu_ps(p.add(2 * NR), _mm256_permute2f128_ps(s2, s6, 0x20));
            _mm256_storeu_ps(p.add(3 * NR), _mm256_permute2f128_ps(s3, s7, 0x20));
            _mm256_storeu_ps(p.add(4 * NR), _mm256_permute2f128_ps(s0, s4, 0x31));
            _mm256_storeu_ps(p.add(5 * NR), _mm256_permute2f128_ps(s1, s5, 0x31));
            _mm256_storeu_ps(p.add(6 * NR), _mm256_permute2f128_ps(s2, s6, 0x31));
            _mm256_storeu_ps(p.add(7 * NR), _mm256_permute2f128_ps(s3, s7, 0x31));
            kk += 8;
        }
        for k in full_k..k_len {
            for dr in 0..8 {
                *panel.get_unchecked_mut(k * NR + r + dr) = src[r + dr][k];
            }
        }
        r += 8;
    }
    if full_r < nr {
        for k in 0..k_len {
            for rr in full_r..nr {
                *panel.get_unchecked_mut(k * NR + rr) = src[rr][k];
            }
            for rr in nr..NR {
                *panel.get_unchecked_mut(k * NR + rr) = 0.0;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn transpose_to_panel_portable<const NR: usize>(
    src: &[[f32; TILED_GEMM_K_PANEL]; NR],
    nr: usize,
    k_len: usize,
    panel: &mut [f32],
) {
    for k in 0..k_len {
        let base = k * NR;
        for r in 0..nr {
            panel[base + r] = src[r][k];
        }
        for r in nr..NR {
            panel[base + r] = 0.0;
        }
    }
}

/// Pure AVX-512 outer-product F32 microkernel: accumulates `A[m, k_len] * panel[k_len, 32]`
/// into `C[m, n0..n0+nr]` (24 `zmm` accumulators in the `12×32` main loop).
///
/// # Safety
/// Caller must have verified `avx512_available()`, bounds of `lhs_sub`/`panel`,
/// and exclusive ownership of columns `n0..n0+nr` in `dst`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_panel_avx512(
    m: usize,
    k_len: usize,
    lda: usize,
    ldc: usize,
    lhs_sub: *const f32,
    panel: *const f32,
    dst_col: *mut f32,
    nr: usize,
    first: bool,
) {
    use std::arch::x86_64::*;
    if nr == 32 {
        let mut m0 = 0;
        while m0 + 12 <= m {
            let mut c0 = [_mm512_setzero_ps(); 12];
            let mut c1 = [_mm512_setzero_ps(); 12];
            let a_base = lhs_sub.add(m0 * lda);
            let mut bp = panel;
            for kk in 0..k_len {
                let b0 = _mm512_loadu_ps(bp);
                let b1 = _mm512_loadu_ps(bp.add(16));
                bp = bp.add(32);
                for i in 0..12 {
                    let a = _mm512_set1_ps(*a_base.add(i * lda + kk));
                    c0[i] = _mm512_fmadd_ps(a, b0, c0[i]);
                    c1[i] = _mm512_fmadd_ps(a, b1, c1[i]);
                }
            }
            for i in 0..12 {
                let cp = dst_col.add((m0 + i) * ldc);
                if !first {
                    c0[i] = _mm512_add_ps(_mm512_loadu_ps(cp), c0[i]);
                    c1[i] = _mm512_add_ps(_mm512_loadu_ps(cp.add(16)), c1[i]);
                }
                _mm512_storeu_ps(cp, c0[i]);
                _mm512_storeu_ps(cp.add(16), c1[i]);
            }
            m0 += 12;
        }
        while m0 + 4 <= m {
            let mut c0 = [_mm512_setzero_ps(); 4];
            let mut c1 = [_mm512_setzero_ps(); 4];
            let a_base = lhs_sub.add(m0 * lda);
            let mut bp = panel;
            for kk in 0..k_len {
                let b0 = _mm512_loadu_ps(bp);
                let b1 = _mm512_loadu_ps(bp.add(16));
                bp = bp.add(32);
                for i in 0..4 {
                    let a = _mm512_set1_ps(*a_base.add(i * lda + kk));
                    c0[i] = _mm512_fmadd_ps(a, b0, c0[i]);
                    c1[i] = _mm512_fmadd_ps(a, b1, c1[i]);
                }
            }
            for i in 0..4 {
                let cp = dst_col.add((m0 + i) * ldc);
                if !first {
                    c0[i] = _mm512_add_ps(_mm512_loadu_ps(cp), c0[i]);
                    c1[i] = _mm512_add_ps(_mm512_loadu_ps(cp.add(16)), c1[i]);
                }
                _mm512_storeu_ps(cp, c0[i]);
                _mm512_storeu_ps(cp.add(16), c1[i]);
            }
            m0 += 4;
        }
        while m0 < m {
            let cp = dst_col.add(m0 * ldc);
            let mut c0 = _mm512_setzero_ps();
            let mut c1 = _mm512_setzero_ps();
            let ap = lhs_sub.add(m0 * lda);
            let mut bp = panel;
            for kk in 0..k_len {
                let a = _mm512_set1_ps(*ap.add(kk));
                c0 = _mm512_fmadd_ps(a, _mm512_loadu_ps(bp), c0);
                c1 = _mm512_fmadd_ps(a, _mm512_loadu_ps(bp.add(16)), c1);
                bp = bp.add(32);
            }
            if !first {
                c0 = _mm512_add_ps(_mm512_loadu_ps(cp), c0);
                c1 = _mm512_add_ps(_mm512_loadu_ps(cp.add(16)), c1);
            }
            _mm512_storeu_ps(cp, c0);
            _mm512_storeu_ps(cp.add(16), c1);
            m0 += 1;
        }
        return;
    }

    // Masked tail panel (`1 <= nr < 32`, at most one panel per matrix).
    let lo_mask: __mmask16 = if nr >= 16 { 0xFFFF } else { ((1u32 << nr) - 1) as u16 };
    let hi_mask: __mmask16 = if nr <= 16 { 0 } else { ((1u32 << (nr - 16)) - 1) as u16 };
    let mut m0 = 0;
    while m0 + 4 <= m {
        let mut c0 = [_mm512_setzero_ps(); 4];
        let mut c1 = [_mm512_setzero_ps(); 4];
        let a_base = lhs_sub.add(m0 * lda);
        let mut bp = panel;
        for kk in 0..k_len {
            let b0 = _mm512_loadu_ps(bp);
            let b1 = _mm512_loadu_ps(bp.add(16));
            bp = bp.add(32);
            for i in 0..4 {
                let a = _mm512_set1_ps(*a_base.add(i * lda + kk));
                c0[i] = _mm512_fmadd_ps(a, b0, c0[i]);
                if hi_mask != 0 {
                    c1[i] = _mm512_fmadd_ps(a, b1, c1[i]);
                }
            }
        }
        for i in 0..4 {
            let cp = dst_col.add((m0 + i) * ldc);
            if !first {
                c0[i] = _mm512_add_ps(_mm512_maskz_loadu_ps(lo_mask, cp), c0[i]);
                if hi_mask != 0 {
                    c1[i] = _mm512_add_ps(_mm512_maskz_loadu_ps(hi_mask, cp.add(16)), c1[i]);
                }
            }
            _mm512_mask_storeu_ps(cp, lo_mask, c0[i]);
            if hi_mask != 0 {
                _mm512_mask_storeu_ps(cp.add(16), hi_mask, c1[i]);
            }
        }
        m0 += 4;
    }
    while m0 < m {
        let cp = dst_col.add(m0 * ldc);
        let mut c0 = _mm512_setzero_ps();
        let mut c1 = _mm512_setzero_ps();
        let ap = lhs_sub.add(m0 * lda);
        let mut bp = panel;
        for kk in 0..k_len {
            let a = _mm512_set1_ps(*ap.add(kk));
            c0 = _mm512_fmadd_ps(a, _mm512_loadu_ps(bp), c0);
            if hi_mask != 0 {
                c1 = _mm512_fmadd_ps(a, _mm512_loadu_ps(bp.add(16)), c1);
            }
            bp = bp.add(32);
        }
        if !first {
            c0 = _mm512_add_ps(_mm512_maskz_loadu_ps(lo_mask, cp), c0);
            if hi_mask != 0 {
                c1 = _mm512_add_ps(_mm512_maskz_loadu_ps(hi_mask, cp.add(16)), c1);
            }
        }
        _mm512_mask_storeu_ps(cp, lo_mask, c0);
        if hi_mask != 0 {
            _mm512_mask_storeu_ps(cp.add(16), hi_mask, c1);
        }
        m0 += 1;
    }
}

/// Pure AVX2+FMA outer-product F32 microkernel (`6×16` main loop, 12 `ymm` accumulators).
///
/// # Safety
/// Caller must have verified `avx2_fma_available()`, bounds, and disjoint `n0..n0+nr`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_panel_avx2(
    m: usize,
    k_len: usize,
    lda: usize,
    ldc: usize,
    lhs_sub: *const f32,
    panel: *const f32,
    dst_col: *mut f32,
    nr: usize,
    first: bool,
) {
    use std::arch::x86_64::*;
    if nr == 16 {
        let mut m0 = 0;
        while m0 + 6 <= m {
            let mut c0 = [_mm256_setzero_ps(); 6];
            let mut c1 = [_mm256_setzero_ps(); 6];
            let a_base = lhs_sub.add(m0 * lda);
            let mut bp = panel;
            for kk in 0..k_len {
                let b0 = _mm256_loadu_ps(bp);
                let b1 = _mm256_loadu_ps(bp.add(8));
                bp = bp.add(16);
                for i in 0..6 {
                    let a = _mm256_set1_ps(*a_base.add(i * lda + kk));
                    c0[i] = _mm256_fmadd_ps(a, b0, c0[i]);
                    c1[i] = _mm256_fmadd_ps(a, b1, c1[i]);
                }
            }
            for i in 0..6 {
                let cp = dst_col.add((m0 + i) * ldc);
                if !first {
                    c0[i] = _mm256_add_ps(_mm256_loadu_ps(cp), c0[i]);
                    c1[i] = _mm256_add_ps(_mm256_loadu_ps(cp.add(8)), c1[i]);
                }
                _mm256_storeu_ps(cp, c0[i]);
                _mm256_storeu_ps(cp.add(8), c1[i]);
            }
            m0 += 6;
        }
        while m0 + 2 <= m {
            let mut c0 = [_mm256_setzero_ps(); 2];
            let mut c1 = [_mm256_setzero_ps(); 2];
            let a_base = lhs_sub.add(m0 * lda);
            let mut bp = panel;
            for kk in 0..k_len {
                let b0 = _mm256_loadu_ps(bp);
                let b1 = _mm256_loadu_ps(bp.add(8));
                bp = bp.add(16);
                for i in 0..2 {
                    let a = _mm256_set1_ps(*a_base.add(i * lda + kk));
                    c0[i] = _mm256_fmadd_ps(a, b0, c0[i]);
                    c1[i] = _mm256_fmadd_ps(a, b1, c1[i]);
                }
            }
            for i in 0..2 {
                let cp = dst_col.add((m0 + i) * ldc);
                if !first {
                    c0[i] = _mm256_add_ps(_mm256_loadu_ps(cp), c0[i]);
                    c1[i] = _mm256_add_ps(_mm256_loadu_ps(cp.add(8)), c1[i]);
                }
                _mm256_storeu_ps(cp, c0[i]);
                _mm256_storeu_ps(cp.add(8), c1[i]);
            }
            m0 += 2;
        }
        while m0 < m {
            let cp = dst_col.add(m0 * ldc);
            let mut c0 = _mm256_setzero_ps();
            let mut c1 = _mm256_setzero_ps();
            let ap = lhs_sub.add(m0 * lda);
            let mut bp = panel;
            for kk in 0..k_len {
                let a = _mm256_set1_ps(*ap.add(kk));
                c0 = _mm256_fmadd_ps(a, _mm256_loadu_ps(bp), c0);
                c1 = _mm256_fmadd_ps(a, _mm256_loadu_ps(bp.add(8)), c1);
                bp = bp.add(16);
            }
            if !first {
                c0 = _mm256_add_ps(_mm256_loadu_ps(cp), c0);
                c1 = _mm256_add_ps(_mm256_loadu_ps(cp.add(8)), c1);
            }
            _mm256_storeu_ps(cp, c0);
            _mm256_storeu_ps(cp.add(8), c1);
            m0 += 1;
        }
        return;
    }

    let mut tmp = [0f32; 16];
    for m0 in 0..m {
        let cp = dst_col.add(m0 * ldc);
        let mut c0 = _mm256_setzero_ps();
        let mut c1 = _mm256_setzero_ps();
        let ap = lhs_sub.add(m0 * lda);
        let mut bp = panel;
        for kk in 0..k_len {
            let a = _mm256_set1_ps(*ap.add(kk));
            c0 = _mm256_fmadd_ps(a, _mm256_loadu_ps(bp), c0);
            c1 = _mm256_fmadd_ps(a, _mm256_loadu_ps(bp.add(8)), c1);
            bp = bp.add(16);
        }
        _mm256_storeu_ps(tmp.as_mut_ptr(), c0);
        _mm256_storeu_ps(tmp.as_mut_ptr().add(8), c1);
        if first {
            std::ptr::copy_nonoverlapping(tmp.as_ptr(), cp, nr);
        } else {
            for j in 0..nr {
                *cp.add(j) += tmp[j];
            }
        }
    }
}

/// Pure NEON outer-product F32 microkernel (`4×16` main loop, 16 `v` accumulators).
///
/// # Safety
/// Caller must ensure bounds and disjoint `n0..n0+nr`.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_panel_neon(
    m: usize,
    k_len: usize,
    lda: usize,
    ldc: usize,
    lhs_sub: *const f32,
    panel: *const f32,
    dst_col: *mut f32,
    nr: usize,
    first: bool,
) {
    use std::arch::aarch64::*;
    if nr == 16 {
        let mut m0 = 0;
        while m0 + 4 <= m {
            let mut c = [[vdupq_n_f32(0.0); 4]; 4];
            let a_base = lhs_sub.add(m0 * lda);
            let mut bp = panel;
            for kk in 0..k_len {
                let b0 = vld1q_f32(bp);
                let b1 = vld1q_f32(bp.add(4));
                let b2 = vld1q_f32(bp.add(8));
                let b3 = vld1q_f32(bp.add(12));
                bp = bp.add(16);
                for i in 0..4 {
                    let a = vdupq_n_f32(*a_base.add(i * lda + kk));
                    c[i][0] = vfmaq_f32(c[i][0], a, b0);
                    c[i][1] = vfmaq_f32(c[i][1], a, b1);
                    c[i][2] = vfmaq_f32(c[i][2], a, b2);
                    c[i][3] = vfmaq_f32(c[i][3], a, b3);
                }
            }
            for i in 0..4 {
                let cp = dst_col.add((m0 + i) * ldc);
                for j in 0..4 {
                    let v = if first {
                        c[i][j]
                    } else {
                        vaddq_f32(vld1q_f32(cp.add(4 * j)), c[i][j])
                    };
                    vst1q_f32(cp.add(4 * j), v);
                }
            }
            m0 += 4;
        }
        while m0 < m {
            let cp = dst_col.add(m0 * ldc);
            let mut c = [vdupq_n_f32(0.0); 4];
            let ap = lhs_sub.add(m0 * lda);
            let mut bp = panel;
            for kk in 0..k_len {
                let a = vdupq_n_f32(*ap.add(kk));
                c[0] = vfmaq_f32(c[0], a, vld1q_f32(bp));
                c[1] = vfmaq_f32(c[1], a, vld1q_f32(bp.add(4)));
                c[2] = vfmaq_f32(c[2], a, vld1q_f32(bp.add(8)));
                c[3] = vfmaq_f32(c[3], a, vld1q_f32(bp.add(12)));
                bp = bp.add(16);
            }
            for j in 0..4 {
                let v = if first {
                    c[j]
                } else {
                    vaddq_f32(vld1q_f32(cp.add(4 * j)), c[j])
                };
                vst1q_f32(cp.add(4 * j), v);
            }
            m0 += 1;
        }
        return;
    }

    let mut tmp = [0f32; 16];
    for m0 in 0..m {
        let cp = dst_col.add(m0 * ldc);
        let mut c = [vdupq_n_f32(0.0); 4];
        let ap = lhs_sub.add(m0 * lda);
        let mut bp = panel;
        for kk in 0..k_len {
            let a = vdupq_n_f32(*ap.add(kk));
            c[0] = vfmaq_f32(c[0], a, vld1q_f32(bp));
            c[1] = vfmaq_f32(c[1], a, vld1q_f32(bp.add(4)));
            c[2] = vfmaq_f32(c[2], a, vld1q_f32(bp.add(8)));
            c[3] = vfmaq_f32(c[3], a, vld1q_f32(bp.add(12)));
            bp = bp.add(16);
        }
        for j in 0..4 {
            vst1q_f32(tmp.as_mut_ptr().add(4 * j), c[j]);
        }
        if first {
            std::ptr::copy_nonoverlapping(tmp.as_ptr(), cp, nr);
        } else {
            for j in 0..nr {
                *cp.add(j) += tmp[j];
            }
        }
    }
}

/// Shared L1-tiled F32 GEMM driver for any quantized weight format.
///
/// `dequant_row(row, k0, &mut out[..k_len])` decodes columns `k0..k0+k_len`
/// of weight row `row` into `out` (`k_len <= TILED_GEMM_K_PANEL`, aligned to
/// the caller's block size).  Returns `true` if a SIMD tiled GEMM ran.
pub(crate) fn try_tiled_gemm(
    mkn: (usize, usize, usize),
    k_step: usize,
    lhs: &[f32],
    dst: &mut [f32],
    parallel: bool,
    dequant_row: impl Fn(usize, usize, &mut [f32]) + Send + Sync,
) -> bool {
    try_tiled_gemm_for(simd_level(), mkn, k_step, lhs, dst, parallel, dequant_row)
}

/// Same as [`try_tiled_gemm`] for an explicit [`SimdLevel`] (so family-specific
/// dispatchers like `try_matmul_fused_avx2` exercise their own microkernel).
pub(crate) fn try_tiled_gemm_for(
    level: SimdLevel,
    (m, k, n): (usize, usize, usize),
    k_step: usize,
    lhs: &[f32],
    dst: &mut [f32],
    parallel: bool,
    dequant_row: impl Fn(usize, usize, &mut [f32]) + Send + Sync,
) -> bool {
    if m < TILED_GEMM_MIN_M || n < TILED_GEMM_MIN_N || k == 0 || k_step == 0 || k_step > TILED_GEMM_K_PANEL {
        return false;
    }
    let dst_ptr = DstPtr::new(dst);
    match level {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 | SimdLevel::Avx512Vnni => {
            const NR: usize = 32;
            for_each_panel(n, NR, parallel, |n0, nr| {
                let mut tmp = [[0f32; TILED_GEMM_K_PANEL]; NR];
                let mut panel = [0f32; TILED_GEMM_K_PANEL * NR];
                let mut k0 = 0;
                while k0 < k {
                    let k_len = (k - k0).min(k_step);
                    for (r, row_buf) in tmp.iter_mut().enumerate().take(nr) {
                        dequant_row(n0 + r, k0, &mut row_buf[..k_len]);
                    }
                    unsafe {
                        transpose_to_panel_avx2::<NR>(&tmp, nr, k_len, &mut panel);
                        gemm_panel_avx512(
                            m,
                            k_len,
                            k,
                            n,
                            lhs.as_ptr().add(k0),
                            panel.as_ptr(),
                            dst_ptr.ptr_at(n0),
                            nr,
                            k0 == 0,
                        );
                    }
                    k0 += k_len;
                }
            });
            true
        }
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => {
            const NR: usize = 16;
            for_each_panel(n, NR, parallel, |n0, nr| {
                let mut tmp = [[0f32; TILED_GEMM_K_PANEL]; NR];
                let mut panel = [0f32; TILED_GEMM_K_PANEL * NR];
                let mut k0 = 0;
                while k0 < k {
                    let k_len = (k - k0).min(k_step);
                    for (r, row_buf) in tmp.iter_mut().enumerate().take(nr) {
                        dequant_row(n0 + r, k0, &mut row_buf[..k_len]);
                    }
                    unsafe {
                        transpose_to_panel_avx2::<NR>(&tmp, nr, k_len, &mut panel);
                        gemm_panel_avx2(
                            m,
                            k_len,
                            k,
                            n,
                            lhs.as_ptr().add(k0),
                            panel.as_ptr(),
                            dst_ptr.ptr_at(n0),
                            nr,
                            k0 == 0,
                        );
                    }
                    k0 += k_len;
                }
            });
            true
        }
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon | SimdLevel::NeonDotProd | SimdLevel::NeonI8mm | SimdLevel::Sme => {
            const NR: usize = 16;
            for_each_panel(n, NR, parallel, |n0, nr| {
                let mut tmp = [[0f32; TILED_GEMM_K_PANEL]; NR];
                let mut panel = [0f32; TILED_GEMM_K_PANEL * NR];
                let mut k0 = 0;
                while k0 < k {
                    let k_len = (k - k0).min(k_step);
                    for (r, row_buf) in tmp.iter_mut().enumerate().take(nr) {
                        dequant_row(n0 + r, k0, &mut row_buf[..k_len]);
                    }
                    transpose_to_panel_portable::<NR>(&tmp, nr, k_len, &mut panel);
                    unsafe {
                        gemm_panel_neon(
                            m,
                            k_len,
                            k,
                            n,
                            lhs.as_ptr().add(k0),
                            panel.as_ptr(),
                            dst_ptr.ptr_at(n0),
                            nr,
                            k0 == 0,
                        );
                    }
                    k0 += k_len;
                }
            });
            true
        }
        _ => false,
    }
}

/// Run `f(head)` over `0..n`, in parallel on Joshua's matmul pool when
/// `parallel` is true and `n > 1`, avoiding wakeups on Candle's global pool.
pub(crate) fn for_each_head(n: usize, parallel: bool, f: impl Fn(usize) + Send + Sync) {
    if !parallel || n <= 1 || pool_threads() <= 1 {
        for h in 0..n {
            f(h);
        }
        return;
    }
    dispatch_indexed(n, f);
}

/// Return the `axpy` implementation for the active SIMD level so inner loops
/// can hoist the dispatch outside the per-row loop.
pub(crate) fn axpy_fn() -> fn(&mut [f32], f32, &[f32]) {
    match simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 | SimdLevel::Avx512Vnni => |dst, alpha, x| {
            let n = dst.len().min(x.len());
            unsafe { axpy_avx512(&mut dst[..n], alpha, &x[..n]) }
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => |dst, alpha, x| {
            let n = dst.len().min(x.len());
            unsafe { axpy_avx2(&mut dst[..n], alpha, &x[..n]) }
        },
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon | SimdLevel::NeonDotProd | SimdLevel::NeonI8mm | SimdLevel::Sme => |dst, alpha, x| {
            let n = dst.len().min(x.len());
            unsafe { axpy_neon(&mut dst[..n], alpha, &x[..n]) }
        },
        _ => |dst, alpha, x| {
            let n = dst.len().min(x.len());
            for (d, &v) in dst[..n].iter_mut().zip(&x[..n]) {
                *d = alpha.mul_add(v, *d);
            }
        },
    }
}

/// `dst[i] += alpha * x[i]` over the common length, using the widest SIMD
/// FMA kernel [`simd_level`] allows.
#[allow(dead_code)]
pub(crate) fn axpy(dst: &mut [f32], alpha: f32, x: &[f32]) {
    axpy_fn()(dst, alpha, x);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn axpy_avx512(dst: &mut [f32], alpha: f32, x: &[f32]) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let av = _mm512_set1_ps(alpha);
    let mut i = 0;
    while i + 16 <= n {
        let dp = dst.as_mut_ptr().add(i);
        let d = _mm512_loadu_ps(dp);
        let xv = _mm512_loadu_ps(x.as_ptr().add(i));
        _mm512_storeu_ps(dp, _mm512_fmadd_ps(av, xv, d));
        i += 16;
    }
    if i < n {
        let mask: __mmask16 = ((1u32 << (n - i)) - 1) as u16;
        let dp = dst.as_mut_ptr().add(i);
        let d = _mm512_maskz_loadu_ps(mask, dp);
        let xv = _mm512_maskz_loadu_ps(mask, x.as_ptr().add(i));
        _mm512_mask_storeu_ps(dp, mask, _mm512_fmadd_ps(av, xv, d));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_avx2(dst: &mut [f32], alpha: f32, x: &[f32]) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let av = _mm256_set1_ps(alpha);
    let mut i = 0;
    while i + 8 <= n {
        let dp = dst.as_mut_ptr().add(i);
        let d = _mm256_loadu_ps(dp);
        let xv = _mm256_loadu_ps(x.as_ptr().add(i));
        _mm256_storeu_ps(dp, _mm256_fmadd_ps(av, xv, d));
        i += 8;
    }
    for j in i..n {
        dst[j] = alpha.mul_add(x[j], dst[j]);
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn axpy_neon(dst: &mut [f32], alpha: f32, x: &[f32]) {
    use std::arch::aarch64::*;
    let n = dst.len();
    let av = vdupq_n_f32(alpha);
    let mut i = 0;
    while i + 4 <= n {
        let dp = dst.as_mut_ptr().add(i);
        let d = vld1q_f32(dp);
        let xv = vld1q_f32(x.as_ptr().add(i));
        vst1q_f32(dp, vfmaq_f32(d, av, xv));
        i += 4;
    }
    for j in i..n {
        dst[j] = alpha.mul_add(x[j], dst[j]);
    }
}

/// Output columns [`vecmat_f32`] keeps in registers at once.
const VECMAT_COLS: usize = 64;

/// `x[1, k] · mat[k, n]` for one row against a contiguous row-major matrix,
/// bit-identical to the `gemm` crate's single-row path that `Tensor::matmul`
/// takes: every output is `x[0]·mat[0][j]` followed by one fused multiply-add
/// per further `k`, in order. That path runs on one thread and reloads and
/// stores the whole output row for every `k`; this one holds a block of
/// outputs in registers across all of `k` and spreads the blocks over the
/// matmul pool. `None` off x86 and below the AVX2 level: there `gemm` rounds
/// the product and the sum separately (its NEON build included), so fusing
/// them would change bits.
pub(crate) fn vecmat_f32(x: &[f32], mat: &[f32], n: usize) -> Option<Vec<f32>> {
    let k = x.len();
    if k == 0 || n == 0 || mat.len() != k * n {
        return None;
    }
    let level = simd_level();
    if !matches!(level, SimdLevel::Avx2 | SimdLevel::Avx512 | SimdLevel::Avx512Vnni) {
        return None;
    }
    let mut out = vec![0f32; n];
    let dst = DstPtr::new(&mut out);
    let block = |b: usize| {
        let cols = b * VECMAT_COLS..((b + 1) * VECMAT_COLS).min(n);
        // SAFETY: the level was detected on this CPU, `mat` is `k * n`, and
        // each block writes only its own output columns.
        unsafe {
            match level {
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Avx512 | SimdLevel::Avx512Vnni => vecmat_cols_avx512(x, mat, n, cols, &dst),
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Avx2 => vecmat_cols_avx2(x, mat, n, cols, &dst),
                _ => vecmat_cols(x, mat, n, cols, &dst),
            }
        }
    };
    let blocks = n.div_ceil(VECMAT_COLS);
    // Waking the pool costs more than a small product.
    if blocks == 1 || k * n < 1 << 17 || pool_threads() <= 1 {
        (0..blocks).for_each(block);
    } else {
        dispatch_indexed(blocks, block);
    }
    Some(out)
}

/// One block of [`vecmat_f32`]'s output columns.
///
/// # Safety
/// `mat` holds `x.len() * n` elements, `cols` is a non-empty range within
/// `0..n` of at most [`VECMAT_COLS`], and no other caller writes `cols`.
#[inline(always)]
unsafe fn vecmat_cols(x: &[f32], mat: &[f32], n: usize, cols: Range<usize>, dst: &DstPtr) {
    let w = cols.len();
    if w == VECMAT_COLS {
        let row = |i: usize| -> &[f32; VECMAT_COLS] { &*mat.as_ptr().add(i * n + cols.start).cast() };
        let mut acc = *row(0);
        for a in &mut acc {
            *a *= x[0];
        }
        for (i, &xi) in x.iter().enumerate().skip(1) {
            let r = row(i);
            for j in 0..VECMAT_COLS {
                acc[j] = r[j].mul_add(xi, acc[j]);
            }
        }
        for (j, a) in acc.into_iter().enumerate() {
            dst.write(cols.start + j, a);
        }
        return;
    }
    for j in cols {
        let mut a = x[0] * mat[j];
        for (i, &xi) in x.iter().enumerate().skip(1) {
            a = mat[i * n + j].mul_add(xi, a);
        }
        dst.write(j, a);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma")]
unsafe fn vecmat_cols_avx512(x: &[f32], mat: &[f32], n: usize, cols: Range<usize>, dst: &DstPtr) {
    vecmat_cols(x, mat, n, cols, dst)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vecmat_cols_avx2(x: &[f32], mat: &[f32], n: usize, cols: Range<usize>, dst: &DstPtr) {
    vecmat_cols(x, mat, n, cols, dst)
}

/// Fused decay + dot step for Gated DeltaNet: for each `j`,
/// `row[j] *= decay; u[j] += row[j] * ki`.
pub(crate) fn delta_decay_dot(row: &mut [f32], decay: f32, ki: f32, u: &mut [f32]) {
    let n = row.len().min(u.len());
    match simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 | SimdLevel::Avx512Vnni => unsafe { delta_decay_dot_avx512(&mut row[..n], decay, ki, &mut u[..n]) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { delta_decay_dot_avx2(&mut row[..n], decay, ki, &mut u[..n]) },
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon | SimdLevel::NeonDotProd | SimdLevel::NeonI8mm | SimdLevel::Sme => {
            unsafe { delta_decay_dot_neon(&mut row[..n], decay, ki, &mut u[..n]) }
        }
        _ => {
            for j in 0..n {
                row[j] *= decay;
                u[j] += row[j] * ki;
            }
        }
    }
}

/// Fused rank-1 update + output dot for Gated DeltaNet: for each `j`,
/// `row[j] += ki * u[j]; o[j] += row[j] * qi`.
pub(crate) fn delta_rank1_dot(row: &mut [f32], ki: f32, qi: f32, u: &[f32], o: &mut [f32]) {
    let n = row.len().min(u.len()).min(o.len());
    match simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 | SimdLevel::Avx512Vnni => unsafe { delta_rank1_dot_avx512(&mut row[..n], ki, qi, &u[..n], &mut o[..n]) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { delta_rank1_dot_avx2(&mut row[..n], ki, qi, &u[..n], &mut o[..n]) },
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon | SimdLevel::NeonDotProd | SimdLevel::NeonI8mm | SimdLevel::Sme => {
            unsafe { delta_rank1_dot_neon(&mut row[..n], ki, qi, &u[..n], &mut o[..n]) }
        }
        _ => {
            for j in 0..n {
                row[j] += ki * u[j];
                o[j] += row[j] * qi;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn delta_decay_dot_neon(row: &mut [f32], decay: f32, ki: f32, u: &mut [f32]) {
    use std::arch::aarch64::*;
    let n = row.len();
    let dv = vdupq_n_f32(decay);
    let kv = vdupq_n_f32(ki);
    let mut i = 0;
    while i + 4 <= n {
        let rp = row.as_mut_ptr().add(i);
        let up = u.as_mut_ptr().add(i);
        let r = vmulq_f32(vld1q_f32(rp), dv);
        vst1q_f32(rp, r);
        vst1q_f32(up, vfmaq_f32(vld1q_f32(up), r, kv));
        i += 4;
    }
    for j in i..n {
        row[j] *= decay;
        u[j] += row[j] * ki;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn delta_rank1_dot_neon(row: &mut [f32], ki: f32, qi: f32, u: &[f32], o: &mut [f32]) {
    use std::arch::aarch64::*;
    let n = row.len();
    let kv = vdupq_n_f32(ki);
    let qv = vdupq_n_f32(qi);
    let mut i = 0;
    while i + 4 <= n {
        let rp = row.as_mut_ptr().add(i);
        let op = o.as_mut_ptr().add(i);
        let r = vfmaq_f32(vld1q_f32(rp), kv, vld1q_f32(u.as_ptr().add(i)));
        vst1q_f32(rp, r);
        vst1q_f32(op, vfmaq_f32(vld1q_f32(op), r, qv));
        i += 4;
    }
    for j in i..n {
        row[j] += ki * u[j];
        o[j] += row[j] * qi;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn delta_decay_dot_avx512(row: &mut [f32], decay: f32, ki: f32, u: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = row.len();
    let dv = _mm512_set1_ps(decay);
    let kv = _mm512_set1_ps(ki);
    let mut i = 0;
    while i + 16 <= n {
        let rp = row.as_mut_ptr().add(i);
        let up = u.as_mut_ptr().add(i);
        let r = _mm512_mul_ps(_mm512_loadu_ps(rp), dv);
        _mm512_storeu_ps(rp, r);
        _mm512_storeu_ps(up, _mm512_fmadd_ps(r, kv, _mm512_loadu_ps(up)));
        i += 16;
    }
    for j in i..n {
        row[j] *= decay;
        u[j] += row[j] * ki;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn delta_decay_dot_avx2(row: &mut [f32], decay: f32, ki: f32, u: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = row.len();
    let dv = _mm256_set1_ps(decay);
    let kv = _mm256_set1_ps(ki);
    let mut i = 0;
    while i + 8 <= n {
        let rp = row.as_mut_ptr().add(i);
        let up = u.as_mut_ptr().add(i);
        let r = _mm256_mul_ps(_mm256_loadu_ps(rp), dv);
        _mm256_storeu_ps(rp, r);
        _mm256_storeu_ps(up, _mm256_fmadd_ps(r, kv, _mm256_loadu_ps(up)));
        i += 8;
    }
    for j in i..n {
        row[j] *= decay;
        u[j] += row[j] * ki;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn delta_rank1_dot_avx512(row: &mut [f32], ki: f32, qi: f32, u: &[f32], o: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = row.len();
    let kv = _mm512_set1_ps(ki);
    let qv = _mm512_set1_ps(qi);
    let mut i = 0;
    while i + 16 <= n {
        let rp = row.as_mut_ptr().add(i);
        let op = o.as_mut_ptr().add(i);
        let uv = _mm512_loadu_ps(u.as_ptr().add(i));
        let r = _mm512_fmadd_ps(kv, uv, _mm512_loadu_ps(rp));
        _mm512_storeu_ps(rp, r);
        _mm512_storeu_ps(op, _mm512_fmadd_ps(r, qv, _mm512_loadu_ps(op)));
        i += 16;
    }
    for j in i..n {
        row[j] += ki * u[j];
        o[j] += row[j] * qi;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn delta_rank1_dot_avx2(row: &mut [f32], ki: f32, qi: f32, u: &[f32], o: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = row.len();
    let kv = _mm256_set1_ps(ki);
    let qv = _mm256_set1_ps(qi);
    let mut i = 0;
    while i + 8 <= n {
        let rp = row.as_mut_ptr().add(i);
        let op = o.as_mut_ptr().add(i);
        let uv = _mm256_loadu_ps(u.as_ptr().add(i));
        let r = _mm256_fmadd_ps(kv, uv, _mm256_loadu_ps(rp));
        _mm256_storeu_ps(rp, r);
        _mm256_storeu_ps(op, _mm256_fmadd_ps(r, qv, _mm256_loadu_ps(op)));
        i += 8;
    }
    for j in i..n {
        row[j] += ki * u[j];
        o[j] += row[j] * qi;
    }
}

/// Fused `silu(gate) * up` on contiguous f32 slices, written directly into
/// `dst` (must cover `gate.len().min(up.len())` elements; parallelized on
/// `POOL` only for large prefill tensors).
pub(crate) fn fused_swiglu_into(gate: &[f32], up: &[f32], dst: &mut [f32]) {
    let n = gate.len().min(up.len()).min(dst.len());
    let dst = &mut dst[..n];
    if n <= 32768 {
        for i in 0..n {
            let g = gate[i];
            dst[i] = (g / (1.0 + (-g).exp())) * up[i];
        }
        return;
    }
    let threads = pool_threads();
    if threads <= 1 {
        for i in 0..n {
            let g = gate[i];
            dst[i] = (g / (1.0 + (-g).exp())) * up[i];
        }
        return;
    }
    let chunk = (n / (threads * 2)).max(4096);
    let n_chunks = n.div_ceil(chunk);
    let dst_ptr = DstPtr::new(dst);
    dispatch_indexed(n_chunks, |ci| {
        let start = ci * chunk;
        let len = (n - start).min(chunk);
        // SAFETY: chunks are disjoint and cover `0..n`.
        let out = unsafe { dst_ptr.slice_mut(start, len) };
        let g = &gate[start..start + len];
        let u = &up[start..start + len];
        for i in 0..len {
            let v = g[i];
            out[i] = (v / (1.0 + (-v).exp())) * u[i];
        }
    });
}

/// Fused `silu(gate) * up` on contiguous f32 slices, returning a newly
/// allocated `Vec<f32>`.
pub(crate) fn fused_swiglu_f32(gate: &[f32], up: &[f32]) -> Vec<f32> {
    let n = gate.len().min(up.len());
    let mut out = vec![0f32; n];
    fused_swiglu_into(gate, up, &mut out);
    out
}

/// Apply RMSNorm `y[i] = x[i] * inv_rms * w[i]` in place on one row of width `d`,
/// using the exact same SIMD reduction order as [`rms_norm_rows_f32`] so
/// fused single-token decode stays bit-identical to prefill.
#[inline]
pub(crate) fn rms_norm_row_inplace(row: &mut [f32], w: &[f32], eps: f32) {
    let d = row.len().min(w.len());
    if d == 0 {
        return;
    }
    let level = simd_level();
    // SAFETY: `tmp` holds an independent copy so `x` and `dst` never alias.
    const STACK_MAX: usize = 512;
    if d <= STACK_MAX {
        let mut tmp = [0f32; STACK_MAX];
        tmp[..d].copy_from_slice(&row[..d]);
        unsafe { rms_norm_row_dispatch(level, &tmp[..d], &w[..d], eps, &mut row[..d]) };
    } else {
        let tmp = row[..d].to_vec();
        unsafe { rms_norm_row_dispatch(level, &tmp, &w[..d], eps, &mut row[..d]) };
    }
}

/// SIMD RMSNorm over `[rows, d]` contiguous row-major f32 slices, running
/// inline for single-token decode and across [`BARRIER_POOL`] for large prefill.
pub(crate) fn rms_norm_rows_f32(x: &[f32], w: &[f32], eps: f32, rows: usize, d: usize) -> Vec<f32> {
    let n = rows * d;
    debug_assert!(x.len() >= n && w.len() >= d);
    let mut out = vec![0f32; n];
    if rows == 0 || d == 0 {
        return out;
    }
    let level = simd_level();
    let do_row = |r: usize, dst: &mut [f32]| {
        let src = &x[r * d..(r + 1) * d];
        // SAFETY: `level` is supported by this CPU and slices have len `d`.
        unsafe { rms_norm_row_dispatch(level, src, &w[..d], eps, dst) };
    };
    if rows == 1 || n < 65_536 {
        for r in 0..rows {
            do_row(r, &mut out[r * d..(r + 1) * d]);
        }
    } else {
        let dst_ptr = DstPtr::new(&mut out);
        dispatch_indexed(rows, |r| {
            // SAFETY: each row writes a disjoint `d`-element slice.
            let dst = unsafe { dst_ptr.slice_mut(r * d, d) };
            do_row(r, dst);
        });
    }
    out
}

/// Fused `sum = xs + h; norm = rms_norm(sum, w, eps)` over `[rows, d]`
/// contiguous row-major f32 slices (single pass per row for `sum_sq`, avoiding
/// an intermediate allocation and Candle's global Rayon pool wakeup).
pub(crate) fn residual_add_rms_norm_rows_f32(
    xs: &[f32],
    h: &[f32],
    w: &[f32],
    eps: f32,
    rows: usize,
    d: usize,
) -> (Vec<f32>, Vec<f32>) {
    let n = rows * d;
    debug_assert!(xs.len() >= n && h.len() >= n && w.len() >= d);
    let mut sum = vec![0f32; n];
    let mut norm = vec![0f32; n];
    if rows == 0 || d == 0 {
        return (sum, norm);
    }
    let level = simd_level();
    let do_row = |r: usize, sum_dst: &mut [f32], norm_dst: &mut [f32]| {
        let off = r * d;
        unsafe {
            residual_add_rms_norm_row_dispatch(
                level,
                &xs[off..off + d],
                &h[off..off + d],
                &w[..d],
                eps,
                sum_dst,
                norm_dst,
            );
        }
    };
    if rows == 1 || n < 65_536 {
        for r in 0..rows {
            let off = r * d;
            do_row(r, &mut sum[off..off + d], &mut norm[off..off + d]);
        }
    } else {
        let sum_ptr = DstPtr::new(&mut sum);
        let norm_ptr = DstPtr::new(&mut norm);
        dispatch_indexed(rows, |r| {
            // SAFETY: each row writes disjoint `d`-element slices.
            let s = unsafe { sum_ptr.slice_mut(r * d, d) };
            let nm = unsafe { norm_ptr.slice_mut(r * d, d) };
            do_row(r, s, nm);
        });
    }
    (sum, norm)
}

#[inline]
unsafe fn rms_norm_row_dispatch(
    level: SimdLevel,
    x: &[f32],
    w: &[f32],
    eps: f32,
    dst: &mut [f32],
) {
    match level {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 | SimdLevel::Avx512Vnni => rms_norm_row_avx512(x, w, eps, dst),
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => rms_norm_row_avx2(x, w, eps, dst),
        _ => {
            let d = x.len();
            let mut sums = [0f64; 8];
            for chunk in x.chunks(8) {
                for (sum, &v) in sums.iter_mut().zip(chunk) {
                    let v = v as f64;
                    *sum += v * v;
                }
            }
            let inv = (sums.iter().sum::<f64>() / d as f64 + eps as f64)
                .sqrt()
                .recip();
            for i in 0..d {
                dst[i] = (x[i] as f64 * inv * w[i] as f64) as f32;
            }
        }
    }
}

#[inline]
unsafe fn residual_add_rms_norm_row_dispatch(
    level: SimdLevel,
    xs: &[f32],
    h: &[f32],
    w: &[f32],
    eps: f32,
    sum_dst: &mut [f32],
    norm_dst: &mut [f32],
) {
    match level {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 | SimdLevel::Avx512Vnni => residual_add_rms_norm_row_avx512(xs, h, w, eps, sum_dst, norm_dst),
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => residual_add_rms_norm_row_avx2(xs, h, w, eps, sum_dst, norm_dst),
        _ => {
            let d = xs.len();
            for i in 0..d {
                sum_dst[i] = xs[i] + h[i];
            }
            let mut sums = [0f64; 8];
            for chunk in sum_dst[..d].chunks(8) {
                for (sum, &v) in sums.iter_mut().zip(chunk) {
                    let v = v as f64;
                    *sum += v * v;
                }
            }
            let inv = (sums.iter().sum::<f64>() / d as f64 + eps as f64)
                .sqrt()
                .recip();
            for i in 0..d {
                norm_dst[i] = (sum_dst[i] as f64 * inv * w[i] as f64) as f32;
            }
        }
    }
}

/// Exact 8-lane f64 RMSNorm matching `candle_nn::ops::rms_norm` bit-for-bit
/// (preserves precision on wide f32 rows and low-rank attention).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn rms_norm_row_avx512(x: &[f32], w: &[f32], eps: f32, dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let d = x.len();
    let mut acc = _mm512_setzero_pd();
    let mut i = 0;
    while i + 8 <= d {
        let v = _mm512_cvtps_pd(_mm256_loadu_ps(x.as_ptr().add(i)));
        acc = _mm512_add_pd(acc, _mm512_mul_pd(v, v));
        i += 8;
    }
    let mut sums = [0f64; 8];
    _mm512_storeu_pd(sums.as_mut_ptr(), acc);
    for (k, j) in (i..d).enumerate() {
        let v = *x.get_unchecked(j) as f64;
        sums[k] += v * v;
    }
    let inv = (sums.iter().sum::<f64>() / d as f64 + eps as f64)
        .sqrt()
        .recip();
    let inv_v = _mm512_set1_pd(inv);
    i = 0;
    while i + 8 <= d {
        let v = _mm512_cvtps_pd(_mm256_loadu_ps(x.as_ptr().add(i)));
        let wv = _mm512_cvtps_pd(_mm256_loadu_ps(w.as_ptr().add(i)));
        let y = _mm512_mul_pd(_mm512_mul_pd(v, inv_v), wv);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm512_cvtpd_ps(y));
        i += 8;
    }
    for j in i..d {
        *dst.get_unchecked_mut(j) = (*x.get_unchecked(j) as f64 * inv * *w.get_unchecked(j) as f64) as f32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rms_norm_row_avx2(x: &[f32], w: &[f32], eps: f32, dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let d = x.len();
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut i = 0;
    while i + 8 <= d {
        let v0 = _mm256_cvtps_pd(_mm_loadu_ps(x.as_ptr().add(i)));
        let v1 = _mm256_cvtps_pd(_mm_loadu_ps(x.as_ptr().add(i + 4)));
        acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(v0, v0));
        acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(v1, v1));
        i += 8;
    }
    let mut sums = [0f64; 8];
    _mm256_storeu_pd(sums.as_mut_ptr(), acc0);
    _mm256_storeu_pd(sums.as_mut_ptr().add(4), acc1);
    for (k, j) in (i..d).enumerate() {
        let v = *x.get_unchecked(j) as f64;
        sums[k] += v * v;
    }
    let inv = (sums.iter().sum::<f64>() / d as f64 + eps as f64)
        .sqrt()
        .recip();
    let inv_v = _mm256_set1_pd(inv);
    i = 0;
    while i + 8 <= d {
        let v0 = _mm256_cvtps_pd(_mm_loadu_ps(x.as_ptr().add(i)));
        let w0 = _mm256_cvtps_pd(_mm_loadu_ps(w.as_ptr().add(i)));
        let v1 = _mm256_cvtps_pd(_mm_loadu_ps(x.as_ptr().add(i + 4)));
        let w1 = _mm256_cvtps_pd(_mm_loadu_ps(w.as_ptr().add(i + 4)));
        _mm_storeu_ps(dst.as_mut_ptr().add(i), _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_mul_pd(v0, inv_v), w0)));
        _mm_storeu_ps(dst.as_mut_ptr().add(i + 4), _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_mul_pd(v1, inv_v), w1)));
        i += 8;
    }
    for j in i..d {
        *dst.get_unchecked_mut(j) = (*x.get_unchecked(j) as f64 * inv * *w.get_unchecked(j) as f64) as f32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn residual_add_rms_norm_row_avx512(
    xs: &[f32],
    h: &[f32],
    w: &[f32],
    eps: f32,
    sum_dst: &mut [f32],
    norm_dst: &mut [f32],
) {
    use std::arch::x86_64::*;
    let d = xs.len();
    let mut acc = _mm512_setzero_pd();
    let mut i = 0;
    while i + 8 <= d {
        let s = _mm256_add_ps(_mm256_loadu_ps(xs.as_ptr().add(i)), _mm256_loadu_ps(h.as_ptr().add(i)));
        _mm256_storeu_ps(sum_dst.as_mut_ptr().add(i), s);
        let sd = _mm512_cvtps_pd(s);
        acc = _mm512_add_pd(acc, _mm512_mul_pd(sd, sd));
        i += 8;
    }
    let mut sums = [0f64; 8];
    _mm512_storeu_pd(sums.as_mut_ptr(), acc);
    for (k, j) in (i..d).enumerate() {
        let s = *xs.get_unchecked(j) + *h.get_unchecked(j);
        *sum_dst.get_unchecked_mut(j) = s;
        let sd = s as f64;
        sums[k] += sd * sd;
    }
    let inv = (sums.iter().sum::<f64>() / d as f64 + eps as f64)
        .sqrt()
        .recip();
    let inv_v = _mm512_set1_pd(inv);
    i = 0;
    while i + 8 <= d {
        let sd = _mm512_cvtps_pd(_mm256_loadu_ps(sum_dst.as_ptr().add(i)));
        let wv = _mm512_cvtps_pd(_mm256_loadu_ps(w.as_ptr().add(i)));
        let y = _mm512_mul_pd(_mm512_mul_pd(sd, inv_v), wv);
        _mm256_storeu_ps(norm_dst.as_mut_ptr().add(i), _mm512_cvtpd_ps(y));
        i += 8;
    }
    for j in i..d {
        *norm_dst.get_unchecked_mut(j) = (*sum_dst.get_unchecked(j) as f64 * inv * *w.get_unchecked(j) as f64) as f32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn residual_add_rms_norm_row_avx2(
    xs: &[f32],
    h: &[f32],
    w: &[f32],
    eps: f32,
    sum_dst: &mut [f32],
    norm_dst: &mut [f32],
) {
    use std::arch::x86_64::*;
    let d = xs.len();
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut i = 0;
    while i + 8 <= d {
        let s0 = _mm_add_ps(_mm_loadu_ps(xs.as_ptr().add(i)), _mm_loadu_ps(h.as_ptr().add(i)));
        let s1 = _mm_add_ps(_mm_loadu_ps(xs.as_ptr().add(i + 4)), _mm_loadu_ps(h.as_ptr().add(i + 4)));
        _mm_storeu_ps(sum_dst.as_mut_ptr().add(i), s0);
        _mm_storeu_ps(sum_dst.as_mut_ptr().add(i + 4), s1);
        let sd0 = _mm256_cvtps_pd(s0);
        let sd1 = _mm256_cvtps_pd(s1);
        acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(sd0, sd0));
        acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(sd1, sd1));
        i += 8;
    }
    let mut sums = [0f64; 8];
    _mm256_storeu_pd(sums.as_mut_ptr(), acc0);
    _mm256_storeu_pd(sums.as_mut_ptr().add(4), acc1);
    for (k, j) in (i..d).enumerate() {
        let s = *xs.get_unchecked(j) + *h.get_unchecked(j);
        *sum_dst.get_unchecked_mut(j) = s;
        let sd = s as f64;
        sums[k] += sd * sd;
    }
    let inv = (sums.iter().sum::<f64>() / d as f64 + eps as f64)
        .sqrt()
        .recip();
    let inv_v = _mm256_set1_pd(inv);
    i = 0;
    while i + 8 <= d {
        let sd0 = _mm256_cvtps_pd(_mm_loadu_ps(sum_dst.as_ptr().add(i)));
        let w0 = _mm256_cvtps_pd(_mm_loadu_ps(w.as_ptr().add(i)));
        let sd1 = _mm256_cvtps_pd(_mm_loadu_ps(sum_dst.as_ptr().add(i + 4)));
        let w1 = _mm256_cvtps_pd(_mm_loadu_ps(w.as_ptr().add(i + 4)));
        _mm_storeu_ps(norm_dst.as_mut_ptr().add(i), _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_mul_pd(sd0, inv_v), w0)));
        _mm_storeu_ps(norm_dst.as_mut_ptr().add(i + 4), _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_mul_pd(sd1, inv_v), w1)));
        i += 8;
    }
    for j in i..d {
        *norm_dst.get_unchecked_mut(j) = (*sum_dst.get_unchecked(j) as f64 * inv * *w.get_unchecked(j) as f64) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// The dot product agrees with a scalar f64 reference at every length
    /// (full vectors plus every tail size) on every level this CPU runs.
    #[test]
    fn dot_matches_scalar_reference_at_every_length() {
        for n in 0..70 {
            let a: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
            let b: Vec<f32> = (0..n).map(|i| (i as f32 * 0.11).cos() - 0.3).collect();
            let want: f64 = a.iter().zip(&b).map(|(x, y)| *x as f64 * *y as f64).sum();
            let got = dot(&a, &b) as f64;
            assert!((got - want).abs() < 1e-4, "n={n}: {got} vs {want}");
            #[cfg(target_arch = "x86_64")]
            unsafe {
                if avx512_available() {
                    assert!((dot_avx512(&a, &b) as f64 - want).abs() < 1e-4, "avx512 n={n}");
                }
                if avx2_fma_available() {
                    assert!((dot_avx2(&a, &b) as f64 - want).abs() < 1e-4, "avx2 n={n}");
                }
            }
        }
    }

    #[test]
    fn simd_level_is_supported_and_ordered() {
        let level = simd_level();
        assert!(level.supported());
        assert!(level <= SimdLevel::detect());
        assert_eq!(SimdLevel::parse("AVX512"), Some(SimdLevel::Avx512));
        assert_eq!(SimdLevel::parse("avx512vnni"), Some(SimdLevel::Avx512Vnni));
        assert_eq!(SimdLevel::parse("avx512-vnni"), Some(SimdLevel::Avx512Vnni));
        assert_eq!(SimdLevel::parse("AVX-512-VNNI"), Some(SimdLevel::Avx512Vnni));
        assert_eq!(SimdLevel::parse("dotprod"), Some(SimdLevel::NeonDotProd));
        assert_eq!(SimdLevel::parse("neon-dotprod"), Some(SimdLevel::NeonDotProd));
        assert_eq!(SimdLevel::parse("i8mm"), Some(SimdLevel::NeonI8mm));
        assert_eq!(SimdLevel::parse("neon-i8mm"), Some(SimdLevel::NeonI8mm));
        assert_eq!(SimdLevel::parse("sme"), Some(SimdLevel::Sme));
        assert_eq!(SimdLevel::parse("bogus"), None);
        assert!(SimdLevel::Scalar < SimdLevel::Neon);
        assert!(SimdLevel::Neon < SimdLevel::NeonDotProd);
        assert!(SimdLevel::NeonDotProd < SimdLevel::NeonI8mm);
        assert!(SimdLevel::NeonI8mm < SimdLevel::Sme);
    }

    #[test]
    fn row_parallel_matches_serial_exactly() {
        let n = 1000;
        // Each row writes its own slot of a shared output, disjoint by row.
        let mut out = vec![0f32; n];
        let work = |dst: &DstPtr, row: usize| {
            let v = (row as f32) * 1.0000001 + 0.5;
            unsafe { dst.write(row, v) };
        };

        {
            let dst = DstPtr::new(&mut out);
            for_each_row_with_threads(1, n, |row| work(&dst, row));
        }
        let serial = out.clone();

        out.fill(0.0);
        let dst = DstPtr::new(&mut out);
        for_each_row_with_threads(8, n, |row| work(&dst, row));
        assert_eq!(serial, out, "parallel rows must match serial bit-for-bit");
    }

    /// Every row in `0..n` must be visited exactly once by the chunked
    /// splitter: no gap, no overlap, in ascending order within a task, for
    /// row counts below the `n < 8` serial cutoff, exactly on a chunk
    /// boundary, and not on one.
    #[test]
    fn chunk_ranges_cover_every_row_exactly_once() {
        let ns = [
            0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 255, 256, 257, 1000, 4096,
        ];
        for threads in [2usize, 3, 8, 16] {
            for n in ns {
                let seen: Mutex<Vec<usize>> = Mutex::new(Vec::new());
                let ranges: Mutex<Vec<Range<usize>>> = Mutex::new(Vec::new());
                for_each_row_chunks_with_threads(threads, n, |rows| {
                    assert!(rows.end <= n, "threads={threads} n={n}: {rows:?} out of range");
                    ranges.lock().unwrap().push(rows.clone());
                    // A range hands rows out ascending by construction; the
                    // chunks themselves must be disjoint, checked below.
                    seen.lock().unwrap().extend(rows);
                });

                let mut visited = seen.into_inner().unwrap();
                visited.sort_unstable();
                assert_eq!(
                    visited,
                    (0..n).collect::<Vec<_>>(),
                    "threads={threads} n={n}: rows must be covered exactly once"
                );

                // One `f` call per chunk — never per row — so a caller that
                // allocates a scratch buffer per call keeps it per *task*.
                // The serial fast path makes exactly one call, even for n = 0.
                let expect = if is_serial(threads, n) {
                    1
                } else {
                    chunk_count(n, threads)
                };
                let ranges = ranges.into_inner().unwrap();
                assert_eq!(ranges.len(), expect, "threads={threads} n={n}");
                let mut sorted = ranges.clone();
                sorted.sort_unstable_by_key(|r| r.start);
                let mut next = 0;
                for r in sorted {
                    assert_eq!(r.start, next, "threads={threads} n={n}: gap/overlap at {r:?}");
                    next = r.end;
                }
                assert_eq!(next, n, "threads={threads} n={n}: tail not covered");
                for r in &ranges {
                    // Only the serial n = 0 case hands out an empty range.
                    assert!(
                        r.start < r.end || n == 0,
                        "threads={threads} n={n}: empty chunk {r:?}"
                    );
                }
            }
        }
    }

    /// `for_each_row` is the per-row face of the same splitter: it must still
    /// visit every row exactly once, at every thread count.
    #[test]
    fn for_each_row_visits_every_row_once() {
        for threads in [1usize, 2, 8, 16] {
            for n in [0usize, 1, 7, 8, 9, 64, 1000] {
                let seen: Mutex<Vec<usize>> = Mutex::new(Vec::new());
                for_each_row_with_threads(threads, n, |row| seen.lock().unwrap().push(row));
                let mut visited = seen.into_inner().unwrap();
                visited.sort_unstable();
                assert_eq!(visited, (0..n).collect::<Vec<_>>(), "threads={threads} n={n}");
            }
        }
        // The global-pool entry point, at whatever this host has.
        for n in [0usize, 1, 7, 8, 1000] {
            let seen: Mutex<Vec<usize>> = Mutex::new(Vec::new());
            for_each_row(n, |row| seen.lock().unwrap().push(row));
            let mut visited = seen.into_inner().unwrap();
            visited.sort_unstable();
            assert_eq!(visited, (0..n).collect::<Vec<_>>(), "for_each_row n={n}");
        }
    }

    #[test]
    fn cpu_rms_norm_and_residual_add_match_candle() {
        let rows = 5;
        for d in [13usize, 64, 128, 259] {
            let xs: Vec<f32> = (0..rows * d).map(|i| ((i * 37) % 101) as f32 * 0.05 - 2.5).collect();
            let h: Vec<f32> = (0..rows * d).map(|i| ((i * 19) % 89) as f32 * 0.04 - 1.7).collect();
            let w: Vec<f32> = (0..d).map(|i| 0.5 + (i % 17) as f32 * 0.1).collect();
            let eps = 1e-5f32;

            let xt = candle_core::Tensor::from_vec(xs.clone(), (rows, d), &candle_core::Device::Cpu).unwrap();
            let ht = candle_core::Tensor::from_vec(h.clone(), (rows, d), &candle_core::Device::Cpu).unwrap();
            let wt = candle_core::Tensor::from_vec(w.clone(), d, &candle_core::Device::Cpu).unwrap();
            let ref_norm = candle_nn::ops::rms_norm(&xt, &wt, eps).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let ref_sum_t = (&xt + &ht).unwrap();
            let ref_sum = ref_sum_t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let ref_res_norm = candle_nn::ops::rms_norm(&ref_sum_t, &wt, eps).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();

            let got_norm = rms_norm_rows_f32(&xs, &w, eps, rows, d);
            let (got_sum, got_res_norm) = residual_add_rms_norm_rows_f32(&xs, &h, &w, eps, rows, d);
            for i in 0..rows * d {
                assert_eq!(got_norm[i].to_bits(), ref_norm[i].to_bits(), "norm d={d} i={i}");
                assert_eq!(got_sum[i].to_bits(), ref_sum[i].to_bits(), "sum d={d} i={i}");
                assert_eq!(got_res_norm[i].to_bits(), ref_res_norm[i].to_bits(), "res_norm d={d} i={i}");
            }
            #[cfg(target_arch = "x86_64")]
            unsafe {
                if avx512_available() {
                    let (mut sn, mut rn) = (vec![0f32; d], vec![0f32; d]);
                    let mut n1 = vec![0f32; d];
                    rms_norm_row_avx512(&xs[..d], &w, eps, &mut n1);
                    residual_add_rms_norm_row_avx512(&xs[..d], &h[..d], &w, eps, &mut sn, &mut rn);
                    for i in 0..d {
                        assert_eq!(n1[i].to_bits(), ref_norm[i].to_bits());
                        assert_eq!(rn[i].to_bits(), ref_res_norm[i].to_bits());
                    }
                }
                if avx2_fma_available() {
                    let (mut sn, mut rn) = (vec![0f32; d], vec![0f32; d]);
                    let mut n1 = vec![0f32; d];
                    rms_norm_row_avx2(&xs[..d], &w, eps, &mut n1);
                    residual_add_rms_norm_row_avx2(&xs[..d], &h[..d], &w, eps, &mut sn, &mut rn);
                    for i in 0..d {
                        assert_eq!(n1[i].to_bits(), ref_norm[i].to_bits());
                        assert_eq!(rn[i].to_bits(), ref_res_norm[i].to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn fused_swiglu_into_matches_reference_bitwise() {
        let gate: Vec<f32> = (0..128).map(|i| (i as f32 - 64.0) * 0.1).collect();
        let up: Vec<f32> = (0..128).map(|i| (i as f32 * 0.31).cos()).collect();
        let mut dst = vec![-999.0f32; 128];
        fused_swiglu_into(&gate, &up, &mut dst);
        let want: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        for i in 0..128 {
            assert_eq!(dst[i].to_bits(), want[i].to_bits(), "mismatch at {i}");
        }
    }
}
