//! Automatic placement: sizing and tuning decisions for the hot-expert cache.
//!
//! Phase 5 of the device expert cache design.  This module is **pure math** —
//! no I/O, no device calls — so it is unit-testable with synthetic inputs.
//! The device backend (CPU now, a CUDA slot cache later) supplies measured
//! inputs (free memory, per-expert bytes, bus bandwidth, routing hit ratio)
//! through the load path; the functions below turn them into a cache budget.
//!
//! Two decisions live here:
//!
//! 1. **Static sizing** ([`expert_budget_for_memory`]): how many experts the
//!    available memory can hold, leaving headroom for the KV cache and the OS.
//! 2. **Adaptive tuning** ([`adaptive_budget`], FreeToken's "bandwidth-adaptive
//!    execution"): grow the cache while routing misses saturate the bus, shrink
//!    it once misses are rare (freeing memory for the KV cache / dense set).

/// Fraction of the memory above `headroom` the expert cache may consume.
///
/// Raised 0.5 -> 0.75 so the automatic RAM hot-expert pin budget engages the
/// measured high-benefit region on kleya (DeepSeek-V4.1, 201 GiB IQ2_XXS
/// routed pool, ~62 GiB RAM).  Pinning more routing-hot experts in RAM
/// directly cuts the NVMe streaming that dominates decode: going from a tiny
/// pin (~740 MiB) to 2800 of 10880 experts (~53 GiB) cut the model's
/// page-fault-in from 68.6 GB to 11.7 GB for the same run (prefill 2->4.9 t/s,
/// decode up to 4.2 t/s).  The 0.75 keeps 25% of free-above-headroom for the
/// OS page cache / KV, trading a little headroom for far less per-token
/// re-reading of the hot expert working set.
pub const CACHE_MEMORY_FRACTION: f64 = 0.75;

/// Hit ratio below which a growing cache is worth it (misses are frequent).
pub const ADAPTIVE_LOW_HIT_RATIO: f64 = 0.80;

/// Hit ratio above which the cache is oversized and should shrink.
pub const ADAPTIVE_HIGH_HIT_RATIO: f64 = 0.98;

/// Static sizing: how many experts fit in `free_bytes`, keeping
/// `headroom_bytes` for the KV cache and the OS and capping at
/// `max_experts` (the backend's capacity).
pub fn expert_budget_for_memory(
    free_bytes: u64,
    expert_bytes: u64,
    max_experts: usize,
    headroom_bytes: u64,
) -> usize {
    if expert_bytes == 0 {
        return 0;
    }
    let usable = (free_bytes.saturating_sub(headroom_bytes)) as f64 * CACHE_MEMORY_FRACTION;
    let n = (usable / expert_bytes as f64).floor();
    if !n.is_finite() || n <= 0.0 {
        return 0;
    }
    (n as u64).min(max_experts as u64) as usize
}

/// Adaptive tuning (bandwidth-adaptive execution).
///
/// - If the routing hit ratio is low **and** the per-step miss traffic would
///   occupy a meaningful slice of the bus, grow the cache (up to
///   `max_budget`): the bus is the limiter and more residency helps.
/// - If the hit ratio is high, shrink (down to `min_budget`): misses are
///   rare, so resident-but-cold experts waste memory that the KV cache or the
///   dense set could use.
/// - Otherwise hold.
///
/// `bus_bytes_per_sec == 0` means "no bus" (pure CPU): never grow on misses,
/// because there is no transfer bottleneck to relieve.
pub fn adaptive_budget(
    current: usize,
    hit_ratio: f64,
    miss_bytes_per_step: f64,
    bus_bytes_per_sec: f64,
    min_budget: usize,
    max_budget: usize,
) -> usize {
    if max_budget == 0 {
        return 0;
    }
    let current = current.clamp(min_budget, max_budget);
    if hit_ratio < ADAPTIVE_LOW_HIT_RATIO {
        // The bus is the bottleneck only if there is a bus *and* the misses
        // would take a non-trivial slice of a step's budget (1 ms of bus
        // time).  With no bus (`bus_bytes_per_sec == 0`) there is no transfer
        // bottleneck to relieve, so a low hit ratio alone never grows.
        let has_bus = bus_bytes_per_sec > 0.0;
        let bus_time = if has_bus {
            miss_bytes_per_step / bus_bytes_per_sec
        } else {
            0.0
        };
        if has_bus && bus_time > 0.001 {
            // saturating_mul: `current` can exceed usize::MAX / 2 when the
            // cap is huge; a plain `* 2` would panic in debug builds and
            // wrap below min_budget in release.
            return current.saturating_mul(2).min(max_budget);
        }
        return current;
    }
    if hit_ratio > ADAPTIVE_HIGH_HIT_RATIO {
        return (current / 2).max(min_budget);
    }
    current
}

/// Budget (in **miBytes** of the expert device) for the bounded VRAM expert
/// cache (#62): the part of the device's free memory left after the dense set,
/// the static placement headroom and a KV reserve.  The device form of a routed
/// expert is larger than its on-disk quantized bytes (e.g. Q4_K → as uploaded),
/// so callers pass the per-expert *uploaded* byte size; `expert_bytes` here is
/// that uploaded figure.
///
/// Returns a byte budget; 0 when `free_bytes` leaves nothing after the
/// reservations.  The engine divides this by the per-expert upload size to get a
/// slot count (and passes it to `--vram-expert-cache auto`).
pub fn device_expert_cache_bytes(
    free_bytes: u64,
    dense_upper_bytes: u64,
    headroom_bytes: u64,
    kv_reserve_bytes: u64,
) -> u64 {
    // The entire leftover of the device budget belongs to the cache (the 0.5
    // RAM fraction is the host-cache heuristic; the device budget already
    // reserved dense + headroom + KV, so there is nothing left to discount).
    free_bytes
        .saturating_sub(dense_upper_bytes)
        .saturating_sub(headroom_bytes)
        .saturating_sub(kv_reserve_bytes)
}

/// Like [`device_expert_cache_bytes`] but returns a slot count (experts) that
/// fit in the budget.  `uploaded_expert_bytes` is the device form's per-expert
/// upload size; `max_experts` caps it.
pub fn device_expert_slots(
    free_bytes: u64,
    dense_upper_bytes: u64,
    headroom_bytes: u64,
    kv_reserve_bytes: u64,
    uploaded_expert_bytes: u64,
    max_experts: usize,
) -> usize {
    if uploaded_expert_bytes == 0 {
        return 0;
    }
    let budget = device_expert_cache_bytes(free_bytes, dense_upper_bytes, headroom_bytes, kv_reserve_bytes);
    (budget / uploaded_expert_bytes).min(max_experts as u64) as usize
}

/// Bytes of memory available for allocation, from `/proc/meminfo`'s
/// `MemAvailable` (Linux), capped by cgroup v2 headroom including reclaimable
/// inactive file pages. `None` where unavailable; callers fall back to a
/// conservative assumption (no auto sizing).
#[cfg(target_os = "linux")]
pub fn available_ram_bytes() -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = meminfo.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    let host = kb.checked_mul(1024)?;
    let (_, available) = process_memory_constraints();
    Some(available.map_or(host, |bytes| host.min(bytes)))
}

/// A finite cgroup v2 RAM limit, including limits imposed by ancestors.
/// `None` means no detectable limit; it does not mean unlimited host RAM.
#[cfg(target_os = "linux")]
pub fn process_memory_limit_bytes() -> Option<u64> {
    process_memory_constraints().0
}

#[cfg(target_os = "linux")]
fn process_memory_constraints() -> (Option<u64>, Option<u64>) {
    let Ok(cgroup) = std::fs::read_to_string("/proc/self/cgroup") else {
        return (None, None);
    };
    let Some(path) = cgroup.lines().find_map(|line| line.strip_prefix("0::")) else {
        return (None, None);
    };
    let mountinfo = std::fs::read_to_string("/proc/self/mountinfo").unwrap_or_default();
    let (root, path) = cgroup2_location(&mountinfo, path)
        .unwrap_or_else(|| (std::path::PathBuf::from("/sys/fs/cgroup"), path.to_owned()));
    cgroup_memory_constraints(&root, &path)
}

/// Locate the process's cgroup v2 directory from `/proc/self/mountinfo`
/// rather than assuming `/sys/fs/cgroup`. Returns the mount point and the
/// cgroup path relative to it, after removing the mount's own root within
/// the hierarchy (bind mounts and containers without a cgroup namespace).
/// `None` when no cgroup2 mount contains `path`.
#[cfg(target_os = "linux")]
fn cgroup2_location(mountinfo: &str, path: &str) -> Option<(std::path::PathBuf, String)> {
    mountinfo.lines().find_map(|line| {
        let (fields, fs) = line.split_once(" - ")?;
        if fs.split_whitespace().next()? != "cgroup2" {
            return None;
        }
        let mut fields = fields.split_whitespace().skip(3);
        let mount_root = unescape_mountinfo(fields.next()?);
        let mount_point = unescape_mountinfo(fields.next()?);
        let relative = if mount_root == "/" {
            path
        } else {
            let rest = path.strip_prefix(mount_root.as_str())?;
            if !rest.is_empty() && !rest.starts_with('/') {
                return None;
            }
            rest
        };
        let relative = if relative.is_empty() { "/" } else { relative };
        Some((std::path::PathBuf::from(mount_point), relative.to_owned()))
    })
}

/// Decode mountinfo's octal escapes (`\040` for space, etc.).
#[cfg(target_os = "linux")]
fn unescape_mountinfo(field: &str) -> String {
    let bytes = field.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let octal = bytes
            .get(i + 1..i + 4)
            .filter(|d| bytes[i] == b'\\' && d.iter().all(|c| (b'0'..=b'7').contains(c)));
        match octal {
            Some(d) => {
                out.push(
                    d.iter()
                        .fold(0u8, |v, c| v.wrapping_mul(8).wrapping_add(c - b'0')),
                );
                i += 4;
            }
            None => {
                out.push(bytes[i]);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(target_os = "linux")]
fn cgroup_memory_constraints(root: &std::path::Path, path: &str) -> (Option<u64>, Option<u64>) {
    let relative = std::path::Path::new(path.trim_start_matches('/'));
    if relative.components().any(|c| !matches!(c, std::path::Component::Normal(_))) {
        return (None, None);
    }
    let directory = root.join(relative);
    let mut capacity: Option<u64> = None;
    let mut available: Option<u64> = None;
    for dir in directory.ancestors().take_while(|dir| dir.starts_with(root)) {
        let read_number = |name| -> Option<u64> {
            std::fs::read_to_string(dir.join(name)).ok()?.trim().parse().ok()
        };
        let Some(limit) = read_number("memory.max") else { continue; };
        capacity = Some(capacity.map_or(limit, |old| old.min(limit)));
        let headroom = match read_number("memory.current") {
            Some(current) => {
                // File cache can be reclaimed without swapping activations.
                // Count only inactive file pages, conservatively leaving the
                // active working set and anonymous allocations charged.
                let inactive = std::fs::read_to_string(dir.join("memory.stat")).ok()
                    .and_then(|stat| stat.lines().find_map(|line| {
                        line.strip_prefix("inactive_file ")?.parse::<u64>().ok()
                    })).unwrap_or(0);
                limit.saturating_sub(current.saturating_sub(inactive.min(current)))
            }
            None => limit,
        };
        available = Some(available.map_or(headroom, |old| old.min(headroom)));
    }
    (capacity, available)
}

#[cfg(not(target_os = "linux"))]
pub fn available_ram_bytes() -> Option<u64> {
    None
}

// ─── Expert placement (where the routed-expert pool lives) ───────────────────

/// Where a sparse MoE model's routed-expert weights live when inference runs
/// on an accelerator.
///
/// The dense set (embeddings, norms, attention, routers, shared experts,
/// output) is small and touched on every token, so it always goes to the
/// compute device.  The routed experts are the bulk of the file and are
/// touched sparsely, so they can either be uploaded too (fastest, needs the
/// whole model in device memory) or stay in host RAM, borrowed in place from
/// the model mapping and run through the CPU expert kernels, with only the
/// per-layer activation hopping across the bus.  The host variant is what
/// makes a model larger than VRAM runnable at all; it is the layout the
/// `deepseek4` loader has always used, extended to `qwen3moe` / `deepseek2`.
///
/// On the CPU device the placement is moot (everything is host memory) and
/// the setting is ignored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExpertPlacement {
    /// Decide from the device's memory: keep experts on the device when the
    /// whole model fits with headroom, otherwise keep them in host RAM.  When
    /// no memory probe is available the experts go to the device (the
    /// historical behaviour) unless the backend cannot hold quantized blocks
    /// at all (OpenCL), which always keeps them on the host.
    #[default]
    Auto,
    /// Always upload the routed experts to the compute device.
    Device,
    /// Always keep the routed experts in host RAM (mmap-borrowed on CPU).
    Host,
}

impl std::str::FromStr for ExpertPlacement {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "device" | "gpu" | "vram" => Ok(Self::Device),
            "host" | "cpu" | "ram" => Ok(Self::Host),
            other => Err(format!(
                "unknown expert placement `{other}` (expected auto, device or host)"
            )),
        }
    }
}

/// A resolved placement: [`ExpertPlacement`] minus `Auto`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedPlacement {
    /// Routed experts uploaded to the compute device.
    Device,
    /// Routed experts kept in host RAM.
    Host,
}

/// Memory the routed-expert upload must leave free on the device, for the KV
/// cache, activations and allocator slack (bytes).
pub const DEVICE_PLACEMENT_HEADROOM: u64 = 1024 * 1024 * 1024; // 1 GiB

/// What is known about the compute device when placing the experts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceProfile {
    /// The device is the CPU: placement is irrelevant.
    pub is_cpu: bool,
    /// The routed experts stay on the host unless explicitly requested
    /// (OpenCL and Vulkan): the dense set is what the device speeds up,
    /// while the experts run on the CPU SIMD expert kernels with the
    /// hot-expert cache and prefetch machinery, sharing DRAM with an iGPU
    /// either way.
    pub dense_only: bool,
    /// Bytes of device memory available for weights, when known: a probe
    /// (`cudaMemGetInfo`), or the operator's `--vram-budget`.
    pub free_bytes: Option<u64>,
}

/// Decide where the routed experts live.  Pure: every input is a number, so
/// the rule is unit-testable without a device.
///
/// * `Device` / `Host` requests are honoured as-is (a `Device` request on a
///   dense-only backend is honoured too — it is the operator's explicit
///   choice — but logged by the caller).
/// * `Auto` on the CPU is `Host` (moot).  On a dense-only backend it is
///   `Host`.  With a memory figure it is `Device` only when
///   `dense + experts + headroom` fits; without one it is `Device`, the
///   historical behaviour, so a machine with no probe changes nothing.
pub fn resolve_expert_placement(
    requested: ExpertPlacement,
    device: DeviceProfile,
    dense_bytes: u64,
    expert_bytes: u64,
    headroom_bytes: u64,
) -> ResolvedPlacement {
    if device.is_cpu {
        return ResolvedPlacement::Host;
    }
    match requested {
        ExpertPlacement::Device => ResolvedPlacement::Device,
        ExpertPlacement::Host => ResolvedPlacement::Host,
        ExpertPlacement::Auto => {
            if device.dense_only {
                return ResolvedPlacement::Host;
            }
            match device.free_bytes {
                Some(free) => {
                    let need = dense_bytes
                        .saturating_add(expert_bytes)
                        .saturating_add(headroom_bytes);
                    if need <= free {
                        ResolvedPlacement::Device
                    } else {
                        ResolvedPlacement::Host
                    }
                }
                None => ResolvedPlacement::Device,
            }
        }
    }
}

// ─── Auto-engaged VRAM expert cache (#110) ──────────────────────────────────

/// The operator's `--vram-expert-cache` setting.
///
/// Both the CLI and the engine default to `Auto`. An explicit `0` opts out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VramExpertCache {
    /// Legacy placement-driven policy for callers that explicitly request
    /// the probe and residency gates in [`auto_vram_expert_cache`].
    Unset,
    /// `--vram-expert-cache 0`: never build a device expert pool.
    Disabled,
    /// `--vram-expert-cache auto`: size a supported accelerator cache from
    /// free memory at load (device free − dense − headroom − scratch − KV).
    #[default]
    Auto,
    /// `--vram-expert-cache <MiB>`: a fixed byte budget.
    Bytes(u64),
}

/// The `--ssd-expert-cache` NVMe/SSD staging-slab setting (Tier 3).
///
/// Mirrors [`VramExpertCache`]: `auto` (size the host-RAM staging slab from the
/// machine's available RAM at load), a fixed byte budget, and `0` (disabled);
/// no flag is its own state.  Where `--vram-expert-cache` sizes a VRAM slot
/// pool on the accelerator, this sizes the bounded host-RAM staging slab that
/// `pread(2)`-streams hot experts off the SSD (see
/// [`crate::residency::NvmeResidency`]).  Unset and `0` stay distinct: `0` is
/// the explicit opt-out, unset leaves the decision to the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SsdExpertCache {
    /// No `--ssd-expert-cache` flag: the engine decides whether a host-RAM
    /// staging slab is worth it.
    #[default]
    Unset,
    /// `--ssd-expert-cache 0`: never build the staging slab.
    Disabled,
    /// `--ssd-expert-cache auto`: size the slab from the host's available RAM
    /// at load.
    Auto,
    /// `--ssd-expert-cache <MiB>`: a fixed host-RAM staging budget.
    Bytes(u64),
}

/// Smallest partial cache `--expert-placement auto` engages by default
/// (#110, softened by #114): the byte budget must hold at least this share
/// (numerator, denominator) of the routed-expert device footprint.
///
/// #110 measured a hard decode regression at 3.3% residency on an Arc Pro
/// B50 — but the root cause was not the small residency itself: the
/// churn cache's host-page releases re-faulted every host miss from disk,
/// and (on SYCL) the uploads shared the compute queue with the kernels.
/// With both fixed (#114: churn experts keep their host pages; uploads
/// run on the transfer queue) and the routing-frequency hot set protected
/// from eviction (it covers up to [`crate::residency::HOT_SET_SHARE`] of
/// the slots and is uploaded ahead of the churn), a small cache converges
/// on the stable hot working set and mostly hits — so the floor only
/// guards against a budget that cannot even hold a working set (well
/// under one decode step's routed experts).
///
/// On DeepSeek-V4/V4.1 the routed pool is ~201 GiB and one decode step
/// routes ~264 experts (~5 GiB of 18.98-MiB slots), so a cache holding a
/// working set is ~2.5% of the pool.  The RTX 5060 Ti's leftover after the
/// dense set is ~4-4.5 GiB of that (≈2%).  Measured on kleya: growing the
/// VRAM expert cache from 1 GiB to ~14 GiB cut the model's page-fault-in
/// (NVMe streaming) roughly in half; even a ~1% cache reduced I/O, because
/// the routing-hot set is heavily reused and the #114 hot-set protection
/// keeps it from churning.  The floor therefore needs only to block budgets
/// that cannot hold *any* working set (well under a decode step's routed
/// experts), and 5% of the pool is far above that on V4's pool size —
/// it was forcing `auto` to decline caches that measurably help.
///
/// The B50's ~356-slot cache protecting ~267 experts against a ~264-per-
/// step routed set is exactly the shape that works; a full sweep of the
/// cache once over the bus (budget ÷ PCIe bandwidth, ~4 s for 2.4 GiB)
/// is a warm-up cost, not a per-step one.
pub const AUTO_VRAM_CACHE_MIN_RESIDENCY: (u64, u64) = (1, 64);

/// Why `--expert-placement auto` kept the all-host expert placement instead
/// of engaging a partial VRAM expert cache (#110).
///
/// [`AutoVramCacheDecline::NotAuto`], [`AutoVramCacheDecline::NotHost`] and
/// [`AutoVramCacheDecline::NotCacheCapable`] mean the decision was not
/// applicable (the caller state made it moot — nothing to log); the rest
/// are real declines worth telling the operator about, with the lever that
/// forces the cache anyway.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AutoVramCacheDecline {
    /// The expert placement was chosen explicitly (not `auto`).
    NotAuto,
    /// The routed experts did not fall back to the host: the whole model
    /// fits the device (or the operator chose `device`), so they are
    /// already on the card.
    NotHost,
    /// The architecture has no device form for its routed experts.
    NotCacheCapable,
    /// No device memory budget: no probe and no `--vram-budget`.
    NoBudget,
    /// The model has no routed-expert device footprint (nothing to cache).
    NoExperts,
    /// The device memory left after the dense set, the placement headroom,
    /// the scratch and the KV reserve is zero.
    ZeroLeftover,
    /// The budget would hold less than [`AUTO_VRAM_CACHE_MIN_RESIDENCY`] of
    /// the routed experts (the measured percent) — the cache would turn
    /// over every step.
    TooSmallResidency(u64),
    /// The placement probe measured the device *decoding* slower than
    /// CPU-BLAS (the measured speedup): resident experts would run on
    /// slower kernels than the host's SIMD ones.
    DeviceSlower(f64),
}

impl AutoVramCacheDecline {
    /// Whether the decline applies to a real cache candidate (worth a log
    /// line); `false` means the decision was simply not applicable.
    pub fn applicable(&self) -> bool {
        !matches!(
            self,
            AutoVramCacheDecline::NotAuto
                | AutoVramCacheDecline::NotHost
                | AutoVramCacheDecline::NotCacheCapable
        )
    }

    /// One log-friendly clause explaining the decline.
    pub fn describe(&self) -> String {
        match self {
            AutoVramCacheDecline::NotAuto => "the expert placement was not `auto`".to_string(),
            AutoVramCacheDecline::NotHost => {
                "the routed experts did not fall back to the host".to_string()
            }
            AutoVramCacheDecline::NotCacheCapable => {
                "the architecture has no device form for its routed experts".to_string()
            }
            AutoVramCacheDecline::NoBudget => {
                "no device memory budget (no probe and no --vram-budget)".to_string()
            }
            AutoVramCacheDecline::NoExperts => {
                "the model has no routed experts to cache".to_string()
            }
            AutoVramCacheDecline::ZeroLeftover => {
                "no device memory is left after the dense set, headroom, scratch and KV reserve"
                    .to_string()
            }
            AutoVramCacheDecline::TooSmallResidency(pct) => format!(
                "the leftover device memory holds {pct}% of the routed experts (below the {:.0}% floor); \
                 even with the hot set protected the cache could not hold a stable working set",
                100.0 * AUTO_VRAM_CACHE_MIN_RESIDENCY.0 as f64 / AUTO_VRAM_CACHE_MIN_RESIDENCY.1 as f64,
            ),
            AutoVramCacheDecline::DeviceSlower(speedup) => format!(
                "the placement probe measured decode at {speedup:.2}x of CPU-BLAS (the device is slower than the CPU for the dense set; the probe is a Q4_K proxy for the expert kernels)"
            ),
        }
    }
}

/// Decide whether `--expert-placement auto` — which resolved to
/// [`ResolvedPlacement::Host`] because the routed experts do not fit the
/// device's memory — should still engage a *bounded* VRAM expert cache over
/// the host pool, sized from the leftover device memory at load (#110), and
/// if not, why not.  `Ok(())` engages (the caller sizes it as
/// `--vram-expert-cache auto`); the error names the decline.
///
/// Conservative by design — the #110 discussion measured a hard decode
/// regression on an Arc Pro B50 whose 2.4 GiB leftover held only 3.3% of
/// the routed experts:
///
/// * only an `Auto` request engages (an explicit `host` is the documented
///   opt-out; an explicit `device` is honoured elsewhere);
/// * only a *fallback* to `Host` engages — the `Device` placement already
///   runs the experts on the card;
/// * only an architecture whose device expert form *is* the cache engages
///   (`deepseek4` on OpenCL/SYCL); the caller passes that as
///   `cache_capable`;
/// * the leftover device budget (`cache_budget_bytes`, computed by
///   [`device_expert_cache_bytes`] from the probe or `--vram-budget`) must
///   be known and non-zero;
/// * it must hold at least [`AUTO_VRAM_CACHE_MIN_RESIDENCY`] of the
///   routed-expert device footprint (`expert_device_bytes`), so the cache
///   does not turn over every step;
/// * a placement probe that measured the device *decoding* slower than
///   CPU-BLAS (`probe_decode_speedup` below 1.0) keeps the cache off — the
///   cache only affects decode, and resident experts would run on slower
///   kernels than the host's.  No probe (`None`) leaves the size rule in
///   charge.  The probe is a *proxy*: it times the dense set's Q4_K GEMM,
///   while the cached deepseek4 experts run IQ2_XXS gate/up and Q2_K down
///   device kernels whose device-vs-CPU speedup can differ — treat this
///   gate as a coarse filter and confirm on hardware (the decode time-split
///   log); `--vram-expert-cache auto` overrides it either way.
pub fn auto_vram_expert_cache(
    requested: ExpertPlacement,
    resolved: ResolvedPlacement,
    cache_capable: bool,
    cache_budget_bytes: Option<u64>,
    expert_device_bytes: u64,
    probe_decode_speedup: Option<f64>,
) -> Result<(), AutoVramCacheDecline> {
    if requested != ExpertPlacement::Auto {
        return Err(AutoVramCacheDecline::NotAuto);
    }
    if resolved != ResolvedPlacement::Host {
        return Err(AutoVramCacheDecline::NotHost);
    }
    if !cache_capable {
        return Err(AutoVramCacheDecline::NotCacheCapable);
    }
    let Some(budget) = cache_budget_bytes else {
        return Err(AutoVramCacheDecline::NoBudget);
    };
    if expert_device_bytes == 0 {
        return Err(AutoVramCacheDecline::NoExperts);
    }
    if budget == 0 {
        return Err(AutoVramCacheDecline::ZeroLeftover);
    }
    let (num, den) = AUTO_VRAM_CACHE_MIN_RESIDENCY;
    // budget/expert >= num/den  is  budget*den >= expert*num; saturating on
    // both sides keeps a huge probe figure from wrapping into a decline.
    if budget.saturating_mul(den) < expert_device_bytes.saturating_mul(num) {
        // The measured percent, in u128 so a huge budget cannot overflow.
        let pct = (100u128 * budget as u128 / expert_device_bytes as u128) as u64;
        return Err(AutoVramCacheDecline::TooSmallResidency(pct));
    }
    if probe_decode_speedup.is_some_and(|s| s < 1.0) {
        return Err(AutoVramCacheDecline::DeviceSlower(
            probe_decode_speedup.unwrap_or(0.0),
        ));
    }
    Ok(())
}

/// Whether the dense set should move to CPU-BLAS to grow the auto-engaged
/// VRAM expert cache (#114), and the cache engaged with the freed memory.
///
/// Applies only when the plain decision declined *solely* on residency
/// (`TooSmallResidency`): the cache candidate is otherwise sound, the dense
/// set is on the device, and the dense bytes are what squeezes the leftover.
/// Moving dense to CPU-BLAS frees them for the cache; it is worth its
/// (slower or equal) dense GEMMs only when the device's dense decode is not
/// decisively faster than CPU-BLAS (`decode_speedup` below
/// [`DENSE_FOR_CACHE_MIN_SPEEDUP`] — below [`MIN_DEVICE_SPEEDUP`]'s 1.5 the
/// dense recommendation itself already picks CPU, so this only bites in the
/// 1.5–2× band where the probe is ambiguous and the cache is the better
/// user of the card) and the freed budget clears the floor.
///
/// Returns `Some(freed_budget_bytes)` to engage the cache with, `None` to
/// keep the decline.
pub fn dense_to_cpu_for_cache(
    decline: &AutoVramCacheDecline,
    cache_capable: bool,
    dense_device_bytes: u64,
    leftover_bytes: u64,
    expert_device_bytes: u64,
    probe_decode_speedup: Option<f64>,
) -> Option<u64> {
    if !matches!(decline, AutoVramCacheDecline::TooSmallResidency(_)) {
        return None;
    }
    if !cache_capable || dense_device_bytes == 0 || expert_device_bytes == 0 {
        return None;
    }
    // The device must not be a GEMM liability: at <1× the dense placement
    // recommendation already moved dense to the CPU (and this helper is
    // only reached with dense on the device); require a clear but not
    // overwhelming win to keep dense on the card today.
    if probe_decode_speedup.is_some_and(|s| s < DENSE_FOR_CACHE_MIN_SPEEDUP) {
        return None;
    }
    let freed = leftover_bytes.saturating_add(dense_device_bytes);
    let (num, den) = AUTO_VRAM_CACHE_MIN_RESIDENCY;
    if freed.saturating_mul(den) < expert_device_bytes.saturating_mul(num) {
        return None;
    }
    Some(freed)
}

/// Decode speedup above which the dense set stays on the device even when
/// moving it would grow the auto expert cache (see [`dense_to_cpu_for_cache`]).
pub const DENSE_FOR_CACHE_MIN_SPEEDUP: f64 = 1.0;

// ─── Dense placement (where the dense set lives) ─────────────────────────────

/// Where a model's dense set — embeddings, norms, attention, routers, shared
/// experts, output — runs when inference is requested on an accelerator.
///
/// These weights are touched on *every* token, so on a backend whose GEMM is
/// faster than CPU-BLAS (big discrete GPUs) they belong on the device.  But a
/// weak integrated GPU / software OpenCL path can be far *slower* than CPU-BLAS
/// (e.g. the Renoir iGPU runs dense OpenCL at ~21 GFLOPS vs ~384 GFLOPS for
/// 16-core BLAS, ~50x worse on attention).  On such systems the best placement
/// keeps the dense set on the CPU and only uses the accelerator where it helps,
/// which is what this knob enables.
///
/// On the CPU device the setting is moot (everything is host memory) and ignored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DensePlacement {
    /// Dense set goes to the requested compute device.  This is the historical
    /// and recommended behaviour on a real accelerator.
    #[default]
    Auto,
    /// The dense set goes to the requested compute device (explicit).
    Device,
    /// The dense set runs on the CPU (CPU-BLAS), even when an accelerator is
    /// requested.  The routed-expert placement is unaffected.  Use this on
    /// systems where the accelerator's GEMM is slower than CPU-BLAS.
    Cpu,
}

impl std::str::FromStr for DensePlacement {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "device" | "gpu" | "accelerator" => Ok(Self::Device),
            "cpu" | "host" | "blas" => Ok(Self::Cpu),
            other => Err(format!(
                "unknown dense placement `{other}` (expected auto, device or cpu)"
            )),
        }
    }
}

/// A resolved dense placement: [`DensePlacement`] minus `Auto`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedDense {
    /// Dense set runs on the accelerator.
    Device,
    /// Dense set runs on the CPU (CPU-BLAS).
    Cpu,
}

/// Decide where the dense set lives.  Pure: every input is a number, so the
/// rule is unit-testable without a device.
///
/// * `Device` / `Cpu` requests are honoured as-is.
/// * `Auto` on the CPU is `Cpu` (moot).  On any accelerator it is `Device`,
///   keeping the historical "dense always on the device" behaviour so a real
///   GPU is unchanged unless the operator opts into `cpu`.
pub fn resolve_dense_placement(
    requested: DensePlacement,
    is_cpu_device: bool,
) -> ResolvedDense {
    if is_cpu_device {
        return ResolvedDense::Cpu;
    }
    match requested {
        DensePlacement::Device => ResolvedDense::Device,
        DensePlacement::Cpu => ResolvedDense::Cpu,
        DensePlacement::Auto => ResolvedDense::Device,
    }
}

// ─── Engram placement (DeepSeek-V4.1) ───────────────────────────────────────

/// Where the DeepSeek-V4.1 Engram n-gram tables live.
///
/// The Engram tables are latency-tolerant hash gathers — a separate residency
/// policy from the ordinary routed experts, which keep their own VRAM/RAM
/// placement.  The tables are always *resolved straight from the mmap mapping*
/// (never folded into a Tier-1 VRAM slot or a Tier-2 host hot-expert slot);
/// the tier here only controls whether a working subset is additionally
/// promoted into RAM (prefixed into the OS page cache so the gather reads
/// resident pages) or left pinned to storage (disk) so pages fault lazily.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EngramTier {
    /// [`EngramResidency::ResolveFromMmap`] by default (disk-pinned); promote a
    /// working subset to RAM only when the available RAM is ample — above
    /// [`ENGRAM_PROMOTE_RAM_FLOOR`].
    #[default]
    Auto,
    /// Always promote the engram working subset to RAM (prefetch the mapped
    /// range at load).
    Ram,
    /// Always pin the engram tables to storage (disk): no promotion, pages
    /// fault in only as the gathers touch them.
    Disk,
}

impl std::str::FromStr for EngramTier {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "ram" | "host" | "cpu" => Ok(Self::Ram),
            "disk" | "storage" | "mmap" => Ok(Self::Disk),
            other => Err(format!(
                "unknown engram tier `{other}` (expected auto, ram or disk)"
            )),
        }
    }
}

/// A resolved engram residency: [`EngramTier`] minus `Auto`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngramResidency {
    /// Resolve the engram tables straight from the mmap mapping; no slot-pool
    /// budget and no RAM promotion.  This is the storage/disk(default) tier.
    ResolveFromMmap,
    /// The tables are still resolved from the mapping, but the working subset
    /// is promoted into RAM (the mapped range is prefetched at load) because
    /// the operator forced it or the RAM budget is ample.
    PromoteToRam,
}

/// Engram / PLE n-gram table residency, reported **separately** from the
/// routed-expert cache.
///
/// The n-gram tables (`deepseek41`'s `engram_embd` and `qwen4exp`'s
/// `per_layer_token_embd`) are latency-tolerant hash gathers an independent
/// placement policy runs, so their residency is never folded into the
/// expert-cache residency numbers.  They are always resolved straight from the
/// CPU mmap mapping (no Tier-1 VRAM slot, no Tier-2 host-slot budget); `tier`
/// records whether a working subset was promoted to RAM (`PromoteToRam`) or
/// pinned to storage (`ResolveFromMmap`, the default).
#[derive(Debug, Clone)]
pub struct EngramResidencyReport {
    /// The resolved residency for this model.
    pub tier: EngramResidency,
    /// Number of n-gram / engram tables carried by this model.
    pub layers: usize,
    /// Total mapped bytes of every table (0 when not mmap-backed).
    pub bytes_total: u64,
    /// Memory resident now, when the kernel reports it (`None` off Linux).
    pub resident_bytes: Option<u64>,
}

/// Host RAM, in bytes, above which the *default* engran tier (`auto`) treats
/// the budget as "ample" and promotes a working subset of the engram tables
/// into RAM.  DeepSeek-V4.1's engram tables are ~189 GiB; with less than this
/// much free RAM leaving the tables to read lazily from disk is the right
/// default, so promoting only above the floor keeps much of the system's RAM
/// for the OS page cache and routine inference state.
pub const ENGRAM_PROMOTE_RAM_FLOOR: u64 = 192 << 30; // 192 GiB

/// Decide how the engram tables should be resident.  Pure: every input is a
/// number, so the rule is unit-testable without a device or a live process.
///
/// The engram tables are *always* resolved straight from the mapping — this
/// function only answers whether to additionally promote a working subset to
/// RAM:
///
/// * `Ram` always promotes (`PromoteToRam`).
/// * `Disk` never promotes (`ResolveFromMmap`).
/// * `Auto` promotes only when the measured available RAM is above
///   [`ENGRAM_PROMOTE_RAM_FLOOR`]; a `None` RAM figure (no probe) stays on
///   disk so memory is never assumed ample without evidence.
pub fn resolve_engram_residency(
    requested: EngramTier,
    available_ram_bytes: Option<u64>,
) -> EngramResidency {
    match requested {
        EngramTier::Ram => EngramResidency::PromoteToRam,
        EngramTier::Disk => EngramResidency::ResolveFromMmap,
        EngramTier::Auto => match available_ram_bytes {
            Some(free) if free > ENGRAM_PROMOTE_RAM_FLOOR => EngramResidency::PromoteToRam,
            _ => EngramResidency::ResolveFromMmap,
        },
    }
}

/// Whether the dense set — which, when not forced to the CPU, goes to the
/// compute device — fits the device's memory with headroom.  Expert placement
/// can only move the routed experts; a budget below this cannot be honoured by
/// any placement, so the engine refuses the load instead of deferring an
/// oversized upload to the first request.
pub fn dense_set_fits(dense_device_bytes: u64, headroom_bytes: u64, budget_bytes: u64) -> bool {
    // An overflowing requirement is "does not fit", never a wrap into fitting.
    dense_device_bytes
        .checked_add(headroom_bytes)
        .is_some_and(|need| need <= budget_bytes)
}

/// Weight bytes the target model keeps on the accelerator a draft model would
/// share: its dense set, the whole routed-expert pool when the loader uploads
/// it there (`pool_on_device`), and a VRAM expert cache's budget when that
/// cache lives on the card (`cache_on_device`).  The two are additive: the
/// Qwen and `deepseek2` loaders build their cache on the expert device next
/// to an uploaded pool, while `deepseek4` never uploads its pool and runs only
/// the cache there.  The draft's fit check adds its own weights to this.
pub fn target_device_weight_bytes(
    dense_bytes: u64,
    expert_bytes: u64,
    pool_on_device: bool,
    cache_on_device: Option<u64>,
) -> u64 {
    let pool = if pool_on_device { expert_bytes } else { 0 };
    dense_bytes
        .saturating_add(pool)
        .saturating_add(cache_on_device.unwrap_or(0))
}

/// How many full copies of `instance_bytes` fit in `free_bytes` once
/// `headroom_bytes` is set aside — the number of model sessions an
/// accelerator can hold when each session carries its own weight copy.
/// Always at least 1 (the first session is loaded regardless) and never more
/// than `cap`.
pub fn instances_for_memory(free_bytes: u64, instance_bytes: u64, headroom_bytes: u64, cap: usize) -> usize {
    if instance_bytes == 0 {
        return cap.max(1);
    }
    let usable = free_bytes.saturating_sub(headroom_bytes);
    let n = (usable / instance_bytes) as usize;
    n.clamp(1, cap.max(1))
}

/// Free and total memory of the compute device in bytes, when the backend
/// can report it.
///
/// * CUDA: `cuMemGetInfo` through cudarc (the `cuda` feature).
/// * Metal: unified memory — the GPU shares system RAM, so the caller's
///   system-RAM figure is the right budget and this returns `None`.
/// * OpenCL: a *discrete* device reports `CL_DEVICE_GLOBAL_MEM_SIZE` as both
///   figures (OpenCL has no free-memory query; the engine's headroom and KV
///   reserve are what absorb the difference).  A device sharing host memory
///   (an iGPU, a CPU runtime such as pocl) returns `None` like Metal: its
///   "global memory" is system RAM, which the caller already budgets.
/// * SYCL: the device's global memory as both figures, as for a discrete
///   OpenCL device (the backend allocates explicit device USM even on an
///   iGPU, so its global memory is the right budget). A SYCL CPU runtime
///   reports system RAM, so it returns `None` like OpenCL CPU runtimes.
/// * CPU / Vulkan: `None`.
pub fn device_memory_info(device: &candle_core::Device) -> Option<(u64, u64)> {
    match device {
        #[cfg(feature = "cuda")]
        candle_core::Device::Cuda(dev) => cuda_memory_info(dev),
        #[cfg(feature = "opencl")]
        candle_core::Device::OpenCl(dev) => {
            if dev.host_unified_memory() {
                return None;
            }
            let total = dev.global_mem_size()?;
            (total > 0).then_some((total, total))
        }
        #[cfg(feature = "sycl")]
        candle_core::Device::Sycl(dev) => {
            if dev.is_cpu_device() {
                return None;
            }
            let total = dev.global_mem_size()?;
            (total > 0).then_some((total, total))
        }
        _ => None,
    }
}

/// Whether [`device_memory_info`] reports *live free VRAM* rather than
/// total capacity. Only CUDA currently exposes free bytes; SYCL and OpenCL
/// return total device memory for both elements of the pair.
pub fn device_reports_free_memory(device: &candle_core::Device) -> bool {
    device.is_cuda()
}

#[cfg(feature = "cuda")]
fn cuda_memory_info(dev: &candle_core::CudaDevice) -> Option<(u64, u64)> {
    use candle_core::cuda::cudarc;
    // cudarc's `CudaContext::mem_get_info` wraps `cuMemGetInfo` for this
    // device's own context, so the figures are for the GPU joshua runs on.
    let stream = dev.cuda_stream();
    let ctx: &std::sync::Arc<cudarc::driver::CudaContext> = stream.context();
    let (free, total) = ctx.mem_get_info().ok()?;
    Some((free as u64, total as u64))
}

/// Geometry the VRAM expert-cache auto sizing needs from a model's header to
/// leave a live session's context state and prefill workspace on the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SessionDeviceGeometry {
    /// Full-attention layers (each owns a KV cache).
    pub attention_layers: u64,
    /// Key + value elements per cached token per attention layer
    /// (`2 * n_kv_head * head_dim`).
    pub kv_elements_per_token: u64,
    /// QSA indexer layers whose raw keys the session stores per token.
    pub indexer_layers: u64,
    /// Indexer key elements stored per token per indexer layer.
    pub indexer_elements_per_token: u64,
    /// Query heads per token (`n_head`): one row per query head per chunk
    /// token in the dense attention score workspace.
    pub query_heads_per_token: u64,
}

impl SessionDeviceGeometry {
    /// Device bytes one session's context state holds at full context (KV rows
    /// for every attention layer plus the QSA indexer's raw keys).
    pub fn context_state_bytes(&self, n_ctx: u64) -> u64 {
        let per_token = self
            .attention_layers
            .saturating_mul(self.kv_elements_per_token)
            .saturating_add(
                self.indexer_layers
                    .saturating_mul(self.indexer_elements_per_token),
            );
        per_token.saturating_mul(4).saturating_mul(n_ctx)
    }

    /// Device bytes one prefill chunk's dense attention workspace needs.
    ///
    /// `crate::attention::cached_attention` materialises a
    /// `[1, n_kv_head, rep * chunk, seq_total]` f32 score tensor and keeps up
    /// to five live copies of it (scores, the scaled copy, the mask sum, the
    /// softmax probabilities and the transposed probabilities for the
    /// accelerator gemm).
    pub fn prefill_workspace_bytes(&self, chunk: u64, n_ctx: u64) -> u64 {
        let one_score = self
            .query_heads_per_token
            .saturating_mul(chunk)
            .saturating_mul(n_ctx)
            .saturating_mul(4);
        one_score.saturating_mul(5)
    }
}

/// Derive [`SessionDeviceGeometry`] from a GGUF header.  `None` unless the
/// architecture is served by the `quantized_qwen` loader (whose layers use
/// the dense `cached_attention` KV layout this geometry describes) and the
/// header carries the attention keys, so callers keep the fixed reserve
/// floor for other architectures (deepseek4's MLA latent rows, candle
/// loaders).
pub fn session_device_geometry(header: &crate::gguf_ext::GgufHeader) -> Option<SessionDeviceGeometry> {
    let arch = crate::model::Architecture::arch_name(&header.metadata)?;
    if !crate::quantized_qwen::ARCHES.contains(&arch.as_str()) {
        return None;
    }
    let m = crate::gguf_meta::Meta::new(&header.metadata, &arch);
    let n_layer = m.u32("block_count").ok()? as usize;
    if n_layer == 0 {
        return None;
    }
    let n_head = m.u32("attention.head_count").ok()? as u64;
    if n_head == 0 {
        return None;
    }
    let n_kv = m.u32_or("attention.head_count_kv", n_head as u32) as u64;
    let n_embd = m.u32("embedding_length").ok()? as u64;
    let head_dim = m
        .u32_or("attention.key_length", 0)
        .max(m.u32_or("attention.value_length", 0)) as u64;
    let head_dim = if head_dim > 0 { head_dim } else { n_embd / n_head };
    let recurrent = m.array_bool("attention.recurrent_layers", n_layer);
    let attention_layers = match recurrent {
        Some(flags) => flags.iter().filter(|&&r| !r).count() as u64,
        None => n_layer as u64,
    };
    let ratios = m.array_u32("attention.compress_ratios", n_layer);
    let indexer_layers = ratios.iter().filter(|&&r| r > 0).count() as u64;
    let indexer_dim = m.u32_or("attention.indexer.key_length", 0) as u64;
    Some(SessionDeviceGeometry {
        attention_layers,
        kv_elements_per_token: 2 * n_kv * head_dim,
        indexer_layers,
        indexer_elements_per_token: indexer_dim,
        query_heads_per_token: n_head,
    })
}

/// Policy controlling the lookup order between a Tier-2 overflow GPU cache and
/// host RAM for experts that miss Tier-1 VRAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OverflowTierOrder {
    /// Choose at load time by comparing measured single-expert CPU RAM latency
    /// against overflow-GPU round-trip latency.
    #[default]
    Auto,
    /// Always consult the overflow GPU before falling back to host RAM.
    BeforeRam,
    /// Check host RAM (`mincore`) first; only consult the overflow GPU when the
    /// expert is not fully resident in host RAM.
    AfterRam,
}

impl std::str::FromStr for OverflowTierOrder {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "before-ram" | "before_ram" | "gpu-first" | "before" => Ok(Self::BeforeRam),
            "after-ram" | "after_ram" | "ram-first" | "after" => Ok(Self::AfterRam),
            other => Err(format!(
                "unknown overflow tier order `{other}` (expected auto, before-ram or after-ram)"
            )),
        }
    }
}

/// Resolved overflow lookup order: [`OverflowTierOrder`] minus `Auto`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedOverflowTierOrder {
    /// Consult the overflow GPU before host RAM.
    BeforeRam,
    /// Check host RAM residency before consulting the overflow GPU.
    AfterRam,
}

impl ResolvedOverflowTierOrder {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::BeforeRam => "before-ram",
            Self::AfterRam => "after-ram",
        }
    }
}

/// Resolve [`OverflowTierOrder`] from optional measured single-expert median
/// latencies (in microseconds).
///
/// * Explicit `BeforeRam` / `AfterRam` policies are honored as-is.
/// * `Auto` picks `AfterRam` when both measurements are finite and
///   `cpu_ram_us <= overflow_gpu_us` (so RAM-resident experts skip a slower
///   or equal bus round-trip); otherwise `BeforeRam` (preserving the original
///   GPU-first behavior when no probe is available or the overflow GPU wins).
pub fn resolve_overflow_tier_order(
    policy: OverflowTierOrder,
    cpu_ram_us: Option<f64>,
    overflow_gpu_us: Option<f64>,
) -> ResolvedOverflowTierOrder {
    match policy {
        OverflowTierOrder::BeforeRam => ResolvedOverflowTierOrder::BeforeRam,
        OverflowTierOrder::AfterRam => ResolvedOverflowTierOrder::AfterRam,
        OverflowTierOrder::Auto => match (cpu_ram_us, overflow_gpu_us) {
            (Some(cpu), Some(gpu)) if cpu.is_finite() && gpu.is_finite() && cpu <= gpu => {
                ResolvedOverflowTierOrder::AfterRam
            }
            _ => ResolvedOverflowTierOrder::BeforeRam,
        },
    }
}

/// Whether the routed experts that do not fit in Tier-1 VRAM exceed available
/// host RAM (meaning releasing Tier-2-resident experts' host pages helps avoid
/// double-caching and page-cache pressure). Returns `false` when RAM is
/// unknown.
pub fn host_ram_overcommitted_for_experts(
    total_expert_bytes: u64,
    tier1_budget_bytes: u64,
    available_ram_bytes: Option<u64>,
) -> bool {
    let Some(avail) = available_ram_bytes else {
        return false;
    };
    total_expert_bytes.saturating_sub(tier1_budget_bytes) > avail
}

/// Device bytes the VRAM expert-cache auto sizing must leave clear for a live
/// session: the full-context KV/indexer state, one prefill chunk's attention
/// workspace, and never less than `floor_bytes` (the fixed KV reserve).
pub fn session_device_reserve_bytes(
    geometry: Option<SessionDeviceGeometry>,
    prefill_chunk: u64,
    n_ctx: u64,
    floor_bytes: u64,
) -> u64 {
    let Some(g) = geometry else {
        return floor_bytes;
    };
    let reserve = g
        .context_state_bytes(n_ctx)
        .saturating_add(g.prefill_workspace_bytes(prefill_chunk, n_ctx));
    reserve.max(floor_bytes)
}

#[cfg(test)]
mod tests {
    use super::target_device_weight_bytes;

    #[test]
    fn target_device_weights_count_device_experts() {
        const G: u64 = 1 << 30;
        // Experts and any cache on the host: only the dense set is on the card.
        assert_eq!(target_device_weight_bytes(2 * G, 8 * G, false, None), 2 * G);
        // Experts on the card: the whole pool counts (Devin's 12 GiB case
        // needs 2 + 8 + draft + headroom, not 2 + draft + headroom).
        assert_eq!(target_device_weight_bytes(2 * G, 8 * G, true, None), 10 * G);
        // A Qwen / deepseek2 cache sits next to the uploaded pool, not in
        // place of it.
        assert_eq!(target_device_weight_bytes(2 * G, 8 * G, true, Some(G)), 11 * G);
        // deepseek4: the pool stays on the host, only the cache is on the card.
        assert_eq!(target_device_weight_bytes(2 * G, 8 * G, false, Some(3 * G)), 5 * G);
        assert_eq!(target_device_weight_bytes(u64::MAX, 1, true, Some(1)), u64::MAX);
    }

    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn cgroup_memory_limits_include_ancestors_and_reclaimable_file_cache() {
        let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
            .unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("joshua-cgroup-{}-{unique}", std::process::id()));
        let parent = root.join("parent");
        let child = parent.join("child");
        std::fs::create_dir_all(&child).unwrap();
        let write = |dir: &std::path::Path, max: &str, current: &str, inactive: &str| {
            std::fs::write(dir.join("memory.max"), max).unwrap();
            std::fs::write(dir.join("memory.current"), current).unwrap();
            std::fs::write(dir.join("memory.stat"), format!("anon 10\ninactive_file {inactive}\n")).unwrap();
        };
        assert_eq!(cgroup_memory_constraints(&root, "/parent/child"), (None, None));
        write(&parent, "1000", "900", "700");
        write(&child, "max", "500", "100");
        assert_eq!(cgroup_memory_constraints(&root, "/parent/child"), (Some(1000), Some(800)));
        write(&child, "600", "500", "100");
        assert_eq!(cgroup_memory_constraints(&root, "/parent/child"), (Some(600), Some(200)));
        write(&parent, "300", "290", "10");
        assert_eq!(cgroup_memory_constraints(&root, "/parent/child"), (Some(300), Some(20)));
        write(&child, "600", "1000", "100");
        assert_eq!(cgroup_memory_constraints(&root, "/parent/child"), (Some(300), Some(0)));
        write(&parent, "max", "900", "700");
        write(&child, "max", "500", "100");
        assert_eq!(cgroup_memory_constraints(&root, "/parent/child"), (None, None));
        write(&root, "100", "90", "10");
        assert_eq!(cgroup_memory_constraints(&root, "/"), (Some(100), Some(20)));
        assert_eq!(cgroup_memory_constraints(&root, "/../escape"), (None, None));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cgroup2_location_follows_the_mount_and_its_root() {
        let info = "\
22 1 0:21 / /proc rw - proc proc rw
30 22 0:26 / /sys/fs/cgroup/memory rw - cgroup cgroup rw,memory
31 22 0:27 / /run/my\\040cgroup rw,nosuid - cgroup2 cgroup2 rw
";
        assert_eq!(
            cgroup2_location(info, "/user.slice/app"),
            Some(("/run/my cgroup".into(), "/user.slice/app".into()))
        );
        let bind = "40 1 0:27 /user.slice /sys/fs/cgroup ro - cgroup2 cgroup2 rw\n";
        assert_eq!(cgroup2_location(bind, "/user.slice/app"), Some(("/sys/fs/cgroup".into(), "/app".into())));
        assert_eq!(cgroup2_location(bind, "/user.slice"), Some(("/sys/fs/cgroup".into(), "/".into())));
        assert_eq!(cgroup2_location(bind, "/user.slicer/app"), None);
        assert_eq!(cgroup2_location("22 1 0:21 / /proc rw - proc proc rw\n", "/"), None);
    }

    #[test]
    fn budget_fits_available_memory() {
        // 8 GiB free, 1 MiB experts, 3/4 usable → 6144 experts.
        let b = expert_budget_for_memory(8 << 30, 1 << 20, 10_000, 0);
        assert_eq!(b, 6144);
    }

    #[test]
    fn device_expert_cache_leaves_only_the_untouched_leftover() {
        // 12 GiB free, 1.1 GiB dense, 1 GiB headroom, 2 GiB KV -> 7.9 GiB cache.
        let b = device_expert_cache_bytes(12 << 30, 1_100 << 20, 1 << 30, 2 << 30);
        assert_eq!(b, (12 << 30) - (1_100 << 20) - (1 << 30) - (2 << 30));
        // Dense + headroom + KV >= free -> 0 (never go negative / overcommit).
        let b0 = device_expert_cache_bytes(3 << 30, 2 << 30, 1 << 30, 1 << 30);
        assert_eq!(b0, 0);
    }

    #[test]
    fn device_expert_slots_fit_uploaded_size_and_cap() {
        // 8 GiB budget, 2 MiB per-expert upload -> 4096 slots, capped at 1000.
        let n = device_expert_slots(8 << 30, 1 << 30, 1 << 30, 1 << 30, 2 << 20, 1000);
        assert_eq!(n, 1000);
        // Uploaded size 1 MiB -> 5120 slots (uncappeduene cap).
        let n2 = device_expert_slots(8 << 30, 1 << 30, 1 << 30, 1 << 30, 1 << 20, 10_000);
        assert_eq!(n2, (5 << 30) / (1 << 20));
    }

    #[test]
    fn budget_reserves_headroom_and_respects_capacity() {
        // 8 GiB free, 2 GiB headroom → 4.5 GiB usable → 4608 experts of 1 MiB.
        let b = expert_budget_for_memory(8 << 30, 1 << 20, 10_000, 2 << 30);
        assert_eq!(b, 4608);
        // Capacity caps the budget.
        let b = expert_budget_for_memory(8 << 30, 1 << 20, 100, 0);
        assert_eq!(b, 100);
    }

    #[test]
    fn budget_handles_degenerate_inputs() {
        assert_eq!(expert_budget_for_memory(1 << 30, 0, 100, 0), 0);
        assert_eq!(expert_budget_for_memory(0, 1 << 20, 100, 0), 0);
        // Headroom larger than free memory.
        assert_eq!(expert_budget_for_memory(1 << 30, 1 << 20, 100, 2 << 30), 0);
    }

    #[test]
    fn adaptive_grows_when_misses_saturate_the_bus() {
        // 40% hits, 1 GiB of misses per step on a 63 GB/s bus ≈ 17 ms/step.
        let b = adaptive_budget(100, 0.40, (1 << 30) as f64, 63.0 * 1e9, 10, 10_000);
        assert_eq!(b, 200, "low hit ratio + busy bus grows the cache");
    }

    #[test]
    fn adaptive_does_not_grow_without_a_bus() {
        // Same misses but no bus (pure CPU): growing cannot help.
        let b = adaptive_budget(100, 0.40, (1 << 30) as f64, 0.0, 10, 10_000);
        assert_eq!(b, 100);
    }

    #[test]
    fn adaptive_shrinks_when_misses_are_rare() {
        let b = adaptive_budget(100, 0.99, (1 << 20) as f64, 63.0 * 1e9, 10, 10_000);
        assert_eq!(b, 50);
        // Never below the floor.
        let b = adaptive_budget(20, 0.99, (1 << 20) as f64, 63.0 * 1e9, 10, 10_000);
        assert_eq!(b, 10);
    }

    #[test]
    fn adaptive_holds_in_the_middle_and_respects_the_cap() {
        assert_eq!(adaptive_budget(100, 0.90, (1 << 20) as f64, 63.0 * 1e9, 10, 10_000), 100);
        // Growth is capped at max_budget.
        assert_eq!(adaptive_budget(6_000, 0.40, (1 << 30) as f64, 63.0 * 1e9, 10, 10_000), 10_000);
        // A huge budget must saturate rather than wrap: usize::MAX / 2 + 10
        // doubled would overflow a plain `* 2` (panic in debug, wrap below
        // the floor in release).
        assert_eq!(
            adaptive_budget(usize::MAX / 2 + 10, 0.40, (1 << 30) as f64, 63.0 * 1e9, 10, usize::MAX),
            usize::MAX,
            "saturating growth must not wrap"
        );
        // A zero cap disables the cache entirely.
        assert_eq!(adaptive_budget(100, 0.40, (1 << 30) as f64, 63.0 * 1e9, 0, 0), 0);
    }

    // ── Expert placement ────────────────────────────────────────────────

    const GIB: u64 = 1 << 30;

    fn gpu(free: Option<u64>) -> DeviceProfile {
        DeviceProfile { is_cpu: false, dense_only: false, free_bytes: free }
    }

    #[test]
    fn placement_parses_aliases() {
        assert_eq!("auto".parse::<ExpertPlacement>().unwrap(), ExpertPlacement::Auto);
        assert_eq!("Device".parse::<ExpertPlacement>().unwrap(), ExpertPlacement::Device);
        assert_eq!("gpu".parse::<ExpertPlacement>().unwrap(), ExpertPlacement::Device);
        assert_eq!("host".parse::<ExpertPlacement>().unwrap(), ExpertPlacement::Host);
        assert_eq!("cpu".parse::<ExpertPlacement>().unwrap(), ExpertPlacement::Host);
        assert!("sideways".parse::<ExpertPlacement>().is_err());
    }

    #[test]
    fn placement_on_cpu_is_always_host() {
        let cpu = DeviceProfile { is_cpu: true, dense_only: false, free_bytes: Some(100 * GIB) };
        for req in [ExpertPlacement::Auto, ExpertPlacement::Device, ExpertPlacement::Host] {
            assert_eq!(resolve_expert_placement(req, cpu, GIB, GIB, 0), ResolvedPlacement::Host);
        }
    }

    #[test]
    fn placement_explicit_requests_are_honoured() {
        // Even a model that plainly does not fit goes to the device on request…
        assert_eq!(
            resolve_expert_placement(ExpertPlacement::Device, gpu(Some(4 * GIB)), 8 * GIB, 60 * GIB, GIB),
            ResolvedPlacement::Device
        );
        // …and a tiny model stays on the host on request.
        assert_eq!(
            resolve_expert_placement(ExpertPlacement::Host, gpu(Some(80 * GIB)), GIB, GIB, GIB),
            ResolvedPlacement::Host
        );
    }

    #[test]
    fn placement_auto_follows_the_memory_probe() {
        // Qwen3-30B-A3B Q4_K_M on a 12 GiB card: dense ~1 GiB + experts ~17 GiB.
        assert_eq!(
            resolve_expert_placement(ExpertPlacement::Auto, gpu(Some(12 * GIB)), GIB, 17 * GIB, GIB),
            ResolvedPlacement::Host
        );
        // The same model on a 24 GiB card fits with headroom.
        assert_eq!(
            resolve_expert_placement(ExpertPlacement::Auto, gpu(Some(24 * GIB)), GIB, 17 * GIB, GIB),
            ResolvedPlacement::Device
        );
        // Exactly at the limit still fits; one byte over does not.
        assert_eq!(
            resolve_expert_placement(ExpertPlacement::Auto, gpu(Some(19 * GIB)), GIB, 17 * GIB, GIB),
            ResolvedPlacement::Device
        );
        assert_eq!(
            resolve_expert_placement(ExpertPlacement::Auto, gpu(Some(19 * GIB - 1)), GIB, 17 * GIB, GIB),
            ResolvedPlacement::Host
        );
    }

    #[test]
    fn placement_auto_without_a_probe_keeps_the_historical_layout() {
        assert_eq!(
            resolve_expert_placement(ExpertPlacement::Auto, gpu(None), GIB, 100 * GIB, GIB),
            ResolvedPlacement::Device
        );
    }

    #[test]
    fn placement_auto_on_a_dense_only_backend_is_host() {
        let ocl = DeviceProfile { is_cpu: false, dense_only: true, free_bytes: Some(1000 * GIB) };
        assert_eq!(
            resolve_expert_placement(ExpertPlacement::Auto, ocl, GIB, GIB, 0),
            ResolvedPlacement::Host
        );
    }

    #[test]
    fn placement_handles_overflowing_sizes() {
        assert_eq!(
            resolve_expert_placement(ExpertPlacement::Auto, gpu(Some(u64::MAX)), u64::MAX, u64::MAX, u64::MAX),
            ResolvedPlacement::Device,
            "saturating add must not wrap below the probe"
        );
    }

    #[test]
    fn dense_set_fit_is_checked_with_headroom() {
        assert!(dense_set_fits(6 * GIB, GIB, 7 * GIB));
        assert!(!dense_set_fits(6 * GIB, GIB, 7 * GIB - 1));
        assert!(!dense_set_fits(6 * GIB, GIB, 4 * GIB));
        assert!(!dense_set_fits(u64::MAX, GIB, u64::MAX), "saturating add must not wrap into a fit");
    }

    #[test]
    fn instances_for_memory_counts_whole_copies() {
        // 24 GiB free, 1 GiB headroom, 5 GiB per instance → 4 sessions.
        assert_eq!(instances_for_memory(24 * GIB, 5 * GIB, GIB, 8), 4);
        // Capped by the pool limit.
        assert_eq!(instances_for_memory(24 * GIB, GIB, 0, 2), 2);
        // Never below one, even when nothing fits.
        assert_eq!(instances_for_memory(GIB, 5 * GIB, GIB, 8), 1);
        // Unknown instance size: no constraint.
        assert_eq!(instances_for_memory(GIB, 0, 0, 3), 3);
        assert_eq!(instances_for_memory(GIB, 0, 0, 0), 1);
    }
    // ── Auto-engaged VRAM expert cache (#110) ───────────────────────────

    fn auto_request(
        cache_budget: Option<u64>,
        expert_bytes: u64,
        probe: Option<f64>,
    ) -> Result<(), AutoVramCacheDecline> {
        auto_vram_expert_cache(
            ExpertPlacement::Auto,
            ResolvedPlacement::Host,
            true,
            cache_budget,
            expert_bytes,
            probe,
        )
    }

    /// The engaged case: a leftover that holds well over the residency floor
    /// on a device that decodes faster than CPU-BLAS.
    #[test]
    fn auto_vram_cache_engages_on_a_meaningful_budget() {
        // 24 GiB card, 9.7 GiB dense on the device, 2 GiB headroom+scratch,
        // 1 GiB KV → ~11.3 GiB left against a 72 GiB expert pool ≈ 15%.
        let leftover = device_expert_cache_bytes(24 * GIB, 9_700 << 20, 2 * GIB, GIB);
        assert_eq!(leftover, (24 * GIB) - (9_700 << 20) - 2 * GIB - GIB);
        auto_request(Some(leftover), 72 * GIB, Some(2.0)).expect("engage");
        // No probe verdict (the probe was skipped): the size rule decides.
        auto_request(Some(leftover), 72 * GIB, None).expect("engage without a probe");
        // Exactly at the floor (1/64 since the 5% floor blocked caches that
        // measurably help on DeepSeek-V4's ~201 GiB pool) engages, and
        // exactly "not slower than CPU" (1.0x) engages; one expert byte
        // short declines.  On a 72 000 MiB pool the floor is 1125 MiB.
        auto_request(Some(1_125 << 20), 72_000 << 20, Some(1.0)).expect("engage at the floor");
        let err = auto_request(Some(1_124 << 20), 72_000 << 20, Some(1.0)).unwrap_err();
        assert!(
            matches!(err, AutoVramCacheDecline::TooSmallResidency(1)),
            "one byte short of the floor: {err:?}"
        );
    }

    /// The B50 shape from the #110 discussion: a ~2.3 GiB leftover against a
    /// ~72 GiB expert pool (3% residency) must stay all-host, and a device
    /// that decodes slower than CPU-BLAS stays all-host even with a large
    /// leftover.
    #[test]
    fn auto_vram_cache_keeps_host_when_the_cache_is_not_worth_it() {
        // The B50's ~2.3 GiB leftover (3% of a 72 GiB pool) now engages
        // under the 1/64 floor: with #114's hot-set protection a cache that
        // holds a routing working set converges and helps (measured on
        // DeepSeek-V4.1's ~201 GiB pool).  A budget still below the floor
        // (e.g. 0.5% of the pool) declines; a device slower than CPU-BLAS on
        // decode never engages, however large the leftover (0.39x below).
        auto_request(Some(2_300 << 20), 72_000 << 20, Some(2.0)).expect("3% of the pool now engages");
        let err = auto_request(Some(360 << 20), 72_000 << 20, Some(2.0)).unwrap_err();
        assert!(
            matches!(err, AutoVramCacheDecline::TooSmallResidency(0)),
            "0.5% residency is below the 1/64 floor: {err:?}"
        );
        // A device slower than CPU-BLAS on decode never engages, however
        // large the leftover (the Arc dense-decode measurement was 0.39x).
        let err = auto_request(Some(72 * GIB), 72 * GIB, Some(0.39)).unwrap_err();
        assert!(
            matches!(err, AutoVramCacheDecline::DeviceSlower(s) if (s - 0.39).abs() < 1e-9),
            "{err:?}"
        );
    }

    /// The explicit opt-outs and the not-applicable states.
    #[test]
    fn auto_vram_cache_honours_explicit_choices_and_states() {
        // An explicit `host` request is the documented opt-out.
        assert_eq!(
            auto_vram_expert_cache(
                ExpertPlacement::Host,
                ResolvedPlacement::Host,
                true,
                Some(72 * GIB),
                72 * GIB,
                None,
            ),
            Err(AutoVramCacheDecline::NotAuto)
        );
        // A device placement never engages (the experts are already there).
        assert_eq!(
            auto_vram_expert_cache(
                ExpertPlacement::Auto,
                ResolvedPlacement::Device,
                true,
                Some(72 * GIB),
                72 * GIB,
                None,
            ),
            Err(AutoVramCacheDecline::NotHost)
        );
        // An architecture without a device expert form never engages.
        assert_eq!(
            auto_vram_expert_cache(
                ExpertPlacement::Auto,
                ResolvedPlacement::Host,
                false,
                Some(72 * GIB),
                72 * GIB,
                None,
            ),
            Err(AutoVramCacheDecline::NotCacheCapable)
        );
        // No budget (no probe, no --vram-budget), no experts, no leftover.
        assert_eq!(
            auto_request(None, 72 * GIB, None),
            Err(AutoVramCacheDecline::NoBudget)
        );
        assert_eq!(
            auto_request(Some(GIB), 0, None),
            Err(AutoVramCacheDecline::NoExperts)
        );
        assert_eq!(
            auto_request(Some(0), 72 * GIB, None),
            Err(AutoVramCacheDecline::ZeroLeftover)
        );
        // Only the non-applicable declines are silent; the rest are logged.
        assert!(!AutoVramCacheDecline::NotAuto.applicable());
        assert!(!AutoVramCacheDecline::NotHost.applicable());
        assert!(!AutoVramCacheDecline::NotCacheCapable.applicable());
        assert!(AutoVramCacheDecline::TooSmallResidency(3).applicable());
        assert!(AutoVramCacheDecline::DeviceSlower(0.39).applicable());
        // The decline text names the measured figures.
        assert!(AutoVramCacheDecline::TooSmallResidency(3)
            .describe()
            .contains("3%"));
        assert!(AutoVramCacheDecline::DeviceSlower(0.39)
            .describe()
            .contains("0.39x"));
    }

    /// The residency comparison saturates instead of wrapping: a huge budget
    /// against a small expert pool engages, never declines through overflow.
    #[test]
    fn auto_vram_cache_residency_handles_huge_inputs() {
        auto_request(Some(u64::MAX), GIB, None).expect("a huge budget engages");
        // The percent fits u64 even for the largest budgets.
        let err = auto_request(Some(1 << 20), u64::MAX, None).unwrap_err();
        assert!(
            matches!(err, AutoVramCacheDecline::TooSmallResidency(0)),
            "{err:?}"
        );
    }

    /// The #114 dense tie-in: a TooSmallResidency decline whose dense set
    /// on the card is what squeezes the leftover moves dense to CPU-BLAS
    /// when that clears the floor and the device's dense GEMM is not the
    /// point of the card.
    #[test]
    fn dense_moves_to_cpu_to_grow_the_cache_over_the_floor() {
        // A 0.8 GiB leftover on a 72 GiB pool is ~1.1% — under the 1/64 floor
        // (1.125 GiB), so it declines on residency.
        let leftover = (800 << 20) as u64; // 0.8 GiB
        let decline = auto_request(Some(leftover), 72 * GIB, Some(1.8)).unwrap_err();
        assert!(matches!(
            decline,
            AutoVramCacheDecline::TooSmallResidency(1)
        ));
        // Freeing a dense set that clears the floor (~2.5% collectively)
        // engages.  floor = 72 GiB/64 = 1.125 GiB; 0.8 + 0.5 = 1.3 GiB.
        let freed =
            dense_to_cpu_for_cache(&decline, true, 500 << 20, leftover, 72 * GIB, Some(1.8))
                .expect("freed dense clears the floor");
        assert_eq!(freed, leftover + (500 << 20));
        // The dense recommendation itself would have picked CPU (<1.5x),
        // so this helper is only reached at >= 1x; below 1x it stays out.
        assert_eq!(
            dense_to_cpu_for_cache(&decline, true, 500 << 20, leftover, 72 * GIB, Some(0.9)),
            None,
            "a device slower than CPU-BLAS must not buy the dense move"
        );
        // Freed memory that still misses the floor keeps the decline: freeing
        // only 0.2 GiB leaves 1.0 GiB < the 1.125 GiB floor.
        assert_eq!(
            dense_to_cpu_for_cache(&decline, true, 200 << 20, leftover, 72 * GIB, Some(1.8)),
            None,
            "a sub-GiB dense set does not clear the floor even freed"
        );
        // Only a residency decline triggers it.
        assert_eq!(
            dense_to_cpu_for_cache(
                &AutoVramCacheDecline::DeviceSlower(0.39),
                true,
                9_730 << 20,
                leftover,
                72 * GIB,
                Some(1.8),
            ),
            None,
        );
        // And the not-cache-capable state never moves dense.
        assert_eq!(
            dense_to_cpu_for_cache(&decline, false, 9_730 << 20, leftover, 72 * GIB, Some(1.8)),
            None,
        );
    }

    // ── Engram placement ─────────────────────────────────────────────────

    #[test]
    fn engram_tier_parses_and_rejects() {
        assert_eq!("auto".parse::<EngramTier>().unwrap(), EngramTier::Auto);
        assert_eq!("Auto".parse::<EngramTier>().unwrap(), EngramTier::Auto);
        assert_eq!("ram".parse::<EngramTier>().unwrap(), EngramTier::Ram);
        assert_eq!("host".parse::<EngramTier>().unwrap(), EngramTier::Ram);
        assert_eq!("disk".parse::<EngramTier>().unwrap(), EngramTier::Disk);
        assert_eq!("storage".parse::<EngramTier>().unwrap(), EngramTier::Disk);
        assert!("sideways".parse::<EngramTier>().is_err());
    }

    /// Default (auto) keeps the engram tables on the slot-free mmap mapping
    /// (disk-pinned) and never promotes without ample RAM.
    #[test]
    fn engram_auto_resolves_from_mmap_default_and_without_ample_ram() {
        // No RAM figure (no probe): stay on disk — never assume ample.
        assert_eq!(
            resolve_engram_residency(EngramTier::Auto, None),
            EngramResidency::ResolveFromMmap
        );
        // Below the ample floor: disk-pinned default.
        assert_eq!(
            resolve_engram_residency(EngramTier::Auto, Some(ENGRAM_PROMOTE_RAM_FLOOR)),
            EngramResidency::ResolveFromMmap
        );
        assert_eq!(
            resolve_engram_residency(EngramTier::Auto, Some(16 << 30)),
            EngramResidency::ResolveFromMmap
        );
    }

    /// `auto` promotes to RAM only when the measured RAM is above the ample
    /// floor (~192 GiB).
    #[test]
    fn engram_auto_promotes_only_when_ram_is_ample() {
        assert_eq!(
            resolve_engram_residency(EngramTier::Auto, Some(ENGRAM_PROMOTE_RAM_FLOOR + 1)),
            EngramResidency::PromoteToRam
        );
        assert_eq!(
            resolve_engram_residency(EngramTier::Auto, Some(256 << 30)),
            EngramResidency::PromoteToRam
        );
        // The floor itself is "not ample": promotion needs to be strictly above.
        assert_eq!(
            resolve_engram_residency(EngramTier::Auto, Some(ENGRAM_PROMOTE_RAM_FLOOR)),
            EngramResidency::ResolveFromMmap
        );
    }

    /// `ram` forces RAM promotion (without needing ample RAM) and `disk`
    /// always pins to storage regardless of the RAM budget.
    #[test]
    fn engram_ram_and_disk_force_residency() {
        for ram in [None, Some(0), Some(1 << 30), Some(ENGRAM_PROMOTE_RAM_FLOOR + (1 << 30))] {
            assert_eq!(
                resolve_engram_residency(EngramTier::Ram, ram),
                EngramResidency::PromoteToRam,
                "ram forces promotion regardless of {ram:?}"
            );
            assert_eq!(
                resolve_engram_residency(EngramTier::Disk, ram),
                EngramResidency::ResolveFromMmap,
                "disk always pins to storage regardless of {ram:?}"
            );
        }
    }
}

#[cfg(test)]
mod session_device_reserve_tests {
    use super::*;
    use candle_core::quantized::gguf_file::Value;
    use std::collections::HashMap;

    fn header(md: Vec<(&str, Value)>) -> crate::gguf_ext::GgufHeader {
        crate::gguf_ext::GgufHeader {
            version: 3,
            metadata: md.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
            tensors: HashMap::new(),
            tensor_data_offset: 0,
        }
    }

    fn u(n: u64) -> Value {
        Value::U64(n)
    }

    #[test]
    fn qwen4_geometry_matches_the_35b_header() {
        // Qwen4-35B-A3B: 41 blocks, full attention every 4th layer + MTP,
        // 16 query heads, 2 KV heads, 256-dim heads, 4 indexer heads x 128.
        let recurrent: Vec<Value> = (0..41)
            .map(|i| Value::Bool(!(i % 4 == 3 || i == 40)))
            .collect();
        let ratios: Vec<Value> = (0..41)
            .map(|i| Value::U32(if i % 4 == 3 || i == 40 { 4 } else { 0 }))
            .collect();
        let h = header(vec![
            ("general.architecture", Value::String("qwen4exp".into())),
            ("qwen4exp.block_count", u(41)),
            ("qwen4exp.attention.head_count", u(16)),
            ("qwen4exp.attention.head_count_kv", u(2)),
            ("qwen4exp.attention.key_length", u(256)),
            ("qwen4exp.embedding_length", u(2048)),
            ("qwen4exp.attention.indexer.key_length", u(128)),
            ("qwen4exp.attention.recurrent_layers", Value::Array(recurrent)),
            ("qwen4exp.attention.compress_ratios", Value::Array(ratios)),
        ]);
        let g = session_device_geometry(&h).expect("qwen4 geometry");
        assert_eq!(g.attention_layers, 11);
        assert_eq!(g.kv_elements_per_token, 2 * 2 * 256);
        assert_eq!(g.indexer_layers, 11);
        assert_eq!(g.indexer_elements_per_token, 128);
        assert_eq!(g.query_heads_per_token, 16);
        // Full 16k context: 11·1024·4·16384 (KV) + 11·128·4·16384 (indexer).
        assert_eq!(g.context_state_bytes(16384), 11 * (1024 + 128) * 4 * 16384);
        // A 1024-token chunk over 4096 cached rows = five 256 MiB score tensors.
        assert_eq!(
            g.prefill_workspace_bytes(1024, 4096),
            16 * 1024 * 4096 * 4 * 5
        );
        // 4k context, 1024 chunk: 1.25 GiB workspace far above the old floor.
        let r = session_device_reserve_bytes(Some(g), 1024, 4096, 1 << 30);
        assert!(r > 1 << 30);
        assert_eq!(r, g.context_state_bytes(4096) + g.prefill_workspace_bytes(1024, 4096));
    }

    #[test]
    fn missing_geometry_keeps_the_floor() {
        let h = header(vec![("general.architecture", Value::String("llama".into()))]);
        assert_eq!(session_device_geometry(&h), None);
        assert_eq!(session_device_reserve_bytes(None, 1024, 16384, 1 << 30), 1 << 30);
    }

    #[test]
    fn non_qwen_architectures_keep_the_floor() {
        // deepseek4's KV is an MLA latent row, not the dense 2*n_kv*hd layout.
        let h = header(vec![
            ("general.architecture", Value::String("deepseek4".into())),
            ("deepseek4.block_count", u(4)),
            ("deepseek4.attention.head_count", u(8)),
            ("deepseek4.embedding_length", u(512)),
            ("deepseek4.attention.key_length", u(64)),
        ]);
        assert_eq!(session_device_geometry(&h), None);
    }

    #[test]
    fn non_hybrid_qwen_has_no_recurrent_layers() {
        let h = header(vec![
            ("general.architecture", Value::String("qwen3moe".into())),
            ("qwen3moe.block_count", u(4)),
            ("qwen3moe.attention.head_count", u(8)),
            ("qwen3moe.attention.head_count_kv", u(2)),
            ("qwen3moe.embedding_length", u(512)),
        ]);
        let g = session_device_geometry(&h).unwrap();
        assert_eq!(g.attention_layers, 4);
        assert_eq!(g.kv_elements_per_token, 2 * 2 * 64);
        assert_eq!(g.indexer_layers, 0);
        assert_eq!(g.query_heads_per_token, 8);
    }

    #[test]
    fn overflow_tier_order_parses_and_resolves() {
        assert_eq!("auto".parse::<OverflowTierOrder>().unwrap(), OverflowTierOrder::Auto);
        assert_eq!(
            "before-ram".parse::<OverflowTierOrder>().unwrap(),
            OverflowTierOrder::BeforeRam
        );
        assert_eq!(
            "after_ram".parse::<OverflowTierOrder>().unwrap(),
            OverflowTierOrder::AfterRam
        );
        assert!("sideways".parse::<OverflowTierOrder>().is_err());

        assert_eq!(ResolvedOverflowTierOrder::BeforeRam.as_str(), "before-ram");
        assert_eq!(ResolvedOverflowTierOrder::AfterRam.as_str(), "after-ram");

        // Explicit policies override probes.
        assert_eq!(
            resolve_overflow_tier_order(OverflowTierOrder::BeforeRam, Some(10.0), Some(1000.0)),
            ResolvedOverflowTierOrder::BeforeRam
        );
        assert_eq!(
            resolve_overflow_tier_order(OverflowTierOrder::AfterRam, Some(1000.0), Some(10.0)),
            ResolvedOverflowTierOrder::AfterRam
        );

        // Auto picks AfterRam when CPU RAM is faster or tied, BeforeRam when GPU-2 wins or unknown.
        assert_eq!(
            resolve_overflow_tier_order(OverflowTierOrder::Auto, Some(80.0), Some(150.0)),
            ResolvedOverflowTierOrder::AfterRam
        );
        assert_eq!(
            resolve_overflow_tier_order(OverflowTierOrder::Auto, Some(100.0), Some(100.0)),
            ResolvedOverflowTierOrder::AfterRam
        );
        assert_eq!(
            resolve_overflow_tier_order(OverflowTierOrder::Auto, Some(200.0), Some(90.0)),
            ResolvedOverflowTierOrder::BeforeRam
        );
        assert_eq!(
            resolve_overflow_tier_order(OverflowTierOrder::Auto, None, None),
            ResolvedOverflowTierOrder::BeforeRam
        );
        assert_eq!(
            resolve_overflow_tier_order(OverflowTierOrder::Auto, Some(f64::NAN), Some(90.0)),
            ResolvedOverflowTierOrder::BeforeRam
        );
        assert_eq!(
            resolve_overflow_tier_order(OverflowTierOrder::Auto, Some(90.0), Some(f64::INFINITY)),
            ResolvedOverflowTierOrder::BeforeRam
        );
    }

    #[test]
    fn host_ram_overcommit_check_accounts_for_tier1() {
        const G: u64 = 1 << 30;
        assert!(!host_ram_overcommitted_for_experts(100 * G, 20 * G, None));
        assert!(host_ram_overcommitted_for_experts(100 * G, 20 * G, Some(60 * G)));
        assert!(!host_ram_overcommitted_for_experts(100 * G, 20 * G, Some(80 * G)));
        assert!(!host_ram_overcommitted_for_experts(100 * G, 20 * G, Some(100 * G)));
        assert!(!host_ram_overcommitted_for_experts(16 * G, 24 * G, Some(1 * G)));
    }
}
