//! NUMA-aware memory placement and worker pinning (opt-in, Linux only).
//!
//! On a multi-node host (dual-socket EPYC, or one EPYC socket booted with
//! NPS2/NPS4), every page lands on the node of the thread that first touches
//! it.  Joshua faults weights in lazily from one loader thread and a
//! work-stealing pool, so in practice most of the model, the KV cache and the
//! page cache pile up on one node.  Decode is memory-bandwidth bound, so the
//! other nodes' memory controllers sit idle while every core streams across
//! the inter-socket / Infinity Fabric link.
//!
//! `JOSHUA_NUMA` selects a policy:
//!
//! * `off` / unset — leave the kernel defaults alone (default).
//! * `interleave`  — interleave every new page of the process (heap, KV cache,
//!   anonymous huge-page model copies, and page-cache fills of the model file)
//!   round-robin over all memory nodes, so reads use every memory controller.
//! * `distribute`  — `interleave`, plus pin worker `i` of each compute pool to
//!   its own physical core, spreading workers round-robin over the nodes so a
//!   short pool still draws on every node's bandwidth, and threads never
//!   migrate mid-matmul.
//! * `node:N` (or `isolate:N`) — keep the process on node `N`: memory bound
//!   there and every thread confined to its CPUs.  Useful to measure one node,
//!   or to run one instance per node.
//!
//! On a single-node host every mode is a logged no-op.
//!
//! The policy only places pages allocated after it is set.  Model pages that
//! an earlier run left in the page cache stay where they are, so after first
//! enabling the policy drop the caches once
//! (`sync; echo 3 | sudo tee /proc/sys/vm/drop_caches`).  [`report_mapping`]
//! samples the resident model pages at load and warns when they are lopsided.
//!
//! Apply [`apply_process_policy`] on the main thread before any other thread
//! exists (in particular before the tokio runtime is built): the memory
//! policy and the CPU mask are inherited by threads created afterwards, never
//! by threads that already exist.

use std::sync::OnceLock;

/// Requested placement policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NumaMode {
    Off,
    Interleave,
    Distribute,
    Isolate(u32),
}

impl NumaMode {
    /// Parse a `JOSHUA_NUMA` value.  `None` means the value is unrecognised.
    pub fn parse(s: &str) -> Option<Self> {
        let s = s.trim().to_ascii_lowercase();
        match s.as_str() {
            "" | "0" | "off" | "false" | "no" | "none" => Some(Self::Off),
            "interleave" | "1" | "on" => Some(Self::Interleave),
            "distribute" | "spread" => Some(Self::Distribute),
            _ => {
                let n = s
                    .strip_prefix("node:")
                    .or_else(|| s.strip_prefix("isolate:"))
                    .or_else(|| s.strip_prefix("node"))?;
                n.trim().parse::<u32>().ok().map(Self::Isolate)
            }
        }
    }

    /// Read the mode from `JOSHUA_NUMA` (default off; unknown values warn and
    /// fall back to off).
    pub fn from_env() -> Self {
        match std::env::var("JOSHUA_NUMA") {
            Err(_) => Self::Off,
            Ok(v) => Self::parse(&v).unwrap_or_else(|| {
                tracing::warn!(
                    "JOSHUA_NUMA={v:?} not understood (want off, interleave, distribute or node:N); NUMA placement left off"
                );
                Self::Off
            }),
        }
    }
}

/// One NUMA node: its id and its online CPUs grouped by physical core
/// (each inner vec lists one core's SMT siblings, lowest first).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Node {
    pub id: u32,
    pub cores: Vec<Vec<u32>>,
}

/// Nodes that have memory, with the CPUs this process may run on.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Topology {
    pub nodes: Vec<Node>,
    /// Memory nodes, including CPU-less ones (CXL / HBM expanders).
    pub memory_nodes: Vec<u32>,
}

impl Topology {
    /// Read the topology from sysfs, restricted to `allowed` CPUs when given.
    #[cfg(target_os = "linux")]
    pub fn detect(allowed: Option<&[u32]>) -> Option<Self> {
        let root = std::path::Path::new("/sys/devices/system/node");
        let read = |p: &str| std::fs::read_to_string(root.join(p)).ok();
        let memory_nodes = parse_list(read("has_memory")?.trim())?;
        let cpu_nodes = read("has_cpu")
            .and_then(|s| parse_list(s.trim()))
            .unwrap_or_default();
        let mut nodes = Vec::new();
        for id in cpu_nodes {
            let Some(list) = read(&format!("node{id}/cpulist")) else {
                continue;
            };
            let mut cpus = parse_list(list.trim()).unwrap_or_default();
            if let Some(allowed) = allowed {
                cpus.retain(|c| allowed.contains(c));
            }
            if cpus.is_empty() {
                continue;
            }
            nodes.push(Node {
                id,
                cores: group_siblings(&cpus, |cpu| {
                    let p =
                        format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
                    std::fs::read_to_string(p)
                        .ok()
                        .and_then(|s| parse_list(s.trim()))
                }),
            });
        }
        Some(Self {
            nodes,
            memory_nodes,
        })
    }

    #[cfg(not(target_os = "linux"))]
    pub fn detect(_allowed: Option<&[u32]>) -> Option<Self> {
        None
    }

    /// The CPU each pinned worker gets, in worker-index order: the first
    /// thread of every physical core, round-robin over nodes (node A core 0,
    /// node B core 0, node A core 1, ...), then the SMT siblings the same way.
    /// Workers past the end wrap around.
    pub fn worker_slots(&self) -> Vec<u32> {
        let max_threads = self
            .nodes
            .iter()
            .flat_map(|n| n.cores.iter().map(Vec::len))
            .max()
            .unwrap_or(0);
        let max_cores = self.nodes.iter().map(|n| n.cores.len()).max().unwrap_or(0);
        let mut out = Vec::new();
        for t in 0..max_threads {
            for c in 0..max_cores {
                for node in &self.nodes {
                    if let Some(cpu) = node.cores.get(c).and_then(|core| core.get(t)) {
                        out.push(*cpu);
                    }
                }
            }
        }
        out
    }
}

/// Group `cpus` into physical cores using `siblings(cpu)` (the kernel's
/// `thread_siblings_list`); CPUs whose siblings are unknown stand alone.
fn group_siblings(cpus: &[u32], siblings: impl Fn(u32) -> Option<Vec<u32>>) -> Vec<Vec<u32>> {
    let mut seen = Vec::new();
    let mut cores = Vec::new();
    for &cpu in cpus {
        if seen.contains(&cpu) {
            continue;
        }
        let mut core: Vec<u32> = siblings(cpu)
            .unwrap_or_else(|| vec![cpu])
            .into_iter()
            .filter(|c| cpus.contains(c))
            .collect();
        if !core.contains(&cpu) {
            core.push(cpu);
        }
        core.sort_unstable();
        core.dedup();
        seen.extend_from_slice(&core);
        cores.push(core);
    }
    cores
}

/// Parse a kernel CPU/node list such as `0-3,8,10-11`.
pub fn parse_list(s: &str) -> Option<Vec<u32>> {
    let mut out = Vec::new();
    if s.is_empty() {
        return Some(out);
    }
    for part in s.split(',') {
        let part = part.trim();
        if let Some((lo, hi)) = part.split_once('-') {
            let lo: u32 = lo.trim().parse().ok()?;
            let hi: u32 = hi.trim().parse().ok()?;
            if hi < lo {
                return None;
            }
            out.extend(lo..=hi);
        } else {
            out.push(part.parse().ok()?);
        }
    }
    out.sort_unstable();
    out.dedup();
    Some(out)
}

const MASK_WORDS: usize = 16; // 1024 bits, the kernel's default MAX_NUMNODES/NR_CPUS cap

/// A bitmask of `words` 64-bit words with `ids` set (`None` if one doesn't fit).
fn bitmask(ids: &[u32], words: usize) -> Option<Vec<u64>> {
    let mut bits = vec![0u64; words];
    for &id in ids {
        let id = id as usize;
        if id >= words * 64 {
            return None;
        }
        bits[id / 64] |= 1u64 << (id % 64);
    }
    Some(bits)
}

/// Worker slots chosen by `distribute`; empty when pinning is off.
static SLOTS: OnceLock<Vec<u32>> = OnceLock::new();
static MODE: OnceLock<NumaMode> = OnceLock::new();

/// The active mode (off until [`apply_process_policy`] ran).
pub fn mode() -> NumaMode {
    MODE.get().copied().unwrap_or(NumaMode::Off)
}

/// Set the process memory policy and CPU mask from `JOSHUA_NUMA`.
///
/// Call once from `main` before any other thread is spawned.  Returns the
/// mode actually applied (off when the host has a single node or a syscall
/// failed).
pub fn apply_process_policy() -> NumaMode {
    let requested = NumaMode::from_env();
    let applied = apply(requested);
    let _ = MODE.set(applied);
    applied
}

#[cfg(target_os = "linux")]
fn apply(requested: NumaMode) -> NumaMode {
    if requested == NumaMode::Off {
        return NumaMode::Off;
    }
    // Without the inherited CPU mask, pinning could widen a `taskset` mask,
    // so the pinning modes need it.
    let allowed = current_affinity();
    if allowed.is_none() && matches!(requested, NumaMode::Isolate(_)) {
        tracing::warn!("JOSHUA_NUMA: could not read this process's CPU mask; left off");
        return NumaMode::Off;
    }
    let Some(topo) = Topology::detect(allowed.as_deref()) else {
        tracing::warn!("JOSHUA_NUMA: could not read /sys/devices/system/node; left off");
        return NumaMode::Off;
    };
    if topo.memory_nodes.len() < 2 && !matches!(requested, NumaMode::Isolate(_)) {
        tracing::info!(
            "JOSHUA_NUMA: one memory node ({:?}); nothing to place. A single-socket EPYC needs NPS2/NPS4 in the BIOS to expose more",
            topo.memory_nodes
        );
        return NumaMode::Off;
    }
    match requested {
        NumaMode::Off => NumaMode::Off,
        NumaMode::Interleave | NumaMode::Distribute => {
            if let Err(e) = set_mempolicy(MPOL_INTERLEAVE, &topo.memory_nodes) {
                tracing::warn!("JOSHUA_NUMA: set_mempolicy(INTERLEAVE) failed: {e}; left off");
                return NumaMode::Off;
            }
            if requested == NumaMode::Distribute && allowed.is_none() {
                tracing::warn!(
                    "JOSHUA_NUMA=distribute: could not read this process's CPU mask, so workers stay unpinned; memory interleaved over nodes {:?}",
                    topo.memory_nodes
                );
                return NumaMode::Interleave;
            }
            if requested == NumaMode::Distribute {
                let slots = topo.worker_slots();
                tracing::info!(
                    "JOSHUA_NUMA=distribute: memory interleaved over nodes {:?}; workers pinned over {} CPU slot(s) on {} node(s)",
                    topo.memory_nodes,
                    slots.len(),
                    topo.nodes.len()
                );
                let _ = SLOTS.set(slots);
            } else {
                tracing::info!(
                    "JOSHUA_NUMA=interleave: memory interleaved over nodes {:?}",
                    topo.memory_nodes
                );
            }
            requested
        }
        NumaMode::Isolate(n) => {
            let Some(node) = topo.nodes.iter().find(|node| node.id == n) else {
                tracing::warn!(
                    "JOSHUA_NUMA=node:{n}: no such node with usable CPUs (have {:?}); left off",
                    topo.nodes.iter().map(|n| n.id).collect::<Vec<_>>()
                );
                return NumaMode::Off;
            };
            if !topo.memory_nodes.contains(&n) {
                tracing::warn!(
                    "JOSHUA_NUMA=node:{n}: node {n} has no local memory (memory nodes {:?}); left off",
                    topo.memory_nodes
                );
                return NumaMode::Off;
            }
            let mem: &[u32] = &[n];
            if let Err(e) = set_mempolicy(MPOL_BIND, mem) {
                tracing::warn!("JOSHUA_NUMA=node:{n}: set_mempolicy(BIND) failed: {e}; left off");
                return NumaMode::Off;
            }
            let cpus: Vec<u32> = node.cores.iter().flatten().copied().collect();
            if let Err(e) = set_affinity(&cpus) {
                tracing::warn!("JOSHUA_NUMA=node:{n}: sched_setaffinity failed: {e}");
            }
            tracing::info!(
                "JOSHUA_NUMA=node:{n}: memory bound to {mem:?}, {} CPU(s) on {} core(s)",
                cpus.len(),
                node.cores.len()
            );
            requested
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn apply(requested: NumaMode) -> NumaMode {
    if requested != NumaMode::Off {
        tracing::info!("JOSHUA_NUMA is Linux-only; ignored");
    }
    NumaMode::Off
}

/// Pin the calling compute worker (index `i` within its pool) under
/// `distribute`.  A no-op in every other mode.  Registered as the start hook
/// of Joshua's matmul pool and candle's worker pools.
pub fn pin_worker(i: usize) {
    let Some(slots) = SLOTS.get() else { return };
    if slots.is_empty() {
        return;
    }
    #[cfg(target_os = "linux")]
    {
        let cpu = slots[i % slots.len()];
        if let Err(e) = set_affinity(&[cpu]) {
            tracing::debug!("JOSHUA_NUMA: pinning worker {i} to cpu {cpu} failed: {e}");
        }
    }
}

#[cfg(target_os = "linux")]
const MPOL_BIND: i32 = 2;
#[cfg(target_os = "linux")]
const MPOL_INTERLEAVE: i32 = 3;

#[cfg(target_os = "linux")]
fn set_mempolicy(mode: i32, nodes: &[u32]) -> std::io::Result<()> {
    let mask =
        bitmask(nodes, MASK_WORDS).ok_or_else(|| std::io::Error::other("node id out of range"))?;
    // maxnode counts bits; the kernel reads maxnode - 1 of them.
    let maxnode = (MASK_WORDS * 64 + 1) as libc::c_ulong;
    let rc = unsafe { libc::syscall(libc::SYS_set_mempolicy, mode, mask.as_ptr(), maxnode) };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn set_affinity(cpus: &[u32]) -> std::io::Result<()> {
    let max = cpus.iter().copied().max().unwrap_or(0) as usize;
    let words = MASK_WORDS.max(max / 64 + 1);
    let mask = bitmask(cpus, words).ok_or_else(|| std::io::Error::other("cpu id out of range"))?;
    let rc = unsafe {
        libc::sched_setaffinity(
            0,
            std::mem::size_of_val(mask.as_slice()) as libc::size_t,
            mask.as_ptr() as *const libc::cpu_set_t,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(target_os = "linux")]
fn current_affinity() -> Option<Vec<u32>> {
    // The kernel refuses a buffer shorter than its own CPU mask (EINVAL), so
    // grow until it fits.
    let mut words = MASK_WORDS;
    let mask = loop {
        let mut mask = vec![0u64; words];
        let rc = unsafe {
            libc::sched_getaffinity(
                0,
                std::mem::size_of_val(mask.as_slice()) as libc::size_t,
                mask.as_mut_ptr() as *mut libc::cpu_set_t,
            )
        };
        if rc == 0 {
            break mask;
        }
        let einval = std::io::Error::last_os_error().raw_os_error() == Some(libc::EINVAL);
        if !einval || words >= 1024 {
            return None;
        }
        words *= 2;
    };
    let mut out = Vec::new();
    for (w, word) in mask.iter().enumerate() {
        for b in 0..64 {
            if word & (1u64 << b) != 0 {
                out.push((w * 64 + b) as u32);
            }
        }
    }
    Some(out)
}

/// Per-node page counts from a sample of a mapping's resident pages.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PageSample {
    /// `(node, pages)` sorted by node.
    pub per_node: Vec<(u32, usize)>,
    pub sampled: usize,
}

impl PageSample {
    /// Largest node share of the sampled pages, in `[0, 1]`.
    pub fn max_share(&self) -> f64 {
        let total: usize = self.per_node.iter().map(|(_, n)| n).sum();
        if total == 0 {
            return 0.0;
        }
        let max = self.per_node.iter().map(|(_, n)| *n).max().unwrap_or(0);
        max as f64 / total as f64
    }
}

/// Sample which nodes hold the already-cached pages of `mapping`.
///
/// `file` is the file `mapping` maps from offset 0, or `None` for an anonymous
/// mapping.  Pages are picked with `mincore`, which never starts I/O, and only
/// cached pages are touched, so this never reads from storage.  For a file
/// the process neither owns nor runs as root over, the kernel's `mincore`
/// reports every page as resident, so such files are not sampled (`None`).
/// At most `max_samples` pages, evenly spaced.
#[cfg(target_os = "linux")]
pub fn sample_pages(
    mapping: &[u8],
    file: Option<&std::fs::File>,
    max_samples: usize,
) -> Option<PageSample> {
    use std::os::unix::fs::MetadataExt;
    if let Some(f) = file {
        let euid = unsafe { libc::geteuid() };
        let owner = f.metadata().ok()?.uid();
        if euid != 0 && euid != owner {
            return None;
        }
    }
    let (ptr, len) = (mapping.as_ptr(), mapping.len());
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if page <= 0 || len == 0 || max_samples == 0 || !(ptr as usize).is_multiple_of(page as usize) {
        return None;
    }
    let page = page as usize;
    let n_pages = len.div_ceil(page);
    let mut resident = vec![0u8; n_pages];
    let rc = unsafe { libc::mincore(ptr as *mut libc::c_void, len, resident.as_mut_ptr()) };
    if rc != 0 {
        return None;
    }
    let cached = |i: usize| resident[i] & 1 != 0;
    let step = n_pages.div_ceil(max_samples).max(1);
    let mut addrs: Vec<*mut libc::c_void> = Vec::new();
    for i in (0..n_pages).step_by(step) {
        if cached(i) {
            let p = unsafe { ptr.add(i * page) };
            // The page is cached, so this is a memory hit that only maps it
            // into our page table, letting move_pages report its node.
            unsafe { std::ptr::read_volatile(p) };
            addrs.push(p as *mut libc::c_void);
        }
    }
    let mut status = vec![0i32; addrs.len()];
    if !addrs.is_empty() {
        let rc = unsafe {
            libc::syscall(
                libc::SYS_move_pages,
                0,
                addrs.len() as libc::c_ulong,
                addrs.as_ptr(),
                std::ptr::null::<i32>(),
                status.as_mut_ptr(),
                0,
            )
        };
        if rc != 0 {
            return None;
        }
    }
    let mut per_node: Vec<(u32, usize)> = Vec::new();
    for s in status.iter().filter(|s| **s >= 0) {
        let node = *s as u32;
        match per_node.iter_mut().find(|(n, _)| *n == node) {
            Some((_, c)) => *c += 1,
            None => per_node.push((node, 1)),
        }
    }
    per_node.sort_unstable();
    Some(PageSample {
        sampled: addrs.len(),
        per_node,
    })
}

#[cfg(not(target_os = "linux"))]
pub fn sample_pages(
    _mapping: &[u8],
    _file: Option<&std::fs::File>,
    _max_samples: usize,
) -> Option<PageSample> {
    None
}

/// Log where the model's cached pages already sit, and warn when an
/// interleaving mode is on but an earlier run left them lopsided.
///
/// `file` is the file `mapping` maps, or `None` when it is an anonymous copy.
pub fn report_mapping(mapping: &[u8], file: Option<&std::fs::File>) {
    let mode = mode();
    if mode == NumaMode::Off {
        return;
    }
    let Some(sample) = sample_pages(mapping, file, 4096) else {
        return;
    };
    if sample.sampled == 0 {
        tracing::info!("JOSHUA_NUMA: no model pages cached yet; they will be placed as they load");
        return;
    }
    tracing::info!(
        "JOSHUA_NUMA: {} sampled cached model page(s) by node: {:?}",
        sample.sampled,
        sample.per_node
    );
    let nodes = Topology::detect(None)
        .map(|t| t.memory_nodes.len())
        .unwrap_or(1)
        .max(1);
    let even = 1.0 / nodes as f64;
    if matches!(mode, NumaMode::Interleave | NumaMode::Distribute)
        && nodes > 1
        && sample.max_share() > even + 0.15
    {
        tracing::warn!(
            "JOSHUA_NUMA: {:.0}% of the cached model sits on one node, and the interleave policy cannot move pages that are already cached. Drop the page cache once (sync; echo 3 | sudo tee /proc/sys/vm/drop_caches) and reload",
            sample.max_share() * 100.0
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_modes() {
        assert_eq!(NumaMode::parse(""), Some(NumaMode::Off));
        assert_eq!(NumaMode::parse("OFF"), Some(NumaMode::Off));
        assert_eq!(NumaMode::parse("interleave"), Some(NumaMode::Interleave));
        assert_eq!(NumaMode::parse(" distribute "), Some(NumaMode::Distribute));
        assert_eq!(NumaMode::parse("node:1"), Some(NumaMode::Isolate(1)));
        assert_eq!(NumaMode::parse("isolate:3"), Some(NumaMode::Isolate(3)));
        assert_eq!(NumaMode::parse("node2"), Some(NumaMode::Isolate(2)));
        assert_eq!(NumaMode::parse("bogus"), None);
        assert_eq!(NumaMode::parse("node:x"), None);
    }

    #[test]
    fn parses_kernel_lists() {
        assert_eq!(parse_list("0-3,8,10-11"), Some(vec![0, 1, 2, 3, 8, 10, 11]));
        assert_eq!(parse_list(""), Some(vec![]));
        assert_eq!(parse_list("3-1"), None);
        assert_eq!(parse_list("a"), None);
    }

    #[test]
    fn groups_smt_siblings() {
        // 4 cores, 2 threads each: cpu c and c+4 are siblings.
        let cpus: Vec<u32> = (0..8).collect();
        let cores = group_siblings(&cpus, |c| Some(vec![c % 4, c % 4 + 4]));
        assert_eq!(cores, vec![vec![0, 4], vec![1, 5], vec![2, 6], vec![3, 7]]);
        // Siblings outside the allowed set are dropped.
        let cores = group_siblings(&[0, 1], |c| Some(vec![c, c + 4]));
        assert_eq!(cores, vec![vec![0], vec![1]]);
    }

    #[test]
    fn worker_slots_round_robin_nodes_then_siblings() {
        let topo = Topology {
            nodes: vec![
                Node {
                    id: 0,
                    cores: vec![vec![0, 8], vec![1, 9]],
                },
                Node {
                    id: 1,
                    cores: vec![vec![4, 12], vec![5, 13], vec![6, 14]],
                },
            ],
            memory_nodes: vec![0, 1],
        };
        assert_eq!(topo.worker_slots(), vec![0, 4, 1, 5, 6, 8, 12, 9, 13, 14]);
    }

    #[test]
    fn bitmask_sets_bits_and_rejects_overflow() {
        let m = bitmask(&[0, 3, 64], MASK_WORDS).unwrap();
        assert_eq!(m.len(), MASK_WORDS);
        assert_eq!(m[0], 0b1001);
        assert_eq!(m[1], 1);
        assert!(bitmask(&[(MASK_WORDS * 64) as u32], MASK_WORDS).is_none());
        assert_eq!(bitmask(&[2000], 32).unwrap()[31], 1u64 << (2000 % 64));
    }

    #[test]
    fn max_share() {
        let s = PageSample {
            per_node: vec![(0, 30), (1, 10)],
            sampled: 40,
        };
        assert!((s.max_share() - 0.75).abs() < 1e-9);
        assert_eq!(PageSample::default().max_share(), 0.0);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn detects_this_host_and_samples_a_mapping() {
        let topo = Topology::detect(None).expect("sysfs node info");
        assert!(!topo.memory_nodes.is_empty());
        assert!(!topo.worker_slots().is_empty());

        // An anonymous, touched buffer: every sampled page is resident.
        let len = 64 * 4096;
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        } as *mut u8;
        assert_ne!(ptr as *mut libc::c_void, libc::MAP_FAILED);
        unsafe { std::ptr::write_bytes(ptr, 1, len) };
        let mapping = unsafe { std::slice::from_raw_parts(ptr as *const u8, len) };
        let s = sample_pages(mapping, None, 16).expect("sample");
        assert_eq!(s.sampled, 16);
        let counted: usize = s.per_node.iter().map(|(_, n)| n).sum();
        assert_eq!(counted, 16);
        unsafe { libc::munmap(ptr as *mut libc::c_void, len) };
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn samples_only_cached_file_pages() {
        use std::io::{Read, Write};
        let path = std::env::temp_dir().join(format!("joshua-numa-{}.bin", std::process::id()));
        let len = 32 * 4096;
        std::fs::File::create(&path)
            .unwrap()
            .write_all(&vec![7u8; len])
            .unwrap();
        let mut f = std::fs::File::open(&path).unwrap();
        let mut sink = Vec::new();
        f.read_to_end(&mut sink).unwrap(); // just written and read: cached
        let map = unsafe { memmap2::Mmap::map(&f).unwrap() };
        let s = sample_pages(&map, Some(&f), 8).expect("sample");
        assert_eq!(s.sampled, 8);
        assert_eq!(s.per_node.iter().map(|(_, n)| n).sum::<usize>(), 8);

        drop(map);
        let _ = std::fs::remove_file(&path);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn leaves_cold_file_pages_cold() {
        use std::io::Write;
        use std::os::fd::AsRawFd;
        let path =
            std::env::temp_dir().join(format!("joshua-numa-cold-{}.bin", std::process::id()));
        let len = 32 * 4096;
        let mut w = std::fs::File::create(&path).unwrap();
        w.write_all(&vec![7u8; len]).unwrap();
        w.sync_all().unwrap();
        drop(w);
        let f = std::fs::File::open(&path).unwrap();
        unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        let map = unsafe { memmap2::Mmap::map(&f).unwrap() };
        let resident = |map: &memmap2::Mmap| {
            let mut res = vec![0u8; 32];
            let rc =
                unsafe { libc::mincore(map.as_ptr() as *mut libc::c_void, len, res.as_mut_ptr()) };
            assert_eq!(rc, 0);
            res.iter().filter(|r| **r & 1 != 0).count()
        };
        let before = resident(&map);
        if before != 0 {
            eprintln!("page cache kept {before} of 32 pages after DONTNEED; cold check skipped");
        } else {
            let s = sample_pages(&map, Some(&f), 8).expect("sample");
            assert_eq!(s.sampled, 0);
            assert_eq!(resident(&map), 0, "sampling read cold pages");
        }
        drop(map);
        let _ = std::fs::remove_file(&path);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn reads_own_cpu_mask() {
        let cpus = current_affinity().expect("affinity");
        assert!(!cpus.is_empty());
    }
}
