//! Model file memory mapping, huge-page pool selection, hot-weight pinning,
//! `mlock(2)` budgeting, and GGUF/tokenizer directory discovery.

use std::fs::File;
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use memmap2::Mmap;

use super::admission::LOW_MEM_FLOOR;
use super::footprint::{base_page_size, weight_ranges, ByteRange};
use crate::error::{JoshuaError, Result};
use crate::moe::is_routed_expert;

// ─── Mmap configuration ─────────────────────────────────────────────────────

/// Explicit huge-page size for [`HugePages::Explicit`].
///
/// The page-bits values match `MAP_HUGE_*` in `mmap(2)`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PageSize {
    /// The system's default huge-page size (from `/proc/meminfo`, usually
    /// 2 MiB).  Corresponds to `MAP_HUGETLB` without a size selector.
    #[default]
    Default,
    /// 2 MiB "large" pages (`MAP_HUGE_2MB`).
    TwoMiB,
    /// 1 GiB "huge" pages (`MAP_HUGE_1GB`); needs 1 GiB pages preallocated.
    OneGiB,
}

impl PageSize {
    /// `(page-bits for MmapOptions::huge, page size in bytes)`.
    fn params(self) -> (Option<u8>, usize) {
        match self {
            Self::Default => (None, default_hugepage_bytes()),
            Self::TwoMiB => (Some(21), 2 * 1024 * 1024),
            Self::OneGiB => (Some(30), 1024 * 1024 * 1024),
        }
    }
}

impl HugePages {
    /// Whether this backing copies the weights into private anonymous memory
    /// (so there is no file mapping left to prefetch, pin or advise).
    pub fn copies_into_anonymous(self) -> bool {
        matches!(self, HugePages::Explicit(_) | HugePages::Anonymous)
    }
}

/// How the model file is backed by physical memory.
///
/// The default keeps the file-backed mmap Joshua has always used; the other
/// variants trade that for huge pages, which cut TLB misses on large models.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum HugePages {
    /// Normal page size; the model stays file-backed via `mmap` and is
    /// shared through the OS page cache (default).
    #[default]
    Off,
    /// Keep the file-backed mmap but ask the kernel to promote it to
    /// transparent huge pages (`MADV_HUGEPAGE`).
    ///
    /// Best-effort and portable — it preserves the shared-page-cache model
    /// and silently does nothing if the kernel can't honour it (no size
    /// control; the kernel picks the THP size, normally 2 MiB).  Linux only.
    Transparent,
    /// Load the model into an **anonymous** mapping backed by explicit
    /// huge pages of the given size (`MAP_HUGETLB`).
    ///
    /// This guarantees the page size but copies the weights into private
    /// RAM: the shared page cache is given up, load touches the whole file
    /// once, and the hugepage pool must be preallocated (e.g.
    /// `sysctl vm.nr_hugepages=…` or `hugeadm`).  Linux only; on other
    /// platforms it falls back to a normal file mapping with a warning.
    Explicit(PageSize),
    /// Copy the model into an **anonymous** mapping on base pages, with
    /// transparent huge pages refused (`MADV_NOHUGEPAGE`).
    ///
    /// Like [`HugePages::Explicit`] this gives up the shared page cache and
    /// costs private RAM, but it needs no preallocated pool. It exists for
    /// hosts where 2 MiB pages stream *slower* than scattered 4 KiB ones: on a
    /// Ryzen 9950X with mixed DIMMs (kleya, 2026-12-23) plain reads reached
    /// ~43 GB/s on 4 KiB pages but ~27 GB/s on THP, and a file mapping cannot
    /// avoid THP once the page cache holds the file in large folios.
    Anonymous,
}

/// How firmly the caller is asking for the model to be memory-mapped.
///
/// Joshua always maps the model file; this only decides how loudly it
/// complains when the file cannot usefully be mapped — because it is a
/// compression container rather than raw GGUF, or because the filesystem
/// stores it compressed (see [`crate::compression`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MmapMode {
    /// Mapping is the implicit default, so a file that maps badly is reported
    /// as a warning and the load continues (default).
    #[default]
    Auto,
    /// The caller explicitly asked for `mmap`, so a file that cannot be mapped
    /// usefully is an error: silently giving them a mapping that decompresses
    /// on every page fault would defeat the point of asking.
    Required,
}

/// How strictly [`EngineOptions::mlock_hot_weights`] must pin the hot set.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MlockMode {
    /// No `mlock(2)`; the hot set is only prefetched (advisory).
    #[default]
    Off,
    /// Lock the hot set; if `RLIMIT_MEMLOCK` is too small, warn once up front
    /// and degrade to advisory pinning (the load still succeeds).
    On,
    /// Lock the hot set; if `RLIMIT_MEMLOCK` is too small, fail the load so a
    /// deployment that must guarantee residency cannot silently lose it.
    Required,
}

// ─── Model mapping ────────────────────────────────────────────────────────────

/// Map the model file into memory according to the huge-page strategy.
///
/// SAFETY (file-backed variants): the mapping is only undefined behaviour if
/// the file is truncated or rewritten while mapped.  Model files are treated
/// as immutable once downloaded, matching llama.cpp's own mmap usage.
///
/// `per_range_advice` skips the blanket hint: the caller (hot-weight pinning)
/// applies per-range advice after parsing the header.  `prefetch_whole` asks
/// the kernel to pull the whole file into the page cache right after mapping
/// (a single `MADV_WILLNEED`); either option skips the blanket hint.
pub(super) fn map_model(
    path: &Path,
    huge: HugePages,
    lazy: bool,
    mmap_mode: MmapMode,
    per_range_advice: bool,
    prefetch_whole: bool,
) -> Result<(Mmap, File)> {
    let file = File::open(path)?;

    // Explicit huge pages use an anonymous copy; handle separately.
    //
    // That copy is read in full up front, which is exactly what `lazy_weights`
    // exists to avoid — and a caller sets it precisely because the model does
    // not fit in memory, where an eager copy cannot succeed at all.  Laziness
    // therefore wins, loudly: silently honouring the huge-page request would
    // turn "page this in on demand" into an out-of-memory failure.
    if huge.copies_into_anonymous() {
        if lazy {
            tracing::warn!(
                "ignoring the --huge-pages request for an anonymous copy: it copies the whole model into \
                 anonymous memory, which cannot work for a model flagged larger than RAM. \
                 Using the file-backed mapping so weights page in on demand. Use \
                 --huge-pages transparent for huge pages that keep the mapping file-backed."
            );
        } else {
            check_mappable(path, &file, mmap_mode, false)?;
            let mapped = match huge {
                HugePages::Explicit(size) => map_model_hugetlb(path, &file, size),
                _ => map_model_anon_base_pages(path, &file),
            };
            return mapped.map(|m| (m, file));
        }
    }

    check_mappable(path, &file, mmap_mode, true)?;

    let mmap = map_model_file_padded(&file)?;

    // Blanket access hint.  The engine *re-reads* every weight on every token,
    // so `MADV_SEQUENTIAL` ("pages may be freed soon after they are accessed")
    // would evict the model from the page cache right after each use — the
    // default path keeps no blanket hint instead, letting the kernel's normal
    // readahead and page-cache retention apply.  Only a model explicitly
    // flagged as far larger than RAM gets `MADV_RANDOM`, since sparse expert
    // access makes readahead evict more than it saves.  Hot-weight pinning and
    // whole-model prefetch skip the blanket hint entirely: they apply targeted
    // advice per range (or none) after the header is parsed.  Best effort
    // either way.
    #[cfg(unix)]
    if !per_range_advice && !prefetch_whole {
        let _ = mmap.advise(if lazy {
            memmap2::Advice::Random
        } else {
            memmap2::Advice::Normal
        });
    }


    if huge == HugePages::Transparent {
        advise_transparent_huge_pages(&mmap);
    }

    // Request whole-file prefetch without forcing every page into RAM.
    #[cfg(unix)]
    if prefetch_whole {
        match mmap.advise(memmap2::Advice::WillNeed) {
            Ok(()) => {
                tracing::info!("prefetching the whole model into the page cache (MADV_WILLNEED)")
            }
            Err(e) => tracing::warn!("could not prefetch the model into the page cache: {e}"),
        }
    }
    #[cfg(not(unix))]
    if prefetch_whole {
        tracing::warn!("whole-model prefetch is unix-only (madvise); ignoring the request");
    }

    Ok((mmap, file))
}

/// What the kernel is willing to do about transparent huge pages for the VMA
/// at `addr`, read back from `/proc/self/smaps`.
///
/// `madvise(MADV_HUGEPAGE)` returns success as long as the *hint* was accepted;
/// it says nothing about whether the VMA can ever be promoted.  For a shared
/// file-backed mapping on a filesystem without file THP support (ext4 among
/// them) the hint succeeds and the pages stay at base size — a silent no-op.
/// `THPeligible` is the kernel's own answer to "can this mapping get huge
/// pages", so it is what the load path reports instead of the return code.
///
/// `None` means the VMA could not be inspected (no `/proc`, the mapping moved,
/// or an unexpected smaps layout); callers must not claim success in that case.
#[cfg(target_os = "linux")]
pub fn thp_eligible_for(addr: usize) -> Option<bool> {
    use std::io::BufRead;
    let file = std::fs::File::open("/proc/self/smaps").ok()?;
    let reader = std::io::BufReader::new(file);
    // Streaming, not a whole-file read: a process with many mappings has a large
    // smaps, and this runs on the load path.  Lines before the region of interest
    // are skipped, and iteration stops as soon as the region ends.
    let mut in_region = false;
    for line in reader.lines() {
        let Ok(line) = line else { break };
        // Header: "7f8a1c000000-7f8a1c001000 rw-p 00000000 00:00 0". Every other
        // line belongs to the region most recently seen. The mapping pointer is
        // only guaranteed to fall *inside* its VMA, so match by containment.
        if let Some((lo, hi)) = line
            .split(' ')
            .next()
            .and_then(|first| first.split_once('-'))
        {
            let parsed = (
                usize::from_str_radix(lo, 16).ok(),
                usize::from_str_radix(hi, 16).ok(),
            );
            match parsed {
                (Some(start), Some(end)) => {
                    if in_region {
                        // Passed the region without reading its answer.
                        break;
                    }
                    in_region = start <= addr && addr < end;
                }
                // Not a header (a field line never parses as two hex numbers);
                // fall through to the field check below.
                _ => {}
            }
            continue;
        }
        if in_region {
            if let Some(v) = line.strip_prefix("THPeligible:") {
                return Some(v.trim() == "1");
            }
        }
    }
    // `None`, not `Some(false)`: a kernel that does not report the field has not
    // said the mapping is ineligible, and the caller must not claim it did.
    None
}

/// Non-Linux has no `/proc/self/smaps` and no file-backed THP to verify.
#[cfg(not(target_os = "linux"))]
pub fn thp_eligible_for(_addr: usize) -> Option<bool> {
    None
}

/// Ask for transparent huge pages on the model mapping and report what the
/// kernel will actually do, not what the hint returned.
fn advise_transparent_huge_pages(mmap: &Mmap) {
    #[cfg(target_os = "linux")]
    {
        match mmap.advise(memmap2::Advice::HugePage) {
            Ok(()) => match thp_eligible_for(mmap.as_ptr() as usize) {
                Some(true) => tracing::info!(
                    "transparent huge pages are eligible for the model mapping; the kernel will \
                     promote pages as they are touched"
                ),
                Some(false) => tracing::warn!(
                    "transparent huge pages were requested but the kernel will not promote this \
                     mapping: THPeligible=0 on a shared file-backed region. Weights stay on base \
                     (4 KiB) pages. Use --huge-pages 2mb or 1gb for an anonymous huge-page \
                     mapping, which does take effect."
                ),
                None => tracing::warn!(
                    "transparent huge pages were requested but eligibility could not be read from \
                     /proc/self/smaps; the mapping may still be on base pages"
                ),
            },
            Err(e) => tracing::warn!("transparent huge pages unavailable; using normal pages: {e}"),
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = mmap;
        tracing::warn!("transparent huge pages are Linux-only; using normal pages");
    }
}


/// Select a byte-bounded resident subset without copying quantized weights.
/// Skip an untied input embedding: decode reads a few rows there, whereas
/// output projection and the other dense matrices are swept every token.
/// Merge page overlap so shared tensor boundary pages are charged once.
#[cfg(unix)]
fn bounded_weight_lock_ranges(
    header: &crate::gguf_ext::GgufHeader,
    map_len: usize,
    page: usize,
    budget: u64,
) -> Vec<ByteRange> {
    let mut tensors: Vec<_> = header.tensors.iter().filter_map(|(name, info)| {
        let off = header.tensor_data_offset.checked_add(info.offset)?;
        let off = usize::try_from(off).ok()?;
        (off < map_len).then_some((off, name.as_str()))
    }).collect();
    tensors.sort_by_key(|(off, _)| *off);
    let map_end = map_len.saturating_add(page - 1) / page * page;
    let untied = header.tensors.contains_key("output.weight");
    let mut remaining = budget / page as u64;
    let mut selected: Vec<ByteRange> = Vec::new();
    let mut covered_end = 0;
    for (i, &(off, name)) in tensors.iter().enumerate() {
        if remaining == 0 { break; }
        if is_routed_expert(name) || (untied && name == "token_embd.weight") {
            continue;
        }
        let end = tensors.get(i + 1).map_or(map_len, |t| t.0);
        if end <= off { continue; }
        let start = (off / page * page).max(covered_end);
        let end = (end.saturating_add(page - 1) / page * page).min(map_end);
        if end <= start { continue; }
        let pages = ((end - start) / page) as u64;
        let pages = pages.min(remaining) as usize;
        let len = pages * page;
        if let Some(last) = selected.last_mut().filter(|r| r.0 + r.1 == start) {
            last.1 += len;
        } else {
            selected.push((start, len));
        }
        remaining -= pages as u64;
        covered_end = start + len;
    }
    selected
}

/// Apply hot-weight pinning to the model mapping: prefetch (`MADV_WILLNEED`)
/// and/or `mlock(2)` the dense ranges, and advise `MADV_RANDOM` on the routed
/// experts so sparse access does not evict the resident hot set.
///
/// Best effort: advice failures are warnings (the kernel may ignore them
/// anyway).  The memlock limit is checked against the hot-set size before any
/// `mlock` call: [`MlockMode::On`] warns once and degrades to advisory when
/// the limit is too low, [`MlockMode::Required`] fails the load.  Never
/// affects correctness.
/// Single-shard wrapper around [`apply_hot_weight_pinning_shards`].
#[cfg(test)]
fn apply_hot_weight_pinning(
    mmap: &Mmap,
    header: &crate::gguf_ext::GgufHeader,
    prefetch: bool,
    mlock: MlockMode,
    lock_budget: Option<u64>,
) -> Result<()> {
    apply_hot_weight_pinning_shards(&[(mmap, header)], prefetch, mlock, lock_budget)
}

/// Apply hot-weight pinning across one or more non-PLE shard mappings,
/// enforcing `--mlock-weight-budget` and `RLIMIT_MEMLOCK` against the model-wide
/// aggregate rather than per shard.
#[cfg(unix)]
pub(super) fn apply_hot_weight_pinning_shards(
    shards: &[(&Mmap, &crate::gguf_ext::GgufHeader)],
    prefetch: bool,
    mlock: MlockMode,
    lock_budget: Option<u64>,
) -> Result<()> {
    let page = base_page_size();
    let mut remaining_budget = (mlock != MlockMode::Off)
        .then_some(lock_budget)
        .flatten()
        .map(|budget| {
            let effective = crate::placement::available_ram_bytes()
                .map_or(budget, |free| budget.min(free.saturating_sub(LOW_MEM_FLOOR * 2)));
            if effective < budget {
                tracing::warn!(
                    "weight lock budget reduced from {} to {} MiB to reserve 3 GiB of available RAM",
                    budget / (1 << 20),
                    effective / (1 << 20)
                );
            }
            effective
        });

    let gib =
        |r: &[ByteRange]| r.iter().map(|(_, l)| *l as u64).sum::<u64>() as f64 / 2f64.powi(30);
    let mut per_shard_resident: Vec<(&Mmap, Vec<ByteRange>)> = Vec::with_capacity(shards.len());
    let mut total_required = 0u64;

    for &(mmap, header) in shards {
        let (dense, experts) = weight_ranges(header, mmap.len() as u64);
        tracing::info!(
            "hot-weight pinning: {} dense range(s) ({:.2} GiB, WILLNEED {}) and {} expert range(s) ({:.2} GiB, RANDOM)",
            dense.len(),
            gib(&dense),
            if prefetch { "on" } else { "off" },
            experts.len(),
            gib(&experts),
        );

        let resident = match remaining_budget.as_mut() {
            Some(rem) => {
                let selected = if *rem == 0 {
                    Vec::new()
                } else {
                    bounded_weight_lock_ranges(header, mmap.len(), page, *rem)
                };
                let used = aligned_range_bytes(&selected, page, mmap.len());
                *rem = rem.saturating_sub(used);
                selected
            }
            None => dense,
        };

        if prefetch {
            let mut failed = 0usize;
            for &(off, len) in &resident {
                if mmap
                    .advise_range(memmap2::Advice::WillNeed, off, len)
                    .is_err()
                {
                    failed += 1;
                }
            }
            if failed > 0 {
                tracing::warn!(
                    "{failed}/{} dense ranges ignored the WILLNEED prefetch hint",
                    resident.len()
                );
            }
        }

        {
            let mut failed = 0usize;
            for &(off, len) in &experts {
                if mmap
                    .advise_range(memmap2::Advice::Random, off, len)
                    .is_err()
                {
                    failed += 1;
                }
            }
            if failed > 0 {
                tracing::warn!(
                    "{failed}/{} expert ranges ignored the RANDOM access hint",
                    experts.len()
                );
            }
        }

        if mlock != MlockMode::Off {
            total_required =
                total_required.saturating_add(aligned_range_bytes(&resident, page, mmap.len()));
            per_shard_resident.push((mmap, resident));
        }
    }

    if mlock != MlockMode::Off {
        if total_required == 0
            && lock_budget.is_some_and(|budget| budget > 0)
            && mlock == MlockMode::Required
        {
            return Err(JoshuaError::ModelLoad(
                "no weight pages fit the requested lock budget and available RAM headroom".into(),
            ));
        }
        if let Some(budget) = lock_budget {
            tracing::info!(
                "bounded weight residency: {:.2} GiB selected within {:.2} GiB budget",
                total_required as f64 / 2f64.powi(30),
                budget as f64 / 2f64.powi(30)
            );
        }
        let limit = memlock_limit_bytes();
        match mlock_decision(mlock, limit, total_required) {
            MlockDecision::Proceed => {
                let mut total_failed = 0usize;
                let mut total_ranges = 0usize;
                for (mmap, resident) in &per_shard_resident {
                    total_ranges += resident.len();
                    total_failed += mlock_ranges(mmap, resident, page);
                }
                if total_failed > 0 && mlock == MlockMode::Required {
                    return Err(JoshuaError::ModelLoad(format!(
                        "mlock of the hot weight set failed ({total_failed}/{total_ranges} ranges) \
                         despite RLIMIT_MEMLOCK appearing sufficient — see the warnings above"
                    )));
                }
            }
            MlockDecision::Degrade => tracing::warn!(
                "RLIMIT_MEMLOCK is {limit}, below the {:.2} GiB hot set — skipping the lock \
                 and degrading to advisory pinning. Raise it with /etc/security/limits.conf \
                 (`{user} - memlock unlimited`), `LimitMEMLOCK=infinity` (systemd), or \
                 `ulimit -l unlimited`; for a live systemd user session apply it without \
                 re-login: `sudo prlimit --pid <user manager pid> --memlock=-1:-1`.",
                total_required as f64 / 2f64.powi(30),
                limit = display_memlock_limit(limit),
                user = whoami(),
            ),
            MlockDecision::Fail => {
                return Err(JoshuaError::ModelLoad(format!(
                    "RLIMIT_MEMLOCK is {limit}, below the {:.2} GiB hot set that \
                     --mlock-hot-weights=required demands be locked. Raise it with \
                     /etc/security/limits.conf (`{user} - memlock unlimited`), \
                     `LimitMEMLOCK=infinity` (systemd), or `ulimit -l unlimited`; for a \
                     live systemd user session: `sudo prlimit --pid <user manager pid> \
                     --memlock=-1:-1`.",
                    total_required as f64 / 2f64.powi(30),
                    limit = display_memlock_limit(limit),
                    user = whoami(),
                )))
            }
        }
    }
    Ok(())
}

#[cfg(not(unix))]
pub(super) fn apply_hot_weight_pinning_shards(
    _shards: &[(&Mmap, &crate::gguf_ext::GgufHeader)],
    _prefetch: bool,
    _mlock: MlockMode,
    _lock_budget: Option<u64>,
) -> Result<()> {
    tracing::warn!("hot-weight pinning is unix-only; ignoring the request");
    Ok(())
}

/// What to do about `mlock` given the limit and what the hot set needs.
#[cfg(unix)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MlockDecision {
    /// The limit is unknown/unlimited or large enough — attempt the lock.
    Proceed,
    /// [`MlockMode::On`] with a too-small limit: warn once, skip the lock.
    Degrade,
    /// [`MlockMode::Required`] with a too-small limit: fail the load.
    Fail,
}

#[cfg(unix)]
fn mlock_decision(mode: MlockMode, limit: Option<u64>, required: u64) -> MlockDecision {
    match mode {
        MlockMode::Off => MlockDecision::Proceed, // caller never invokes with Off
        MlockMode::On => match limit {
            Some(l) if l < required => MlockDecision::Degrade,
            _ => MlockDecision::Proceed,
        },
        MlockMode::Required => match limit {
            Some(l) if l < required => MlockDecision::Fail,
            _ => MlockDecision::Proceed,
        },
    }
}

/// Current `RLIMIT_MEMLOCK` in bytes; `None` when unlimited or unreadable.
#[cfg(unix)]
fn memlock_limit_bytes() -> Option<u64> {
    let mut lim = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `lim` is a valid out-pointer for getrlimit; no other memory is
    // touched.
    if unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut lim) } != 0 {
        return None;
    }
    if lim.rlim_cur == libc::RLIM_INFINITY {
        return None; // unlimited
    }
    Some(lim.rlim_cur)
}

/// Human-readable form of a memlock limit for warnings.
#[cfg(unix)]
fn display_memlock_limit(limit: Option<u64>) -> String {
    match limit {
        None => "unlimited".to_string(),
        Some(b) if b >= 1024 * 1024 && b % (1024 * 1024) == 0 => {
            format!("{} MiB", b / (1024 * 1024))
        }
        Some(b) => format!("{b} bytes"),
    }
}

/// Best-effort current login name, for the limits.conf remediation hint.
#[cfg(unix)]
fn whoami() -> String {
    std::env::var("USER").unwrap_or_else(|_| "USER".to_string())
}

/// Total bytes the ranges occupy once page-aligned and clamped to the
/// mapping — exactly what `mlock` will lock.  Ranges are expected sorted by
/// offset; page-space overlaps between neighbouring ranges are coalesced so
/// a page shared by two ranges is counted once (the kernel counts locked
/// pages once too).
#[cfg(unix)]
fn aligned_range_bytes(ranges: &[ByteRange], page: usize, map_len: usize) -> u64 {
    // The kernel locks every page intersecting the requested range, so the
    // clamp is to the mapping's last *page* (a tail that ends mid-page still
    // locks that page).
    let map_end = map_len.saturating_add(page - 1) & !(page - 1);
    let mut total: u64 = 0;
    let mut covered_end: usize = 0; // exclusive page-space end of previous extent
    for &(off, len) in ranges {
        let start = off & !(page - 1);
        let end = ((off + len).saturating_add(page - 1)) & !(page - 1);
        let end = end.min(map_end);
        if end <= start {
            continue;
        }
        if start >= covered_end {
            total += (end - start) as u64;
        } else if end > covered_end {
            total += (end - covered_end) as u64;
        }
        covered_end = covered_end.max(end);
    }
    total
}

/// `mlock(2)` the given ranges, page-aligned and clamped to the mapping.
///
/// Returns the number of ranges that failed to lock.  Failures are reported
/// with the remediation hint; the caller decides whether they are fatal
/// ([`MlockMode::Required`] fails the load, [`MlockMode::On`] degrades to
/// advisory pinning).
#[cfg(unix)]
fn mlock_ranges(mmap: &Mmap, ranges: &[ByteRange], page: usize) -> usize {
    let total: u64 = ranges.iter().map(|(_, l)| *l as u64).sum();
    let mut locked: u64 = 0;
    let mut failed = 0usize;
    for &(off, len) in ranges {
        let start = off & !(page - 1);
        let end = ((off + len).saturating_add(page - 1)) & !(page - 1);
        // The kernel locks every page intersecting the range, so clamp to the
        // mapping's last page, not its raw length (a tail ending mid-page
        // still locks that page).
        let end = end.min(mmap.len().saturating_add(page - 1) & !(page - 1));
        if end <= start {
            continue;
        }
        // SAFETY: `start..end` lies within the mapping (clamped above) and
        // mlock does not modify memory.  The mapping lives until the engine
        // is dropped; mlock is released automatically on munmap.
        let rc =
            unsafe { libc::mlock(mmap.as_ptr().add(start).cast::<libc::c_void>(), end - start) };
        if rc == 0 {
            locked += (end - start) as u64;
        } else {
            failed += 1;
            if failed <= 3 {
                tracing::warn!(
                    "mlock of hot weight range at offset {off:#x} failed: {}",
                    std::io::Error::last_os_error()
                );
            }
        }
    }
    if failed > 0 {
        tracing::warn!(
            "mlock failed for {failed}/{} hot ranges ({:.2} of {:.2} GiB locked). \
             Raise the process memlock limit to pin them: /etc/security/limits.conf \
             (`{user} - memlock unlimited`), `LimitMEMLOCK=infinity` (systemd), or \
             `ulimit -l unlimited`; for a live systemd user session: \
             `sudo prlimit --pid <user manager pid> --memlock=-1:-1`.",
            ranges.len(),
            locked as f64 / 2f64.powi(30),
            total as f64 / 2f64.powi(30),
            user = whoami(),
        );
    }
    failed
}

/// Refuse — or at least complain about — a model file that `mmap` cannot serve
/// usefully.
///
/// Compressed model files are the recurring trap: a `.gguf` that is really a
/// gzip stream maps to compressed bytes and fails to parse at all, and a
/// `.gguf` stored on a transparently compressing filesystem maps fine but
/// decompresses a block on every page fault, which quietly costs most of what
/// mmap-based loading buys.  Neither is visible from the filename.
///
/// `file_backed` says whether the mapping about to be created actually reads
/// through the file: the explicit huge-page path copies the model into
/// anonymous memory with one sequential pass, so filesystem compression costs
/// it a single decompression rather than a per-fault one and is not worth
/// reporting — a compression *container* is still fatal there, since the bytes
/// copied in are not the model.
///
/// Under [`MmapMode::Required`] the caller asked for mapping explicitly, so
/// this is an error; otherwise mapping is just the implicit default and the
/// load continues with a warning.
fn check_mappable(path: &Path, file: &File, mode: MmapMode, file_backed: bool) -> Result<()> {
    let Some(found) = crate::compression::detect_gguf(file) else {
        return Ok(());
    };
    if !file_backed && matches!(found, crate::compression::Compression::Filesystem { .. }) {
        return Ok(());
    }

    let what = format!("{path:?} cannot be memory-mapped usefully: {found}");
    match mode {
        MmapMode::Required => Err(JoshuaError::ModelLoad(format!(
            "{what}. Memory mapping was requested explicitly, so this is an error; \
             drop the explicit mmap request to load the model anyway."
        ))),
        MmapMode::Auto => {
            tracing::warn!("{what}.");
            Ok(())
        }
    }
}

/// A huge-page size the kernel offers, and how much of it can be obtained.
///
/// Plain numbers so [`select_huge_page`] is unit-testable anywhere; the values
/// come from [`read_huge_pools`] (Linux sysfs) at load time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HugePool {
    /// Page size in bytes (2 MiB, 64 MiB, 1 GiB, ...).
    pub page_bytes: usize,
    /// Pages in the persistent pool not currently allocated.
    pub free_bytes: u64,
    /// Spare bytes from the kernel's surplus (overcommit) allowance — headroom
    /// beyond `nr_hugepages` that the kernel will still hand out.  Zero when
    /// overcommit is off or already fully consumed.
    pub surplus_bytes: u64,
}

impl HugePool {
    /// Bytes this pool could plausibly back a mapping with: persistent free
    /// pages plus whatever surplus allowance is still unspent.  Surplus pages
    /// are not guaranteed — the kernel may decline under fragmentation — so this
    /// deliberately keeps the preflight permissive and leaves the final word to
    /// `mmap`, which still reports honestly if it fails.
    pub fn available_bytes(&self) -> u64 {
        self.free_bytes.saturating_add(self.surplus_bytes)
    }
}

/// `MmapOptions::huge` selector bits for a page size, or `None` when the size
/// cannot be asked for explicitly.
///
/// Linux encodes the requested size as `MAP_HUGE_SHIFT`: the page size's own
/// power of two (2 MiB -> 21, 64 MiB -> 26, 1 GiB -> 30).  Any power-of-two size
/// at least the 2 MiB minimum is therefore encodable, not just those two.  Sizes
/// that cannot be encoded must never be selected, because `None` means "kernel
/// default size" rather than "this size", and would round and preflight against
/// one size while mapping another.
fn huge_page_bits(page_bytes: usize) -> Option<u8> {
    if page_bytes < 2 * 1024 * 1024 || !page_bytes.is_power_of_two() {
        return None;
    }
    u8::try_from(page_bytes.trailing_zeros()).ok()
}

/// Bytes needed to cover `model_len` with whole pages of `page_bytes`.
///
/// Each candidate size rounds to **its own** page size.  Rounding the model once
/// up front at the *requested* size would reject a 2 MiB pool that is perfectly
/// sufficient: a file of 2 MiB + 1 byte needs two 2 MiB pages, not one gibibyte.
/// Returns `None` only on overflow.
fn huge_mapping_len(model_len: u64, page_bytes: usize) -> Option<u64> {
    let page = u64::try_from(page_bytes).ok()?;
    if page == 0 {
        return None;
    }
    model_len.div_ceil(page).checked_mul(page)
}

/// Choose which huge-page size should back a `model_len` mapping.
///
/// The requested size is honoured whenever its pool can actually hold the
/// mapping.  Otherwise the **largest encodable size that fits** is chosen, so a
/// `1gb` request degrades to 2 MiB pages rather than failing the load outright —
/// the weights are still huge-backed, just with more (and smaller) entries.
/// `None` means no offered size fits, and the caller must not attempt the
/// allocation.
///
/// Returns the chosen pool, whether it differs from the request, and the byte
/// length to map — always rounded to the chosen size, so the preflight, the
/// length and the `mmap` request can never disagree.
///
/// Pure: no I/O, no device, no `/proc`.
pub fn select_huge_page(
    pools: &[HugePool],
    requested_page_bytes: usize,
    model_len: u64,
) -> Option<(HugePool, bool, u64)> {
    let fits = |p: &HugePool| -> Option<u64> {
        huge_page_bits(p.page_bytes)?;
        let need = huge_mapping_len(model_len, p.page_bytes)?;
        (p.available_bytes() >= need).then_some(need)
    };
    // Exact request first: an available 1 GiB pool must never be silently
    // downgraded to something smaller.
    if let Some(exact) = pools.iter().find(|p| p.page_bytes == requested_page_bytes) {
        if let Some(need) = fits(exact) {
            return Some((*exact, false, need));
        }
    }
    let mut best: Option<(HugePool, u64)> = None;
    for p in pools.iter().filter(|p| p.page_bytes != requested_page_bytes) {
        if let Some(need) = fits(p) {
            if best.is_none() || p.page_bytes > best.unwrap().0.page_bytes {
                best = Some((*p, need));
            }
        }
    }
    best.map(|(p, need)| (p, p.page_bytes != requested_page_bytes, need))
}


/// Huge-page sizes the kernel offers, with the bytes free at each.
///
/// Empty means "cannot tell" (non-Linux, an unexpected sysfs layout, or no
/// huge-page support), in which case the caller attempts the requested size
/// unmodified rather than guessing.
#[cfg(target_os = "linux")]
pub fn read_huge_pools() -> Vec<HugePool> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir("/sys/kernel/mm/hugepages") else {
        return out;
    };
    for entry in entries.flatten() {
        // "hugepages-1048576kB" -> 1048576 KiB -> bytes.
        let name = entry.file_name().to_string_lossy().to_string();
        let Some(kb) = name
            .strip_prefix("hugepages-")
            .and_then(|s| s.strip_suffix("kB"))
            .and_then(|s| s.parse::<u64>().ok())
        else {
            continue;
        };
        let count = |f: &str| -> u64 {
            std::fs::read_to_string(entry.path().join(f))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .unwrap_or(0)
        };
        let page_bytes = kb * 1024;
        // Surplus capacity is the overcommit allowance minus the surplus already
        // handed out elsewhere; pages reserved for live mappings are not ours to
        // take.  Counting only free_hugepages would reject a mapping the kernel
        // could still satisfy from `nr_overcommit_hugepages`.
        let surplus = count("nr_overcommit_hugepages")
            .saturating_sub(count("surplus_hugepages"))
            .saturating_mul(page_bytes);
        out.push(HugePool {
            page_bytes: page_bytes as usize,
            free_bytes: count("free_hugepages").saturating_mul(page_bytes),
            surplus_bytes: surplus,
        });
    }
    out.sort_by_key(|p| std::cmp::Reverse(p.page_bytes));
    out
}

/// Non-Linux: no sysfs huge-page inventory.
#[cfg(not(target_os = "linux"))]
pub fn read_huge_pools() -> Vec<HugePool> {
    Vec::new()
}

/// Load the model into an anonymous mapping backed by explicit huge pages.
#[cfg(target_os = "linux")]
fn map_model_hugetlb(path: &Path, file: &File, size: PageSize) -> Result<Mmap> {
    let len = file.metadata()?.len() as usize;
    let (req_bits, req_len) = size.params();
    // The requirement for the *requested* size, for diagnostics only: each
    // candidate in select_huge_page is measured against its own page size.
    let need_at_request = (len as u64)
        .div_ceil(req_len as u64)
        .checked_mul(req_len as u64)
        .unwrap_or(u64::MAX);

    // Inspect the pool before attempting the mapping, the same way the memlock
    // path checks the limit before locking: an impossible request degrades with
    // one warning naming requested-vs-available instead of failing the load, and
    // a request that is available is never silently downgraded.  An empty
    // inventory means "cannot tell", so the request is honoured untouched.
    let pools = read_huge_pools();
    let req_avail = pools
        .iter()
        .find(|p| p.page_bytes == req_len)
        .map(HugePool::available_bytes)
        .unwrap_or(0);
    let gib = |b: u64| b as f64 / 2f64.powi(30);
    // `mapped_len` is always the chosen size's own rounding, and `page_bits`
    // always encodes that same size, so the three can never disagree.
    let (page_bits, page_len, mapped_len) = match select_huge_page(&pools, req_len, len as u64) {
        Some((pool, degraded, mapped_len)) => {
            if degraded {
                tracing::warn!(
                    "huge pages: cannot back a {:.2} GiB mapping with {}-byte pages ({:.2} GiB \
                     available); using {}-byte pages instead ({:.0} entries). To keep the \
                     requested size, enlarge the pool — 1 GiB pages must be reserved at boot \
                     (`default_hugepagesz=1G hugepagesz=1G hugepages=N`).",
                    gib(need_at_request),
                    req_len,
                    gib(req_avail),
                    pool.page_bytes,
                    mapped_len as f64 / pool.page_bytes as f64,
                );
            }
            (
                huge_page_bits(pool.page_bytes),
                pool.page_bytes,
                usize::try_from(mapped_len)
                    .map_err(|_| JoshuaError::ModelLoad("model too large for this platform".into()))?,
            )
        }
        None if pools.is_empty() => {
            let mapped = (len as u64)
                .div_ceil(req_len as u64)
                .checked_mul(req_len as u64)
                .ok_or_else(|| JoshuaError::ModelLoad("model too large for huge-page mapping".into()))?;
            (req_bits, req_len, mapped as usize)
        }
        None => {
            return Err(JoshuaError::ModelLoad(format!(
                "no huge-page pool can back a {:.2} GiB model mapping: requested {}-byte pages \
                 with {:.2} GiB available (free pool plus surplus allowance). Raise the pool \
                 (`sysctl vm.nr_hugepages=N`, sized for {:.0} pages), allow overcommit \
                 (`/sys/kernel/mm/hugepages/hugepages-{}kB/nr_overcommit_hugepages`), or load \
                 without --huge-pages.",
                gib(need_at_request),
                req_len,
                gib(req_avail),
                need_at_request as f64 / 2097152.0,
                req_len / 1024,
            )))
        }
    };

    let mut anon = memmap2::MmapOptions::new()
        .len(mapped_len)
        .huge(page_bits)
        .map_anon()
        .map_err(|e| {
            JoshuaError::ModelLoad(format!(
                "could not allocate {} MiB of {}-byte huge pages — is the pool configured \
                 (e.g. `sysctl vm.nr_hugepages`)?: {e}",
                mapped_len / (1024 * 1024),
                page_len
            ))
        })?;

    // Copy the model bytes into the huge-page-backed region.
    File::open(path)?
        .read_exact(&mut anon[..len])
        .map_err(|e| {
            JoshuaError::ModelLoad(format!("reading model into huge pages failed: {e}"))
        })?;

    let mmap = anon
        .make_read_only()
        .map_err(|e| JoshuaError::ModelLoad(format!("freezing huge-page mapping failed: {e}")))?;
    tracing::info!(
        "loaded model into {} MiB of explicit huge pages ({}-byte pages, anonymous — \
         not shared through the page cache)",
        mapped_len / (1024 * 1024),
        page_len
    );
    Ok(mmap)
}

/// Non-Linux fallback: explicit huge pages are unsupported, so map the file
/// normally with a warning.
#[cfg(not(target_os = "linux"))]
fn map_model_hugetlb(_path: &Path, file: &File, _size: PageSize) -> Result<Mmap> {
    tracing::warn!("explicit huge pages are Linux-only; using a normal file mapping");
    map_model_file_padded(file)
}

/// Copy the model into an anonymous mapping on base pages ([`HugePages::Anonymous`]).
fn map_model_anon_base_pages(path: &Path, file: &File) -> Result<Mmap> {
    let len = file.metadata()?.len() as usize;
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let map_len = if page > 0 && page.is_power_of_two() {
        len.next_multiple_of(page)
    } else {
        len
    };
    let mut anon = memmap2::MmapOptions::new()
        .len(map_len.max(1))
        .map_anon()
        .map_err(|e| {
            JoshuaError::ModelLoad(format!(
                "could not allocate {} MiB of anonymous memory for the model: {e}",
                map_len / (1024 * 1024)
            ))
        })?;
    // Refuse THP before the first touch, so the copy faults in base pages.
    #[cfg(target_os = "linux")]
    if let Err(e) = anon.advise(memmap2::Advice::NoHugePage) {
        tracing::warn!("MADV_NOHUGEPAGE on the anonymous model copy failed: {e}");
    }
    File::open(path)?
        .read_exact(&mut anon[..len])
        .map_err(|e| JoshuaError::ModelLoad(format!("reading model into memory failed: {e}")))?;
    let mmap = anon
        .make_read_only()
        .map_err(|e| JoshuaError::ModelLoad(format!("freezing the model copy failed: {e}")))?;
    tracing::info!(
        "loaded model into {} MiB of anonymous memory on base pages (no THP, not shared \
         through the page cache)",
        map_len / (1024 * 1024)
    );
    Ok(mmap)
}

/// Map `file` with its length rounded up to a whole page.
///
/// `mmap(2)` maps whole pages anyway, so the rounded-up region is valid
/// address space (the tail past EOF is zero-filled).  The page-multiple
/// length matters to the zero-copy Metal weight path:
/// `newBufferWithBytesNoCopy` requires the wrapped region's length to be a
/// multiple of the page size.
fn map_model_file_padded(file: &File) -> Result<Mmap> {
    let len = file
        .metadata()
        .map_err(|e| JoshuaError::ModelLoad(format!("stat of GGUF file failed: {e}")))?
        .len() as usize;
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let map_len = if page > 0 && page.is_power_of_two() {
        len.next_multiple_of(page)
    } else {
        len
    };
    unsafe { memmap2::MmapOptions::new().len(map_len).map(file) }
        .map_err(|e| JoshuaError::ModelLoad(format!("mmap of GGUF file failed: {e}")))
}

/// The system's default huge-page size in bytes, read from `/proc/meminfo`
/// (`Hugepagesize:`), falling back to 2 MiB.
fn default_hugepage_bytes() -> usize {
    const FALLBACK: usize = 2 * 1024 * 1024;
    let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") else {
        return FALLBACK;
    };
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("Hugepagesize:") {
            // Format: "Hugepagesize:    2048 kB".
            let mut it = rest.split_whitespace();
            if let (Some(kb), Some(_unit)) = (it.next(), it.next()) {
                if let Ok(kb) = kb.parse::<usize>() {
                    return kb * 1024;
                }
            }
        }
    }
    FALLBACK
}

/// Locate `tokenizer.json` in `model_dir`, falling back to
/// `model_dir/tokenizer-compat/tokenizer.json` (used by `Qwen/Qwen4-35B-A3B`).
pub(super) fn resolve_tokenizer_path(model_dir: &Path) -> Result<PathBuf> {
    let direct = model_dir.join("tokenizer.json");
    if direct.exists() {
        return Ok(direct);
    }
    let compat = model_dir.join("tokenizer-compat").join("tokenizer.json");
    if compat.exists() {
        return Ok(compat);
    }
    Err(JoshuaError::ModelLoad(format!(
        "tokenizer.json not found at {:?} (or {:?}).\n\
         Place it alongside the .gguf file \
         (download from the model's HuggingFace repository).",
        direct, compat
    )))
}

/// Map and validate one extra GGUF shard (a split part `2..=N` or a `--ple`
/// engram sidecar) using regular file-backed `mmap` (never anonymous huge
/// pages, so large PLE tables demand-page cleanly from storage).
pub(super) fn map_and_validate_extra_shard(
    path: &Path,
) -> Result<(Arc<Mmap>, Arc<File>, crate::gguf_ext::GgufHeader, u64)> {
    let file = File::open(path).map_err(|e| {
        JoshuaError::ModelLoad(format!("failed to open GGUF shard {:?}: {e}", path))
    })?;
    let len = file
        .metadata()
        .map_err(|e| JoshuaError::ModelLoad(format!("stat of GGUF shard {:?} failed: {e}", path)))?
        .len();
    // Pad the mapping length to a whole page (matching `map_model_file_padded`)
    // so non-PLE split shards stay eligible for Metal zero-copy buffers, while
    // validating tensor bounds against the true on-disk file length `len`.
    let mmap = Arc::new(map_model_file_padded(&file)?);
    let raw = crate::gguf_ext::read_header(&mut Cursor::new(&mmap[..])).map_err(|e| {
        JoshuaError::ModelLoad(format!("GGUF header read failed for {:?}: {e}", path))
    })?;
    raw.validate_shard_layout(len).map_err(|e| {
        JoshuaError::ModelLoad(format!("GGUF layout check failed for {:?}: {e}", path))
    })?;
    Ok((mmap, Arc::new(file), raw, len))
}

/// Find the primary `.gguf` file in a model directory.
///
/// Ignores non-`.gguf` files (such as Unsloth's standalone `*.gguf_file`
/// engrams), ignores multimodal projector files (`mmproj*.gguf`) when model
/// files exist, sorts deterministically, and prefers part 1
/// (`*-00001-of-NNNNN.gguf`) of a split GGUF over later parts.
pub fn find_gguf_in_dir(dir: &Path) -> Result<PathBuf> {
    find_gguf_in_dir_excluding(dir, None)
}

/// Like [`find_gguf_in_dir`], excluding an explicitly configured sidecar path
/// (e.g. `--ple`) so a `.gguf` sidecar sorting before the model is not chosen.
pub fn find_gguf_in_dir_excluding(dir: &Path, exclude: Option<&Path>) -> Result<PathBuf> {
    let excluded_canon = exclude.and_then(|p| std::fs::canonicalize(p).ok());
    let is_excluded = |path: &Path| -> bool {
        let Some(ex) = exclude else {
            return false;
        };
        if path == ex {
            return true;
        }
        match (&excluded_canon, std::fs::canonicalize(path).ok()) {
            (Some(a), Some(b)) => a == &b,
            _ => false,
        }
    };
    let mut files: Vec<PathBuf> = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_file()
            && path.extension().and_then(|e| e.to_str()) == Some("gguf")
            && !is_excluded(&path)
        {
            files.push(path);
        }
    }
    if files.is_empty() {
        return Err(JoshuaError::ModelLoad(format!(
            "No .gguf file found in {:?}",
            dir
        )));
    }
    files.sort();
    let non_mmproj: Vec<&PathBuf> = files
        .iter()
        .filter(|p| {
            !p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.to_ascii_lowercase().starts_with("mmproj"))
        })
        .collect();
    let pool: Vec<&PathBuf> = if non_mmproj.is_empty() {
        files.iter().collect()
    } else {
        non_mmproj
    };
    if let Some(first_split) = pool
        .iter()
        .find(|p| matches!(crate::gguf_ext::parse_split_path(p), Some((_, 1, _))))
    {
        return Ok((*first_split).clone());
    }
    Ok(pool[0].clone())
}

/// Whether `path` names an SLLM model descriptor.
pub fn is_sllm_path(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.ends_with(".sllm.json"))
}

/// Resolve a model directory containing either one SLLM descriptor or GGUFs.
pub fn find_model_in_dir(dir: &Path) -> Result<PathBuf> {
    find_model_in_dir_excluding(dir, None)
}

pub(super) fn find_model_in_dir_excluding(dir: &Path, exclude_gguf: Option<&Path>) -> Result<PathBuf> {
    let mut descriptors = Vec::new();
    let mut has_gguf = false;
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if is_sllm_path(&path) && path.is_file() {
            descriptors.push(path);
        } else if path.extension().and_then(|extension| extension.to_str()) == Some("gguf") {
            has_gguf = true;
        }
    }
    match descriptors.len() {
        0 => find_gguf_in_dir_excluding(dir, exclude_gguf),
        1 if !has_gguf => Ok(descriptors.remove(0)),
        _ => Err(JoshuaError::ModelLoad(format!(
            "ambiguous model directory {}; select a .gguf or .sllm.json file explicitly",
            dir.display()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::footprint::header_with_tensors;

    #[test]
    fn page_size_params_are_correct() {
        assert_eq!(PageSize::TwoMiB.params(), (Some(21), 2 * 1024 * 1024));
        assert_eq!(PageSize::OneGiB.params(), (Some(30), 1024 * 1024 * 1024));
        // System default: no size selector, and a sane power-of-two byte size.
        let (bits, bytes) = PageSize::Default.params();
        assert_eq!(bits, None);
        assert!(bytes >= 4096 && bytes.is_power_of_two(), "got {bytes}");
    }

    #[test]
    fn default_hugepage_bytes_is_sane() {
        let bytes = default_hugepage_bytes();
        assert!(
            bytes >= 2 * 1024 * 1024 && bytes.is_power_of_two(),
            "got {bytes}"
        );
    }

    /// A huge-page pool: page size in MiB, free megabytes, no surplus.
    fn pool(page_mib: usize, free_mib: u64) -> HugePool {
        HugePool {
            page_bytes: page_mib * 1024 * 1024,
            free_bytes: free_mib * 1024 * 1024,
            surplus_bytes: 0,
        }
    }

    /// The 1 GiB and 2 MiB sizes, in bytes, for readable call sites.
    const GIB_BYTES: usize = 1024 * 1024 * 1024;
    const MIB2_BYTES: usize = 2 * 1024 * 1024;
    fn gib(n: u64) -> u64 { n * 1024 * 1024 * 1024 }

    /// The pool preflight must honour an available 1 GiB request exactly — a
    /// real 1 GiB mapping is the point of asking for it.
    #[test]
    fn select_huge_page_honours_an_available_request() {
        let pools = [pool(1024, 60 * 1024), pool(2, 60 * 1024)];
        let (chosen, degraded, mapped_len) =
            select_huge_page(&pools, GIB_BYTES, gib(58) + 1).unwrap();
        assert_eq!(chosen.page_bytes, GIB_BYTES);
        assert!(!degraded, "an available 1 GiB pool must never be silently downgraded");
        // 58 GiB + 1 byte needs 59 whole 1 GiB pages, not 58.
        assert_eq!(mapped_len, gib(59), "length rounded to the chosen size");
    }

    /// 1 GiB pages exist but are fragmentation-capped below the model: the load
    /// must fall back to 2 MiB rather than failing outright.
    #[test]
    fn select_huge_page_degrades_when_the_requested_size_cannot_hold_the_model() {
        let pools = [pool(1024, 31 * 1024), pool(2, 70 * 1024)];
        let model = 62_394_667_168u64; // the reap-150b GGUF, as measured
        let (chosen, degraded, mapped_len) = select_huge_page(&pools, GIB_BYTES, model).unwrap();
        assert_eq!(chosen.page_bytes, MIB2_BYTES, "must fall back to the size that fits");
        assert!(degraded, "the caller has to warn that the request changed");
        assert_eq!(mapped_len % MIB2_BYTES as u64, 0, "length is a whole number of chosen pages");
        assert!(mapped_len >= model);
    }

    /// Regression: each candidate must be measured against **its own** page
    /// size.  Rounding once at the requested 1 GiB size rejected a 2 MiB pool
    /// that could comfortably hold the file (2 MiB + 1 byte needs two 2 MiB
    /// pages, not one gibibyte).
    #[test]
    fn select_huge_page_rounds_each_candidate_to_its_own_page_size() {
        let pools = [pool(1024, 0), pool(2, 4)];
        let model = 2 * 1024 * 1024 + 1;
        let (chosen, degraded, mapped_len) =
            select_huge_page(&pools, GIB_BYTES, model).unwrap();
        assert_eq!(chosen.page_bytes, MIB2_BYTES);
        assert!(degraded);
        assert_eq!(mapped_len, 4 * 1024 * 1024, "two 2 MiB pages, not one 1 GiB page");
    }

    /// Regression: Linux hands out surplus pages beyond `nr_hugepages` when
    /// overcommit allows it.  Counting only the persistent free pool rejected
    /// mappings the kernel would have satisfied.
    #[test]
    fn select_huge_page_counts_surplus_allowance_as_available() {
        let empty_pool_with_headroom = HugePool {
            page_bytes: MIB2_BYTES,
            free_bytes: 0,
            surplus_bytes: 4 * 1024 * 1024,
        };
        let (chosen, _, mapped_len) =
            select_huge_page(&[empty_pool_with_headroom], MIB2_BYTES, 2 * 1024 * 1024 + 1)
                .expect("surplus allowance must be usable");
        assert_eq!(chosen.page_bytes, MIB2_BYTES);
        assert_eq!(mapped_len, 4 * 1024 * 1024);
    }

    /// Surplus already consumed by other mappings is not ours to count.
    #[test]
    fn select_huge_page_does_not_double_count_consumed_surplus() {
        let p = HugePool {
            page_bytes: MIB2_BYTES,
            free_bytes: 0,
            surplus_bytes: 0, // allowance fully spent already
        };
        assert!(select_huge_page(&[p], MIB2_BYTES, gib(1)).is_none());
    }

    /// Regression: a size whose selector bits cannot be computed must never be
    /// chosen — `None` means "kernel default size", so preflight and mapping
    /// would disagree about which pages are actually being asked for.
    #[test]
    fn select_huge_page_refuses_sizes_it_cannot_encode() {
        // 3 MiB is not a power of two: unencodable.  1 MiB is below the minimum.
        let bad = [pool(3, 70 * 1024), pool(1, 70 * 1024)];
        assert!(select_huge_page(&bad, GIB_BYTES, gib(8)).is_none());
        // 64 MiB *is* encodable and must be preferred when it is the largest fit.
        let ok = [pool(64, 70 * 1024), pool(2, 70 * 1024)];
        let (chosen, degraded, _) = select_huge_page(&ok, GIB_BYTES, gib(8)).unwrap();
        assert_eq!(chosen.page_bytes, 64 * 1024 * 1024);
        assert!(degraded);
    }

    /// Nothing fits: report it instead of attempting a mapping that must fail.
    #[test]
    fn select_huge_page_reports_when_no_size_fits() {
        let pools = [pool(1024, 4 * 1024), pool(2, 8 * 1024)];
        assert!(select_huge_page(&pools, GIB_BYTES, gib(59)).is_none());
    }

    /// 4 KiB base pages are not huge pages and must never be chosen; an empty
    /// inventory means "cannot tell", not "no way".
    #[test]
    fn select_huge_page_ignores_base_pages_and_empty_inventories() {
        let base_only = [HugePool {
            page_bytes: 4 * 1024,
            free_bytes: gib(200),
            surplus_bytes: 0,
        }];
        assert!(select_huge_page(&base_only, MIB2_BYTES, gib(1)).is_none());
        assert!(
            select_huge_page(&[], MIB2_BYTES, gib(10)).is_none(),
            "no inventory must read as unknown, not as impossible"
        );
    }

    #[test]
    fn huge_page_bits_encodes_every_power_of_two_size_at_least_2mib() {
        assert_eq!(huge_page_bits(2 * 1024 * 1024), Some(21));
        assert_eq!(huge_page_bits(64 * 1024 * 1024), Some(26));
        assert_eq!(huge_page_bits(1024 * 1024 * 1024), Some(30));
        assert_eq!(huge_page_bits(4 * 1024), None, "below the huge-page minimum");
        assert_eq!(huge_page_bits(3 * 1024 * 1024), None, "not a power of two");
    }

    /// The advice/mlock path must never fail the load, even when the mapping
    /// or the memlock limit is small (warnings only).
    #[cfg(unix)]
    #[test]
    fn apply_hot_weight_pinning_is_best_effort_on_a_real_mapping() {
        let (path, _) = model_fixture("pin.gguf", &vec![0u8; 16 * 4096]);
        let file = File::open(&path).expect("reopen fixture");
        let mmap = unsafe { Mmap::map(&file) }.expect("mmap fixture");

        // Empty tensor table: nothing to do, still Ok.
        let empty = crate::gguf_ext::GgufHeader {
            version: 3,
            metadata: std::collections::HashMap::new(),
            tensors: std::collections::HashMap::new(),
            tensor_data_offset: 0,
        };
        apply_hot_weight_pinning(&mmap, &empty, true, MlockMode::On, None).expect("no tensors is fine");

        // Real split: prefetch + lock, plus the random hint on experts.
        let header = header_with_tensors(
            0,
            &[
                ("token_embd.weight", 0),
                ("blk.0.ffn_gate_exps.weight", 4096),
            ],
        );
        apply_hot_weight_pinning(&mmap, &header, true, MlockMode::On, None)
            .expect("advice/mlock is best effort");

        let _ = std::fs::remove_file(&path);
    }

    #[cfg(unix)]
    #[test]
    fn bounded_weight_residency_skips_sparse_weights_and_charges_whole_pages() {
        let page = 4096;
        let header = header_with_tensors(0, &[
            ("token_embd.weight", 0),
            ("output.weight", page as u64),
            ("blk.0.attn_q.weight", (2 * page + 16) as u64),
            ("blk.0.ffn_gate_inp.weight", (3 * page + 16) as u64),
            ("blk.0.ffn_gate_exps.weight", (4 * page + 16) as u64),
        ]);
        let map_len = 6 * page + 7;
        for budget in [0, 1, 4095, 4096, 8191, 8192, 8193, 16384, u64::MAX] {
            let ranges = bounded_weight_lock_ranges(&header, map_len, page, budget);
            let bytes = aligned_range_bytes(&ranges, page, map_len);
            assert!(bytes <= budget);
            assert!(ranges.iter().all(|&(off, len)| {
                off >= page && off + len <= 5 * page && off % page == 0 && len % page == 0
            }));
        }
        assert_eq!(bounded_weight_lock_ranges(&header, map_len, page, 8193), vec![(page, 2 * page)]);
        assert_eq!(bounded_weight_lock_ranges(&header, map_len, page, u64::MAX), vec![(page, 4 * page)]);
    }

    #[cfg(unix)]
    #[test]
    fn bounded_weight_residency_keeps_a_tied_output_embedding() {
        let header = header_with_tensors(0, &[
            ("token_embd.weight", 0), ("blk.0.attn_q.weight", 8192),
        ]);
        assert_eq!(bounded_weight_lock_ranges(&header, 16384, 4096, 4096), vec![(0, 4096)]);
    }

    #[cfg(unix)]
    #[test]
    fn bounded_weight_residency_accounts_for_the_final_partial_page() {
        let header = header_with_tensors(0, &[("output.weight", 4097)]);
        let ranges = bounded_weight_lock_ranges(&header, 8193, 4096, 8192);
        assert_eq!(ranges, vec![(4096, 8192)]);
        assert_eq!(aligned_range_bytes(&ranges, 4096, 8193), 8192);
        assert_eq!(bounded_weight_lock_ranges(&header, 8193, 4096, 4096), vec![(4096, 4096)]);
    }

    /// Whole-model prefetch must never fail the load: `MADV_WILLNEED` over
    /// the whole mapping is advisory, and a mapping that supports advice at
    /// all accepts it.  The observable contract is a usable mapping of the
    /// full file length whose contents are readable.
    #[cfg(unix)]
    #[test]
    fn map_model_prefetch_whole_is_best_effort_and_readable() {
        let payload = vec![7u8; 64 * 1024];
        let (path, _) = model_fixture("prefetch.gguf", &payload);

        // With prefetch (and with pinning, which skips the blanket hint too):
        let (mmap, _) = map_model(&path, HugePages::Off, false, MmapMode::Auto, true, true)
            .expect("prefetching map must succeed");
        assert_eq!(mmap.len(), payload.len());
        assert!(mmap[..].iter().all(|&b| b == 7), "contents readable");

        // And without any of it — the plain default path.
        let (mmap, _) = map_model(&path, HugePages::Off, false, MmapMode::Auto, false, false)
            .expect("plain map must still succeed");
        assert_eq!(mmap.len(), payload.len());

        let _ = std::fs::remove_file(&path);
    }

    #[cfg(unix)]
    #[test]
    fn anonymous_copy_holds_the_file_on_base_pages() {
        // An odd length checks the page padding past EOF reads as zeros.
        let payload: Vec<u8> = (0..70_001u32).map(|i| (i % 251) as u8).collect();
        let (path, _) = model_fixture("anon-copy.gguf", &payload);
        let (mmap, _) = map_model(&path, HugePages::Anonymous, false, MmapMode::Auto, false, false)
            .expect("anonymous copy must succeed");
        assert!(mmap.len() >= payload.len());
        assert_eq!(&mmap[..payload.len()], &payload[..]);
        assert!(mmap[payload.len()..].iter().all(|&b| b == 0));
        #[cfg(target_os = "linux")]
        assert_eq!(thp_eligible_for(mmap.as_ptr() as usize), Some(false));
        let _ = std::fs::remove_file(&path);
    }

    #[cfg(unix)]
    #[test]
    fn mlock_decision_degrades_or_fails_on_short_limit() {
        let required = 8 * 1024 * 1024 * 1024; // 8 GiB hot set
                                               // On: too-small limit degrades; sufficient or unknown limit proceeds.
        assert_eq!(
            mlock_decision(MlockMode::On, Some(8 * 1024 * 1024), required),
            MlockDecision::Degrade
        );
        assert_eq!(
            mlock_decision(MlockMode::On, Some(required), required),
            MlockDecision::Proceed
        );
        assert_eq!(
            mlock_decision(MlockMode::On, Some(required + 1), required),
            MlockDecision::Proceed
        );
        assert_eq!(
            mlock_decision(MlockMode::On, None, required),
            MlockDecision::Proceed
        );
        // Required: too-small limit fails the load; sufficient or unknown
        // limit proceeds (an unreadable limit is not fatal — runtime mlock
        // failures still get reported).
        assert_eq!(
            mlock_decision(MlockMode::Required, Some(8 * 1024 * 1024), required),
            MlockDecision::Fail
        );
        assert_eq!(
            mlock_decision(MlockMode::Required, Some(required), required),
            MlockDecision::Proceed
        );
        assert_eq!(
            mlock_decision(MlockMode::Required, None, required),
            MlockDecision::Proceed
        );
    }

    #[cfg(unix)]
    #[test]
    fn memlock_limit_bytes_reads_without_panicking() {
        // The value is environment-dependent; this only pins down that the
        // syscall path works (returns Some for a finite limit, None for
        // unlimited — never a panic).
        if let Some(bytes) = memlock_limit_bytes() {
            assert!(bytes > 0, "a finite memlock limit must be positive");
        }
    }

    #[cfg(unix)]
    #[test]
    fn aligned_range_bytes_rounds_to_pages_and_clamps() {
        let page = 4096;
        // Exact page already aligned.
        assert_eq!(aligned_range_bytes(&[(0, 4096)], page, 1 << 20), 4096);
        // Sub-page range still locks the whole page.
        assert_eq!(aligned_range_bytes(&[(100, 100)], page, 1 << 20), 4096);
        // Two disjoint ranges lock two pages each... on distinct pages.
        assert_eq!(
            aligned_range_bytes(&[(0, 100), (8192, 100)], page, 1 << 20),
            2 * 4096
        );
        // Ranges on the same page merge into one page of locked memory.
        assert_eq!(
            aligned_range_bytes(&[(0, 100), (100, 100)], page, 1 << 20),
            4096
        );
        // Clamped to the mapping: a range running past the end locks only
        // what exists (and the partial tail page still counts).
        assert_eq!(aligned_range_bytes(&[(0, 1 << 20)], page, 4096 + 10), 8192);
    }

    /// Write `bytes` to a temp file, returning its path and an open handle.
    fn model_fixture(name: &str, bytes: &[u8]) -> (PathBuf, File) {
        use std::io::Write;
        let path =
            std::env::temp_dir().join(format!("joshua-mapcheck-{}-{name}", std::process::id()));
        let mut f = File::create(&path).expect("create fixture");
        f.write_all(bytes).expect("write fixture");
        drop(f);
        let opened = File::open(&path).expect("open fixture");
        (path, opened)
    }

    #[test]
    fn compressed_model_warns_by_default_and_errors_when_mmap_is_explicit() {
        // A gzip stream that happens to be named `.gguf`.
        let (path, file) = model_fixture("gz.gguf", b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\x03");

        // Implicit mapping: complain in the log, but let the load proceed and
        // fail (or not) on its own terms.
        check_mappable(&path, &file, MmapMode::Auto, true).expect("warn, not fail");

        // Explicit request: refuse, naming the format and the way out.
        let err = check_mappable(&path, &file, MmapMode::Required, true).unwrap_err();
        assert!(matches!(err, JoshuaError::ModelLoad(_)));
        let msg = err.to_string();
        assert!(msg.contains("gzip"), "got: {msg}");
        assert!(msg.contains("gunzip"), "got: {msg}");

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn plain_model_file_passes_the_mappability_check() {
        let (path, file) = model_fixture("plain.gguf", b"GGUF\x03\x00\x00\x00");
        check_mappable(&path, &file, MmapMode::Auto, true).expect("plain GGUF is fine");
        check_mappable(&path, &file, MmapMode::Required, true).expect("plain GGUF is fine");
        let _ = std::fs::remove_file(&path);
    }

    /// Filesystem-level compression only matters for a mapping that faults
    /// through the file; the huge-page path copies the model in one pass.
    #[cfg(unix)]
    #[test]
    fn filesystem_compression_is_ignored_for_the_anonymous_copy() {
        let path = std::env::temp_dir().join(format!(
            "joshua-mapcheck-{}-sparse.gguf",
            std::process::id()
        ));
        let mut f = File::create(&path).expect("create sparse fixture");
        // A written prefix plus a hole for the rest: allocation-poor in the
        // same way a transparently compressed file is, and creatable anywhere.
        std::io::Write::write_all(&mut f, &[0x5Au8; 64 * 1024]).expect("write prefix");
        f.set_len(64 * 1024 * 1024).expect("set_len");
        drop(f);
        let file = File::open(&path).expect("open sparse fixture");

        // Not every filesystem reports a sparse allocation; skip where the
        // condition under test cannot be created.
        if !matches!(
            crate::compression::detect_gguf(&file),
            Some(crate::compression::Compression::Filesystem { .. })
        ) {
            let _ = std::fs::remove_file(&path);
            return;
        }

        // Anonymous copy: not this check's problem, even when mmap is required.
        check_mappable(&path, &file, MmapMode::Required, false).expect("copy path is unaffected");
        // File-backed mapping: warn by default, refuse when asked explicitly.
        check_mappable(&path, &file, MmapMode::Auto, true).expect("warn, not fail");
        assert!(check_mappable(&path, &file, MmapMode::Required, true).is_err());

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn resolve_tokenizer_path_falls_back_to_tokenizer_compat() {
        let dir = std::env::temp_dir().join(format!(
            "joshua-tok-compat-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let compat_dir = dir.join("tokenizer-compat");
        std::fs::create_dir_all(&compat_dir).unwrap();
        let compat_tok = compat_dir.join("tokenizer.json");
        std::fs::write(&compat_tok, b"{}").unwrap();

        assert_eq!(resolve_tokenizer_path(&dir).unwrap(), compat_tok);

        // Root `tokenizer.json` wins when present.
        let root_tok = dir.join("tokenizer.json");
        std::fs::write(&root_tok, b"{}").unwrap();
        assert_eq!(resolve_tokenizer_path(&dir).unwrap(), root_tok);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn find_gguf_in_dir_prefers_split_part_one_and_skips_mmproj_and_gguf_file() {
        let dir = std::env::temp_dir().join(format!(
            "joshua-find-gguf-split-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("mmproj-BF16.gguf"), b"").unwrap();
        std::fs::write(dir.join("engram-Q8_0.gguf_file"), b"").unwrap();
        std::fs::write(dir.join("Qwen4-35B-A3B-00002-of-00002.gguf"), b"").unwrap();
        std::fs::write(dir.join("Qwen4-35B-A3B-00001-of-00002.gguf"), b"").unwrap();

        assert_eq!(
            find_gguf_in_dir(&dir).unwrap(),
            dir.join("Qwen4-35B-A3B-00001-of-00002.gguf")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
