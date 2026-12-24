//! One owned model mapping, possibly composed of differently-sized huge pages.
//!
//! Joshua maps the GGUF once and cuts every tensor out of that single mapping
//! (see [`crate::mmap_tensor`]), so the load path needs *one* object that
//! behaves like a byte slice.  `memmap2::Mmap` cannot be that object for a
//! mixed-page mapping: it exposes no constructor for a region the caller
//! already mapped, so a mapping made of two `MAP_HUGETLB` sub-regions of
//! different sizes cannot be handed back as an `Mmap`.
//!
//! [`ModelMapping`] closes that gap.  It is either an ordinary file-backed
//! `Mmap` — today's behaviour, untouched — or a single contiguous virtual
//! range this module owns and unmaps itself.  The range may be backed by a
//! head of 1 GiB pages and a tail of 2 MiB pages, because two `MAP_FIXED`
//! sub-mappings inside one reserved range are simply addresses: a tensor may
//! straddle the boundary and the kernel walks whichever page table entry the
//! touch lands on.  Nothing about the tensors changes.
//!
//! # Why tier at all
//!
//! `PageSize::OneGiB` used to be all-or-nothing: either the whole model fits in
//! 1 GiB pages or the load fails.  Hosts rarely cooperate.  On the reference
//! machine (Ryzen 9 9950X, 80 GiB, DDR5 at 4000 MT/s) the kernel will gather at
//! most 31 of the 59 one-gibibyte pages a 58.1 GiB model needs, even after
//! `drop_caches` and `compact_memory`.  Tiering keeps the pages the host *can*
//! provide — 31 whole gibibytes of single-entry coverage — and pays for the rest
//! with 2 MiB pages, instead of throwing away all 31 because they could not
//! cover everything.
//!
//! The page-split arithmetic is in [`HugeSplit`] and is pure, so the rules that
//! decide how much of the model ends up on which page size can be tested
//! without a pool, a device, or a root-owned sysctl.

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = PAGE_1GIB;
    const MIB: u64 = PAGE_2MIB;
    const MIB32: u64 = PAGE_32MIB;

    /// The reference host, measured: a 62,394,667,168-byte GGUF against 31 free
    /// 1 GiB pages (the most the kernel would gather after `drop_caches` and
    /// `compact_memory`) and a large 2 MiB pool.  Tiering must keep all 31
    /// gibibytes and cover the rest with 2 MiB pages.
    #[test]
    fn plan_tiers_to_what_the_host_can_actually_gather() {
        let tail_page = default_tail_page_bytes();
        let model = 62_394_667_168;
        let split = plan_huge_split(model, 31 * GIB, 70 * GIB).expect("both pools");
        assert_eq!(split.head_bytes, 31 * GIB, "every available 1 GiB page is used");
        assert_eq!(split.head_pages(), 31);
        assert_eq!(split.tail_bytes % tail_page, 0, "tail is whole tail huge pages");
        assert!(
            split.total_bytes() >= model,
            "mapping covers the model: {} < {model}",
            split.total_bytes()
        );
        // All-tail for the same model: tiering with 1 GiB pages must do
        // materially better, which is the entire point of the change.
        let flat = model.div_ceil(tail_page);
        assert!(
            split.page_entries() * 2 < flat,
            "expected >2x fewer entries: {} vs {}",
            split.page_entries(),
            flat
        );
    }

    /// No 1 GiB pages at all: the split degenerates to a single-size
    /// tail huge-page mapping (2 MiB on 4 KiB hosts, 32 MiB on 16 KiB hosts),
    /// with no head.
    #[test]
    fn plan_without_any_1gib_pool_is_all_tail() {
        let tail_page = default_tail_page_bytes();
        let model = 62_394_667_168;
        let split = plan_huge_split(model, 0, 70 * GIB).expect("tail pool alone");
        assert_eq!(split.head_bytes, 0);
        assert_eq!(split.tail_bytes, model.div_ceil(tail_page) * tail_page);
        assert_eq!(split.head_pages(), 0);
    }

    /// Regression: with a sufficient 1 GiB pool and **no** tail pool, the head
    /// must round *up* to cover the sub-gibibyte remainder.  Rounding it down
    /// left 0.11 GiB with nowhere to go and rejected a mapping that can work.
    #[test]
    fn plan_uses_a_final_whole_gibibyte_when_no_small_pool_exists() {
        let model = 58 * GIB + GIB / 8; // 58.125 GiB
        let split = plan_huge_split(model, 59 * GIB, 0).expect("1 GiB pool alone");
        assert_eq!(split.tail_bytes, 0, "the head absorbs the remainder");
        assert_eq!(split.head_pages(), 59);
        assert!(split.total_bytes() >= model);
        assert_eq!(split.page_entries(), 59, "59 entries for the whole model");
    }

    /// Neither pool, alone or together, can cover the model.
    #[test]
    fn plan_reports_when_the_pools_cannot_cover_the_model() {
        let tail_page = default_tail_page_bytes();
        assert!(plan_huge_split(100 * GIB, 31 * GIB, 8 * GIB).is_none());
        // Exactly enough on one axis still has to work.
        assert!(plan_huge_split(tail_page, 0, tail_page).is_some());
    }

    /// A model smaller than one page still yields a legal, non-empty split.
    #[test]
    fn plan_handles_a_model_smaller_than_a_page() {
        let tail_page = default_tail_page_bytes();
        let split = plan_huge_split(1024, 0, 64 * MIB).expect("tiny model");
        assert_eq!(split.head_bytes, 0);
        assert_eq!(split.tail_bytes, tail_page, "rounded to one whole tail huge page");
        assert_eq!(split.page_entries(), 1);
    }

    /// Explicit 32 MiB tail-page planning (16 KiB Apple Silicon Linux geometry)
    /// works independently of host page size.
    #[test]
    fn plan_huge_split_supports_32mib_tail_pages() {
        let model = 33 * MIB32;
        let split = plan_huge_split_with_tail(model, 0, 64 * MIB32, MIB32).expect("32 MiB pool");
        assert_eq!(split.head_bytes, 0);
        assert_eq!(split.tail_bytes, 33 * MIB32);
        assert_eq!(split.tail_pages_for(MIB32), 33);
        assert_eq!(split.page_entries_for(MIB32), 33);

        // Model smaller than 32 MiB rounds to one 32 MiB page; a 2 MiB pool is insufficient.
        assert!(plan_huge_split_with_tail(1024, 0, MIB, MIB32).is_none());
        let tiny = plan_huge_split_with_tail(1024, 0, MIB32, MIB32).expect("one 32 MiB page");
        assert_eq!(tiny.tail_bytes, MIB32);
        assert_eq!(tiny.tail_pages_for(MIB32), 1);

        // Tiered 1 GiB + 32 MiB tail.
        let tiered = plan_huge_split_with_tail(2 * GIB + 10 * MIB32, GIB, 2 * GIB, MIB32)
            .expect("tiered 1 GiB + 32 MiB");
        assert_eq!(tiered.head_bytes, GIB);
        assert_eq!(tiered.tail_bytes, GIB + 10 * MIB32);
        assert_eq!(tiered.tail_pages_for(MIB32), 32 + 10);
    }

    /// The head is always a legal `MAP_HUGE_1GB` sub-mapping length and the tail
    /// a legal PMD huge-page sub-mapping length, whatever the pool sizes.
    #[test]
    fn plan_invariants_hold_across_pool_shapes() {
        let tail_page = default_tail_page_bytes();
        for model in [1u64, tail_page - 1, tail_page, GIB - 1, GIB, GIB + 1, 58 * GIB + 7] {
            for a1 in [0, GIB, 31 * GIB, 64 * GIB] {
                for a2 in [0, tail_page, 4 * GIB, 70 * GIB] {
                    let Some(s) = plan_huge_split(model, a1, a2) else {
                        continue;
                    };
                    assert_eq!(s.head_bytes % GIB, 0, "head is whole gibibytes");
                    assert_eq!(s.tail_bytes % tail_page, 0, "tail is whole tail huge pages");
                    assert!(s.total_bytes() >= model);
                    assert_eq!(s.head_bytes + s.tail_bytes, s.total_bytes());
                    assert!(
                        s.head_bytes <= model.div_ceil(GIB) * GIB,
                        "head never exceeds a page per gibibyte the model needs"
                    );
                }
            }
        }
    }
}

/// Bytes in the huge-page sizes this module tiers between.
///
/// `PAGE_2MIB` is the classic 4 KiB-host PMD huge-page size; `PAGE_32MIB` is
/// the PMD huge-page size on 16 KiB base-page `aarch64` Linux (Apple Silicon).
pub const PAGE_2MIB: u64 = 2 * 1024 * 1024;
pub const PAGE_32MIB: u64 = 32 * 1024 * 1024;
pub const PAGE_1GIB: u64 = 1024 * 1024 * 1024;

/// Default tail huge-page size for the host.
///
/// Returns [`PAGE_2MIB`] on 4 KiB hosts (including x86_64) for zero behavior
/// change, and respects [`crate::engine::default_hugepage_bytes()`] when
/// `base_page_size() == 16384` (32 MiB on Apple Silicon Linux).
pub fn default_tail_page_bytes() -> u64 {
    if crate::engine::base_page_size() == 16384 {
        (crate::engine::default_hugepage_bytes() as u64).max(PAGE_2MIB)
    } else {
        PAGE_2MIB
    }
}

/// How a model mapping is split between 1 GiB and PMD huge pages (2 MiB on
/// 4 KiB hosts, or 32 MiB on 16 KiB Apple Silicon Linux).
///
/// Produced by [`plan_huge_split`] and consumed by the Linux mapping code.  The
/// head is always page-aligned to 1 GiB so a `MAP_HUGETLB` + `MAP_HUGE_1GB`
/// sub-mapping is legal at that address; the tail is a whole number of tail
/// huge pages, which also makes the *total* a whole number of tail huge pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HugeSplit {
    /// Bytes covered by 1 GiB pages at the start of the mapping.
    pub head_bytes: u64,
    /// Bytes covered by tail huge pages (2 MiB or 32 MiB) after the head.
    pub tail_bytes: u64,
}

impl HugeSplit {
    /// Total length of the mapping, and the only length `munmap` may use.
    pub fn total_bytes(&self) -> u64 {
        self.head_bytes + self.tail_bytes
    }

    /// Whole 1 GiB pages in the head.
    pub fn head_pages(&self) -> u64 {
        self.head_bytes / PAGE_1GIB
    }

    /// Whole tail huge pages in the tail (for the host's [`default_tail_page_bytes`]).
    pub fn tail_pages(&self) -> u64 {
        self.tail_pages_for(default_tail_page_bytes())
    }

    /// Whole tail huge pages in the tail for an explicit `tail_page_bytes` size.
    pub fn tail_pages_for(&self, tail_page_bytes: u64) -> u64 {
        assert!(tail_page_bytes > 0, "tail_page_bytes must be non-zero");
        self.tail_bytes / tail_page_bytes
    }

    /// Approximate number of page-table entries the model mapping costs, which
    /// is the whole point: fewer entries, fewer TLB misses on a weight sweep.
    pub fn page_entries(&self) -> u64 {
        self.head_pages() + self.tail_pages()
    }

    /// Approximate number of page-table entries for an explicit `tail_page_bytes` size.
    pub fn page_entries_for(&self, tail_page_bytes: u64) -> u64 {
        self.head_pages() + self.tail_pages_for(tail_page_bytes)
    }
}

/// Round `n` up to a whole multiple of `page`, or `None` on overflow.
fn round_up(n: u64, page: u64) -> Option<u64> {
    n.checked_add(page - 1).map(|v| v / page * page)
}

/// Decide the 1 GiB / tail huge-page split for a model of `model_len` bytes,
/// using the host's [`default_tail_page_bytes`] (2 MiB on 4 KiB hosts,
/// 32 MiB on 16 KiB Apple Silicon Linux).
///
/// `avail_1gib` and `avail_tail` are the bytes the kernel could plausibly hand
/// out at each size (free pool plus unspent surplus — see
/// [`crate::engine::HugePool`]).
///
/// 1 GiB pages are strictly better — each one replaces 512 of the 2 MiB pages
/// (or 32 of the 32 MiB pages) — so the head is taken **as large as the model
/// needs and the pool allows**, and only the remainder falls to tail huge pages.
/// The head is rounded *up* to a whole gibibyte, because a model of 58.11 GiB
/// with 59 GiB of 1 GiB pages and no tail pool at all should map 59 whole pages
/// rather than fail looking for 0.11 GiB of tail pages it cannot get.
///
/// Returns `None` when the two pools together cannot cover the model, which the
/// caller turns into a clear error or a normal file-backed mapping.
///
/// No `mmap`, no root; on 16 KiB hosts [`default_tail_page_bytes`] reads
/// `/proc/meminfo` (use [`plan_huge_split_with_tail`] for a strictly pure call).
pub fn plan_huge_split(model_len: u64, avail_1gib: u64, avail_tail: u64) -> Option<HugeSplit> {
    plan_huge_split_with_tail(model_len, avail_1gib, avail_tail, default_tail_page_bytes())
}

/// Like [`plan_huge_split`], parameterized over `tail_page_bytes` (e.g.
/// [`PAGE_2MIB`] or [`PAGE_32MIB`]).
pub fn plan_huge_split_with_tail(
    model_len: u64,
    avail_1gib: u64,
    avail_tail: u64,
    tail_page_bytes: u64,
) -> Option<HugeSplit> {
    if tail_page_bytes == 0 || !tail_page_bytes.is_power_of_two() || tail_page_bytes > PAGE_1GIB {
        return None;
    }
    // Minimum mapping length: a whole number of tail huge pages.
    let minimum = round_up(model_len, tail_page_bytes)?;
    // Head that would cover the model on its own.
    let full_head = round_up(minimum, PAGE_1GIB)?;
    let head_bytes = full_head.min((avail_1gib / PAGE_1GIB) * PAGE_1GIB);
    let tail_capacity = (avail_tail / tail_page_bytes) * tail_page_bytes;
    // The mapping must cover `minimum`; a larger head is allowed to overshoot it.
    let mapped = minimum.max(head_bytes);
    let tail_bytes = mapped - head_bytes;
    (tail_bytes <= tail_capacity).then_some(HugeSplit {
        head_bytes,
        tail_bytes,
    })
}
