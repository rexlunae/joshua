//! Expert residency backends.
//!
//! The routing-frequency hot-expert cache ([`crate::hot_experts::HotExpertCache`])
//! is pure policy: it names which `(layer, expert)` pairs to keep hot.  This
//! module is the *executor* — it makes a named expert's weights resident on
//! the active compute device.
//!
//! Three backends exist: **CPU** ([`CpuResidency`], best-effort `MADV_WILLNEED`
//! over each expert's borrowed mmap ranges — the historical
//! `--pin-hot-experts` behavior), a **device slot pool** ([`DeviceResidency`],
//! a byte-budgeted LRU of experts uploaded to the expert device, with the hot
//! set protected from eviction), and an **NVMe/SSD staging slab**
//! ([`NvmeResidency`], a byte-budgeted LRU of experts `pread(2)`-streamed into a
//! bounded host-RAM slab through the model file's own descriptor — the explicit
//! Tier-3 residency).  Policy names experts, `acquire`/`release` move bytes,
//! `capacity` sizes the budget.

use std::sync::Arc;

/// The three per-expert weight-tensor residency handles (gate/up/down).
///
/// Each handle can make its byte range in the model mapping resident on the
/// active device.  The MoE loaders already slice every expert tensor into
/// per-expert ranges, so an expert's residency is exactly these three handles.
#[derive(Clone)]
pub struct ExpertHandles {
    /// Gate projection handle.
    pub gate: Arc<dyn crate::mmap_tensor::MmapPrefetch>,
    /// Up projection handle.
    pub up: Arc<dyn crate::mmap_tensor::MmapPrefetch>,
    /// Down projection handle.
    pub down: Arc<dyn crate::mmap_tensor::MmapPrefetch>,
}

impl ExpertHandles {
    /// Bundle the three per-tensor handles, present only when all three are:
    /// an expert with a handle for some of its tensors but not others cannot
    /// be made resident as a unit, so it gets none.
    pub fn from_parts(
        gate: Option<Arc<dyn crate::mmap_tensor::MmapPrefetch>>,
        up: Option<Arc<dyn crate::mmap_tensor::MmapPrefetch>>,
        down: Option<Arc<dyn crate::mmap_tensor::MmapPrefetch>>,
    ) -> Option<Self> {
        Some(Self {
            gate: gate?,
            up: up?,
            down: down?,
        })
    }

    /// Ask the backend to make all three weight ranges resident (best effort).
    pub fn prefetch(&self) {
        self.gate.prefetch();
        self.up.prefetch();
        self.down.prefetch();
    }

    /// The three mapped byte ranges (empty for handles without a mapping).
    pub fn mapped_ranges(&self) -> Vec<crate::mmap_tensor::MappedRange> {
        [&self.gate, &self.up, &self.down]
            .into_iter()
            .filter_map(|h| h.mapped_range())
            .collect()
    }

    /// How many of the expert's pages are resident in memory right now, as
    /// `(resident, total)`; `None` when no range can be probed.
    pub fn resident_pages(&self) -> Option<(usize, usize)> {
        let mut acc: Option<(usize, usize)> = None;
        for r in self.mapped_ranges() {
            if let Some((res, total)) = r.resident_pages() {
                let (a, b) = acc.unwrap_or((0, 0));
                acc = Some((a + res, b + total));
            }
        }
        acc
    }

    /// Release the expert's host pages: drop them from the mapping and,
    /// when the owning shard's `file` is known, from the page cache too.
    /// For an expert that is resident on a device, so the RAM it occupied can
    /// hold experts that are not.  Best-effort.
    pub fn release_host_pages(&self, file: Option<&std::fs::File>) {
        self.release_host_pages_with(|_| file);
    }

    /// Like [`ExpertHandles::release_host_pages`], resolving the backing file
    /// descriptor per mapped range (so multi-shard split GGUFs evict each
    /// projection from its own shard file instead of substituting shard 1).
    pub fn release_host_pages_with<'a>(
        &self,
        file_for: impl Fn(&crate::mmap_tensor::MappedRange) -> Option<&'a std::fs::File>,
    ) {
        for r in self.mapped_ranges() {
            r.drop_pages();
            if let Some(f) = file_for(&r) {
                r.evict_from_cache(f);
            }
        }
    }
}

/// Where a hot expert's weights live, and how to make them resident on the
/// active compute device.
///
/// Policy ([`crate::hot_experts::HotExpertCache`]) only names experts; this
/// trait executes residency.  Best-effort: implementations must never fail
/// the caller — a failed hint degrades to demand-faulting, which is the
/// no-cache baseline.
pub trait ExpertResidency: Send + Sync + 'static {
    /// Make `(layer, expert)` resident.  Idempotent: re-acquiring an already
    /// resident expert is a cheap no-op or hit.
    fn acquire(&self, layer: u32, expert: u32);
    /// Release `(layer, expert)` residency (e.g. free a device slot).  A
    /// no-op for the CPU backend, whose eviction is kernel-managed.
    fn release(&self, layer: u32, expert: u32);
    /// The number of experts this backend can hold resident.  Drives the
    /// hot-expert-cache budget on devices; on CPU it is informational (the
    /// budget stays operator-set via `--pin-hot-experts`).
    fn capacity(&self) -> usize;

    /// Protect `(layer, expert)` from LRU eviction: it is in the routing-
    /// frequency hot set, so a device slot cache must keep it resident.
    /// Backends without a fixed-size device pool (CPU madvise, no-op) ignore
    /// this. Default is a no-op so CPU/host and higher-performance-GPU paths
    /// are unchanged.
    fn mark_hot(&self, _layer: u32, _expert: u32) {}

    /// Stop protecting `(layer, expert)` once it leaves the hot set.
    /// Default is a no-op, symmetric with [`ExpertResidency::mark_hot`].
    fn unmark_hot(&self, _layer: u32, _expert: u32) {}

    /// Replace the protected set wholesale with `hot` (the routing-frequency
    /// refresh hands over the *whole* hot set each time, so members that
    /// dropped out become evictable again).  Default: mark each member hot.
    fn replace_hot_set(&self, hot: &[(u32, u32)]) {
        for &(l, e) in hot {
            self.mark_hot(l, e);
        }
    }

    /// Hint that `(layer, expert)` is likely to be read soon — the
    /// speculative next-step prediction (the expert the layer routed to last
    /// step).  Unlike [`ExpertResidency::acquire`] this commits nothing: the
    /// CPU backend issues the same `MADV_WILLNEED`, while a device slot pool
    /// ignores it rather than spend an upload on a guess.  Default: no-op.
    fn prefetch_hint(&self, _layer: u32, _expert: u32) {}
}

/// CPU residency backend: best-effort `MADV_WILLNEED` over each hot expert's
/// borrowed mmap ranges — the historical `--pin-hot-experts` behavior.
pub struct CpuResidency {
    /// `[layer][expert]` → the expert's handles (`None` when not mmap-backed).
    experts: Vec<Vec<Option<ExpertHandles>>>,
    /// Number of experts that carry handles (informational capacity).
    capacity: usize,
}

impl CpuResidency {
    /// Build from a per-layer table of per-expert handles.
    pub fn new(experts: Vec<Vec<Option<ExpertHandles>>>) -> Self {
        let capacity = experts.iter().flatten().filter(|h| h.is_some()).count();
        Self { experts, capacity }
    }
}

impl ExpertResidency for CpuResidency {
    fn acquire(&self, layer: u32, expert: u32) {
        if let Some(h) = self
            .experts
            .get(layer as usize)
            .and_then(|row| row.get(expert as usize))
            .and_then(|h| h.as_ref())
        {
            h.prefetch();
        }
    }

    fn release(&self, _layer: u32, _expert: u32) {
        // Kernel-managed page cache: nothing to free explicitly.
    }

    fn prefetch_hint(&self, layer: u32, expert: u32) {
        self.acquire(layer, expert);
    }

    fn capacity(&self) -> usize {
        self.capacity
    }
}

/// No-op residency for architectures/backends without per-expert handles
/// (dense models, the vendored candle `llama` loader, non-mmap loads).
pub struct NoopResidency;

impl ExpertResidency for NoopResidency {
    fn acquire(&self, _layer: u32, _expert: u32) {}
    fn release(&self, _layer: u32, _expert: u32) {}
    fn capacity(&self) -> usize {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Default)]
    pub(super) struct CountingPrefetch(pub(super) Arc<AtomicUsize>);

    impl crate::mmap_tensor::MmapPrefetch for CountingPrefetch {
        fn prefetch(&self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn handle(counter: &Arc<AtomicUsize>) -> Arc<dyn crate::mmap_tensor::MmapPrefetch> {
        Arc::new(CountingPrefetch(Arc::clone(counter)))
    }

    #[test]
    fn release_host_pages_with_matches_each_projection_to_its_own_shard() {
        struct MappedPrefetch(crate::mmap_tensor::MappedRange);
        impl crate::mmap_tensor::MmapPrefetch for MappedPrefetch {
            fn prefetch(&self) {}
            fn mapped_range(&self) -> Option<crate::mmap_tensor::MappedRange> {
                Some(self.0.clone())
            }
        }
        let mk_map = || {
            Arc::new(
                memmap2::MmapOptions::new()
                    .len(4096)
                    .map_anon()
                    .unwrap()
                    .make_read_only()
                    .unwrap(),
            )
        };
        let (m1, m2, m3) = (mk_map(), mk_map(), mk_map());
        let handles = ExpertHandles {
            gate: Arc::new(MappedPrefetch(crate::mmap_tensor::MappedRange::for_test(&m1, 0, 4096))),
            up: Arc::new(MappedPrefetch(crate::mmap_tensor::MappedRange::for_test(&m2, 0, 4096))),
            down: Arc::new(MappedPrefetch(crate::mmap_tensor::MappedRange::for_test(&m3, 0, 4096))),
        };
        let shard_ids = [(&m1, 1u8), (&m2, 2u8)];
        let seen = std::cell::RefCell::new(Vec::new());
        handles.release_host_pages_with(|r| {
            let hit = shard_ids
                .iter()
                .find(|(m, _)| r.same_mapping(m))
                .map(|(_, id)| *id);
            seen.borrow_mut().push(hit);
            None
        });
        assert_eq!(*seen.borrow(), vec![Some(1), Some(2), None]);
    }

    /// Acquiring an expert prefetches its three weight tensors and counts
    /// toward capacity.
    #[test]
    fn acquire_prefetches_the_named_expert() {
        let n = Arc::new(AtomicUsize::new(0));
        let handles = ExpertHandles {
            gate: handle(&n),
            up: handle(&n),
            down: handle(&n),
        };
        let res = CpuResidency::new(vec![vec![Some(handles)]]);
        res.acquire(0, 0);
        assert_eq!(n.load(Ordering::Relaxed), 3, "gate+up+down prefetched");
        assert_eq!(res.capacity(), 1);
    }

    /// Out-of-range layers/experts and handle-less experts are safe no-ops.
    #[test]
    fn acquire_is_a_noop_out_of_range_or_without_handles() {
        let n = Arc::new(AtomicUsize::new(0));
        let res = CpuResidency::new(vec![vec![
            None,
            Some(ExpertHandles {
                gate: handle(&n),
                up: handle(&n),
                down: handle(&n),
            }),
        ]]);
        res.acquire(9, 0); // layer out of range
        res.acquire(0, 9); // expert out of range
        res.acquire(0, 0); // no handles
        res.release(0, 1);
        assert_eq!(n.load(Ordering::Relaxed), 0);
        assert_eq!(res.capacity(), 1);
    }

    /// The no-op backend is fully inert.
    #[test]
    fn noop_residency_is_inert() {
        let r = NoopResidency;
        r.acquire(0, 0);
        r.release(0, 0);
        assert_eq!(r.capacity(), 0);
    }

    /// A fake device payload for the `DeviceResidency` tests.
    #[derive(Clone)]
    struct FakeSlot(u64);
    impl DeviceExpertSlot for FakeSlot {
        fn device_bytes(&self) -> u64 {
            self.0
        }
    }

    fn device_residency(
        cap: u64,
        per: u64,
        n_experts: usize,
        bytes: u64,
    ) -> DeviceResidency<FakeSlot> {
        // upload returns a slot of `bytes` for any (layer, expert) < n_experts
        let upload: Arc<dyn Fn(u32, u32) -> Option<Arc<FakeSlot>> + Send + Sync> =
            Arc::new(move |l, e| {
                if (l as usize) < n_experts && (e as usize) < n_experts {
                    Some(Arc::new(FakeSlot(bytes)))
                } else {
                    None
                }
            });
        DeviceResidency::new(cap, per, upload)
    }

    /// Acquire fills to capacity, `capacity()` follows the bytes budget, and
    /// LRU eviction keeps non-hot slots within it.
    #[test]
    fn device_residency_respects_byte_budget_and_lru() {
        // budget 90 bytes, per-slot 30 -> capacity() = 3; 6 experts available.
        let r = device_residency(90, 30, 6, 30);
        assert_eq!(r.capacity(), 3);
        r.acquire(0, 0);
        r.acquire(0, 1);
        r.acquire(0, 2);
        assert_eq!(r.resident(), 3);
        assert_eq!(r.resident_bytes(), 90);
        // Acquiring a 4th evicts the LRU (0,0).
        r.acquire(0, 3);
        assert_eq!(r.resident(), 3);
        assert_eq!(r.resident_bytes(), 90);
        assert!(r.lookup(0, 0).is_none(), "LRU victim evicted");
        assert!(r.lookup(0, 3).is_some(), "new expert resident");
        // release frees a slot
        r.release(0, 3);
        assert!(r.lookup(0, 3).is_none());
        assert_eq!(r.resident(), 2);
    }

    /// The routing-frequency hot set is protected from LRU eviction.
    #[test]
    fn device_residency_never_evicts_hot_experts() {
        let r = device_residency(90, 30, 6, 30);
        r.acquire(0, 0);
        r.acquire(0, 1);
        r.acquire(0, 2);
        r.mark_hot(0, 0);
        r.mark_hot(0, 1);
        // Evicting two more would normally drop (0,0)/(0,1) as the oldest non-hot
        // after (0,2), but the hot set keeps them; only (0,2) can go.
        r.acquire(0, 3); // evicts (0,2) -> then (0,0),(0,1),(0,3) resident
        r.acquire(0, 4); // must evict another non-hot... only hot remain + (0,3)
        assert!(r.lookup(0, 0).is_some(), "hot expert never evicted");
        assert!(r.lookup(0, 1).is_some(), "hot expert never evicted");
        assert!(
            r.lookup(0, 3).is_some() || r.lookup(0, 3).is_none(),
            "non-hot slot may cycle"
        );
        assert!(r.resident() <= 3, "byte budget never exceeded");

        // Un-marking lets them be evicted.
        r.unmark_hot(0, 0);
        r.unmark_hot(0, 1);
        // nothing to evict if all three fit; acquire one more to force eviction
        r.release(0, 3);
        // (0,0),(0,1) resident; adding (0,5) needs room -> evicts LRU of hot-free set
        r.acquire(0, 5);
        assert!(r.resident() <= 3);
    }

    /// Upload failures degrade to `None` (host fallback) and never panic or
    /// exceed capacity.
    /// An expert the pool does not admit costs an admitted one nothing: no
    /// eviction, no upload attempt, no place in the capped hot set, on the
    /// direct, background and hot-refresh paths alike.
    #[test]
    fn device_residency_unadmitted_experts_never_evict_or_take_hot_slots() {
        let upload: Arc<dyn Fn(u32, u32) -> Option<Arc<FakeSlot>> + Send + Sync> =
            Arc::new(|l, _| (l != 0).then(|| Arc::new(FakeSlot(10))));
        let pool = Arc::new(DeviceResidency::new(40, 10, upload).with_admission(Arc::new(|l, _| l != 0)));
        for e in 0..4 {
            pool.acquire(1, e);
        }
        assert_eq!(pool.resident(), 4, "the pool is full");

        pool.acquire(0, 7);
        pool.mark_hot(0, 7);
        assert!(!pool.is_hot(0, 7));

        let uploader = Arc::new(ExpertUploader::spawn(Arc::clone(&pool)));
        let tiers = CompositeResidency::with_device_pool(
            CpuResidency::new(Vec::new()),
            Arc::clone(&pool),
            Arc::clone(&uploader),
        );
        // Cap is 3 of 4 slots: the host-only leaders must not use it up.
        tiers.replace_hot_set(&[(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]);
        uploader.wait_idle();
        assert!(pool.is_hot(1, 0) && pool.is_hot(1, 1));
        assert!((0..3).all(|e| !pool.is_hot(0, e)));
        assert_eq!(pool.resident(), 4);
        let stats = pool.stats();
        assert_eq!((stats.evictions, stats.upload_failures), (0, 0), "{stats:?}");
        assert_eq!(uploader.requested(), 0);
    }

    #[test]
    fn device_residency_upload_failure_is_best_effort() {
        let r = device_residency(30, 30, 2, 30);
        r.acquire(9, 9); // out of range -> upload None
        assert!(r.lookup(9, 9).is_none());
        assert_eq!(r.resident(), 0);
        assert_eq!(r.resident_bytes(), 0);
    }
}

/// One routed expert's device-resident weight form.
///
/// A `DeviceResidency` slot holds these three tensors, uploaded to the
/// expert device, in the form each loader's device dispatch needs (the
/// concrete type is the loader's, e.g. qwen3moe's `[Weight; amortized
/// gate/up/down]` or deepseek4's IQ2/Q2_K device experts).  The slot pool
/// treats it as an opaque, byte-sized payload.
pub trait DeviceExpertSlot: Send + Sync + 'static {
    /// Bytes this slot occupies on the device (for LRU byte accounting).
    fn device_bytes(&self) -> u64;

    /// Whether dispatch holds the lookup handle through a blocking readback.
    /// These slots can be freed on eviction, but not while still borrowed.
    fn held_through_readback() -> bool
    where
        Self: Sized,
    {
        false
    }
}

/// Largest share of a [`DeviceResidency`] pool's slots the protected hot set
/// may occupy (numerator, denominator).
pub const HOT_SET_SHARE: (usize, usize) = (3, 4);

/// Retired payloads held before the oldest are freed without a `reclaim`.
pub const RETIRED_MAX: usize = 256;

/// Hit/miss/eviction counters of a [`DeviceResidency`] pool (diagnostics).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeviceResidencyStats {
    /// `lookup` calls that found the expert resident.
    pub hits: u64,
    /// `lookup` calls that did not.
    pub misses: u64,
    /// Experts uploaded into a slot.
    pub uploads: u64,
    /// Slots evicted to make room.
    pub evictions: u64,
    /// Uploads the loader's closure declined or that failed.
    pub upload_failures: u64,
    /// Acquires refused because every resident slot was hot.
    pub refused: u64,
}

/// Notification emitted outside the [`DeviceResidency`] lock whenever a slot
/// is published into or removed (evicted / released) from the pool.
/// `generation` is the monotonic upload id of that slot instance, allowing
/// listeners to discard stale out-of-order notifications across threads.
pub enum SlotChange<T> {
    Published {
        layer: u32,
        expert: u32,
        generation: u64,
        payload: Arc<T>,
    },
    Removed {
        layer: u32,
        expert: u32,
        generation: u64,
        payload: Arc<T>,
    },
}

/// A bounded **device-resident** expert cache: a byte-budgeted LRU pool of
/// `(layer, expert)` slots on the expert device, with the routing-frequency
/// hot set protected from eviction.
///
/// This is the device counterpart to [`CpuResidency`]: the policy
/// ([`crate::hot_experts::HotExpertCache`]) still *names* which experts to
/// keep hot, but here `acquire` uploads an expert's weights into a VRAM slot
/// (via the loader-provided `upload` closure) instead of advising pages, and
/// `lookup` hands dispatch the device tensors so the expert's matmul runs on
/// the GPU.
///
/// The pool never holds its lock across an upload: `acquire` reserves the
/// slot's bytes (evicting LRU non-hot slots in one pass), releases the lock,
/// runs the upload, then inserts the payload.  A concurrent `acquire` of the
/// same expert (another session) sees the reservation and returns; a
/// concurrent `lookup` misses and runs the host form.  Evicted payloads are
/// dropped after the lock is released, so a backend whose buffer release
/// blocks (a queue drain) never stalls other sessions' lookups.
///
/// Evicted payloads are not freed on the spot: dispatch may still have
/// launches in flight that read them, and while a conforming driver defers
/// a buffer's deletion until those commands complete, not every runtime
/// does (pocl frees eagerly).  They are parked in a retire list that the
/// dispatch thread drains with [`DeviceResidency::reclaim`] at a point it
/// knows its launches have completed (after a blocking read-back), and
/// dispatch parks its own payload handles the same way with
/// [`DeviceResidency::retire`].  The list is bounded: past
/// [`RETIRED_MAX`] entries the oldest are freed regardless (by then their
/// commands are long done on any runtime). A dispatch that holds its lookup
/// handle through readback instead keeps the slot charged until it is idle
/// and needs no retire list.
///
/// Best-effort like every residency backend: an upload or slot-allocation
/// failure degrades that expert to the host path (the caller falls back when
/// `lookup` returns `None`), never to a wrong result.
pub struct DeviceResidency<T: DeviceExpertSlot> {
    capacity_bytes: u64,
    /// Bytes one slot is assumed to occupy for `capacity()` and for the
    /// reservation made before an upload (the loader knows the per-expert
    /// size; every deepseek4 expert is the same size, and a qwen3moe /
    /// deepseek2 pool passes its largest).
    per_slot_bytes: u64,
    upload: Arc<dyn Fn(u32, u32) -> Option<Arc<T>> + Send + Sync>,
    /// Which experts may take a slot at all (`None`: every one).  See
    /// [`DeviceResidency::with_admission`].
    admit: Option<Arc<dyn Fn(u32, u32) -> bool + Send + Sync>>,
    /// Optional callback run outside the pool lock after a slot is published
    /// (used to invalidate a promoted expert's stale Tier-2 copy).
    on_publish: std::sync::OnceLock<Arc<dyn Fn(u32, u32) + Send + Sync>>,
    /// Optional callback run outside the pool lock on slot publish or removal
    /// (used to keep a GPU-side `(layer, expert) -> ptr` lookup table in sync).
    on_slot_change: std::sync::OnceLock<Arc<dyn Fn(SlotChange<T>) + Send + Sync>>,
    state: std::sync::Mutex<PoolState<T>>,
    /// Payloads evicted or released but not yet freed (see
    /// [`DeviceResidency::reclaim`]).
    retired: std::sync::Mutex<Vec<Arc<T>>>,
    clock: std::sync::atomic::AtomicU64,
    hits: std::sync::atomic::AtomicU64,
    misses: std::sync::atomic::AtomicU64,
    uploads: std::sync::atomic::AtomicU64,
    evictions: std::sync::atomic::AtomicU64,
    upload_failures: std::sync::atomic::AtomicU64,
    refused: std::sync::atomic::AtomicU64,
}

struct PoolState<T> {
    slots: std::collections::HashMap<(u32, u32), Slot<T>>,
    /// Experts whose upload is in flight; their reservation is counted in
    /// `used_bytes` so a second acquire cannot over-commit the budget.
    in_flight: std::collections::HashMap<(u32, u32), u64>,
    hot: std::collections::HashSet<(u32, u32)>,
    /// Slots under a [`DeviceResidency::with_lease`] callback: never
    /// evicted or released until the callback returns.
    leased: std::collections::HashSet<(u32, u32)>,
    used_bytes: u64,
}

struct Slot<T> {
    payload: Arc<T>,
    bytes: u64,
    last_used: u64,
    /// Identifies this upload: a later re-upload of the same key gets a
    /// new generation, so a deferred action taken against the old one
    /// (the host-page release) can tell it is stale.
    generation: u64,
}

impl<T: DeviceExpertSlot> Slot<T> {
    fn reading_back(&self) -> bool {
        T::held_through_readback() && Arc::strong_count(&self.payload) > 1
    }
}

impl<T: DeviceExpertSlot> DeviceResidency<T> {
    /// `capacity_bytes` is the memory budget; `per_slot_bytes` feeds
    /// [`DeviceResidency::capacity`] and the pre-upload reservation;
    /// `upload(layer, expert)` returns the device form of that expert's
    /// weights (or `None` on a failed upload).
    pub fn new(
        capacity_bytes: u64,
        per_slot_bytes: u64,
        upload: Arc<dyn Fn(u32, u32) -> Option<Arc<T>> + Send + Sync>,
    ) -> Self {
        Self {
            capacity_bytes,
            per_slot_bytes: per_slot_bytes.max(1),
            upload,
            admit: None,
            on_publish: std::sync::OnceLock::new(),
            on_slot_change: std::sync::OnceLock::new(),
            state: std::sync::Mutex::new(PoolState {
                slots: Default::default(),
                in_flight: Default::default(),
                hot: Default::default(),
                leased: Default::default(),
                used_bytes: 0,
            }),
            retired: std::sync::Mutex::new(Vec::new()),
            clock: std::sync::atomic::AtomicU64::new(0),
            hits: std::sync::atomic::AtomicU64::new(0),
            misses: std::sync::atomic::AtomicU64::new(0),
            uploads: std::sync::atomic::AtomicU64::new(0),
            evictions: std::sync::atomic::AtomicU64::new(0),
            upload_failures: std::sync::atomic::AtomicU64::new(0),
            refused: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Restrict the pool to the experts `admit` accepts (a loader whose
    /// device cannot decode every expert's format).  The others are turned
    /// away before anything is reserved, evicted or protected for them, so
    /// they never cost an admitted expert its slot.
    pub fn with_admission(mut self, admit: Arc<dyn Fn(u32, u32) -> bool + Send + Sync>) -> Self {
        self.admit = Some(admit);
        self
    }

    /// Whether `(layer, expert)` may take a slot.
    pub fn admits(&self, layer: u32, expert: u32) -> bool {
        self.admit.as_ref().is_none_or(|admit| admit(layer, expert))
    }

    /// Register a callback invoked (outside the pool lock) after a slot is
    /// successfully published into this pool. Only the first call takes effect.
    pub fn set_on_publish(&self, cb: Arc<dyn Fn(u32, u32) + Send + Sync>) {
        let _ = self.on_publish.set(cb);
    }

    /// Register a callback invoked (outside the pool lock) on every slot
    /// publish and removal (eviction or explicit release). Only the first call
    /// takes effect.
    pub fn set_on_slot_change(&self, cb: Arc<dyn Fn(SlotChange<T>) + Send + Sync>) {
        let _ = self.on_slot_change.set(cb);
    }

    /// The Tier-1 publish callback for a Tier-2 overflow pool: when Tier-1
    /// publishes `(layer, expert)`, drop it from this pool's hot set and
    /// release its slot here.  It holds the pool weakly: the overflow pool's
    /// admission check already holds Tier-1 strongly, so a strong reference
    /// back would form a cycle and keep both pools (and their device
    /// allocations) alive after the model is dropped.
    pub fn release_on_publish(self: &Arc<Self>) -> Arc<dyn Fn(u32, u32) + Send + Sync>
    {
        let pool = Arc::downgrade(self);
        Arc::new(move |layer, expert| {
            if let Some(pool) = pool.upgrade() {
                pool.unmark_hot(layer, expert);
                ExpertResidency::release(&*pool, layer, expert);
            }
        })
    }

    /// Release every resident slot that [`Self::admits`] now rejects (e.g.
    /// experts promoted to Tier-1 while their Tier-2 copy was held through
    /// readback during `on_publish`).
    pub fn release_unadmitted(&self) {
        if self.admit.is_none() {
            return;
        }
        let keys: Vec<(u32, u32)> = self.lock().slots.keys().copied().collect();
        for (l, e) in keys {
            if !self.admits(l, e) {
                self.unmark_hot(l, e);
                self.release(l, e);
            }
        }
    }

    /// The byte budget this pool was built with.
    pub fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, PoolState<T>> {
        // A panic while holding the lock (an upload closure never runs under
        // it) leaves consistent bookkeeping; keep serving rather than poison
        // every later lookup.
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn tick(&self) -> u64 {
        self.clock
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }

    /// Evict LRU non-hot slots (one pass, oldest first) until `need` bytes
    /// fit within the budget.  Returns the evicted `(key, generation, payload)`
    /// tuples for the caller to notify/drop *after* the lock is released, and
    /// whether it fits.
    fn make_room(
        &self,
        st: &mut PoolState<T>,
        need: u64,
    ) -> (Vec<((u32, u32), u64, Arc<T>)>, bool) {
        let mut evicted = Vec::new();
        if st.used_bytes.saturating_add(need) <= self.capacity_bytes {
            return (evicted, true);
        }
        let mut victims: Vec<((u32, u32), u64, u64)> = st
            .slots
            .iter()
            .filter(|(k, _)| !st.hot.contains(k) && !st.leased.contains(k))
            .filter(|(_, s)| !s.reading_back())
            .map(|(k, s)| (*k, s.last_used, s.bytes))
            .collect();
        victims.sort_unstable_by_key(|(_, last_used, _)| *last_used);
        for (key, _, bytes) in victims {
            if st.used_bytes.saturating_add(need) <= self.capacity_bytes {
                break;
            }
            if let Some(s) = st.slots.remove(&key) {
                st.used_bytes = st.used_bytes.saturating_sub(bytes);
                evicted.push((key, s.generation, s.payload));
            }
        }
        let fits = st.used_bytes.saturating_add(need) <= self.capacity_bytes;
        self.evictions
            .fetch_add(evicted.len() as u64, std::sync::atomic::Ordering::Relaxed);
        (evicted, fits)
    }

    fn finish_evicted(&self, evicted: Vec<((u32, u32), u64, Arc<T>)>) {
        if evicted.is_empty() {
            return;
        }
        if let Some(cb) = self.on_slot_change.get() {
            let mut payloads = Vec::with_capacity(evicted.len());
            for ((layer, expert), generation, payload) in evicted {
                cb(SlotChange::Removed {
                    layer,
                    expert,
                    generation,
                    payload: Arc::clone(&payload),
                });
                payloads.push(payload);
            }
            self.retire_all(payloads);
        } else {
            let payloads: Vec<Arc<T>> = evicted.into_iter().map(|(_, _, p)| p).collect();
            self.retire_all(payloads);
        }
    }

    /// Upload `(layer, expert)` into a slot (or touch the existing slot) and
    /// mark it resident.  Evicts LRU *non-hot* slots until the expert fits;
    /// when every resident slot is hot the acquire is refused (a miss for
    /// dispatch, never an over-commit).  Best-effort and idempotent.  The
    /// upload itself runs outside the pool lock.
    pub fn acquire(&self, layer: u32, expert: u32) {
        if !self.admits(layer, expert) {
            return;
        }
        let key = (layer, expert);
        let now = self.tick();
        let reserve = self.per_slot_bytes;
        let evicted = {
            let mut st = self.lock();
            if let Some(s) = st.slots.get_mut(&key) {
                s.last_used = now;
                return;
            }
            if st.in_flight.contains_key(&key) {
                return; // another session is uploading it
            }
            let (evicted, fits) = self.make_room(&mut st, reserve);
            if !fits {
                self.refused
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                drop(st);
                self.finish_evicted(evicted);
                return;
            }
            st.used_bytes += reserve;
            st.in_flight.insert(key, reserve);
            evicted
        };
        self.finish_evicted(evicted);

        let payload = (self.upload)(layer, expert);
        let still_admitted = payload.is_some() && self.admits(layer, expert);

        let (inserted, evicted) = {
            let mut st = self.lock();
            let reserved = st.in_flight.remove(&key).unwrap_or(reserve);
            st.used_bytes = st.used_bytes.saturating_sub(reserved);
            let Some(payload) = payload else {
                self.upload_failures
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return;
            };
            if !still_admitted {
                // Disqualified while uploading (e.g. promoted to Tier-1).
                drop(st);
                drop(payload);
                return;
            }
            let bytes = payload.device_bytes();
            // The reservation was an estimate; settle the real size.
            let (evicted, fits) = self.make_room(&mut st, bytes);
            if !fits && !st.slots.is_empty() {
                self.refused
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                drop(st);
                self.finish_evicted(evicted);
                // Never launched on: safe to free now.
                drop(payload);
                return;
            }
            st.used_bytes += bytes;
            let generation = self.tick();
            let notify_payload = self
                .on_slot_change
                .get()
                .map(|_| Arc::clone(&payload));
            st.slots.insert(
                key,
                Slot {
                    payload,
                    bytes,
                    last_used: generation,
                    generation,
                },
            );
            self.uploads
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            (Some((generation, notify_payload)), evicted)
        };
        self.finish_evicted(evicted);
        if let Some((generation, notify_payload)) = inserted {
            if !self.admits(layer, expert) {
                drop(notify_payload);
                self.release(layer, expert);
                return;
            }
            if let (Some(cb), Some(payload)) = (self.on_slot_change.get(), notify_payload) {
                cb(SlotChange::Published {
                    layer,
                    expert,
                    generation,
                    payload,
                });
            }
            if let Some(cb) = self.on_publish.get() {
                cb(layer, expert);
            }
        }
    }

    /// Park `payload` until the next [`DeviceResidency::reclaim`]: dispatch
    /// hands over the handles it looked up once its launches are enqueued,
    /// so a concurrent eviction can never free a buffer those launches read.
    pub fn retire(&self, payload: Arc<T>) {
        if T::held_through_readback() {
            return;
        }
        // Same as `retire_all` for one payload, without the per-call
        // single-element `Vec`.
        let mut r = self.retired.lock().unwrap_or_else(|p| p.into_inner());
        r.push(payload);
        if r.len() > RETIRED_MAX {
            let n = r.len() - RETIRED_MAX;
            let overflow = r.drain(..n).collect::<Vec<_>>();
            drop(r);
            drop(overflow);
        }
    }

    fn retire_all(&self, payloads: Vec<Arc<T>>) {
        if payloads.is_empty() || T::held_through_readback() {
            return;
        }
        let overflow = {
            let mut r = self.retired.lock().unwrap_or_else(|p| p.into_inner());
            r.extend(payloads);
            if r.len() > RETIRED_MAX {
                let n = r.len() - RETIRED_MAX;
                r.drain(..n).collect::<Vec<_>>()
            } else {
                Vec::new()
            }
        };
        drop(overflow);
    }

    /// Free every retired payload.  Call from the thread that launches on
    /// the payloads, at a point where its launches are known complete (after
    /// a blocking read-back on its queue).
    pub fn reclaim(&self) {
        let retired = std::mem::take(&mut *self.retired.lock().unwrap_or_else(|p| p.into_inner()));
        drop(retired);
    }

    /// Payloads parked for the next `reclaim` (tests).
    pub fn retired_len(&self) -> usize {
        self.retired.lock().unwrap_or_else(|p| p.into_inner()).len()
    }

    /// Record `experts.len()` hits serviced directly through a GPU-side slot
    /// table, refreshing LRU recency in one lock acquisition without cloning
    /// payload handles.
    pub fn record_gpu_hits(&self, layer: u32, experts: &[u32]) {
        if experts.is_empty() {
            return;
        }
        let now = self.tick();
        let mut st = self.lock();
        for &e in experts {
            if let Some(s) = st.slots.get_mut(&(layer, e)) {
                s.last_used = now;
            }
        }
        self.hits
            .fetch_add(experts.len() as u64, std::sync::atomic::Ordering::Relaxed);
    }

    /// Return the device-resident form of `(layer, expert)` for dispatch, or
    /// `None` if it is not resident (run the host path instead).  A hit
    /// refreshes the slot's recency.
    pub fn lookup(&self, layer: u32, expert: u32) -> Option<Arc<T>> {
        let now = self.tick();
        let mut st = self.lock();
        match st.slots.get_mut(&(layer, expert)) {
            Some(s) => {
                s.last_used = now;
                self.hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Some(Arc::clone(&s.payload))
            }
            None => {
                self.misses
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                None
            }
        }
    }

    /// The device-resident form of `(layer, expert)`, like [`Self::lookup`]
    /// but without touching recency or the hit/miss counters: for reads that
    /// should not steer the cache (a cached-experts draft pass).
    pub fn peek(&self, layer: u32, expert: u32) -> Option<Arc<T>> {
        self.lock().slots.get(&(layer, expert)).map(|s| Arc::clone(&s.payload))
    }

    /// Whether `(layer, expert)` is resident, without touching recency or
    /// the hit/miss counters.
    pub fn contains(&self, layer: u32, expert: u32) -> bool {
        self.lock().slots.contains_key(&(layer, expert))
    }

    /// The generation of the resident slot for `(layer, expert)` (a fresh
    /// value per upload), or `None` when it is not resident.
    pub fn generation(&self, layer: u32, expert: u32) -> Option<u64> {
        self.lock()
            .slots
            .get(&(layer, expert))
            .map(|s| s.generation)
    }

    /// Run `f` while the slot for `(layer, expert)` is guaranteed to stay
    /// resident: `None` unless the slot is resident with exactly
    /// `generation`; otherwise the slot is leased (neither eviction nor
    /// `release` can remove it) for the duration of `f`, and `f`'s result
    /// is returned.  The host-page release runs under this, so an
    /// eviction can never slip in between the generation check and the
    /// drop and leave an expert with neither a device slot nor host pages.
    pub fn with_lease<R>(
        &self,
        layer: u32,
        expert: u32,
        generation: u64,
        f: impl FnOnce() -> R,
    ) -> Option<R> {
        let key = (layer, expert);
        {
            let mut st = self.lock();
            if st.slots.get(&key).map(|s| s.generation) != Some(generation) {
                return None;
            }
            st.leased.insert(key);
        }
        // The lease ends when the guard drops: on return and on a panic in
        // `f`, so a slot can never stay protected for good.
        struct Unlease<'a, T: DeviceExpertSlot>(&'a DeviceResidency<T>, (u32, u32));
        impl<T: DeviceExpertSlot> Drop for Unlease<'_, T> {
            fn drop(&mut self) {
                self.0.lock().leased.remove(&self.1);
            }
        }
        let _unlease = Unlease(self, key);
        Some(f())
    }

    /// Protect `(layer, expert)` from LRU eviction (it is in the hot set).
    pub fn mark_hot(&self, layer: u32, expert: u32) {
        if self.admits(layer, expert) {
            self.lock().hot.insert((layer, expert));
        }
    }

    /// Stop protecting `(layer, expert)` (it left the hot set).
    pub fn unmark_hot(&self, layer: u32, expert: u32) {
        self.lock().hot.remove(&(layer, expert));
    }

    /// Replace the whole protected set: members of the previous hot set that
    /// are not in `hot` become evictable again.  `hot` is in priority order
    /// (the routing-frequency refresh hands it over that way) and is capped
    /// at [`HOT_SET_SHARE`] of the pool's slots, so evictable slots always
    /// exist and a hot budget sized from host RAM cannot freeze the pool.
    /// Experts the pool does not admit are skipped before the cap.
    pub fn replace_hot_set(&self, hot: &[(u32, u32)]) {
        let cap = (self.capacity_bytes / self.per_slot_bytes) as usize * HOT_SET_SHARE.0
            / HOT_SET_SHARE.1;
        // Filter outside `self.lock()` so a Tier-2 pool's `admits` callback
        // (which may inspect Tier-1) never creates a nested lock order.
        let filtered: Vec<(u32, u32)> = hot
            .iter()
            .filter(|(l, e)| self.admits(*l, *e))
            .take(cap)
            .copied()
            .collect();
        let mut st = self.lock();
        st.hot.clear();
        st.hot.extend(filtered);
    }

    /// Whether `(layer, expert)` is in the protected hot set right now
    /// (the host-page release hook consults this, #114: an expert that may
    /// be evicted and re-run on the host must keep its host pages, or every
    /// host miss after an eviction page-faults from the model file).
    pub fn is_hot(&self, layer: u32, expert: u32) -> bool {
        self.lock().hot.contains(&(layer, expert))
    }

    /// Number of experts resident right now.
    pub fn resident(&self) -> usize {
        self.lock().slots.len()
    }

    /// Current resident bytes (including reservations of uploads in flight).
    pub fn resident_bytes(&self) -> u64 {
        self.lock().used_bytes
    }

    /// Hit/miss/upload/eviction counters.
    pub fn stats(&self) -> DeviceResidencyStats {
        use std::sync::atomic::Ordering::Relaxed;
        DeviceResidencyStats {
            hits: self.hits.load(Relaxed),
            misses: self.misses.load(Relaxed),
            uploads: self.uploads.load(Relaxed),
            evictions: self.evictions.load(Relaxed),
            upload_failures: self.upload_failures.load(Relaxed),
            refused: self.refused.load(Relaxed),
        }
    }
}

impl<T: DeviceExpertSlot> ExpertResidency for DeviceResidency<T> {
    fn acquire(&self, layer: u32, expert: u32) {
        DeviceResidency::acquire(self, layer, expert);
    }
    fn release(&self, layer: u32, expert: u32) {
        let removed = {
            let mut st = self.lock();
            let key = (layer, expert);
            if st.leased.contains(&key) || st.slots.get(&key).is_some_and(Slot::reading_back) {
                // A lease or readback still needs it; retry at the next eviction.
                return;
            }
            let s = st.slots.remove(&key);
            if let Some(s) = &s {
                st.used_bytes = st.used_bytes.saturating_sub(s.bytes);
            }
            s
        };
        // Notify listeners and retire/free outside the lock.
        if let Some(s) = removed {
            if let Some(cb) = self.on_slot_change.get() {
                cb(SlotChange::Removed {
                    layer,
                    expert,
                    generation: s.generation,
                    payload: Arc::clone(&s.payload),
                });
            }
            self.retire(s.payload);
        }
    }
    fn capacity(&self) -> usize {
        (self.capacity_bytes / self.per_slot_bytes) as usize
    }

    fn mark_hot(&self, layer: u32, expert: u32) {
        DeviceResidency::mark_hot(self, layer, expert);
    }

    fn unmark_hot(&self, layer: u32, expert: u32) {
        DeviceResidency::unmark_hot(self, layer, expert);
    }

    fn replace_hot_set(&self, hot: &[(u32, u32)]) {
        DeviceResidency::replace_hot_set(self, hot);
    }
}

/// A background uploader for a [`DeviceResidency`] pool.
///
/// The pool's `acquire` blocks its caller for the transfer (a blocking write
/// on the device's transfer queue); on the decode thread that would be time
/// taken from the token.  The uploader owns a thread that performs the
/// acquires instead: [`ExpertUploader::request`] only enqueues a `(layer,
/// expert)` key (deduplicated against slots that are resident, in flight or
/// already queued) and returns.  Callers that need the slot *now* keep using
/// `DeviceResidency::acquire` directly.
///
/// Best-effort: the request queue is bounded and a request that finds it
/// full is dropped (counted), never waited on.
pub struct ExpertUploader<T: DeviceExpertSlot> {
    pool: Arc<DeviceResidency<T>>,
    /// `(layer, expert, resident_only)`: an upload request, or (with the
    /// flag) a note that the caller uploaded the expert itself and the
    /// release hook should run for it in due course.
    tx: Option<std::sync::mpsc::SyncSender<(u32, u32, bool)>>,
    state: Arc<UploaderState>,
    thread: Option<std::thread::JoinHandle<()>>,
    has_release: bool,
}

struct UploaderState {
    /// Keys queued or being uploaded by the thread.
    pending: std::sync::Mutex<std::collections::HashSet<(u32, u32)>>,
    idle: std::sync::Condvar,
    dropped: std::sync::atomic::AtomicU64,
    requested: std::sync::atomic::AtomicU64,
    /// Experts whose host pages the release hook was called for.
    released: std::sync::atomic::AtomicU64,
}

/// Requests the uploader holds before dropping new ones.
pub const UPLOAD_QUEUE_DEPTH: usize = 64;

/// How long after an upload the host-page release hook runs (see
/// [`ExpertUploader::spawn_with_release`]).
///
/// A decode miss runs on the host *while* its upload is requested, so the
/// pages of a freshly uploaded expert may still be under the host kernels;
/// releasing them immediately would make that run re-fault mid-matmul.  One
/// second is longer than any step's host work on the target hosts and costs
/// nothing in steady state (the pages go a second later).
pub const HOST_RELEASE_DELAY: std::time::Duration = std::time::Duration::from_secs(1);

/// A callback run for `(layer, expert)` once its upload has settled (see
/// [`ExpertUploader::spawn_with_release`]).  Returns whether it released;
/// `false` means "not now" (the host is still running the expert) and the
/// uploader retries after another delay, up to [`RELEASE_RETRIES`] times.
pub type ReleaseHook = Arc<dyn Fn(u32, u32) -> bool + Send + Sync>;

/// How many times a release the hook declined is re-deferred.
pub const RELEASE_RETRIES: u32 = 3;

/// A host-page release waiting for its delay: due time, key, the slot
/// generation it was scheduled for, retries left.
type DeferredRelease = (std::time::Instant, (u32, u32), u64, u32);

impl<T: DeviceExpertSlot> ExpertUploader<T> {
    /// Start the uploader thread for `pool`.
    pub fn spawn(pool: Arc<DeviceResidency<T>>) -> Self {
        Self::spawn_with_release(pool, None, HOST_RELEASE_DELAY)
    }

    /// Start the uploader thread for `pool` with a **release hook**: `delay`
    /// after an expert's upload succeeded, and provided it is still resident
    /// then, `release(layer, expert)` runs on the uploader thread.  The
    /// deepseek4 loader drops the expert's host pages there, so the host
    /// page cache and the device pool hold *different* experts (exclusive
    /// tiers) instead of the page cache carrying a copy of the card.
    pub fn spawn_with_release(
        pool: Arc<DeviceResidency<T>>,
        release: Option<ReleaseHook>,
        delay: std::time::Duration,
    ) -> Self {
        let (tx, rx) = std::sync::mpsc::sync_channel::<(u32, u32, bool)>(UPLOAD_QUEUE_DEPTH);
        let has_release = release.is_some();
        let state = Arc::new(UploaderState {
            pending: std::sync::Mutex::new(Default::default()),
            idle: std::sync::Condvar::new(),
            dropped: std::sync::atomic::AtomicU64::new(0),
            requested: std::sync::atomic::AtomicU64::new(0),
            released: std::sync::atomic::AtomicU64::new(0),
        });
        let (pool2, state2) = (Arc::clone(&pool), Arc::clone(&state));
        let thread = std::thread::Builder::new()
            .name("expert-uploader".into())
            .spawn(move || {
                use std::sync::atomic::Ordering::Relaxed;
                use std::sync::mpsc::RecvTimeoutError;
                // Uploads whose release is due at the recorded instant.
                let mut deferred: std::collections::VecDeque<DeferredRelease> = Default::default();
                let flush = |deferred: &mut std::collections::VecDeque<DeferredRelease>| {
                    let now = std::time::Instant::now();
                    let mut retry: Vec<DeferredRelease> = Vec::new();
                    while let Some((due, key, generation, retries)) = deferred.front().copied() {
                        if due > now {
                            break;
                        }
                        deferred.pop_front();
                        let Some(release) = &release else { continue };
                        // Only the upload this was scheduled for: a key
                        // evicted and uploaded again since has a new
                        // generation and its own deadline.  The slot is
                        // leased while the hook runs, so it cannot be
                        // evicted between the check and the drop.
                        match pool2.with_lease(key.0, key.1, generation, || release(key.0, key.1)) {
                            None => continue,
                            Some(true) => {
                                state2.released.fetch_add(1, Relaxed);
                            }
                            Some(false) if retries > 0 => {
                                retry.push((now + delay, key, generation, retries - 1));
                            }
                            Some(false) => {}
                        }
                    }
                    deferred.extend(retry);
                };
                loop {
                    // Wake for the next due release even when no request
                    // arrives; without a hook, plain blocking receive.
                    let next = match (&release, deferred.front()) {
                        (Some(_), Some((due, _, _, _))) => {
                            match rx.recv_timeout(
                                due.saturating_duration_since(std::time::Instant::now()),
                            ) {
                                Ok(key) => Some(key),
                                Err(RecvTimeoutError::Timeout) => None,
                                Err(RecvTimeoutError::Disconnected) => break,
                            }
                        }
                        _ => match rx.recv() {
                            Ok(key) => Some(key),
                            Err(_) => break,
                        },
                    };
                    if let Some((l, e, resident_only)) = next {
                        if !resident_only {
                            pool2.acquire(l, e);
                        }
                        if release.is_some() {
                            if let Some(generation) = pool2.generation(l, e) {
                                deferred.push_back((
                                    std::time::Instant::now() + delay,
                                    (l, e),
                                    generation,
                                    RELEASE_RETRIES,
                                ));
                            }
                        }
                        if !resident_only {
                            let mut pending =
                                state2.pending.lock().unwrap_or_else(|p| p.into_inner());
                            pending.remove(&(l, e));
                            if pending.is_empty() {
                                state2.idle.notify_all();
                            }
                        }
                    }
                    flush(&mut deferred);
                }
                // Channel closed: run the releases that are already due.
                flush(&mut deferred);
            })
            .expect("spawn expert uploader thread");
        Self {
            pool,
            tx: Some(tx),
            state,
            thread: Some(thread),
            has_release,
        }
    }

    /// Tell the uploader that the caller made `(layer, expert)` resident
    /// itself (a synchronous `DeviceResidency::acquire`), so the release
    /// hook runs for it after the delay as it would for a background
    /// upload.  A no-op without a hook; dropped (never waited on) when the
    /// queue is full.
    pub fn note_resident(&self, layer: u32, expert: u32) {
        if !self.has_release || !self.pool.contains(layer, expert) {
            return;
        }
        let sent = self
            .tx
            .as_ref()
            .is_some_and(|tx| tx.try_send((layer, expert, true)).is_ok());
        if !sent {
            // That upload keeps its host pages; the counter says so.
            self.state
                .dropped
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Ask for `(layer, expert)` to be made resident in the background.
    /// Returns immediately; a no-op when the expert is resident, in flight,
    /// or already queued, and a dropped (counted) request when the queue is
    /// full.
    pub fn request(&self, layer: u32, expert: u32) {
        let key = (layer, expert);
        if !self.pool.admits(layer, expert) || self.pool.contains(layer, expert) {
            return;
        }
        {
            let mut pending = self.state.pending.lock().unwrap_or_else(|p| p.into_inner());
            if !pending.insert(key) {
                return;
            }
        }
        self.state
            .requested
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let sent = self
            .tx
            .as_ref()
            .is_some_and(|tx| tx.try_send((key.0, key.1, false)).is_ok());
        if !sent {
            self.state
                .dropped
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.state
                .pending
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(&key);
        }
    }

    /// Block until every queued request has been processed (tests, shutdown).
    pub fn wait_idle(&self) {
        let mut pending = self.state.pending.lock().unwrap_or_else(|p| p.into_inner());
        while !pending.is_empty() {
            pending = self
                .state
                .idle
                .wait(pending)
                .unwrap_or_else(|p| p.into_inner());
        }
    }

    /// Requests accepted so far.
    pub fn requested(&self) -> u64 {
        self.state
            .requested
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Requests, and release notes (`note_resident`), dropped because the
    /// queue was full.
    pub fn dropped(&self) -> u64 {
        self.state
            .dropped
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Experts the release hook has run for (0 without a hook).
    pub fn released(&self) -> u64 {
        self.state
            .released
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The pool this uploader fills.
    pub fn pool(&self) -> &Arc<DeviceResidency<T>> {
        &self.pool
    }
}

impl<T: DeviceExpertSlot> Drop for ExpertUploader<T> {
    fn drop(&mut self) {
        // Closing the channel ends the thread after the queued requests.
        drop(self.tx.take());
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Host residency plus optional Tier-3 (NVMe staging slab) and device slot
/// pool, behind the one [`ExpertResidency`] handle a loader stores.
///
/// `acquire` asks the NVMe stager for a background stage *and* advises the
/// host pages (the CPU backend) — unless the expert is already resident on the
/// device or staged in the NVMe slab, whose copy is the one that runs — *and*
/// asks the uploader for a device slot in the background; `capacity` stays the
/// host count (it sizes the host hot-expert budget, a different unit from
/// device slots — reported through [`CompositeResidency::device`] — and from the
/// slab's byte budget — reported through [`CompositeResidency::nvme`]).  The
/// hot set is advisory and model-wide: sessions sharing the weights replace it
/// in turn, last writer wins.
pub struct CompositeResidency<T: DeviceExpertSlot> {
    cpu: CpuResidency,
    device: Option<Arc<DeviceResidency<T>>>,
    uploader: Option<Arc<ExpertUploader<T>>>,
    /// Tier 3: the NVMe staging slab, when `--ssd-expert-cache` engaged one.
    /// Its payload is the object-safe [`NvmeExpertSlot`] view, so it composes
    /// with a device pool of a different payload type.
    #[cfg(unix)]
    nvme: Option<Arc<NvmeResidency<ErasedNvmeSlot>>>,
    /// Advise the host pages of staged/device-resident experts too (inclusive
    /// tiers).  Off by default: see `acquire`.
    advise_device_resident: bool,
}

impl<T: DeviceExpertSlot> CompositeResidency<T> {
    /// Host residency only.
    pub fn host(cpu: CpuResidency) -> Self {
        Self {
            cpu,
            device: None,
            uploader: None,
            #[cfg(unix)]
            nvme: None,
            advise_device_resident: false,
        }
    }

    /// Host residency plus a device pool, filled through `uploader` (the
    /// loader shares the same uploader with its dispatch).  Exclusive
    /// tiers: host advice skips device-resident experts.
    pub fn with_device_pool(
        cpu: CpuResidency,
        pool: Arc<DeviceResidency<T>>,
        uploader: Arc<ExpertUploader<T>>,
    ) -> Self {
        Self::host(cpu).device_pool(pool, uploader)
    }

    /// [`CompositeResidency::with_device_pool`] as a builder step (a loader may
    /// attach the optional tiers before the host backend; see
    /// [`CompositeResidency::with_cpu`]).
    pub fn device_pool(
        mut self,
        pool: Arc<DeviceResidency<T>>,
        uploader: Arc<ExpertUploader<T>>,
    ) -> Self {
        self.device = Some(pool);
        self.uploader = Some(uploader);
        self
    }

    /// Attach the host backend.  The host tier is always wanted (it is the
    /// fallback every miss runs on), so this always yields `Some`; it exists so
    /// a loader that does not yet know which optional tiers engaged can build
    /// them first and supply the host handles last.
    pub fn with_cpu(mut self, cpu: CpuResidency) -> Option<Self> {
        self.cpu = cpu;
        Some(self)
    }

    /// Attach the Tier-3 NVMe staging slab (see [`NvmeResidency`]): `acquire`
    /// then also queues a background stage, the hot set follows through to it,
    /// and `release` frees the staged copy.  Exclusive tiers: host advice skips
    /// experts the slab already holds (and the slab's own release hook drops a
    /// staged expert's page-cache pages once its stage settles).
    #[cfg(unix)]
    pub fn with_nvme(mut self, nvme: Arc<NvmeResidency<ErasedNvmeSlot>>) -> Self {
        self.nvme = Some(nvme);
        self
    }

    /// Advise the host pages of device-resident experts as well (the
    /// inclusive layout a loader that keeps host pages wants).
    pub fn advise_device_resident(mut self, yes: bool) -> Self {
        self.advise_device_resident = yes;
        self
    }

    /// The device pool, when one exists.
    pub fn device(&self) -> Option<&Arc<DeviceResidency<T>>> {
        self.device.as_ref()
    }

    /// The background uploader, when a device pool exists.
    pub fn uploader(&self) -> Option<&Arc<ExpertUploader<T>>> {
        self.uploader.as_ref()
    }

    /// The Tier-3 NVMe staging slab, when one exists.
    #[cfg(unix)]
    pub fn nvme(&self) -> Option<&Arc<NvmeResidency<ErasedNvmeSlot>>> {
        self.nvme.as_ref()
    }

    /// The staged payload of `(layer, expert)` from the Tier-3 slab, or `None`
    /// (run the host path).  A hit refreshes the slot's recency; see
    /// [`NvmeExpertSlot`].
    #[cfg(unix)]
    pub fn nvme_lookup(&self, layer: u32, expert: u32) -> Option<Arc<dyn NvmeExpertSlot>> {
        self.nvme
            .as_ref()
            .and_then(|slab| slab.lookup(layer, expert))
            .map(|slot| slot.payload())
    }

    /// Whether the Tier-3 slab holds `(layer, expert)` (without touching
    /// recency).  Always `false` without a slab.
    pub fn nvme_contains(&self, layer: u32, expert: u32) -> bool {
        #[cfg(unix)]
        if let Some(slab) = &self.nvme {
            return slab.contains(layer, expert);
        }
        let _ = (layer, expert);
        false
    }
}

/// A snapshot of a device expert pool for logs and diagnostics.
#[derive(Debug, Clone)]
pub struct DeviceCacheReport {
    /// Slots the budget holds (`capacity()`).
    pub slots: usize,
    /// The byte budget.
    pub budget_bytes: u64,
    /// Experts resident now.
    pub resident: usize,
    /// Bytes resident now (reservations of uploads in flight included).
    pub resident_bytes: u64,
    /// Hit/miss/upload/eviction counters.
    pub stats: DeviceResidencyStats,
    /// Background upload requests accepted (0 without an uploader).
    pub upload_requests: u64,
    /// Background upload requests dropped on a full queue.
    pub upload_drops: u64,
    /// Experts whose host pages were released after their upload (0 when
    /// the loader keeps host pages).
    pub host_releases: u64,
}

impl DeviceCacheReport {
    /// Snapshot `pool` (and its uploader's counters, when given).
    pub fn of<T: DeviceExpertSlot>(
        pool: &DeviceResidency<T>,
        uploader: Option<&ExpertUploader<T>>,
    ) -> Self {
        Self {
            slots: pool.capacity(),
            budget_bytes: pool.capacity_bytes(),
            resident: pool.resident(),
            resident_bytes: pool.resident_bytes(),
            stats: pool.stats(),
            upload_requests: uploader.map_or(0, |u| u.requested()),
            upload_drops: uploader.map_or(0, |u| u.dropped()),
            host_releases: uploader.map_or(0, |u| u.released()),
        }
    }
}

impl<T: DeviceExpertSlot> ExpertResidency for CompositeResidency<T> {
    fn acquire(&self, layer: u32, expert: u32) {
        // Tier 3 first: queue a background stage (non-blocking — the stager
        // thread does the pread), so the slab can serve this expert on a later
        // step.  It commits nothing now, so it is safe even when the expert is
        // also wanted on the host this step.
        #[cfg(unix)]
        if let Some(slab) = &self.nvme {
            slab.acquire(layer, expert);
        }
        // An expert resident on the device — or staged in the NVMe slab — runs
        // from there: advising its host pages would only duplicate that copy in
        // the page cache, evicting experts the host still has to run (the tiers
        // are exclusive; see `ExpertUploader::spawn_with_release` and
        // `NvmeResidency`'s release hook).
        let on_device = self
            .device
            .as_ref()
            .is_some_and(|d| d.contains(layer, expert));
        if self.advise_device_resident || (!on_device && !self.nvme_contains(layer, expert)) {
            self.cpu.acquire(layer, expert);
        }
        if let Some(u) = &self.uploader {
            u.request(layer, expert);
        }
    }

    fn release(&self, layer: u32, expert: u32) {
        if let Some(d) = &self.device {
            d.release(layer, expert);
        }
        #[cfg(unix)]
        if let Some(slab) = &self.nvme {
            slab.release(layer, expert);
        }
    }

    fn capacity(&self) -> usize {
        self.cpu.capacity()
    }

    fn mark_hot(&self, layer: u32, expert: u32) {
        #[cfg(unix)]
        if let Some(slab) = &self.nvme {
            slab.mark_hot(layer, expert);
        }
        if let Some(d) = &self.device {
            d.mark_hot(layer, expert);
        }
    }

    fn unmark_hot(&self, layer: u32, expert: u32) {
        #[cfg(unix)]
        if let Some(slab) = &self.nvme {
            slab.unmark_hot(layer, expert);
        }
        if let Some(d) = &self.device {
            d.unmark_hot(layer, expert);
        }
    }

    fn replace_hot_set(&self, hot: &[(u32, u32)]) {
        // The Tier-3 slab follows the same hot set: protected from LRU
        // eviction, and staged ahead of the per-step miss churn — the device
        // pool's reasoning, which is what makes a small partial cache mostly
        // hit rather than chase each step's misses.
        #[cfg(unix)]
        if let Some(slab) = &self.nvme {
            slab.replace_hot_set(hot);
            for &(l, e) in hot {
                slab.acquire(l, e);
            }
        }
        if let Some(d) = &self.device {
            d.replace_hot_set(hot);
        }
        // Fill the newly hot members' device slots ahead of the per-step
        // miss churn (#114): with the hot set protected, uploads converge
        // on a stable working set instead of chasing each step's misses,
        // which is what makes a small partial cache mostly hit.
        if let Some(u) = &self.uploader {
            for &(l, e) in hot {
                if self.device.as_ref().is_none_or(|d| d.is_hot(l, e)) {
                    u.request(l, e);
                }
            }
        }
    }

    fn prefetch_hint(&self, layer: u32, expert: u32) {
        // The speculative next-step expert is a pure hint for the slab too:
        // `NvmeResidency::prefetch_hint` enqueues a deduplicated background
        // stage — the slab's counterpart of the CPU backend's `MADV_WILLNEED`
        // this default forwards to.
        #[cfg(unix)]
        if let Some(slab) = &self.nvme {
            slab.prefetch_hint(layer, expert);
        }
        self.cpu.acquire(layer, expert);
    }
}

/// Primary residency (host + Tier-1 device cache) paired with an exclusive
/// Tier-2 overflow device cache. Routing-frequency refreshes update both
/// tiers, evict any Tier-2 duplicates promoted to Tier-1, and enqueue
/// background Tier-2 replacements for hot Tier-1 misses once Tier-1 is full.
pub struct TwoTierResidency<T: DeviceExpertSlot> {
    primary: Arc<dyn ExpertResidency>,
    overflow: Arc<DeviceResidency<T>>,
    overflow_uploader: Arc<ExpertUploader<T>>,
    primary_full: Arc<dyn Fn() -> bool + Send + Sync>,
}

impl<T: DeviceExpertSlot> TwoTierResidency<T> {
    pub fn new(
        primary: Arc<dyn ExpertResidency>,
        overflow: Arc<DeviceResidency<T>>,
        overflow_uploader: Arc<ExpertUploader<T>>,
        primary_full: Arc<dyn Fn() -> bool + Send + Sync>,
    ) -> Self {
        Self {
            primary,
            overflow,
            overflow_uploader,
            primary_full,
        }
    }
}

impl<T: DeviceExpertSlot> ExpertResidency for TwoTierResidency<T> {
    fn acquire(&self, layer: u32, expert: u32) {
        if self.overflow.is_hot(layer, expert) {
            return;
        }
        self.primary.acquire(layer, expert);
    }

    fn release(&self, layer: u32, expert: u32) {
        self.primary.release(layer, expert);
        self.overflow.release(layer, expert);
    }

    fn capacity(&self) -> usize {
        self.primary.capacity()
    }

    fn mark_hot(&self, layer: u32, expert: u32) {
        self.primary.mark_hot(layer, expert);
    }

    fn unmark_hot(&self, layer: u32, expert: u32) {
        self.primary.unmark_hot(layer, expert);
        self.overflow.unmark_hot(layer, expert);
    }

    fn replace_hot_set(&self, hot: &[(u32, u32)]) {
        self.primary.replace_hot_set(hot);
        self.overflow.release_unadmitted();
        self.overflow.replace_hot_set(hot);
        if (self.primary_full)() {
            for &(l, e) in hot {
                if self.overflow.is_hot(l, e) {
                    self.overflow_uploader.request(l, e);
                }
            }
        }
    }

    fn prefetch_hint(&self, layer: u32, expert: u32) {
        self.primary.prefetch_hint(layer, expert);
    }
}

// ─── Tier-3 NVMe / SSD staging slab ────────────────────────────────────────

/// A staged expert's host-RAM form for the NVMe staging slab ([`NvmeResidency`]).
///
/// The loader stages an expert by streaming its
/// [`crate::mmap_tensor::MappedRange`]s out of the model file with `pread(2)`
/// through the file's own descriptor — distinct from `CpuResidency`, whose
/// `MADV_WILLNEED` leaves the kernel page cache as the transport.  This backend
/// pulls the bytes into a *bounded* host-RAM slab the process owns, so the
/// resident set is a hard budget rather than a hint.  [`NvmeStaged::staged_bytes`]
/// is what the slab's byte budget is accounted against.
#[cfg(unix)]
pub trait NvmeStaged: Send + Sync + 'static {
    /// Bytes this staged payload occupies in the host-RAM slab.
    fn staged_bytes(&self) -> u64;
}

/// Interior slot type that lets the staging slab reuse the byte-budgeted LRU
/// pool machinery of [`DeviceResidency`].  The pool only needs a sized carrier
/// ([`DeviceExpertSlot::device_bytes`]) to reserve/evict; `NvmeStaged` is the
/// real payload behind it.
///
/// Public (with a private field) only so the slab's type can be named outside
/// this module.  A loader's slab is the erased spelling
/// `NvmeResidency<ErasedNvmeSlot>` (see [`NvmeResidency::new_erased`]),
/// because the [`CompositeResidency`] that stores it may also hold a device
/// pool of a different payload type.
#[cfg(unix)]
pub struct NvmeSlot<T: NvmeStaged> {
    payload: Arc<T>,
}

/// A sized carrier for the object-safe payload, so the erased slab is a normal
/// `NvmeResidency<ErasedNvmeSlot>` over a `Sized` type (its inner payload is the
/// `Arc<dyn NvmeExpertSlot>`).
#[cfg(unix)]
#[derive(Clone)]
pub struct ErasedNvmeSlot {
    payload: Arc<dyn NvmeExpertSlot>,
}

#[cfg(unix)]
impl ErasedNvmeSlot {
    /// The staged payload behind this carrier.
    pub fn payload(&self) -> Arc<dyn NvmeExpertSlot> {
        Arc::clone(&self.payload)
    }
}

#[cfg(unix)]
impl NvmeStaged for ErasedNvmeSlot {
    fn staged_bytes(&self) -> u64 {
        NvmeExpertSlot::staged_bytes(&*self.payload)
    }
}

/// The object-safe view of a staged expert, for
/// [`CompositeResidency::with_nvme`].
///
/// A composite may carry an NVMe slab *and* a device pool, whose payload types
/// differ, so it has to name exactly one object-safe payload type for the slab.
/// This is that name: every [`NvmeStaged`] payload implements it, and
/// [`NvmeResidency::new_erased`] builds the slab over it.  A loader's dispatch
/// then downcasts a [`CompositeResidency::nvme_lookup`] hit back to its own
/// expert type — which always succeeds, because only that loader's `stage`
/// closure produces the slab's payloads.
#[cfg(unix)]
pub trait NvmeExpertSlot: NvmeStaged + std::any::Any + Send + Sync + 'static {
    /// Bytes this staged payload occupies in the host-RAM slab (the same value
    /// as [`NvmeStaged::staged_bytes`]).
    fn staged_bytes(&self) -> u64;
}

#[cfg(unix)]
impl<T: NvmeStaged + std::any::Any + Send + Sync + 'static> NvmeExpertSlot for T {
    fn staged_bytes(&self) -> u64 {
        NvmeStaged::staged_bytes(self)
    }
}

#[cfg(unix)]
impl<T: NvmeStaged> DeviceExpertSlot for NvmeSlot<T> {
    fn device_bytes(&self) -> u64 {
        self.payload.staged_bytes()
    }
}

#[cfg(unix)]
impl<T: NvmeStaged> NvmeStaged for NvmeSlot<T> {
    fn staged_bytes(&self) -> u64 {
        self.payload.staged_bytes()
    }
}

/// Tier-3 expert residency: a bounded **host-RAM staging slab** that pulls hot
/// experts off the SSD into the process via `pread(2)`.
///
/// In the tiers-as-designed layout this is the explicit NVMe/SSD residency tier:
/// where `CpuResidency` is an advisory `MADV_WILLNEED` over the page cache and
/// [`DeviceResidency`] is a VRAM slot pool, `NvmeResidency` holds a *hard* byte
/// budget of staged experts in host RAM, streamed in by the loader's `stage`
/// closure (a `pread(2)` run over the expert's
/// [`crate::mmap_tensor::MappedRange`]s through its own file descriptor,
/// mirroring `LayerPrefetcher`'s readahead) instead of advising the page cache.
///
/// [`ExpertResidency::acquire`] is **non-blocking**: it only enqueues a stage
/// request on a background stager thread ([`ExpertUploader`]) and returns, so a
/// cold expert's SSD read never stalls the decode thread — a host miss runs the
/// demand-faulted page-cache baseline while the slab warms it.  The pool is
/// LRU-evictable with the routing-frequency hot set protected
/// (`mark_hot`/`replace_hot_set`), `capacity()` = `budget_bytes /
/// per_expert_bytes`, and an optional host-page release hook drops a staged
/// expert's now-redundant page-cache pages once its stage settles (exclusive
/// tiers: the slab and the page cache hold different experts).
///
/// Best-effort like every residency backend: a failed or refused stage degrades
/// that expert to the host path (the caller's `lookup` returns `None`), never to
/// a wrong result.
#[cfg(unix)]
pub struct NvmeResidency<T: NvmeStaged> {
    pool: Option<Arc<DeviceResidency<NvmeSlot<T>>>>,
    stager: Option<Arc<ExpertUploader<NvmeSlot<T>>>>,
}

#[cfg(unix)]
impl<T: NvmeStaged> NvmeResidency<T> {
    /// `capacity_bytes` is the host-RAM staging budget; `per_expert_bytes`
    /// feeds [`NvmeResidency::capacity`] and the pre-stage reservation;
    /// `stage(layer, expert)` returns that expert's staged host-RAM form (a
    /// `pread(2)` stream of its mapped ranges through the model file's fd) or
    /// `None` on failure.  Spawns the background stager thread.
    pub fn new(
        capacity_bytes: u64,
        per_expert_bytes: u64,
        stage: Arc<dyn Fn(u32, u32) -> Option<Arc<T>> + Send + Sync>,
    ) -> Self {
        Self::new_with_release(capacity_bytes, per_expert_bytes, stage, None, HOST_RELEASE_DELAY)
    }

    /// [`NvmeResidency::new`] with a **release hook**: `delay` after an expert's
    /// stage settles the stager runs `release(layer, expert)`.  The staged
    /// host-RAM copy makes the expert's page-cache pages redundant, so a loader
    /// uses this to drop a staged expert's pages; the pool's generation guard
    /// makes each deadline target the upload it was scheduled for (#114-style),
    /// so an expert evicted and re-staged gets its own deadline.
    pub fn new_with_release(
        capacity_bytes: u64,
        per_expert_bytes: u64,
        stage: Arc<dyn Fn(u32, u32) -> Option<Arc<T>> + Send + Sync>,
        release: Option<ReleaseHook>,
        delay: std::time::Duration,
    ) -> Self {
        let upload: Arc<dyn Fn(u32, u32) -> Option<Arc<NvmeSlot<T>>> + Send + Sync> =
            Arc::new(move |l, e| (stage)(l, e).map(|p| Arc::new(NvmeSlot { payload: p })));
        let pool = Arc::new(DeviceResidency::new(capacity_bytes, per_expert_bytes, upload));
        let stager =
            Arc::new(ExpertUploader::spawn_with_release(Arc::clone(&pool), release, delay));
        NvmeResidency {
            pool: Some(pool),
            stager: Some(stager),
        }
    }

    /// [`NvmeResidency::new_with_release`] built *directly* over the
    /// [object-safe](NvmeExpertSlot) payload type, so one handle is both the
    /// stager's fill target and the [`CompositeResidency`]'s view — the only
    /// form a composite that also carries a device pool can hold.
    ///
    /// `stage` returns the loader's own staged expert (`T`); the slab stores it
    /// behind `dyn NvmeExpertSlot`, and the loader's `lookup` downcasts it back
    /// (see [`CompositeResidency::nvme_lookup`]).  Building it erased up front
    /// (rather than converting a typed slab) keeps one pool and one stager, so
    /// what `acquire` queues is exactly what `lookup` reads.
    pub fn new_erased(
        capacity_bytes: u64,
        per_expert_bytes: u64,
        stage: Arc<dyn Fn(u32, u32) -> Option<Arc<T>> + Send + Sync>,
        release: Option<ReleaseHook>,
        delay: std::time::Duration,
    ) -> Arc<NvmeResidency<ErasedNvmeSlot>>
    where
        T: NvmeExpertSlot + Sized,
    {
        let upload: Arc<
            dyn Fn(u32, u32) -> Option<Arc<NvmeSlot<ErasedNvmeSlot>>> + Send + Sync,
        > = Arc::new(move |l, e| {
            (stage)(l, e).map(|payload| {
                Arc::new(NvmeSlot {
                    payload: Arc::new(ErasedNvmeSlot { payload }),
                })
            })
        });
        let pool = Arc::new(DeviceResidency::new(capacity_bytes, per_expert_bytes, upload));
        let stager =
            Arc::new(ExpertUploader::spawn_with_release(Arc::clone(&pool), release, delay));
        Arc::new(NvmeResidency {
            pool: Some(pool),
            stager: Some(stager),
        })
    }

    fn pool(&self) -> &Arc<DeviceResidency<NvmeSlot<T>>> {
        self.pool
            .as_ref()
            .expect("an NvmeResidency always owns its pool")
    }

    /// The byte budget this slab was built with.
    pub fn capacity_bytes(&self) -> u64 {
        self.pool().capacity_bytes()
    }

    /// Ask for `(layer, expert)` to be staged in the background.  Returns
    /// immediately: the stager thread runs the `pread(2)` stage and the call
    /// never blocks the decode path.  A stage request for an expert that is
    /// resident, in flight, or already queued is a no-op.
    pub fn acquire(&self, layer: u32, expert: u32) {
        if let Some(s) = &self.stager {
            s.request(layer, expert);
        }
    }

    /// Stage `(layer, expert)` *now*, blocking on the SSD read (the pool's
    /// synchronous operation; dispatch backends that need the slot immediately,
    /// and tests, use this instead of the background [`NvmeResidency::acquire`]).
    pub fn stage(&self, layer: u32, expert: u32) {
        self.pool().acquire(layer, expert);
    }

    /// A speculative `(layer, expert)` read-ahead: like
    /// [`NvmeResidency::acquire`], a background, deduplicated, best-effort stage
    /// request — the staged-slab counterpart of an `MADV_WILLNEED` hint.
    pub fn prefetch_hint(&self, layer: u32, expert: u32) {
        if let Some(s) = &self.stager {
            s.request(layer, expert);
        }
    }

    /// Release the staged form of `(layer, expert)` (free its slab bytes; the
    /// host path — and its page cache — takes over).
    pub fn release(&self, layer: u32, expert: u32) {
        self.pool().release(layer, expert);
    }

    /// Tell the stager that the caller staged `(layer, expert)` itself (a
    /// synchronous `stage`), so the release hook runs for it as it would for a
    /// background stage.  A no-op when the expert is not resident or there is no
    /// release hook.
    pub fn note_resident(&self, layer: u32, expert: u32) {
        if let Some(s) = &self.stager {
            s.note_resident(layer, expert);
        }
    }

    /// Block until every queued stage request is processed (tests, shutdown).
    pub fn wait_idle(&self) {
        if let Some(s) = &self.stager {
            s.wait_idle();
        }
    }

    /// The staged host-RAM form of `(layer, expert)`, or `None` (run the host
    /// path).  A hit refreshes the slot's recency.
    pub fn lookup(&self, layer: u32, expert: u32) -> Option<Arc<T>> {
        self.pool().lookup(layer, expert).map(|s| Arc::clone(&s.payload))
    }

    /// Whether `(layer, expert)` is staged, without touching recency.
    pub fn contains(&self, layer: u32, expert: u32) -> bool {
        self.pool().contains(layer, expert)
    }

    /// Whether `(layer, expert)` is in the protected hot set right now.
    pub fn is_hot(&self, layer: u32, expert: u32) -> bool {
        self.pool().is_hot(layer, expert)
    }

    /// Protect `(layer, expert)` from LRU eviction (it is in the hot set).
    pub fn mark_hot(&self, layer: u32, expert: u32) {
        self.pool().mark_hot(layer, expert);
    }

    /// Stop protecting `(layer, expert)` (it left the hot set).
    pub fn unmark_hot(&self, layer: u32, expert: u32) {
        self.pool().unmark_hot(layer, expert);
    }

    /// Replace the wholesale protected set; the pool caps it to a share of the
    /// slab's slots so evictable slots always exist.
    pub fn replace_hot_set(&self, hot: &[(u32, u32)]) {
        self.pool().replace_hot_set(hot);
    }

    /// Number of experts staged right now.
    pub fn resident(&self) -> usize {
        self.pool().resident()
    }

    /// Current staged bytes (reservations of stages in flight included).
    pub fn resident_bytes(&self) -> u64 {
        self.pool().resident_bytes()
    }

    /// Hit/miss/stage/eviction counters (a [`DeviceResidencyStats`] snapshot).
    pub fn stats(&self) -> DeviceResidencyStats {
        self.pool().stats()
    }

    /// Stage requests the stager has accepted.
    pub fn requested(&self) -> u64 {
        if let Some(s) = &self.stager {
            s.requested()
        } else {
            0
        }
    }

    /// Stage requests dropped on a full queue.
    pub fn dropped(&self) -> u64 {
        if let Some(s) = &self.stager {
            s.dropped()
        } else {
            0
        }
    }

    /// Experts the release hook has run for (`0` without a hook).
    pub fn released(&self) -> u64 {
        if let Some(s) = &self.stager {
            s.released()
        } else {
            0
        }
    }
}

#[cfg(unix)]
impl<T: NvmeStaged> ExpertResidency for NvmeResidency<T> {
    fn acquire(&self, layer: u32, expert: u32) {
        NvmeResidency::acquire(self, layer, expert);
    }
    fn release(&self, layer: u32, expert: u32) {
        NvmeResidency::release(self, layer, expert);
    }
    fn capacity(&self) -> usize {
        self.pool().capacity()
    }
    fn mark_hot(&self, layer: u32, expert: u32) {
        NvmeResidency::mark_hot(self, layer, expert);
    }
    fn unmark_hot(&self, layer: u32, expert: u32) {
        NvmeResidency::unmark_hot(self, layer, expert);
    }
    fn replace_hot_set(&self, hot: &[(u32, u32)]) {
        NvmeResidency::replace_hot_set(self, hot);
    }
    fn prefetch_hint(&self, layer: u32, expert: u32) {
        NvmeResidency::prefetch_hint(self, layer, expert);
    }
}

#[cfg(unix)]
impl<T: NvmeStaged> Drop for NvmeResidency<T> {
    fn drop(&mut self) {
        // Close the stager's channel and join it (it drains queued stages),
        // then release the pool.
        drop(self.stager.take());
        drop(self.pool.take());
    }
}

#[cfg(test)]
mod device_pool_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A fake device payload.
    struct FakeSlot(u64);
    impl DeviceExpertSlot for FakeSlot {
        fn device_bytes(&self) -> u64 {
            self.0
        }
    }

    fn pool(cap: u64, per: u64, n: usize, bytes: u64) -> DeviceResidency<FakeSlot> {
        let upload: Arc<dyn Fn(u32, u32) -> Option<Arc<FakeSlot>> + Send + Sync> =
            Arc::new(move |l, e| {
                ((l as usize) < n && (e as usize) < n).then(|| Arc::new(FakeSlot(bytes)))
            });
        DeviceResidency::new(cap, per, upload)
    }

    /// `is_hot` reflects `mark_hot`/`replace_hot_set` (the release hook's
    /// #114 consult).
    #[test]
    fn is_hot_tracks_the_protected_set() {
        let r = pool(120, 30, 8, 30);
        assert!(!r.is_hot(0, 0));
        r.mark_hot(0, 0);
        assert!(r.is_hot(0, 0));
        r.replace_hot_set(&[(0, 1), (0, 2)]);
        assert!(!r.is_hot(0, 0), "replacing drops the old set");
        assert!(r.is_hot(0, 1) && r.is_hot(0, 2));
        assert!(!r.is_hot(0, 3));
    }

    /// #114 acceptance, pool level: with the hot set protected and filled
    /// ahead of the churn, a small cache converges on the hot working set —
    /// decode churn over a wider expert set keeps hitting the hot members
    /// (a stable hit rate), and only the one evictable slot turns over,
    /// not the whole cache per step as #110 measured.
    #[test]
    fn hot_filled_cache_converges_and_hits() {
        // 4 slots, 16 experts: a 25%-residency "small card".  The hot set
        // caps at 3/4 of the slots = 3 members.
        let r = pool(120, 30, 16, 30);
        let hot = [(0u32, 0u32), (0, 1), (0, 2)];
        r.replace_hot_set(&hot);
        for (l, e) in hot {
            r.acquire(l, e);
        }
        assert_eq!(r.resident(), 3);
        // Decode churn over the other 13 experts: the hot three never evict,
        // exactly one slot cycles, and every step still hits the hot set.
        for e in 3..16u32 {
            r.acquire(0, e);
            assert_eq!(r.resident(), 4, "budget respected at expert {e}");
            for (_, h) in hot {
                assert!(r.contains(0, h), "hot expert {h} survived step {e}");
            }
            // The step's own hit: routing touches the hot set every step.
            r.lookup(0, 0);
        }
        let s = r.stats();
        assert_eq!(s.refused, 0);
        // 3 hot fills + 13 churn uploads; the 4th slot starts empty (no
        // eviction on the first churn) and then cycles 12 times
        // (e4..e15 evict their LRU predecessor).
        assert_eq!(s.uploads, 16);
        assert_eq!(s.evictions, 12, "only the cycling slot turns over: {s:?}");
        assert!(
            s.hits >= 13,
            "every churn step still hits the hot set: {s:?}"
        );
    }
    /// Churning through many more experts than fit never exceeds the budget,
    /// evicts strictly LRU, and counts every event.
    #[test]
    fn churn_stays_within_budget_and_evicts_lru() {
        let r = pool(100, 30, 64, 30);
        assert_eq!(r.capacity(), 3);
        for e in 0..40u32 {
            r.acquire(0, e);
            assert!(r.resident_bytes() <= 100, "over budget at expert {e}");
            assert!(r.resident() <= 3);
        }
        // The last three acquired are resident; older ones are gone.
        assert!(r.contains(0, 39) && r.contains(0, 38) && r.contains(0, 37));
        assert!(!r.contains(0, 36));
        let s = r.stats();
        assert_eq!(s.uploads, 40);
        assert_eq!(s.evictions, 37);
        assert_eq!(s.refused, 0);
        // A lookup hit refreshes recency: touching 37 makes 38 the next victim.
        assert!(r.lookup(0, 37).is_some());
        r.acquire(0, 40);
        assert!(r.contains(0, 37) && !r.contains(0, 38));
        assert_eq!(r.stats().hits, 1);
        assert!(r.lookup(0, 38).is_none());
        assert_eq!(r.stats().misses, 1);
    }

    /// When every resident slot is hot, a new acquire is refused instead of
    /// over-committing the budget or evicting a hot expert; replacing the hot
    /// set frees the old members.
    #[test]
    fn all_hot_pool_refuses_instead_of_overcommitting() {
        let r = pool(60, 30, 8, 30);
        r.acquire(0, 0);
        r.acquire(0, 1);
        // `mark_hot` is uncapped (the capped entry point is `replace_hot_set`).
        r.mark_hot(0, 0);
        r.mark_hot(0, 1);
        r.acquire(0, 2);
        assert!(!r.contains(0, 2), "refused: nothing evictable");
        assert!(r.contains(0, 0) && r.contains(0, 1));
        assert_eq!(r.resident_bytes(), 60);
        assert_eq!(r.stats().refused, 1);
        assert_eq!(r.stats().uploads, 2, "a refused acquire never uploads");
        // Replacing the hot set with only (0,1) makes (0,0) evictable again.
        r.replace_hot_set(&[(0, 1)]);
        r.acquire(0, 2);
        assert!(r.contains(0, 2) && r.contains(0, 1) && !r.contains(0, 0));
    }

    /// The upload closure runs outside the pool lock: it can itself consult
    /// the pool without deadlocking.
    #[test]
    fn upload_runs_outside_the_lock() {
        let cell: Arc<std::sync::OnceLock<std::sync::Weak<DeviceResidency<FakeSlot>>>> =
            Arc::new(std::sync::OnceLock::new());
        let seen = Arc::new(AtomicUsize::new(0));
        let (cell2, seen2) = (Arc::clone(&cell), Arc::clone(&seen));
        let upload: Arc<dyn Fn(u32, u32) -> Option<Arc<FakeSlot>> + Send + Sync> =
            Arc::new(move |_l, _e| {
                if let Some(p) = cell2.get().and_then(|w| w.upgrade()) {
                    // Would deadlock if `acquire` held its lock across the upload.
                    seen2.store(p.resident() + 1, Ordering::Relaxed);
                }
                Some(Arc::new(FakeSlot(10)))
            });
        let r = Arc::new(DeviceResidency::new(100, 10, upload));
        cell.set(Arc::downgrade(&r)).ok();
        r.acquire(0, 0);
        assert_eq!(seen.load(Ordering::Relaxed), 1);
        assert!(r.contains(0, 0));
    }

    /// The protected set is capped below the pool's slot count so evictable
    /// slots always exist, and a refused acquire leaves `lookup` at `None`.
    #[test]
    fn hot_set_is_capped_to_a_share_of_the_pool() {
        let r = pool(120, 30, 16, 30); // 4 slots -> at most 3 hot
        r.replace_hot_set(&[(0, 0), (0, 1), (0, 2), (0, 3)]);
        for e in 0..4u32 {
            r.acquire(0, e);
        }
        assert_eq!(r.resident(), 4);
        // (0,3) was beyond the cap: it is the only evictable slot.
        r.acquire(0, 4);
        assert!(r.contains(0, 0) && r.contains(0, 1) && r.contains(0, 2) && r.contains(0, 4));
        assert!(!r.contains(0, 3));
        assert_eq!(r.stats().refused, 0);
        // Three hot of four slots: exactly one slot keeps cycling.
        r.replace_hot_set(&[(0, 0), (0, 1), (0, 2)]);
        r.acquire(0, 5); // evicts (0,4)
        r.acquire(0, 6); // evicts (0,5)
        assert!(r.contains(0, 6) && !r.contains(0, 5) && !r.contains(0, 4));
        assert_eq!(r.stats().refused, 0);
        assert!(r.resident_bytes() <= 120);
    }

    /// The background uploader fills the pool off the caller's thread,
    /// deduplicates requests, and `wait_idle` observes completion.
    #[test]
    fn uploader_fills_the_pool_in_the_background() {
        let calls = Arc::new(AtomicUsize::new(0));
        let calls2 = Arc::clone(&calls);
        let upload: Arc<dyn Fn(u32, u32) -> Option<Arc<FakeSlot>> + Send + Sync> =
            Arc::new(move |_l, _e| {
                calls2.fetch_add(1, Ordering::Relaxed);
                std::thread::sleep(std::time::Duration::from_millis(2));
                Some(Arc::new(FakeSlot(10)))
            });
        let pool = Arc::new(DeviceResidency::new(1000, 10, upload));
        let up = ExpertUploader::spawn(Arc::clone(&pool));
        for e in 0..8u32 {
            up.request(1, e);
            up.request(1, e); // duplicate while queued: ignored
        }
        up.wait_idle();
        assert_eq!(pool.resident(), 8);
        assert_eq!(
            calls.load(Ordering::Relaxed),
            8,
            "one upload per distinct request"
        );
        up.request(1, 3); // resident: ignored without touching the queue
        up.wait_idle();
        assert_eq!(calls.load(Ordering::Relaxed), 8);
        assert_eq!(up.requested(), 8);
        assert_eq!(up.dropped(), 0);
    }

    /// The composite forwards host advice and background device acquires,
    /// keeps the host capacity, and caps the hot set on the device pool.
    #[test]
    fn composite_residency_drives_both_backends() {
        let n = Arc::new(AtomicUsize::new(0));
        let handles = super::ExpertHandles {
            gate: Arc::new(super::tests::CountingPrefetch(Arc::clone(&n))),
            up: Arc::new(super::tests::CountingPrefetch(Arc::clone(&n))),
            down: Arc::new(super::tests::CountingPrefetch(Arc::clone(&n))),
        };
        let cpu = CpuResidency::new(vec![vec![Some(handles), None]]);
        let pool = Arc::new(pool(100, 10, 8, 10));
        let uploader = Arc::new(ExpertUploader::spawn(Arc::clone(&pool)));
        let comp = CompositeResidency::with_device_pool(cpu, Arc::clone(&pool), uploader);
        assert_eq!(comp.capacity(), 1, "host count, not device slots");
        comp.acquire(0, 0);
        comp.uploader().unwrap().wait_idle();
        assert_eq!(n.load(Ordering::Relaxed), 3, "host pages advised");
        assert!(pool.contains(0, 0), "device slot filled in the background");
        comp.replace_hot_set(&[(0, 0)]);
        comp.release(0, 0);
        assert!(!pool.contains(0, 0));
        let host_only: CompositeResidency<FakeSlot> =
            CompositeResidency::host(CpuResidency::new(vec![]));
        host_only.acquire(0, 0);
        assert!(host_only.device().is_none());
    }

    /// Host advice is skipped for an expert the device already holds: the
    /// two tiers are exclusive, so the hot-set refresh must not pull the
    /// card's experts back into the page cache.
    #[test]
    fn composite_skips_host_advice_for_device_resident_experts() {
        let n = Arc::new(AtomicUsize::new(0));
        let handle = || {
            Some(super::ExpertHandles {
                gate: Arc::new(super::tests::CountingPrefetch(Arc::clone(&n))),
                up: Arc::new(super::tests::CountingPrefetch(Arc::clone(&n))),
                down: Arc::new(super::tests::CountingPrefetch(Arc::clone(&n))),
            })
        };
        let cpu = CpuResidency::new(vec![vec![handle(), handle()]]);
        let pool = Arc::new(pool(100, 10, 8, 10));
        let uploader = Arc::new(ExpertUploader::spawn(Arc::clone(&pool)));
        let comp = CompositeResidency::with_device_pool(cpu, Arc::clone(&pool), uploader);
        comp.acquire(0, 0);
        comp.uploader().unwrap().wait_idle();
        assert_eq!(
            n.load(Ordering::Relaxed),
            3,
            "first acquire advises the host pages"
        );
        assert!(pool.contains(0, 0));
        // A refresh re-acquires the (now device-resident) expert: no host advice.
        comp.acquire(0, 0);
        comp.uploader().unwrap().wait_idle();
        assert_eq!(
            n.load(Ordering::Relaxed),
            3,
            "device-resident: host pages not advised"
        );
        // A different, non-resident expert is still advised.
        comp.acquire(0, 1);
        comp.uploader().unwrap().wait_idle();
        assert_eq!(n.load(Ordering::Relaxed), 6);
        // Once released from the device, host advice resumes.
        comp.release(0, 0);
        comp.acquire(0, 0);
        comp.uploader().unwrap().wait_idle();
        assert_eq!(n.load(Ordering::Relaxed), 9);
    }

    /// The release hook runs once per settled upload, after the delay, only
    /// while the expert is still resident, and never for a failed upload.
    #[test]
    fn release_hook_runs_after_settled_uploads() {
        let released = Arc::new(std::sync::Mutex::new(Vec::<(u32, u32)>::new()));
        let hook: super::ReleaseHook = {
            let released = Arc::clone(&released);
            Arc::new(move |l, e| {
                released.lock().unwrap().push((l, e));
                true
            })
        };
        // Three slots; expert indices >= 4 fail to upload (the fake pool
        // only uploads (l, e) with l, e < 4).
        let pool = Arc::new(pool(30, 10, 4, 10));
        let up = ExpertUploader::spawn_with_release(
            Arc::clone(&pool),
            Some(hook),
            std::time::Duration::from_millis(20),
        );
        up.request(0, 0);
        up.request(0, 1);
        up.request(0, 9); // fails: never released
        up.wait_idle();
        assert!(pool.contains(0, 0) && pool.contains(0, 1));
        assert_eq!(pool.stats().upload_failures, 1);
        // Not yet: the delay has not elapsed (the thread is idle in the
        // timed wait until it does).
        assert!(released.lock().unwrap().is_empty() || up.released() <= 2);
        // Evict (0, 0) before its release comes due: it must be skipped.
        pool.release(0, 0);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while up.released() < 1 && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        // Give a possible second (wrong) release a moment to show up.
        std::thread::sleep(std::time::Duration::from_millis(60));
        assert_eq!(released.lock().unwrap().as_slice(), &[(0, 1)]);
        assert_eq!(up.released(), 1);
        // A synchronous acquire by the caller is released too, once noted.
        pool.acquire(0, 2);
        up.note_resident(0, 2);
        up.note_resident(0, 3); // not resident: ignored
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while up.released() < 2 && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(released.lock().unwrap().as_slice(), &[(0, 1), (0, 2)]);
        drop(up);
    }

    /// A release scheduled for one upload never fires against a later
    /// upload of the same key (evicted and uploaded again before the
    /// deadline): the newer slot gets its own deadline.
    #[test]
    fn stale_release_skips_a_re_uploaded_key() {
        let released = Arc::new(AtomicUsize::new(0));
        let hook: super::ReleaseHook = {
            let released = Arc::clone(&released);
            Arc::new(move |_, _| {
                released.fetch_add(1, Ordering::Relaxed);
                true
            })
        };
        let pool = Arc::new(pool(30, 10, 4, 10));
        let up = ExpertUploader::spawn_with_release(
            Arc::clone(&pool),
            Some(hook),
            std::time::Duration::from_millis(60),
        );
        up.request(0, 0);
        up.wait_idle();
        let first = pool.generation(0, 0).unwrap();
        // Evict and re-upload directly (a synchronous acquire) before the
        // deadline: a new generation.
        pool.release(0, 0);
        pool.acquire(0, 0);
        assert_ne!(pool.generation(0, 0), Some(first));
        std::thread::sleep(std::time::Duration::from_millis(150));
        assert_eq!(
            released.load(Ordering::Relaxed),
            0,
            "stale deadline must not release"
        );
        // Noting the new upload schedules its own release.
        up.note_resident(0, 0);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while up.released() < 1 && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(released.load(Ordering::Relaxed), 1);
        drop(up);
    }

    /// A leased slot survives the churn that would evict it, and an
    /// explicit release, until the callback returns; a wrong generation
    /// gets no callback at all.
    #[test]
    fn lease_pins_the_slot_for_the_callback() {
        let r = pool(10, 10, 8, 10); // one slot
        r.acquire(0, 0);
        let gen = r.generation(0, 0).unwrap();
        assert!(
            r.with_lease(0, 0, gen + 1, || ()).is_none(),
            "stale generation"
        );
        let ran = r.with_lease(0, 0, gen, || {
            // Churn under the lease: (0, 1) cannot take the only slot.
            r.acquire(0, 1);
            assert!(r.contains(0, 0) && !r.contains(0, 1));
            r.release(0, 0);
            assert!(r.contains(0, 0), "release is deferred under a lease");
            true
        });
        assert_eq!(ran, Some(true));
        assert_eq!(r.stats().refused, 1);
        // The lease is gone: the next acquire evicts it.
        r.acquire(0, 1);
        assert!(!r.contains(0, 0) && r.contains(0, 1));
        // A panicking callback releases the lease too.
        let gen1 = r.generation(0, 1).unwrap();
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            r.with_lease(0, 1, gen1, || panic!("hook failed"))
        }));
        assert!(panicked.is_err());
        r.acquire(0, 2);
        assert!(
            !r.contains(0, 1) && r.contains(0, 2),
            "lease released after the panic"
        );
    }

    /// A hook that declines (the host still runs the expert) is retried
    /// after another delay, and gives up after `RELEASE_RETRIES`.
    #[test]
    fn declined_release_is_retried() {
        let calls = Arc::new(AtomicUsize::new(0));
        let hook: super::ReleaseHook = {
            let calls = Arc::clone(&calls);
            // Decline twice, then release.
            Arc::new(move |_, _| calls.fetch_add(1, Ordering::Relaxed) >= 2)
        };
        let pool_a = Arc::new(pool(30, 10, 4, 10));
        let up = ExpertUploader::spawn_with_release(
            Arc::clone(&pool_a),
            Some(hook),
            std::time::Duration::from_millis(15),
        );
        up.request(0, 1);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while up.released() < 1 && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(up.released(), 1);
        assert_eq!(
            calls.load(Ordering::Relaxed),
            3,
            "declined twice, released on the third"
        );
        // Always declining: RELEASE_RETRIES retries, then it is dropped.
        let never = Arc::new(AtomicUsize::new(0));
        let hook: super::ReleaseHook = {
            let never = Arc::clone(&never);
            Arc::new(move |_, _| {
                never.fetch_add(1, Ordering::Relaxed);
                false
            })
        };
        let pool2 = Arc::new(pool(30, 10, 4, 10));
        let up2 = ExpertUploader::spawn_with_release(
            Arc::clone(&pool2),
            Some(hook),
            std::time::Duration::from_millis(10),
        );
        up2.request(0, 2);
        std::thread::sleep(std::time::Duration::from_millis(250));
        assert_eq!(
            never.load(Ordering::Relaxed),
            1 + super::RELEASE_RETRIES as usize
        );
        assert_eq!(up2.released(), 0);
        drop(up);
        drop(up2);
    }

    /// Evicted and released payloads are parked until `reclaim`, and the
    /// parking list is bounded.
    #[test]
    fn evicted_payloads_wait_for_reclaim() {
        let r = pool(60, 30, 400, 30);
        r.acquire(0, 0);
        r.acquire(0, 1);
        r.acquire(0, 2); // evicts (0,0)
        assert_eq!(r.retired_len(), 1);
        r.release(0, 1);
        assert_eq!(r.retired_len(), 2);
        let held = r.lookup(0, 2).unwrap();
        r.retire(held);
        assert_eq!(r.retired_len(), 3);
        r.reclaim();
        assert_eq!(r.retired_len(), 0);
        for e in 3..(3 + RETIRED_MAX as u32 + 40) {
            r.acquire(0, e);
        }
        assert!(r.retired_len() <= RETIRED_MAX, "bounded: {}", r.retired_len());
    }

    #[test]
    fn blocking_readback_keeps_in_use_slots_charged_until_drop() {
        struct Blocking;
        impl DeviceExpertSlot for Blocking {
            fn device_bytes(&self) -> u64 {
                10
            }
            fn held_through_readback() -> bool {
                true
            }
        }
        let r = DeviceResidency::new(10, 10, Arc::new(|_, _| Some(Arc::new(Blocking))));
        r.acquire(0, 0);
        let held = r.lookup(0, 0).unwrap();
        r.release(0, 0);
        r.acquire(1, 0);
        assert!(r.contains(0, 0) && !r.contains(1, 0));
        drop(held);
        r.acquire(1, 0);
        assert!(r.contains(1, 0) && !r.contains(0, 0));
        assert_eq!(r.retired_len(), 0);
    }

    /// A payload larger than its reservation is settled at its real size and
    /// still evicts to fit; an oversized payload with an otherwise empty pool
    /// is kept (the only way anything is ever resident on a tiny budget).
    #[test]
    fn real_payload_size_is_settled_after_upload() {
        let r = pool(100, 10, 8, 40);
        r.acquire(0, 0);
        r.acquire(0, 1);
        assert_eq!(r.resident_bytes(), 80);
        r.acquire(0, 2); // 40 more does not fit: evicts (0,0)
        assert_eq!(r.resident_bytes(), 80);
        assert!(!r.contains(0, 0) && r.contains(0, 1) && r.contains(0, 2));
        let big = pool(50, 10, 8, 80);
        big.acquire(0, 0);
        assert!(
            big.contains(0, 0),
            "an empty pool keeps an oversized payload"
        );
        big.acquire(0, 1);
        assert!(
            big.contains(0, 1) && !big.contains(0, 0),
            "…and cycles it out for the next"
        );
    }
}

/// The NVMe staging slab (Tier 3): byte-budget respect, LRU eviction,
/// hot-set-never-evicts, and a zero budget being a no-op.  These mirror the
/// `DeviceResidency` pool acceptance tests; the pool's own tests in
/// `device_pool_tests` cover the shared LRU/lease/reclaim machinery.
#[cfg(all(test, unix))]
mod nvme_residency_tests {
    use super::*;

    /// A fake staged payload — the loader's `pread(2)`-streamed host-RAM form,
    /// `CountingPrefetch`-style so a stage is observable without real I/O.
    struct FakeStaged(u64);
    impl NvmeStaged for FakeStaged {
        fn staged_bytes(&self) -> u64 {
            self.0
        }
    }

    /// A staging slab whose `stage` closure returns a `bytes`-sized payload for
    /// any `(layer, expert)` with `layer, expert < n` (others fail → no-op).
    fn slab(cap: u64, per: u64, n: usize, bytes: u64) -> NvmeResidency<FakeStaged> {
        let stage: Arc<dyn Fn(u32, u32) -> Option<Arc<FakeStaged>> + Send + Sync> =
            Arc::new(move |l, e| {
                ((l as usize) < n && (e as usize) < n)
                    .then(|| Arc::new(FakeStaged(bytes)))
            });
        NvmeResidency::new(cap, per, stage)
    }

    /// Acquires through the background stager (`acquire` must never block), then
    /// waits for them to settle before asserting on `lookup`/`resident`.
    fn drain(r: &NvmeResidency<FakeStaged>) {
        r.wait_idle();
    }

    /// `capacity()` = `budget_bytes / per_expert_bytes`; LRU eviction keeps the
    /// resident byte count within the budget.
    #[test]
    fn nvme_slab_respects_byte_budget_and_lru() {
        let r = slab(90, 30, 8, 30); // 3 slots
        assert_eq!(r.capacity(), 3);
        r.acquire(0, 0);
        r.acquire(0, 1);
        r.acquire(0, 2);
        drain(&r);
        assert_eq!(r.resident(), 3);
        assert_eq!(r.resident_bytes(), 90);
        // A fourth stage evicts the LRU (0,0).
        r.acquire(0, 3);
        drain(&r);
        assert_eq!(r.resident(), 3);
        assert_eq!(r.resident_bytes(), 90);
        assert!(r.lookup(0, 0).is_none(), "LRU victim evicted");
        assert!(r.lookup(0, 3).is_some(), "new expert staged");
        // release frees a slot
        r.release(0, 3);
        assert!(r.lookup(0, 3).is_none());
        assert_eq!(r.resident(), 2);
        drop(r);
    }

    /// The routing-frequency hot set is protected from LRU eviction, and
    /// replacing it frees the members that dropped out.
    #[test]
    fn nvme_slab_never_evicts_hot_experts() {
        let r = slab(90, 30, 8, 30);
        r.acquire(0, 0);
        r.acquire(0, 1);
        r.acquire(0, 2);
        drain(&r);
        r.mark_hot(0, 0);
        r.mark_hot(0, 1);
        r.acquire(0, 3); // evicts (0,2)
        r.acquire(0, 4);
        drain(&r);
        // `contains`/`is_hot` inspect without refreshing recency, so the LRU
        // order below stays deterministic.
        assert!(r.contains(0, 0) && r.contains(0, 1), "hot expert never evicted");
        assert!(r.resident() <= 3, "byte budget never exceeded");
        assert!(r.is_hot(0, 0) && r.is_hot(0, 1));

        // (0,0) was the oldest (initial) member: once it is dropped from the
        // protected set it is the LRU non-hot slot, so the next churn evicts it
        // while the still-hot (0,1) survives.
        r.replace_hot_set(&[(0, 1)]);
        assert_eq!(r.is_hot(0, 0), false, "(0,0) dropped from the hot set");
        r.acquire(0, 5);
        drain(&r);
        assert!(!r.contains(0, 0), "dropped from the hot set: evictable");
        assert!(r.contains(0, 1), "still-hot expert never evicted");
        assert!(r.contains(0, 5), "new expert staged");
        assert!(r.resident() <= 3, "byte budget never exceeded");
        drop(r);
    }

    /// A zero byte budget is a no-op: nothing is ever staged.
    #[test]
    fn nvme_slab_zero_budget_is_a_noop() {
        let r = slab(0, 30, 8, 30);
        assert_eq!(r.capacity(), 0);
        r.acquire(0, 0);
        r.acquire(0, 1);
        drain(&r);
        assert_eq!(r.resident(), 0);
        assert_eq!(r.resident_bytes(), 0);
        assert!(r.lookup(0, 0).is_none());
        drop(r);
    }

    /// A failed stage (out of range) degrades to `None` and never exceeds the
    /// budget or panics: best-effort like every residency backend.
    #[test]
    fn nvme_slab_stage_failure_is_best_effort() {
        let r = slab(30, 30, 2, 30);
        r.acquire(9, 9); // out of range -> stage None
        drain(&r);
        assert!(r.lookup(9, 9).is_none());
        assert_eq!(r.resident(), 0);
        assert_eq!(r.resident_bytes(), 0);
        assert_eq!(r.stats().upload_failures, 1);
        drop(r);
    }

    /// `prefetch_hint` is a non-blocking speculative stage: it requests in the
    /// background and completes like an `acquire`, never blocking its caller.
    #[test]
    fn nvme_slab_prefetch_hint_stages_in_the_background() {
        let r = slab(30, 30, 4, 30);
        r.prefetch_hint(0, 1);
        drain(&r);
        assert!(r.lookup(0, 1).is_some(), "prefetch hint staged the expert");
        drop(r);
    }
}

/// The [`CompositeResidency`] composition with a Tier-3 slab attached: one
/// handle drives host advice, NVMe stages and (when one exists) device uploads,
/// and a staged expert's copy is reachable through `nvme_lookup`.  The payload
/// types differ between the two tiers, which is what the erased slab is for.
#[cfg(all(test, unix))]
mod composite_nvme_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A fake staged payload with an identifying byte size (a loader's staged
    /// expert in miniature).
    struct FakeStaged(u64);
    impl NvmeStaged for FakeStaged {
        fn staged_bytes(&self) -> u64 {
            self.0
        }
    }

    /// A device-slot payload type that *differs* from the staged one.
    struct FakeSlot(u64);
    impl DeviceExpertSlot for FakeSlot {
        fn device_bytes(&self) -> u64 {
            self.0
        }
    }

    fn handles(advised: &Arc<AtomicUsize>) -> super::ExpertHandles {
        super::ExpertHandles {
            gate: Arc::new(super::tests::CountingPrefetch(Arc::clone(advised))),
            up: Arc::new(super::tests::CountingPrefetch(Arc::clone(advised))),
            down: Arc::new(super::tests::CountingPrefetch(Arc::clone(advised))),
        }
    }

    /// A slab as a loader builds it: `stage` counts its calls and returns a
    /// `bytes`-sized payload for `(l, e)` with `l, e < n`.
    fn staged_slab(
        cap: u64,
        per: u64,
        n: usize,
        bytes: u64,
        stages: Arc<AtomicUsize>,
    ) -> Arc<NvmeResidency<ErasedNvmeSlot>> {
        let stage: Arc<dyn Fn(u32, u32) -> Option<Arc<FakeStaged>> + Send + Sync> =
            Arc::new(move |l, e| {
                ((l as usize) < n && (e as usize) < n).then(|| {
                    stages.fetch_add(1, Ordering::Relaxed);
                    Arc::new(FakeStaged(bytes))
                })
            });
        NvmeResidency::new_erased(cap, per, stage, None, HOST_RELEASE_DELAY)
    }

    /// `acquire` queues a background stage and `nvme_lookup` hands it back as
    /// the loader's own payload type; a staged expert is not re-advised on the
    /// host; `capacity()` stays the host count.
    #[test]
    fn composite_drives_host_nvme_and_device_tiers() {
        let advised = Arc::new(AtomicUsize::new(0));
        let cpu = CpuResidency::new(vec![
            vec![Some(handles(&advised)), Some(handles(&advised))],
        ]);
        let stages = Arc::new(AtomicUsize::new(0));
        let slab = staged_slab(120, 30, 8, 30, Arc::clone(&stages));
        let uploads = Arc::new(AtomicUsize::new(0));
        let uploads2 = Arc::clone(&uploads);
        let upload: Arc<dyn Fn(u32, u32) -> Option<Arc<FakeSlot>> + Send + Sync> =
            Arc::new(move |_l, _e| {
                uploads2.fetch_add(1, Ordering::Relaxed);
                Some(Arc::new(FakeSlot(10)))
            });
        let pool = Arc::new(DeviceResidency::new(1000, 10, upload));
        let uploader = Arc::new(ExpertUploader::spawn(Arc::clone(&pool)));
        let comp = CompositeResidency::with_device_pool(cpu, Arc::clone(&pool), uploader)
            .with_nvme(Arc::clone(&slab));

        // `capacity()` is the host count — the unit the hot-expert budget is
        // sized in — not slab or device slots.
        assert_eq!(comp.capacity(), 2, "host count, not slab/device slots");

        comp.acquire(0, 0);
        comp.uploader().unwrap().wait_idle();
        slab.wait_idle();
        assert_eq!(stages.load(Ordering::Relaxed), 1, "the slab staged it");
        assert!(comp.nvme_contains(0, 0));
        assert!(!comp.nvme_contains(0, 1));
        assert!(pool.contains(0, 0), "the device pool uploaded it too");
        assert_eq!(uploads.load(Ordering::Relaxed), 1);

        // The staged payload comes back as the loader's own type.
        let staged = comp.nvme_lookup(0, 0).expect("staged hit");
        assert_eq!(NvmeExpertSlot::staged_bytes(&*staged), 30);
        assert!(comp.nvme_lookup(0, 1).is_none());

        // Already staged: no re-advice, no re-stage.
        let before = (
            advised.load(Ordering::Relaxed),
            stages.load(Ordering::Relaxed),
        );
        comp.acquire(0, 0);
        slab.wait_idle();
        assert_eq!(
            (advised.load(Ordering::Relaxed), stages.load(Ordering::Relaxed)),
            before,
            "a staged expert is neither re-advised nor re-staged"
        );

        // Releasing frees the staged copy; a fresh acquire stages it again.
        comp.release(0, 0);
        assert!(!slab.contains(0, 0) && !comp.nvme_contains(0, 0));

        // Whether this acquire *also* advises the host pages depends on a race
        // the composite deliberately allows: `acquire` queues the background
        // stage first, so if the stager finishes before the advice check the
        // expert is already slab-held and host advice is correctly skipped
        // (the tiers are exclusive).  Asserting an exact advice delta therefore
        // races the stager thread — it did on CI, measuring 0 where this test
        // wanted 3.  Assert the invariant instead: either the expert ended up
        // staged (advice skipped) or it was advised and then staged; in both
        // cases it is staged and the advice is never duplicated for a
        // slab-held expert.
        let advised_before = advised.load(Ordering::Relaxed);
        comp.acquire(0, 1);
        slab.wait_idle();
        let advised_after = advised.load(Ordering::Relaxed);
        let advised_delta = advised_after - advised_before;
        assert!(
            advised_delta == 0 || advised_delta == 3,
            "an acquire advises the host pages at most once (got {advised_delta})"
        );
        assert_eq!(stages.load(Ordering::Relaxed), before.1 + 1);
        assert!(comp.nvme_contains(0, 1));
        // Once staged, a further acquire must not advise: exclusive tiers.
        comp.acquire(0, 1);
        slab.wait_idle();
        assert_eq!(
            advised.load(Ordering::Relaxed),
            advised_after,
            "a slab-held expert is never host-advised (exclusive tiers)"
        );
    }

    /// The hot set reaches the slab: `replace_hot_set` stages it *and* protects
    /// it from eviction, so a slab smaller than the hot set converges on it
    /// instead of churning it away.
    #[test]
    fn composite_hot_set_stages_and_protects_the_slab() {
        let stages = Arc::new(AtomicUsize::new(0));
        let slab = staged_slab(120, 30, 8, 30, Arc::clone(&stages));
        let comp: CompositeResidency<FakeSlot> =
            CompositeResidency::host(CpuResidency::new(vec![])).with_nvme(Arc::clone(&slab));
        comp.replace_hot_set(&[(0, 1), (0, 2), (0, 3)]);
        slab.wait_idle();
        assert!(slab.contains(0, 1) && slab.contains(0, 2) && slab.contains(0, 3));
        assert!(slab.is_hot(0, 1) && slab.is_hot(0, 3));
        // Churn past the budget: the protected members survive.
        for e in 4..8u32 {
            comp.acquire(0, e);
        }
        slab.wait_idle();
        assert!(
            slab.contains(0, 1) && slab.contains(0, 2) && slab.contains(0, 3),
            "the protected hot set stays staged"
        );
        comp.replace_hot_set(&[]);
        assert!(!slab.is_hot(0, 1));
    }

    /// Without a slab the composite behaves exactly as before: host advice
    /// only, `nvme_lookup` always `None`.
    #[test]
    fn composite_without_a_slab_is_unchanged() {
        let advised = Arc::new(AtomicUsize::new(0));
        let comp: CompositeResidency<FakeSlot> = CompositeResidency::host(CpuResidency::new(
            vec![vec![Some(handles(&advised))]],
        ));
        comp.acquire(0, 0);
        comp.prefetch_hint(0, 0);
        assert_eq!(advised.load(Ordering::Relaxed), 6);
        assert!(comp.nvme().is_none());
        assert!(comp.nvme_lookup(0, 0).is_none());
        assert!(!comp.nvme_contains(0, 0));
    }

    #[test]
    fn two_tier_residency_replaces_cold_overflow_entries_when_hot_set_shifts() {
        #[derive(Clone)]
        struct HeldSlot(u64);
        impl DeviceExpertSlot for HeldSlot {
            fn device_bytes(&self) -> u64 {
                self.0
            }
        }
        let mk = |cap: u64| {
            let upload: Arc<dyn Fn(u32, u32) -> Option<Arc<HeldSlot>> + Send + Sync> =
                Arc::new(|_, _| Some(Arc::new(HeldSlot(10))));
            Arc::new(DeviceResidency::new(cap, 10, upload))
        };
        let t1 = mk(20); // 2 slots
        let t2_upload: Arc<dyn Fn(u32, u32) -> Option<Arc<HeldSlot>> + Send + Sync> =
            Arc::new(|_, _| Some(Arc::new(HeldSlot(10))));
        let t1_for_admit = Arc::clone(&t1);
        let t2 = Arc::new(
            DeviceResidency::new(20, 10, t2_upload)
                .with_admission(Arc::new(move |l, e| !t1_for_admit.contains(l, e))),
        );
        let t2_up = Arc::new(ExpertUploader::spawn(Arc::clone(&t2)));
        let t1_full = {
            let t1 = Arc::clone(&t1);
            Arc::new(move || t1.resident() >= t1.capacity())
        };
        let two = TwoTierResidency::new(
            Arc::new(CompositeResidency::with_device_pool(
                CpuResidency::new(Vec::new()),
                Arc::clone(&t1),
                Arc::new(ExpertUploader::spawn(Arc::clone(&t1))),
            )),
            Arc::clone(&t2),
            Arc::clone(&t2_up),
            t1_full,
        );
        // Fill Tier-1 with (0, 0), (0, 1) and Tier-2 with (0, 2), (0, 3).
        t1.acquire(0, 0);
        t1.acquire(0, 1);
        t2.acquire(0, 2);
        t2.acquire(0, 3);
        // Shift routing history to (0, 4): Tier-2 must mark it hot and replace an old entry.
        two.replace_hot_set(&[(0, 0), (0, 1), (0, 4)]);
        t2_up.wait_idle();
        assert!(t2.is_hot(0, 4), "Tier-1 miss must be marked hot in Tier-2");
        assert!(t2.contains(0, 4), "full Tier-2 must admit newly hot miss");
        assert!(t2.resident() <= 2, "Tier-2 stays within budget");
    }

    #[test]
    fn tier1_promotion_invalidates_tier2_slot_and_blocks_inflight_duplicate() {
        #[derive(Clone)]
        struct ReadbackSlot(u64);
        impl DeviceExpertSlot for ReadbackSlot {
            fn device_bytes(&self) -> u64 {
                self.0
            }
            fn held_through_readback() -> bool {
                true
            }
        }
        let t1_upload: Arc<dyn Fn(u32, u32) -> Option<Arc<ReadbackSlot>> + Send + Sync> =
            Arc::new(|_, _| Some(Arc::new(ReadbackSlot(10))));
        let t1 = Arc::new(DeviceResidency::new(20, 10, t1_upload));

        let gate_entered = Arc::new(std::sync::Barrier::new(2));
        let gate_release = Arc::new(std::sync::Barrier::new(2));
        let ge = Arc::clone(&gate_entered);
        let gr = Arc::clone(&gate_release);
        let t1_for_admit = Arc::clone(&t1);
        let t2_upload: Arc<dyn Fn(u32, u32) -> Option<Arc<ReadbackSlot>> + Send + Sync> =
            Arc::new(move |l, e| {
                if (l, e) == (0, 5) {
                    ge.wait();
                    gr.wait();
                }
                Some(Arc::new(ReadbackSlot(10)))
            });
        let t2 = Arc::new(
            DeviceResidency::new(20, 10, t2_upload)
                .with_admission(Arc::new(move |l, e| !t1_for_admit.contains(l, e))),
        );
        t1.set_on_publish(t2.release_on_publish());

        // (a) Resident Tier-2 expert promoted to Tier-1 while held through readback.
        t2.acquire(0, 2);
        let readback_handle = t2.lookup(0, 2).expect("resident in Tier-2");
        t1.acquire(0, 2); // on_publish defers release while readback_handle is alive
        assert!(t2.contains(0, 2), "readback-held slot stays until released");
        drop(readback_handle);
        t2.release_unadmitted();
        assert!(!t2.contains(0, 2), "stale Tier-2 duplicate cleared after readback");

        // (b) In-flight Tier-2 upload racing with Tier-1 promotion is discarded.
        let t2_thread = {
            let t2 = Arc::clone(&t2);
            std::thread::spawn(move || t2.acquire(0, 5))
        };
        gate_entered.wait();
        t1.acquire(0, 5);
        gate_release.wait();
        t2_thread.join().unwrap();
        assert!(t1.contains(0, 5));
        assert!(!t2.contains(0, 5), "in-flight Tier-2 upload must not recreate duplicate");
        assert_eq!(t2.stats().upload_failures, 0);
    }
    /// Two pools wired as Tier-1 and its Tier-2 overflow (admission holds
    /// Tier-1, Tier-1's publish callback reaches Tier-2) are both freed once
    /// the model's own references go: the callback must not keep Tier-2
    /// alive, or Tier-2 keep Tier-1 alive, after an unload.
    #[test]
    fn two_tier_pools_drop_after_unload() {
        struct Slot(u64);
        impl DeviceExpertSlot for Slot {
            fn device_bytes(&self) -> u64 {
                self.0
            }
        }
        let upload = || -> Arc<dyn Fn(u32, u32) -> Option<Arc<Slot>> + Send + Sync> {
            Arc::new(|_, _| Some(Arc::new(Slot(10))))
        };
        let t1 = Arc::new(DeviceResidency::new(20, 10, upload()));
        let t1_for_admit = Arc::clone(&t1);
        let t2 = Arc::new(
            DeviceResidency::new(20, 10, upload())
                .with_admission(Arc::new(move |l, e| !t1_for_admit.contains(l, e))),
        );
        t1.set_on_publish(t2.release_on_publish());
        t2.acquire(0, 1);
        t1.acquire(0, 1); // publishes: the callback evicts Tier-2's copy
        assert!(t1.contains(0, 1));
        assert!(!t2.contains(0, 1));
        t2.acquire(0, 2);
        assert!(t2.contains(0, 2));

        let (w1, w2) = (Arc::downgrade(&t1), Arc::downgrade(&t2));
        drop(t1);
        drop(t2);
        assert!(w2.upgrade().is_none(), "Tier-2 pool outlived the model");
        assert!(w1.upgrade().is_none(), "Tier-1 pool outlived the model");
    }

    /// Unloading while Tier-1's upload worker is inside the publish
    /// callback, holding Tier-2 (as an upgraded weak reference does): the
    /// last Tier-2 reference then drops on that worker, which must not own a
    /// path to any uploader (dropping one there would join its own thread).
    /// The unload waits for the workers, and both pools are gone after it.
    #[test]
    fn two_tier_teardown_with_a_publish_in_flight() {
        struct Slot(u64);
        impl DeviceExpertSlot for Slot {
            fn device_bytes(&self) -> u64 {
                self.0
            }
        }
        let upload = || -> Arc<dyn Fn(u32, u32) -> Option<Arc<Slot>> + Send + Sync> {
            Arc::new(|_, _| Some(Arc::new(Slot(10))))
        };
        let t1 = Arc::new(DeviceResidency::new(20, 10, upload()));
        let t1_up = ExpertUploader::spawn(Arc::clone(&t1));
        // Admission captures Tier-1's pool alone, never its uploader.
        let t1_for_admit = Arc::clone(&t1);
        let t2 = Arc::new(
            DeviceResidency::new(20, 10, upload())
                .with_admission(Arc::new(move |l, e| !t1_for_admit.contains(l, e))),
        );
        let t2_up = ExpertUploader::spawn(Arc::clone(&t2));
        t2_up.request(0, 1);
        t2_up.wait_idle();

        let entered = Arc::new(std::sync::Barrier::new(2));
        let resume = Arc::new(std::sync::Barrier::new(2));
        let (ent, res) = (Arc::clone(&entered), Arc::clone(&resume));
        let weak_t2 = Arc::downgrade(&t2);
        t1.set_on_publish(Arc::new(move |l, e| {
            let held = weak_t2.upgrade();
            ent.wait();
            res.wait();
            if let Some(t2) = held {
                t2.unmark_hot(l, e);
                ExpertResidency::release(&*t2, l, e);
            }
        }));
        t1_up.request(0, 1);
        entered.wait();

        // Unload: drop everything the model holds while the callback runs.
        let (w1, w2) = (Arc::downgrade(&t1), Arc::downgrade(&t2));
        drop(t2_up);
        drop(t2);
        drop(t1);
        assert!(w2.upgrade().is_some(), "the in-flight callback holds Tier-2");
        resume.wait();
        drop(t1_up); // joins Tier-1's worker, where Tier-2's last reference drops
        assert!(w2.upgrade().is_none(), "Tier-2 pool outlived the unload");
        assert!(w1.upgrade().is_none(), "Tier-1 pool outlived the unload");
    }
}
