//! Parallel, large-request reads of routed-expert weights that are not in
//! RAM.
//!
//! A MoE model bigger than RAM runs its routed experts straight out of the
//! model mapping.  When an expert's pages are not resident, the matmul that
//! touches them stalls on page faults: one small synchronous read per fault
//! (4 KiB plus whatever readahead the kernel attaches), issued by the one
//! compute thread, so the drive sees a queue depth of about one.  On kleya
//! that showed up as ~17-19k major faults/s with under one of 32 cores busy
//! and DeepSeek V4 decode at ~0.4 tok/s.  `MADV_WILLNEED` is only a hint;
//! on some file systems (ZFS among them) it does little for a mapping.
//!
//! This module replaces that with real reads: the byte ranges an expert
//! occupies are split into large chunks (1 MiB by default), the chunks whose
//! pages are already resident are skipped (`mincore`), and the rest are read
//! with `pread(2)` by a small pool of worker threads, so many large requests
//! are in flight at once.  The bytes land in the page cache; the read data
//! itself is discarded (each worker reuses one scratch buffer).  For a
//! demand read the worker then maps the freshly cached pages into the process
//! (`MADV_POPULATE_READ`, best effort) so the compute thread does not take
//! even minor faults on them.
//!
//! The matmuls still read the same mapping, so the arithmetic, and the
//! output, is bit-for-bit what the faulting path computes: only the
//! transport changes.
//!
//! Two priorities share the workers:
//! * **Demand** reads ([`ExpertReader::read`]): the experts the current step
//!   is about to run.  The caller gets a [`ReadBatch`] and waits on each
//!   range just before the matmul that needs it, so the first expert's gate
//!   runs while later ranges are still being read.
//! * **Speculative** reads ([`ExpertReader::prefetch`]): fire-and-forget
//!   fetches for experts a predictor expects soon.  Workers take them only
//!   when no demand chunk is queued, so a prediction never delays a real
//!   miss, and the speculative queue is bounded (excess is dropped).  A
//!   speculative chunk is checked for residency again just before it is read
//!   and is not mapped into the process afterwards, so a stale prediction
//!   costs at most a `mincore`.  A predictor that re-plans every step can
//!   drop its last round with [`ExpertReader::clear_speculative`].
//!
//! Knobs (read once):
//! * `JOSHUA_EXPERT_READ` — `pread` (default on Linux) or `madvise`/`off`/`0`
//!   to fall back to the `MADV_WILLNEED` hints.
//! * `JOSHUA_EXPERT_READ_THREADS` — worker count (default 16; these threads
//!   wait on I/O, not the CPU).
//! * `JOSHUA_EXPERT_READ_CHUNK_KIB` — request size (default 1024).
//! * `JOSHUA_EXPERT_READ_POPULATE` — `0` skips `MADV_POPULATE_READ`.

use std::collections::VecDeque;
use std::fs::File;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::mmap_tensor::MappedRange;

/// Default bytes per `pread(2)` request.
const DEFAULT_CHUNK: usize = 1 << 20;
/// Default worker threads.
const DEFAULT_THREADS: usize = 16;
/// Most speculative chunks queued at once; further prefetches are dropped.
const SPECULATIVE_QUEUE_CAP: usize = 1024;

/// Where one expert's weights live in the model file: the open file and the
/// gate, up and down byte ranges inside its mapping (the mapping covers the
/// file from offset 0, so a mapping offset is a file offset).
#[derive(Clone)]
pub struct ExpertSource {
    /// The model file.
    pub file: Arc<File>,
    /// Gate, up and down ranges, in that order.
    pub ranges: [MappedRange; 3],
}

impl ExpertSource {
    /// `None` unless `mincore` tells the truth about `file`
    /// ([`residency_reliable`]): without that the reader would see every
    /// page as resident and skip every read, so the caller keeps the
    /// `MADV_WILLNEED` hints instead.
    pub fn new(file: &Arc<File>, ranges: [MappedRange; 3]) -> Option<Self> {
        residency_reliable(file).then(|| Self {
            file: Arc::clone(file),
            ranges,
        })
    }
}

/// Whether `mincore` reports real page-cache residency for a mapping of
/// `file`.  Since Linux 5.0 it does so only for a file the caller owns or
/// may write (or with `CAP_SYS_ADMIN`); for any other file it reports every
/// page resident.  Checked once per file (the answer is cached by inode);
/// conservative: a group-writable file, or a capability without root, reads
/// as unreliable, which only means the hints stay.
pub fn residency_reliable(file: &File) -> bool {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::MetadataExt;
        static SEEN: OnceLock<Mutex<std::collections::HashMap<(u64, u64), bool>>> =
            OnceLock::new();
        let Ok(meta) = file.metadata() else {
            return false;
        };
        let key = (meta.dev(), meta.ino());
        let seen = SEEN.get_or_init(Default::default);
        let mut seen = seen.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(&known) = seen.get(&key) {
            return known;
        }
        // SAFETY: geteuid has no preconditions.
        let euid = unsafe { libc::geteuid() };
        let other_write = meta.mode() & 0o002 != 0;
        let ok = euid == 0 || meta.uid() == euid || other_write;
        if !ok {
            tracing::warn!(
                "expert reader: the model file belongs to uid {} and this process (uid {euid}) \
                 cannot write it, so the kernel hides its page-cache residency; parallel expert \
                 reads are off for it and the MADV_WILLNEED hints stay (own the file to enable them)",
                meta.uid()
            );
        }
        seen.insert(key, ok);
        ok
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = file;
        false
    }
}

impl std::fmt::Debug for ExpertSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpertSource").field("ranges", &self.ranges).finish()
    }
}

/// Whether the parallel reader is on (`JOSHUA_EXPERT_READ`, read once).
/// Linux only: elsewhere the `mincore` residency check this relies on is
/// not implemented, so the hints stay.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !cfg!(target_os = "linux") {
            return false;
        }
        !matches!(
            std::env::var("JOSHUA_EXPERT_READ").as_deref(),
            Ok("madvise") | Ok("off") | Ok("0") | Ok("false") | Ok("no")
        )
    })
}

/// The process-wide reader, created on first use.  `None` when
/// [`enabled`] is false.
pub fn global() -> Option<&'static ExpertReader> {
    static READER: OnceLock<Option<ExpertReader>> = OnceLock::new();
    READER
        .get_or_init(|| enabled().then(|| ExpertReader::new(ReaderConfig::from_env())))
        .as_ref()
}

/// Worker count, request size and whether to populate the mapping.
#[derive(Clone, Copy, Debug)]
pub struct ReaderConfig {
    /// Worker threads.
    pub threads: usize,
    /// Bytes per `pread(2)`.
    pub chunk: usize,
    /// Map the read pages into the process afterwards.
    pub populate: bool,
}

impl Default for ReaderConfig {
    fn default() -> Self {
        Self {
            threads: DEFAULT_THREADS,
            chunk: DEFAULT_CHUNK,
            populate: true,
        }
    }
}

impl ReaderConfig {
    fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Some(n) = env_usize("JOSHUA_EXPERT_READ_THREADS") {
            cfg.threads = n.clamp(1, 64);
        }
        if let Some(kib) = env_usize("JOSHUA_EXPERT_READ_CHUNK_KIB") {
            cfg.chunk = (kib.clamp(4, 8 * 1024)) * 1024;
        }
        if matches!(
            std::env::var("JOSHUA_EXPERT_READ_POPULATE").as_deref(),
            Ok("0") | Ok("off") | Ok("false") | Ok("no")
        ) {
            cfg.populate = false;
        }
        cfg
    }
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.trim().parse().ok()
}

/// One `pread(2)` request.
struct Chunk {
    file: Arc<File>,
    /// The range it belongs to (keeps the mapping alive for the populate).
    range: MappedRange,
    /// File offset and length of this request.
    offset: usize,
    len: usize,
    /// The batch and range index to count down; `None` for a speculative read.
    done: Option<(Arc<BatchState>, usize)>,
}

#[derive(Default)]
struct Queues {
    demand: VecDeque<Chunk>,
    bulk: VecDeque<Chunk>,
    speculative: VecDeque<Chunk>,
    /// Bulk and speculative chunks being read right now.
    background_active: usize,
    shutdown: bool,
}

/// Which queue a batch goes to.
#[derive(Clone, Copy)]
enum Priority {
    Demand,
    Bulk,
}

struct Shared {
    queues: Mutex<Queues>,
    work: Condvar,
    stats: Stats,
    populate: bool,
    /// Most workers on bulk or speculative chunks at once: the rest stay
    /// free for demand reads, which would otherwise wait for a busy
    /// worker's read to finish (priority only orders the queues).
    background_cap: usize,
}

/// Workers kept free of bulk and speculative work for demand reads: a
/// quarter of the pool, at least one.  A one-thread pool keeps none (and
/// the layer read-ahead then keeps its own thread; see
/// [`ExpertReader::threads`]).
fn background_cap(threads: usize) -> usize {
    if threads <= 1 {
        threads
    } else {
        threads - (threads / 4).max(1)
    }
}

/// Counters, cumulative since the reader started.
#[derive(Default)]
struct Stats {
    bulk_bytes: AtomicU64,
    demand_bytes: AtomicU64,
    demand_chunks: AtomicU64,
    skipped_bytes: AtomicU64,
    speculative_bytes: AtomicU64,
    speculative_dropped: AtomicU64,
    errors: AtomicU64,
}

/// A snapshot of the reader's counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReaderStats {
    /// Bytes read for bulk (whole-layer, prefill read-ahead) batches.
    pub bulk_bytes: u64,
    /// Bytes read for demand batches.
    pub demand_bytes: u64,
    /// `pread(2)` requests issued for demand batches.
    pub demand_chunks: u64,
    /// Bytes a batch or prefetch skipped because their pages were resident.
    pub skipped_bytes: u64,
    /// Bytes read speculatively.
    pub speculative_bytes: u64,
    /// Speculative chunks dropped on a full queue.
    pub speculative_dropped: u64,
    /// Failed or short reads (the range is then left to page faults).
    pub errors: u64,
}

impl ReaderStats {
    /// One log-friendly line.
    pub fn describe(&self) -> String {
        let gib = |b: u64| b as f64 / 2f64.powi(30);
        format!(
            "read {:.2} GiB for decode misses ({} requests), {:.2} GiB layer read-ahead, \
             {:.2} GiB speculative ({} chunks dropped); {:.2} GiB found resident and skipped; \
             {} failed reads",
            gib(self.demand_bytes),
            self.demand_chunks,
            gib(self.bulk_bytes),
            gib(self.speculative_bytes),
            self.speculative_dropped,
            gib(self.skipped_bytes),
            self.errors,
        )
    }
}

/// A pool of reader threads.  See the module docs.
pub struct ExpertReader {
    shared: Arc<Shared>,
    chunk: usize,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl ExpertReader {
    /// Start `cfg.threads` workers.
    pub fn new(cfg: ReaderConfig) -> Self {
        let shared = Arc::new(Shared {
            queues: Mutex::new(Queues::default()),
            work: Condvar::new(),
            stats: Stats::default(),
            populate: cfg.populate,
            background_cap: background_cap(cfg.threads.max(1)),
        });
        let chunk = cfg.chunk.max(page_size());
        let workers = (0..cfg.threads.max(1))
            .filter_map(|i| {
                let shared = Arc::clone(&shared);
                std::thread::Builder::new()
                    .name(format!("expert-read-{i}"))
                    .spawn(move || worker(shared, chunk))
                    .ok()
            })
            .collect::<Vec<_>>();
        tracing::debug!(
            "expert reader: {} threads, {} KiB requests, populate {}",
            workers.len(),
            chunk / 1024,
            cfg.populate
        );
        Self {
            shared,
            chunk,
            workers,
        }
    }

    /// Read every non-resident part of `ranges` (all in `file`) with demand
    /// priority.  Returns at once; wait on a range with [`ReadBatch::wait`]
    /// before touching its bytes.  Chunks are queued in `ranges` order, so
    /// list the ranges in the order they will be used.
    pub fn read(&self, file: &Arc<File>, ranges: &[MappedRange]) -> ReadBatch {
        self.submit(file, ranges, Priority::Demand)
    }

    /// Like [`ExpertReader::read`], for large read-ahead (a prefill's next
    /// layers): queued behind every demand chunk and ahead of speculative
    /// ones, so a session's whole-layer stream never delays another
    /// session's decode misses.  [`ReadBatch::cancel`] drops what is left
    /// when the compute thread no longer needs it.
    pub fn read_bulk(&self, file: &Arc<File>, ranges: &[MappedRange]) -> ReadBatch {
        self.submit(file, ranges, Priority::Bulk)
    }

    fn submit(&self, file: &Arc<File>, ranges: &[MappedRange], priority: Priority) -> ReadBatch {
        let state = Arc::new(BatchState {
            remaining: ranges.iter().map(|_| AtomicUsize::new(0)).collect(),
            lock: Mutex::new(()),
            cv: Condvar::new(),
            cancelled: AtomicBool::new(false),
            bulk: matches!(priority, Priority::Bulk),
        });
        if self.workers.is_empty() {
            return ReadBatch { state };
        }
        let probe = residency_reliable(file);
        let mut chunks = Vec::new();
        for (i, range) in ranges.iter().enumerate() {
            let spans = self.spans(range, probe);
            state.remaining[i].store(spans.len(), Ordering::Release);
            for (offset, len) in spans {
                chunks.push(Chunk {
                    file: Arc::clone(file),
                    range: range.clone(),
                    offset,
                    len,
                    done: Some((Arc::clone(&state), i)),
                });
            }
        }
        if !chunks.is_empty() {
            let n = chunks.len();
            let mut q = self.shared.queues.lock().unwrap_or_else(|p| p.into_inner());
            match priority {
                Priority::Demand => q.demand.extend(chunks),
                Priority::Bulk => q.bulk.extend(chunks),
            }
            drop(q);
            if n == 1 {
                self.shared.work.notify_one();
            } else {
                self.shared.work.notify_all();
            }
        }
        ReadBatch { state }
    }

    /// Queue speculative reads of the non-resident parts of `ranges`.  Never
    /// blocks; chunks past the speculative queue's cap are dropped.
    pub fn prefetch(&self, file: &Arc<File>, ranges: &[MappedRange]) {
        if self.workers.is_empty() {
            return;
        }
        let probe = residency_reliable(file);
        let mut chunks = Vec::new();
        for range in ranges {
            for (offset, len) in self.spans(range, probe) {
                chunks.push(Chunk {
                    file: Arc::clone(file),
                    range: range.clone(),
                    offset,
                    len,
                    done: None,
                });
            }
        }
        if chunks.is_empty() {
            return;
        }
        let mut q = self.shared.queues.lock().unwrap_or_else(|p| p.into_inner());
        let room = SPECULATIVE_QUEUE_CAP.saturating_sub(q.speculative.len());
        let dropped = chunks.len().saturating_sub(room);
        q.speculative.extend(chunks.into_iter().take(room));
        drop(q);
        if dropped > 0 {
            self.shared
                .stats
                .speculative_dropped
                .fetch_add(dropped as u64, Ordering::Relaxed);
        }
        self.shared.work.notify_all();
    }

    /// Drop every speculative chunk still queued (demand reads are kept).
    /// For a predictor whose new round supersedes the last one.
    pub fn clear_speculative(&self) {
        let mut q = self.shared.queues.lock().unwrap_or_else(|p| p.into_inner());
        q.speculative.clear();
    }

    /// Worker threads running.
    pub fn threads(&self) -> usize {
        self.workers.len()
    }

    /// The counters so far.
    pub fn stats(&self) -> ReaderStats {
        let s = &self.shared.stats;
        ReaderStats {
            bulk_bytes: s.bulk_bytes.load(Ordering::Relaxed),
            demand_bytes: s.demand_bytes.load(Ordering::Relaxed),
            demand_chunks: s.demand_chunks.load(Ordering::Relaxed),
            skipped_bytes: s.skipped_bytes.load(Ordering::Relaxed),
            speculative_bytes: s.speculative_bytes.load(Ordering::Relaxed),
            speculative_dropped: s.speculative_dropped.load(Ordering::Relaxed),
            errors: s.errors.load(Ordering::Relaxed),
        }
    }

    /// The non-resident parts of `range` as `(file offset, len)` requests of
    /// at most `self.chunk` bytes, page-aligned except at the range's ends.
    /// The whole range when residency cannot be probed, or when `probe` is
    /// false (the kernel would report every page resident; see
    /// [`residency_reliable`]).
    fn spans(&self, range: &MappedRange, probe: bool) -> Vec<(usize, usize)> {
        let (spans, skipped) = nonresident_spans(range, self.chunk, probe);
        if skipped > 0 {
            self.shared
                .stats
                .skipped_bytes
                .fetch_add(skipped as u64, Ordering::Relaxed);
        }
        spans
    }
}

impl Drop for ExpertReader {
    fn drop(&mut self) {
        {
            let mut q = self.shared.queues.lock().unwrap_or_else(|p| p.into_inner());
            q.shutdown = true;
            // Pending demand chunks still count down so no waiter hangs.
            let q = &mut *q;
            let pending: Vec<Chunk> = q.demand.drain(..).chain(q.bulk.drain(..)).collect();
            for chunk in pending {
                if let Some((state, i)) = chunk.done {
                    state.finish(i);
                }
            }
            q.speculative.clear();
        }
        self.shared.work.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// Completion counts of one demand batch, one per range.
struct BatchState {
    remaining: Vec<AtomicUsize>,
    lock: Mutex<()>,
    cv: Condvar,
    /// Set by [`ReadBatch::cancel`]: workers count the rest down unread.
    cancelled: AtomicBool,
    /// Queued as bulk (for the byte counters).
    bulk: bool,
}

impl BatchState {
    fn finish(&self, i: usize) {
        if self.remaining[i].fetch_sub(1, Ordering::AcqRel) == 1 {
            // Take the lock so a waiter between its check and its wait
            // cannot miss the notification.
            let _g = self.lock.lock().unwrap_or_else(|p| p.into_inner());
            self.cv.notify_all();
        }
    }
}

/// A demand read in flight.  Dropping it does not cancel the reads (their
/// pages are still worth having); it only stops waiting.
pub struct ReadBatch {
    state: Arc<BatchState>,
}

impl ReadBatch {
    /// Block until every request of range `i` (its index in the slice given
    /// to [`ExpertReader::read`]) has completed or failed.  A failed read
    /// leaves the bytes to ordinary page faults, so the caller may always go
    /// on to read the mapping afterwards.
    pub fn wait(&self, i: usize) {
        let Some(rem) = self.state.remaining.get(i) else {
            return;
        };
        if rem.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut g = self.state.lock.lock().unwrap_or_else(|p| p.into_inner());
        while rem.load(Ordering::Acquire) != 0 {
            g = self.state.cv.wait(g).unwrap_or_else(|p| p.into_inner());
        }
    }

    /// Wait for every range.
    pub fn wait_all(&self) {
        for i in 0..self.state.remaining.len() {
            self.wait(i);
        }
    }

    /// Stop reading: chunks not yet started are counted down unread (a
    /// waiter returns once the chunks in flight finish).
    pub fn cancel(&self) {
        self.state.cancelled.store(true, Ordering::Release);
    }

    /// Whether every range has finished (or was cancelled), without
    /// blocking.
    pub fn is_all_done(&self) -> bool {
        self.state
            .remaining
            .iter()
            .all(|r| r.load(Ordering::Acquire) == 0)
    }

    /// Whether range `i` has finished, without blocking.
    pub fn is_done(&self, i: usize) -> bool {
        self.state
            .remaining
            .get(i)
            .is_none_or(|r| r.load(Ordering::Acquire) == 0)
    }
}

fn worker(shared: Arc<Shared>, chunk: usize) {
    let mut buf = vec![0u8; chunk];
    loop {
        let job = {
            let mut q = shared.queues.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                if q.shutdown {
                    return;
                }
                if let Some(c) = q.demand.pop_front() {
                    break c;
                }
                if q.background_active < shared.background_cap {
                    if let Some(c) = q.bulk.pop_front().or_else(|| q.speculative.pop_front()) {
                        q.background_active += 1;
                        break c;
                    }
                }
                q = shared.work.wait(q).unwrap_or_else(|p| p.into_inner());
            }
        };
        let background = job.done.as_ref().is_none_or(|(state, _)| state.bulk);
        run_job(&shared, &job, &mut buf);
        if background {
            let mut q = shared.queues.lock().unwrap_or_else(|p| p.into_inner());
            q.background_active -= 1;
            let more = !q.bulk.is_empty() || !q.speculative.is_empty();
            drop(q);
            if more {
                shared.work.notify_one();
            }
        }
    }
}

/// Read one chunk and count it (see [`worker`]).
fn run_job(shared: &Shared, job: &Chunk, buf: &mut [u8]) {
    if job.done.is_none() {
        // A speculative chunk may have waited a while: skip it if its
        // pages arrived meanwhile (a demand read of the same expert, or
        // the faults of a step that got there first).  Not mapped into
        // the process either, so a prediction never re-pins pages the
        // device pool has just released.
        let span = job.range.sub(job.offset, job.len);
        if span.resident_pages().is_some_and(|(r, t)| r == t) {
            shared
                .stats
                .skipped_bytes
                .fetch_add(job.len as u64, Ordering::Relaxed);
            return;
        }
        if !read_chunk(job, buf) {
            shared.stats.errors.fetch_add(1, Ordering::Relaxed);
        }
        shared
            .stats
            .speculative_bytes
            .fetch_add(job.len as u64, Ordering::Relaxed);
        return;
    }
    if let Some((state, i)) = &job.done {
        if state.cancelled.load(Ordering::Acquire) {
            state.finish(*i);
            return;
        }
    }
    let ok = read_chunk(job, buf);
    if ok && shared.populate {
        job.range.populate(job.offset, job.len);
    }
    let s = &shared.stats;
    if !ok {
        s.errors.fetch_add(1, Ordering::Relaxed);
    }
    if let Some((state, i)) = &job.done {
        if state.bulk {
            s.bulk_bytes.fetch_add(job.len as u64, Ordering::Relaxed);
        } else {
            s.demand_bytes.fetch_add(job.len as u64, Ordering::Relaxed);
            s.demand_chunks.fetch_add(1, Ordering::Relaxed);
        }
        state.finish(*i);
    }
}

/// `pread(2)` the whole chunk into the scratch buffer (discarded).  `false`
/// on an error or a short file.
#[cfg(unix)]
fn read_chunk(job: &Chunk, buf: &mut [u8]) -> bool {
    crate::mmap_tensor::pread_discard(&job.file, job.offset, job.len, buf)
}

#[cfg(not(unix))]
fn read_chunk(_job: &Chunk, _buf: &mut [u8]) -> bool {
    false
}

fn page_size() -> usize {
    crate::mmap_tensor::system_page_size()
}

/// Split `range` into requests of at most `chunk` bytes covering its
/// non-resident pages, plus the number of bytes skipped as resident.
/// Requests are clamped to the range itself, so they never read a
/// neighbouring tensor's bytes.
fn nonresident_spans(
    range: &MappedRange,
    chunk: usize,
    probe: bool,
) -> (Vec<(usize, usize)>, usize) {
    if range.len == 0 {
        return (Vec::new(), 0);
    }
    spans_from_map(
        range.offset,
        range.len,
        if probe { range.residency_map() } else { None },
        page_size(),
        chunk,
    )
}

/// [`nonresident_spans`] over an explicit residency map (one flag per page
/// covering `[start, start + len)`, the first page rounded down).
fn spans_from_map(
    start: usize,
    len: usize,
    map: Option<Vec<bool>>,
    page: usize,
    chunk: usize,
) -> (Vec<(usize, usize)>, usize) {
    let end = start + len;
    let chunk = chunk.max(page) / page * page;
    // Runs of non-resident covering pages, as byte offsets clamped to the
    // range.  Without a residency map, the whole range is one run.
    let runs: Vec<(usize, usize)> = match map {
        Some(map) => {
            let first = start / page * page;
            let mut runs = Vec::new();
            let mut run_start: Option<usize> = None;
            for (i, resident) in map.iter().enumerate() {
                let p0 = first + i * page;
                match (resident, run_start) {
                    (false, None) => run_start = Some(p0.max(start)),
                    (true, Some(s)) => {
                        runs.push((s, p0.min(end)));
                        run_start = None;
                    }
                    _ => {}
                }
            }
            if let Some(s) = run_start {
                runs.push((s, end));
            }
            runs
        }
        None => vec![(start, end)],
    };
    let mut spans = Vec::new();
    let mut covered = 0usize;
    for (s, e) in runs {
        if e <= s {
            continue;
        }
        covered += e - s;
        let mut off = s;
        while off < e {
            // Break at chunk-aligned file offsets so neighbouring requests
            // line up with the file system's records.
            let next = ((off / chunk) + 1) * chunk;
            let stop = next.min(e);
            spans.push((off, stop - off));
            off = stop;
        }
    }
    (spans, len.saturating_sub(covered))
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::io::Write;

    fn temp_file(len: usize) -> (std::path::PathBuf, Arc<File>, Arc<memmap2::Mmap>) {
        let dir = std::env::temp_dir();
        let path = dir.join(format!(
            "joshua-expert-read-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut f = File::create(&path).unwrap();
        let data: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
        f.write_all(&data).unwrap();
        f.sync_all().unwrap();
        let file = Arc::new(File::open(&path).unwrap());
        // SAFETY: the test owns the file and never modifies it while mapped.
        let mmap = Arc::new(unsafe { memmap2::Mmap::map(file.as_ref()).unwrap() });
        (path, file, mmap)
    }

    #[test]
    fn spans_cover_range_and_respect_chunk() {
        let page: usize = 4096;
        let (start, len): (usize, usize) = (1000, (2 << 20) + 123);
        let pages = (start + len).div_ceil(page) - start / page;
        let (spans, skipped) = spans_from_map(start, len, Some(vec![false; pages]), page, 256 * 1024);
        assert_eq!(skipped, 0);
        assert_eq!(spans.first().unwrap().0, start);
        let last = spans.last().unwrap();
        assert_eq!(last.0 + last.1, start + len);
        let total: usize = spans.iter().map(|s| s.1).sum();
        assert_eq!(total, len);
        for w in spans.windows(2) {
            assert_eq!(w[0].0 + w[0].1, w[1].0, "spans not contiguous: {w:?}");
        }
        for (off, l) in &spans {
            assert!(*l <= 256 * 1024);
            if *off != start {
                assert_eq!(off % (256 * 1024), 0, "interior break off a chunk boundary");
            }
        }
        // No map: the whole range, same split.
        let (all, _) = spans_from_map(start, len, None, page, 256 * 1024);
        assert_eq!(all, spans);
    }

    #[test]
    fn resident_pages_split_the_runs() {
        let page = 4096;
        // Pages 0-1 missing, 2-3 resident, 4 missing; range covers 5 pages.
        let map = vec![false, false, true, true, false];
        let (spans, skipped) = spans_from_map(100, 5 * page - 200, Some(map), page, 1 << 20);
        assert_eq!(spans, vec![(100, 2 * page - 100), (4 * page, page - 100)]);
        assert_eq!(skipped, 2 * page);
    }

    #[test]
    fn own_file_has_reliable_residency() {
        let (path, file, _mmap) = temp_file(4096);
        assert!(residency_reliable(&file));
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn resident_range_is_skipped() {
        let (path, _file, mmap) = temp_file(1 << 20);
        let r = MappedRange::for_test(&mmap, 0, 1 << 20);
        // Touch every page so it is resident.
        let sum: u64 = mmap.iter().step_by(page_size()).map(|b| *b as u64).sum();
        std::hint::black_box(sum);
        let (spans, skipped) = nonresident_spans(&r, 1 << 20, true);
        assert!(spans.is_empty(), "resident pages were scheduled: {spans:?}");
        assert_eq!(skipped, 1 << 20);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn batch_reads_and_completes_every_range() {
        let (path, file, mmap) = temp_file(4 << 20);
        let ranges: Vec<MappedRange> = (0..4)
            .map(|i| MappedRange::for_test(&mmap, i << 20, 1 << 20))
            .collect();
        for r in &ranges {
            r.evict_for_test(&file);
        }
        let reader = ExpertReader::new(ReaderConfig {
            threads: 3,
            chunk: 128 * 1024,
            populate: true,
        });
        let batch = reader.read(&file, &ranges);
        for i in (0..ranges.len()).rev() {
            batch.wait(i);
            assert!(batch.is_done(i));
        }
        batch.wait_all();
        let st = reader.stats();
        assert_eq!(st.errors, 0);
        assert!(st.demand_bytes + st.skipped_bytes >= 4 << 20);
        // The bytes the mapping shows are the file's.
        for (i, b) in mmap.iter().enumerate().step_by(4093) {
            assert_eq!(*b, (i % 251) as u8);
        }
        // A second read of now-resident ranges schedules nothing.
        let before = reader.stats().demand_chunks;
        let again = reader.read(&file, &ranges);
        again.wait_all();
        assert_eq!(reader.stats().demand_chunks, before);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn speculative_reads_drain_and_drop_counts() {
        let (path, file, mmap) = temp_file(2 << 20);
        let r = MappedRange::for_test(&mmap, 0, 2 << 20);
        r.evict_for_test(&file);
        let reader = ExpertReader::new(ReaderConfig {
            threads: 2,
            chunk: 64 * 1024,
            populate: false,
        });
        reader.prefetch(&file, std::slice::from_ref(&r));
        // A demand batch behind it still completes.
        let batch = reader.read(&file, std::slice::from_ref(&r));
        batch.wait_all();
        drop(reader); // joins the workers
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn bulk_batches_complete_and_cancel_without_hanging() {
        let (path, file, mmap) = temp_file(4 << 20);
        let r = MappedRange::for_test(&mmap, 0, 4 << 20);
        r.evict_for_test(&file);
        let reader = ExpertReader::new(ReaderConfig {
            threads: 2,
            chunk: 64 * 1024,
            populate: false,
        });
        let cancelled = reader.read_bulk(&file, std::slice::from_ref(&r));
        cancelled.cancel();
        cancelled.wait_all();
        assert!(cancelled.is_all_done());
        let done = reader.read_bulk(&file, std::slice::from_ref(&r));
        done.wait_all();
        assert!(done.is_all_done());
        assert_eq!(reader.stats().demand_chunks, 0, "bulk reads counted as demand");
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn background_work_leaves_workers_for_demand() {
        assert_eq!(background_cap(1), 1);
        assert_eq!(background_cap(2), 1);
        assert_eq!(background_cap(4), 3);
        assert_eq!(background_cap(16), 12);
        // Demand behind a long bulk batch still completes, and so does the
        // bulk batch.
        let (path, file, mmap) = temp_file(16 << 20);
        let r = MappedRange::for_test(&mmap, 0, 16 << 20);
        r.evict_for_test(&file);
        let reader = ExpertReader::new(ReaderConfig {
            threads: 2,
            chunk: 64 * 1024,
            populate: false,
        });
        let bulk = reader.read_bulk(&file, std::slice::from_ref(&r));
        let small = MappedRange::for_test(&mmap, 0, 64 * 1024);
        let demand = reader.read(&file, std::slice::from_ref(&small));
        demand.wait_all();
        bulk.wait_all();
        assert!(bulk.is_all_done() && demand.is_all_done());
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn empty_and_out_of_order_waits_do_not_hang() {
        let (path, file, mmap) = temp_file(1 << 20);
        let reader = ExpertReader::new(ReaderConfig::default());
        let batch = reader.read(&file, &[]);
        batch.wait(0);
        batch.wait_all();
        let r = MappedRange::for_test(&mmap, 4096, 0);
        let batch = reader.read(&file, &[r]);
        batch.wait_all();
        std::fs::remove_file(path).ok();
    }
}
