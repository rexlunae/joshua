//! Iteration-level continuous-batching decode coordinator.
//!
//! Groups concurrent single-token decode steps (up to [`MAX_DECODE_BATCH`] = 8,
//! matching `candle_core::quantized::fast_mmvq::MMVQ_MAX_BATCH`) from
//! independent in-flight requests into a single batched forward pass across
//! their per-slot sessions.
//!
//! # Concurrency model (leader-follower rendezvous)
//!
//! Requests stay on their own threads (preserving per-request sampling state,
//! grammar matchers, streaming callbacks, cancellation flags, error isolation,
//! and session return to the warm prefix-cache pool). No background worker
//! thread is spawned.
//!
//! * Active batch-eligible plain-decode requests hold a [`DecoderGuard`],
//!   tracking per-[`BatchKey`] concurrency. When only one decoder is active
//!   for a key and no batch is in flight, [`BatchDecodeCoordinator::step`]
//!   bypasses queueing and coalescing altogether and runs the caller's serial
//!   `b == 1` path (preserving CUDA Graph / in-graph argmax with zero latency
//!   overhead).
//! * When multiple decoders share a [`BatchKey`], the first arrival while idle
//!   becomes the **leader**, waits on a `Condvar` until either
//!   `matching_queued >= active_for_key.min(max_batch)` or `coalesce_window`
//!   elapses (dropping a [`DecoderGuard`] immediately wakes a coalescing
//!   leader so finishing requests never stall survivors), drains up to
//!   `max_batch` compatible slots in FIFO order, executes one batched forward
//!   pass, delivers each slot's model and output back to its thread, and wakes
//!   the next leader if other slots remain queued.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::error::{JoshuaError, Result};
use crate::lora::AdapterKey;

/// Maximum concurrent sequences grouped into a single decode forward pass,
/// matching `candle_core::quantized::fast_mmvq::MMVQ_MAX_BATCH`.
pub const MAX_DECODE_BATCH: usize = 8;

/// Default runtime batch cap preserving exact greedy parity with serial decode
/// on CUDA (`mmvq_gguf.cu` uses 4 warps for `1..=4` rows and switches to 2 warps
/// for `5..=8` rows). Opt in up to [`MAX_DECODE_BATCH`] via
/// `JOSHUA_MAX_DECODE_BATCH`.
pub const DEFAULT_DECODE_BATCH: usize = 4;

/// Resolve the default batch cap from `JOSHUA_MAX_DECODE_BATCH`, falling back
/// to [`DEFAULT_DECODE_BATCH`] and clamping to `1..=MAX_DECODE_BATCH`.
pub fn default_max_decode_batch() -> usize {
    parse_max_decode_batch(std::env::var("JOSHUA_MAX_DECODE_BATCH").ok().as_deref())
}

fn parse_max_decode_batch(raw: Option<&str>) -> usize {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .map_or(DEFAULT_DECODE_BATCH, |n| n.clamp(1, MAX_DECODE_BATCH))
}

/// Default coalescing window while waiting for peer decoders finishing their
/// per-token CPU sampling/streaming work between iterations.
pub const DEFAULT_COALESCE_WINDOW: Duration = Duration::from_micros(500);

/// Compatibility key for grouping concurrent decode slots into one batched
/// forward pass. Two slots are grouped only when they share both the exact
/// same immutable weights (`Arc::ptr_eq`) and the same active LoRA adapter set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchKey {
    /// Raw pointer identity of the shared immutable weights (`Arc::as_ptr`).
    pub weights_ptr: usize,
    /// Active LoRA adapter set (`None` = base model).
    pub adapter_key: Option<AdapterKey>,
}

/// Parameters for on-device GPU Top-K candidate extraction on one non-greedy
/// decode step. When eligible, the host receives only the `fetch_m` largest raw
/// logits instead of the full `[vocab]` tensor.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuTopKSpec {
    pub k: usize,
    pub temperature: f32,
    pub min_p: f32,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    /// Sliding-window recent token history (empty when all penalties are inactive).
    pub recent_tokens: Vec<u32>,
    /// `k + 1 + distinct_recent`, bounded by `GPU_TOPK_MAX_M`.
    pub fetch_m: usize,
}

/// Output requested for one single-token decode step.
#[derive(Debug, Clone, PartialEq)]
pub enum DecodeOutputRequest {
    Logits,
    Argmax,
    TopK(GpuTopKSpec),
}

/// Output of one single-token decode step.
pub enum BatchStepOut {
    /// Full `[vocab]` f32 logits on host.
    Logits(Vec<f32>),
    /// On-device GPU greedy argmax token id (4-byte D2H fast path).
    Argmax(u32),
    /// Penalty-adjusted, filtered, normalized `(token_id, prob)` pairs sorted
    /// by ascending `token_id` from the on-device GPU Top-K fast path.
    TopK(Vec<(u32, f32)>),
}

/// Point-in-time counters for observability and verification tests.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BatchDecodeStats {
    /// Single-token steps executed through the serial `b == 1` path.
    pub serial_steps: u64,
    /// Multi-sequence (`b >= 2`) batched forward passes executed.
    pub batched_steps: u64,
    /// Total tokens advanced across all `b >= 2` batched forward passes.
    pub batched_tokens: u64,
    /// Largest batch size `b` observed so far (`0` before any step).
    pub max_batch_observed: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Idle,
    Coalescing,
    Executing,
}

struct SlotResult<M> {
    model: M,
    output: Result<BatchStepOut>,
}

struct PendingSlot<M> {
    key: BatchKey,
    model: M,
    token: u32,
    pos: usize,
    output_req: DecodeOutputRequest,
    completion: Arc<Mutex<Option<SlotResult<M>>>>,
}

struct CoordinatorState<M> {
    phase: Phase,
    /// Per-key count of active batch-eligible decode loops. Almost always 0-2
    /// entries, so a flat `Vec` avoids hashing overhead under the mutex.
    active: Vec<(BatchKey, usize)>,
    queue: VecDeque<PendingSlot<M>>,
}

impl<M> CoordinatorState<M> {
    fn new() -> Self {
        Self {
            phase: Phase::Idle,
            active: Vec::new(),
            queue: VecDeque::new(),
        }
    }

    fn active_for(&self, key: BatchKey) -> usize {
        self.active
            .iter()
            .find_map(|&(k, n)| (k == key).then_some(n))
            .unwrap_or(0)
    }

    fn inc_active(&mut self, key: BatchKey) {
        if let Some((_, n)) = self.active.iter_mut().find(|(k, _)| *k == key) {
            *n += 1;
        } else {
            self.active.push((key, 1));
        }
    }

    fn dec_active(&mut self, key: BatchKey) {
        if let Some(idx) = self.active.iter().position(|(k, _)| *k == key) {
            self.active[idx].1 = self.active[idx].1.saturating_sub(1);
            if self.active[idx].1 == 0 {
                self.active.swap_remove(idx);
            }
        }
    }

    fn queued_for(&self, key: BatchKey) -> usize {
        self.queue.iter().filter(|s| s.key == key).count()
    }

    /// Pop the FIFO head and up to `max_batch - 1` additional queued slots
    /// sharing the head's [`BatchKey`], preserving FIFO order of any unpicked
    /// slots left in the queue.
    fn drain_compatible_batch(&mut self, max_batch: usize) -> Vec<PendingSlot<M>> {
        let Some(head) = self.queue.pop_front() else {
            return Vec::new();
        };
        let key = head.key;
        let mut batch = Vec::with_capacity(max_batch.min(self.queue.len() + 1));
        batch.push(head);
        if max_batch <= 1 || self.queue.is_empty() {
            return batch;
        }
        let mut remaining = VecDeque::with_capacity(self.queue.len());
        while let Some(slot) = self.queue.pop_front() {
            if batch.len() < max_batch && slot.key == key {
                batch.push(slot);
            } else {
                remaining.push_back(slot);
            }
        }
        self.queue = remaining;
        batch
    }
}

/// Execution hooks supplied by the caller of [`BatchDecodeCoordinator::step`].
///
/// Using a single mutable executor lets the caller share per-thread scratch
/// buffers (e.g. GPU argmax scratch) across both the serial `b == 1` fast path
/// and the batched `b >= 2` path without double-borrowing closures.
pub trait DecodeExecutor<M> {
    /// Execute a single-sequence (`b == 1`) decode step (e.g. CUDA Graph /
    /// fused greedy / GPU Top-K fast path).
    fn run_serial(
        &mut self,
        model: &mut M,
        token: u32,
        pos: usize,
        output_req: &DecodeOutputRequest,
    ) -> Result<BatchStepOut>;

    /// Execute a batched (`b >= 2`) decode step across `models`, each at its
    /// own ragged position `offsets[i]`, returning one output per slot in the
    /// same order.
    fn run_batch(
        &mut self,
        models: &mut [&mut M],
        tokens: &[u32],
        offsets: &[usize],
        output_reqs: &[DecodeOutputRequest],
    ) -> Result<Vec<BatchStepOut>>;
}

/// Iteration-level continuous-batching coordinator shared across concurrent
/// requests on an [`crate::Engine`].
pub struct BatchDecodeCoordinator<M> {
    max_batch: usize,
    coalesce_window: Duration,
    state: Mutex<CoordinatorState<M>>,
    cv: Condvar,
    serial_steps: AtomicU64,
    batched_steps: AtomicU64,
    batched_tokens: AtomicU64,
    max_batch_observed: AtomicU64,
}

impl<M> Default for BatchDecodeCoordinator<M> {
    fn default() -> Self {
        Self::new(default_max_decode_batch(), DEFAULT_COALESCE_WINDOW)
    }
}

/// RAII guard registering an active decode loop for a [`BatchKey`].
///
/// Dropping this guard decrements the key's active count and immediately wakes
/// any leader waiting in the coalescing phase so surviving requests do not wait
/// for a request that just finished, cancelled, or errored out.
pub struct DecoderGuard<'a, M> {
    coord: &'a BatchDecodeCoordinator<M>,
    key: BatchKey,
}

impl<M> Drop for DecoderGuard<'_, M> {
    fn drop(&mut self) {
        let mut st = self.coord.lock_state();
        st.dec_active(self.key);
        if st.phase == Phase::Coalescing {
            self.coord.cv.notify_all();
        }
    }
}

/// Panic-safe guard that resets `phase` back to [`Phase::Idle`], delivers an
/// error result + returns ownership of every undelivered slot's `model` so no
/// waiting follower can ever deadlock, and notifies peers.
struct LeaderGuard<'a, M> {
    coord: &'a BatchDecodeCoordinator<M>,
    batch: Vec<PendingSlot<M>>,
}

impl<'a, M> LeaderGuard<'a, M> {
    fn new(coord: &'a BatchDecodeCoordinator<M>) -> Self {
        Self {
            coord,
            batch: Vec::new(),
        }
    }

    fn deliver_all(&mut self, mut outputs: Vec<Result<BatchStepOut>>) {
        debug_assert_eq!(self.batch.len(), outputs.len());
        let batch = std::mem::take(&mut self.batch);
        for (slot, output) in batch.into_iter().zip(outputs.drain(..)) {
            deliver_slot(slot, output);
        }
    }

    fn deliver_error(&mut self, msg: &str) {
        let batch = std::mem::take(&mut self.batch);
        for slot in batch {
            deliver_slot(slot, Err(JoshuaError::Inference(msg.to_string())));
        }
    }
}

impl<M> Drop for LeaderGuard<'_, M> {
    fn drop(&mut self) {
        for slot in self.batch.drain(..) {
            deliver_slot(
                slot,
                Err(JoshuaError::Inference(
                    "batched decode leader terminated unexpectedly".to_string(),
                )),
            );
        }
        let mut st = self.coord.lock_state();
        st.phase = Phase::Idle;
        self.coord.cv.notify_all();
    }
}

fn deliver_slot<M>(slot: PendingSlot<M>, output: Result<BatchStepOut>) {
    let mut guard = slot
        .completion
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    *guard = Some(SlotResult {
        model: slot.model,
        output,
    });
}

impl<M> BatchDecodeCoordinator<M> {
    /// Create a coordinator capping each batched forward pass at `max_batch`
    /// (clamped to `1..=MAX_DECODE_BATCH`) with coalescing window
    /// `coalesce_window`.
    pub fn new(max_batch: usize, coalesce_window: Duration) -> Self {
        Self {
            max_batch: max_batch.clamp(1, MAX_DECODE_BATCH),
            coalesce_window,
            state: Mutex::new(CoordinatorState::new()),
            cv: Condvar::new(),
            serial_steps: AtomicU64::new(0),
            batched_steps: AtomicU64::new(0),
            batched_tokens: AtomicU64::new(0),
            max_batch_observed: AtomicU64::new(0),
        }
    }

    /// Configured upper bound on batch size (`1..=MAX_DECODE_BATCH`).
    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    /// Snapshot of step counters.
    pub fn stats(&self) -> BatchDecodeStats {
        BatchDecodeStats {
            serial_steps: self.serial_steps.load(Ordering::Relaxed),
            batched_steps: self.batched_steps.load(Ordering::Relaxed),
            batched_tokens: self.batched_tokens.load(Ordering::Relaxed),
            max_batch_observed: self.max_batch_observed.load(Ordering::Relaxed),
        }
    }

    /// Register an active batch-eligible decode loop for `key`.
    pub fn enter_decoder(&self, key: BatchKey) -> DecoderGuard<'_, M> {
        let mut st = self.lock_state();
        st.inc_active(key);
        DecoderGuard { coord: self, key }
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, CoordinatorState<M>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn record_serial(&self) {
        self.serial_steps.fetch_add(1, Ordering::Relaxed);
        self.max_batch_observed.fetch_max(1, Ordering::Relaxed);
    }

    fn record_batch(&self, b: usize) {
        let b = b as u64;
        self.batched_steps.fetch_add(1, Ordering::Relaxed);
        self.batched_tokens.fetch_add(b, Ordering::Relaxed);
        self.max_batch_observed.fetch_max(b, Ordering::Relaxed);
    }

    /// Submit one single-token decode step for `model` at `(token, pos)`.
    ///
    /// Ownership of `model` is always returned to the caller alongside the
    /// step's output (even on error), keeping session lifetimes and warm
    /// prefix-cache return intact.
    ///
    /// * When no peer shares `key` and the coordinator is idle,
    ///   [`DecodeExecutor::run_serial`] executes directly on the calling thread
    ///   with zero queue allocation and zero coalescing wait.
    /// * When concurrent peers are active for `key`, the leader collects up to
    ///   `max_batch` compatible slots and invokes [`DecodeExecutor::run_batch`]
    ///   (or [`DecodeExecutor::run_serial`] if only one compatible slot arrived).
    pub fn step<E: DecodeExecutor<M>>(
        &self,
        mut model: M,
        key: BatchKey,
        token: u32,
        pos: usize,
        output_req: DecodeOutputRequest,
        executor: &mut E,
    ) -> (M, Result<BatchStepOut>) {
        // Fast path: single active decoder for this key, coordinator idle and
        // queue empty. Skip Arc/queue allocation and coalescing wait entirely.
        {
            let mut st = self.lock_state();
            if st.phase == Phase::Idle
                && st.queue.is_empty()
                && (self.max_batch <= 1 || st.active_for(key) <= 1)
            {
                st.phase = Phase::Executing;
                drop(st);
                let _guard = LeaderGuard::new(self);
                let out = executor.run_serial(&mut model, token, pos, &output_req);
                self.record_serial();
                return (model, out);
            }
        }

        let completion: Arc<Mutex<Option<SlotResult<M>>>> = Arc::new(Mutex::new(None));
        {
            let mut st = self.lock_state();
            st.queue.push_back(PendingSlot {
                key,
                model,
                token,
                pos,
                output_req,
                completion: Arc::clone(&completion),
            });
            // Wake a coalescing leader immediately when our arrival may satisfy
            // its target batch size.
            if st.phase == Phase::Coalescing {
                self.cv.notify_all();
            }
        }

        loop {
            let mut st = self.lock_state();
            if let Some(res) = completion.lock().unwrap_or_else(|e| e.into_inner()).take() {
                return (res.model, res.output);
            }
            if st.phase != Phase::Idle || st.queue.is_empty() {
                let _st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
                continue;
            }

            // Become the leader: coalesce briefly for peers sharing the head's
            // BatchKey, then execute one batch.
            st.phase = Phase::Coalescing;
            let mut guard = LeaderGuard::new(self);
            let head_key = st.queue.front().expect("checked non-empty").key;

            if self.max_batch > 1 && !self.coalesce_window.is_zero() {
                let deadline = Instant::now() + self.coalesce_window;
                loop {
                    let target = st.active_for(head_key).min(self.max_batch).max(1);
                    if st.queued_for(head_key) >= target {
                        break;
                    }
                    let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                        break;
                    };
                    if rem.is_zero() {
                        break;
                    }
                    let (new_st, timeout) = self
                        .cv
                        .wait_timeout(st, rem)
                        .unwrap_or_else(|e| e.into_inner());
                    st = new_st;
                    if timeout.timed_out() {
                        break;
                    }
                }
            }

            st.phase = Phase::Executing;
            guard.batch = st.drain_compatible_batch(self.max_batch);
            drop(st);

            let b = guard.batch.len();
            if b == 1 {
                let slot = &mut guard.batch[0];
                let out = executor.run_serial(
                    &mut slot.model,
                    slot.token,
                    slot.pos,
                    &slot.output_req,
                );
                self.record_serial();
                guard.deliver_all(vec![out]);
            } else if b >= 2 {
                let tokens: Vec<u32> = guard.batch.iter().map(|s| s.token).collect();
                let offsets: Vec<usize> = guard.batch.iter().map(|s| s.pos).collect();
                let output_reqs: Vec<DecodeOutputRequest> =
                    guard.batch.iter().map(|s| s.output_req.clone()).collect();
                let mut models: Vec<&mut M> =
                    guard.batch.iter_mut().map(|s| &mut s.model).collect();
                let batch_res = executor.run_batch(&mut models, &tokens, &offsets, &output_reqs);
                drop(models);
                self.record_batch(b);
                match batch_res {
                    Ok(outs) if outs.len() == b => {
                        guard.deliver_all(outs.into_iter().map(Ok).collect());
                    }
                    Ok(outs) => {
                        guard.deliver_error(&format!(
                            "batched decode returned {} outputs for batch size {b}",
                            outs.len()
                        ));
                    }
                    Err(e) => {
                        guard.deliver_error(&e.to_string());
                    }
                }
            }
            // Drop `guard`: resets `phase = Phase::Idle` and notifies waiting
            // followers (and any remaining queued slots with other BatchKeys).
            drop(guard);

            // Fast return when our own slot was part of the batch we just ran.
            if let Some(res) = completion.lock().unwrap_or_else(|e| e.into_inner()).take() {
                return (res.model, res.output);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[derive(Debug)]
    struct MockSession {
        id: usize,
        history: Vec<(u32, usize)>,
    }

    fn key(weights_ptr: usize) -> BatchKey {
        BatchKey {
            weights_ptr,
            adapter_key: None,
        }
    }

    struct FnExec<FS, FB> {
        serial: FS,
        batch: FB,
    }

    impl<M, FS, FB> DecodeExecutor<M> for FnExec<FS, FB>
    where
        FS: FnMut(&mut M, u32, usize, &DecodeOutputRequest) -> Result<BatchStepOut>,
        FB: FnMut(
            &mut [&mut M],
            &[u32],
            &[usize],
            &[DecodeOutputRequest],
        ) -> Result<Vec<BatchStepOut>>,
    {
        fn run_serial(
            &mut self,
            model: &mut M,
            token: u32,
            pos: usize,
            output_req: &DecodeOutputRequest,
        ) -> Result<BatchStepOut> {
            (self.serial)(model, token, pos, output_req)
        }

        fn run_batch(
            &mut self,
            models: &mut [&mut M],
            tokens: &[u32],
            offsets: &[usize],
            output_reqs: &[DecodeOutputRequest],
        ) -> Result<Vec<BatchStepOut>> {
            (self.batch)(models, tokens, offsets, output_reqs)
        }
    }

    /// Single active decoder takes the fast serial path with zero coalescing wait.
    #[test]
    fn single_decoder_uses_serial_fast_path() {
        let coord = BatchDecodeCoordinator::<MockSession>::new(8, Duration::from_secs(5));
        let k = key(0x1000);
        let _g = coord.enter_decoder(k);
        let start = Instant::now();
        let mut exec = FnExec {
            serial: |s: &mut MockSession, tok, pos, req: &DecodeOutputRequest| {
                assert_eq!(req, &DecodeOutputRequest::Argmax);
                s.history.push((tok, pos));
                Ok(BatchStepOut::Argmax(tok + pos as u32))
            },
            batch: |_: &mut [&mut MockSession], _: &[u32], _: &[usize], _: &[DecodeOutputRequest]| {
                unreachable!("single decoder must not run batch path")
            },
        };
        let (sess, res) = coord.step(
            MockSession {
                id: 0,
                history: Vec::new(),
            },
            k,
            42,
            7,
            DecodeOutputRequest::Argmax,
            &mut exec,
        );
        // Must not wait for the 5-second coalesce window.
        assert!(start.elapsed() < Duration::from_millis(200));
        assert_eq!(sess.history, vec![(42, 7)]);
        match res.unwrap() {
            BatchStepOut::Argmax(v) => assert_eq!(v, 49),
            _ => panic!("expected Argmax"),
        }
        let stats = coord.stats();
        assert_eq!(stats.serial_steps, 1);
        assert_eq!(stats.batched_steps, 0);
        assert_eq!(stats.max_batch_observed, 1);
    }

    /// `b = 2, 4, 8` concurrent decoders with ragged positions coalesce into
    /// batched forward passes and return exact per-slot results + sessions.
    #[test]
    fn concurrent_decoders_batch_with_ragged_positions() {
        for &n_req in &[2usize, 4, 8] {
            let coord = Arc::new(BatchDecodeCoordinator::<MockSession>::new(
                MAX_DECODE_BATCH,
                Duration::from_millis(50),
            ));
            let k = key(0x2000 + n_req);
            let barrier = Arc::new(Barrier::new(n_req));
            let steps = 6usize;

            let handles: Vec<_> = (0..n_req)
                .map(|id| {
                    let coord = Arc::clone(&coord);
                    let barrier = Arc::clone(&barrier);
                    std::thread::spawn(move || {
                        let _g = coord.enter_decoder(k);
                        let mut sess = MockSession {
                            id,
                            history: Vec::new(),
                        };
                        let base_pos = id * 7 + 1;
                        let mut exec = FnExec {
                            serial: |m: &mut MockSession, t: u32, p: usize, req: &DecodeOutputRequest| {
                                m.history.push((t, p));
                                match req {
                                    DecodeOutputRequest::Argmax => {
                                        Ok(BatchStepOut::Argmax(t * 10 + p as u32))
                                    }
                                    DecodeOutputRequest::Logits => {
                                        Ok(BatchStepOut::Logits(vec![t as f32, p as f32, m.id as f32]))
                                    }
                                    DecodeOutputRequest::TopK(_) => unreachable!(),
                                }
                            },
                            batch: |ms: &mut [&mut MockSession], toks: &[u32], offs: &[usize], reqs: &[DecodeOutputRequest]| {
                                assert!(ms.len() >= 2 && ms.len() <= MAX_DECODE_BATCH);
                                let mut outs = Vec::with_capacity(ms.len());
                                for i in 0..ms.len() {
                                    ms[i].history.push((toks[i], offs[i]));
                                    match &reqs[i] {
                                        DecodeOutputRequest::Argmax => {
                                            outs.push(BatchStepOut::Argmax(
                                                toks[i] * 10 + offs[i] as u32,
                                            ));
                                        }
                                        DecodeOutputRequest::Logits => {
                                            outs.push(BatchStepOut::Logits(vec![
                                                toks[i] as f32,
                                                offs[i] as f32,
                                                ms[i].id as f32,
                                            ]));
                                        }
                                        DecodeOutputRequest::TopK(_) => unreachable!(),
                                    }
                                }
                                Ok(outs)
                            },
                        };
                        // Synchronize start so all `n_req` threads enter step 0 together.
                        barrier.wait();
                        for s in 0..steps {
                            let tok = (id * 100 + s) as u32;
                            let pos = base_pos + s;
                            let want_arg = id % 2 == 0;
                            let req = if want_arg {
                                DecodeOutputRequest::Argmax
                            } else {
                                DecodeOutputRequest::Logits
                            };
                            let (returned, out) =
                                coord.step(sess, k, tok, pos, req, &mut exec);
                            sess = returned;
                            assert_eq!(sess.id, id, "session identity must be preserved");
                            match out.unwrap() {
                                BatchStepOut::Argmax(v) => {
                                    assert!(want_arg);
                                    assert_eq!(v, tok * 10 + pos as u32);
                                }
                                BatchStepOut::Logits(v) => {
                                    assert!(!want_arg);
                                    assert_eq!(v, vec![tok as f32, pos as f32, id as f32]);
                                }
                                BatchStepOut::TopK(_) => panic!("unexpected TopK"),
                            }
                        }
                        assert_eq!(sess.history.len(), steps);
                        for (s, &(t, p)) in sess.history.iter().enumerate() {
                            assert_eq!(t, (id * 100 + s) as u32);
                            assert_eq!(p, base_pos + s);
                        }
                    })
                })
                .collect();

            for h in handles {
                h.join().unwrap();
            }
            let stats = coord.stats();
            assert!(
                stats.batched_steps > 0,
                "n_req={n_req}: expected batched steps, got {stats:?}"
            );
            assert!(
                stats.max_batch_observed >= 2 && stats.max_batch_observed <= n_req as u64,
                "n_req={n_req}: unexpected max_batch_observed in {stats:?}"
            );
            assert_eq!(
                stats.serial_steps + stats.batched_tokens,
                (n_req * steps) as u64,
                "every token must be accounted for"
            );
        }
    }

    /// More than `MAX_DECODE_BATCH` concurrent requests never exceed `max_batch`
    /// and complete without starvation.
    #[test]
    fn caps_batch_size_at_max_decode_batch() {
        let n_req = 12usize;
        let coord = Arc::new(BatchDecodeCoordinator::<MockSession>::new(
            MAX_DECODE_BATCH,
            Duration::from_millis(50),
        ));
        let k = key(0x3000);
        let barrier = Arc::new(Barrier::new(n_req));
        let handles: Vec<_> = (0..n_req)
            .map(|id| {
                let coord = Arc::clone(&coord);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    let _g = coord.enter_decoder(k);
                    let mut sess = MockSession {
                        id,
                        history: Vec::new(),
                    };
                    let mut exec = FnExec {
                        serial: |m: &mut MockSession, t: u32, p: usize, _: &DecodeOutputRequest| {
                            m.history.push((t, p));
                            Ok(BatchStepOut::Argmax(t))
                        },
                        batch: |ms: &mut [&mut MockSession], toks: &[u32], offs: &[usize], _: &[DecodeOutputRequest]| {
                            assert!(ms.len() <= MAX_DECODE_BATCH);
                            for i in 0..ms.len() {
                                ms[i].history.push((toks[i], offs[i]));
                            }
                            Ok(toks.iter().map(|&t| BatchStepOut::Argmax(t)).collect())
                        },
                    };
                    barrier.wait();
                    for s in 0..4usize {
                        let (ret, out) = coord.step(
                            sess,
                            k,
                            id as u32,
                            s,
                            DecodeOutputRequest::Argmax,
                            &mut exec,
                        );
                        sess = ret;
                        assert!(matches!(out.unwrap(), BatchStepOut::Argmax(v) if v == id as u32));
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        let stats = coord.stats();
        assert!(stats.max_batch_observed <= MAX_DECODE_BATCH as u64);
        assert!(stats.max_batch_observed >= 2);
        assert_eq!(stats.serial_steps + stats.batched_tokens, (n_req * 4) as u64);
    }

    /// Incompatible `BatchKey`s (e.g., different weights or LoRA adapters) are
    /// never mixed in the same `run_batch` call.
    #[test]
    fn incompatible_batch_keys_never_mix() {
        let coord = Arc::new(BatchDecodeCoordinator::<MockSession>::new(
            MAX_DECODE_BATCH,
            Duration::from_millis(20),
        ));
        let k1 = key(0x4001);
        let k2 = key(0x4002);
        let barrier = Arc::new(Barrier::new(4));
        let handles: Vec<_> = (0..4usize)
            .map(|id| {
                let coord = Arc::clone(&coord);
                let barrier = Arc::clone(&barrier);
                let my_key = if id < 2 { k1 } else { k2 };
                std::thread::spawn(move || {
                    let _g = coord.enter_decoder(my_key);
                    let mut sess = MockSession {
                        id,
                        history: Vec::new(),
                    };
                    let mut exec = FnExec {
                        serial: |m: &mut MockSession, t: u32, p: usize, _: &DecodeOutputRequest| {
                            m.history.push((t, p));
                            Ok(BatchStepOut::Argmax(t))
                        },
                        batch: |ms: &mut [&mut MockSession], toks: &[u32], offs: &[usize], _: &[DecodeOutputRequest]| {
                            let group0 = ms[0].id < 2;
                            for m in ms.iter() {
                                assert_eq!(
                                    m.id < 2,
                                    group0,
                                    "mismatched BatchKey slots must not be batched together"
                                );
                            }
                            for i in 0..ms.len() {
                                ms[i].history.push((toks[i], offs[i]));
                            }
                            Ok(toks.iter().map(|&t| BatchStepOut::Argmax(t)).collect())
                        },
                    };
                    barrier.wait();
                    for s in 0..5usize {
                        let (ret, out) = coord.step(
                            sess,
                            my_key,
                            (id * 10 + s) as u32,
                            s,
                            DecodeOutputRequest::Argmax,
                            &mut exec,
                        );
                        sess = ret;
                        assert!(matches!(out.unwrap(), BatchStepOut::Argmax(v) if v == (id * 10 + s) as u32));
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        let stats = coord.stats();
        assert_eq!(stats.serial_steps + stats.batched_tokens, 20);
        assert!(stats.max_batch_observed <= 2);
    }

    /// Dropping a `DecoderGuard` when a request exits early wakes a coalescing
    /// leader immediately instead of waiting for the full coalesce timeout.
    #[test]
    fn early_exit_wakes_coalescing_leader_immediately() {
        let coord = Arc::new(BatchDecodeCoordinator::<MockSession>::new(
            MAX_DECODE_BATCH,
            Duration::from_secs(5),
        ));
        let k = key(0x5000);
        let g2 = coord.enter_decoder(k);
        let entered = Arc::new(Barrier::new(2));

        let coord2 = Arc::clone(&coord);
        let entered2 = Arc::clone(&entered);
        let handle = std::thread::spawn(move || {
            let _g1 = coord2.enter_decoder(k);
            entered2.wait();
            let start = Instant::now();
            let mut exec = FnExec {
                serial: |_: &mut MockSession, t: u32, p: usize, _: &DecodeOutputRequest| {
                    Ok(BatchStepOut::Argmax(t + p as u32))
                },
                batch: |_: &mut [&mut MockSession], _: &[u32], _: &[usize], _: &[DecodeOutputRequest]| {
                    unreachable!("peer dropped before stepping")
                },
            };
            let (sess, res) = coord2.step(
                MockSession {
                    id: 1,
                    history: Vec::new(),
                },
                k,
                9,
                3,
                DecodeOutputRequest::Argmax,
                &mut exec,
            );
            (sess.id, res.unwrap(), start.elapsed())
        });

        entered.wait();
        // Give thread 1 a moment to enter Coalescing, then drop peer 2's guard.
        std::thread::sleep(Duration::from_millis(20));
        drop(g2);

        let (id, out, elapsed) = handle.join().unwrap();
        assert_eq!(id, 1);
        assert!(matches!(out, BatchStepOut::Argmax(12)));
        assert!(
            elapsed < Duration::from_secs(1),
            "expected immediate wake on peer drop, took {elapsed:?}"
        );
    }

    /// A leader panic returns every follower's model with an error instead of
    /// deadlocking followers.
    #[test]
    fn leader_panic_releases_followers_without_deadlock() {
        let coord = Arc::new(BatchDecodeCoordinator::<MockSession>::new(
            MAX_DECODE_BATCH,
            Duration::from_millis(50),
        ));
        let k = key(0x6000);
        let barrier = Arc::new(Barrier::new(2));
        let handles: Vec<_> = (0..2usize)
            .map(|id| {
                let coord = Arc::clone(&coord);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    let _g = coord.enter_decoder(k);
                    barrier.wait();
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let mut exec = FnExec {
                            serial: |_: &mut MockSession, _: u32, _: usize, _: &DecodeOutputRequest| {
                                panic!("boom serial")
                            },
                            batch: |_: &mut [&mut MockSession], _: &[u32], _: &[usize], _: &[DecodeOutputRequest]| {
                                panic!("boom batch")
                            },
                        };
                        coord.step(
                            MockSession {
                                id,
                                history: Vec::new(),
                            },
                            k,
                            id as u32,
                            0,
                            DecodeOutputRequest::Argmax,
                            &mut exec,
                        )
                    }))
                })
            })
            .collect();
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        // One thread panicked (the leader); the follower got an Err cleanly with its model back.
        let panicked = results.iter().filter(|r| r.is_err()).count();
        let errored = results
            .iter()
            .filter(|r| matches!(r, Ok((_, Err(_)))))
            .count();
        assert!(panicked >= 1);
        assert_eq!(panicked + errored, 2);

        // Coordinator remains usable after panic recovery.
        let _g = coord.enter_decoder(k);
        let mut exec = FnExec {
            serial: |_: &mut MockSession, t: u32, _: usize, _: &DecodeOutputRequest| {
                Ok(BatchStepOut::Argmax(t))
            },
            batch: |_: &mut [&mut MockSession], _: &[u32], _: &[usize], _: &[DecodeOutputRequest]| unreachable!(),
        };
        let (_, res) = coord.step(
            MockSession {
                id: 99,
                history: Vec::new(),
            },
            k,
            7,
            1,
            DecodeOutputRequest::Argmax,
            &mut exec,
        );
        assert!(matches!(res.unwrap(), BatchStepOut::Argmax(7)));
    }

    #[test]
    fn default_max_decode_batch_clamps_and_defaults_to_four() {
        assert_eq!(DEFAULT_DECODE_BATCH, 4);
        assert_eq!(parse_max_decode_batch(None), DEFAULT_DECODE_BATCH);
        assert_eq!(parse_max_decode_batch(Some("")), DEFAULT_DECODE_BATCH);
        assert_eq!(parse_max_decode_batch(Some("invalid")), DEFAULT_DECODE_BATCH);
        assert_eq!(parse_max_decode_batch(Some("0")), 1);
        assert_eq!(parse_max_decode_batch(Some("6")), 6);
        assert_eq!(parse_max_decode_batch(Some("8")), MAX_DECODE_BATCH);
        assert_eq!(parse_max_decode_batch(Some("32")), MAX_DECODE_BATCH);
    }
}
