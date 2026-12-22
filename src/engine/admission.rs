//! Concurrency admission gate and low-memory guard for [`super::Engine`].

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::error::{JoshuaError, Result};

/// How many requests may wait for a concurrency permit when the admission
/// queue is enabled ([`EngineOptions::queue_timeout_ms`] > 0).  Waiting
/// requests occupy a server thread, so the queue must be finite even though
/// the concurrency cap alone bounds inference memory.
pub const DEFAULT_ADMISSION_QUEUE_DEPTH: usize = 64;

/// Minimum free system RAM required to admit a new request (bytes).  Below
/// this the engine refuses new generations (memory-aware admission, #2) rather
/// than letting a heavy load push the working set into swap.  Kept well above
/// a single decode's transient allocations so it only fires under real
/// pressure.
pub(super) const LOW_MEM_FLOOR: u64 = 1536 * 1024 * 1024; // 1.5 GiB

/// Admission state for in-flight generations/embeddings.
///
/// A request takes a permit before doing any work.  When every permit is in
/// use it may wait on [`Self::released`] for a bounded time
/// ([`EngineOptions::queue_timeout_ms`]); with a zero timeout it fails at
/// once.  Waiting is only about smoothing bursts — the cap still bounds peak
/// memory, and a request that waits too long returns the same overloaded
/// error the immediate path returns.
#[derive(Debug)]
pub(super) struct AdmissionGate {
    state: Mutex<AdmissionState>,
    released: Condvar,
}

/// Active permits and parked waiters, updated under one lock so the queue
/// bound cannot race with a permit release.
#[derive(Debug, Default)]
struct AdmissionState {
    active: usize,
    waiting: usize,
}

impl AdmissionGate {
    pub(super) fn new() -> Self {
        Self {
            state: Mutex::new(AdmissionState::default()),
            released: Condvar::new(),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, AdmissionState> {
        // A panic while holding the count cannot leave it inconsistent (the
        // only mutation is +=/-= around a permit), so recover the guard.
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn active(&self) -> usize {
        self.lock().active
    }

    #[cfg(test)]
    fn waiting(&self) -> usize {
        self.lock().waiting
    }
}

/// Reject before admitting when the machine is critically low on RAM, so a
/// new request cannot push a heavy model load/working set into swap.  Run it
/// again after waiting: memory can fall while a request sits in the queue.
fn check_admission_memory() -> Result<()> {
    if let Some(free) = crate::placement::available_ram_bytes() {
        if free < LOW_MEM_FLOOR {
            return Err(JoshuaError::Overloaded(format!(
                "low memory ({} MiB free < {} MiB floor); retry shortly",
                free / (1024 * 1024),
                LOW_MEM_FLOOR / (1024 * 1024),
            )));
        }
    }
    Ok(())
}

fn at_capacity(max: usize, waited: Option<Duration>) -> JoshuaError {
    let suffix = waited.map_or_else(String::new, |w| format!(" for {} ms", w.as_millis()));
    JoshuaError::Overloaded(format!(
        "at capacity ({max} concurrent requests){suffix}; retry shortly"
    ))
}

/// RAII permit for one in-flight generation/embedding.
///
/// Takes a slot from the gate on acquisition and returns it on drop, so the
/// count is released even if generation errors or panics.
pub(super) struct InFlightGuard<'a> {
    gate: &'a AdmissionGate,
}

impl<'a> InFlightGuard<'a> {
    /// [`Self::acquire_with`] at the default queue depth, uncancellable.
    #[cfg(test)]
    fn acquire(gate: &'a AdmissionGate, max: usize, wait: Duration) -> Result<Self> {
        Self::acquire_with(gate, max, DEFAULT_ADMISSION_QUEUE_DEPTH, wait, None)
    }

    /// Take a permit, waiting at most `wait` and at most `queue_depth`
    /// requests deep.  `cancel` is polled while parked so a disconnected
    /// client stops occupying a thread before a slot frees.
    pub(super) fn acquire_with(
        gate: &'a AdmissionGate,
        max: usize,
        queue_depth: usize,
        wait: Duration,
        cancel: Option<&AtomicBool>,
    ) -> Result<Self> {
        check_admission_memory()?;
        let max = max.max(1);
        let queue_depth = queue_depth.max(1);
        let mut state = gate.lock();
        // Let parked requests go first: a new caller must not barge past a
        // waiter that was woken by the permit it is about to take.
        if state.active < max && state.waiting == 0 {
            state.active += 1;
            return Ok(Self { gate });
        }
        if wait.is_zero() {
            return Err(at_capacity(max, None));
        }
        if state.waiting >= queue_depth {
            return Err(JoshuaError::Overloaded(format!(
                "admission queue is full ({queue_depth} waiting); retry shortly"
            )));
        }
        state.waiting += 1;
        let deadline = Instant::now() + wait;
        let outcome = loop {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                break Err(JoshuaError::Cancelled);
            }
            let now = Instant::now();
            let Some(left) = deadline.checked_duration_since(now) else {
                break Err(at_capacity(max, Some(wait)));
            };
            // Wake periodically even without a release so cancellation is
            // observed promptly.
            let slice = left.min(Duration::from_millis(20));
            let (guard, _) = gate
                .released
                .wait_timeout(state, slice)
                .unwrap_or_else(|e| e.into_inner());
            state = guard;
            if state.active < max {
                if Instant::now() >= deadline {
                    // The slot freed after the deadline; do not admit.
                    break Err(at_capacity(max, Some(wait)));
                }
                state.active += 1;
                break Ok(());
            }
        };
        state.waiting -= 1;
        drop(state);
        // A timed-out or cancelled waiter may have left a slot free for
        // someone else, and a new waiter may have joined; wake them all.
        // (The queue is bounded, so this is not a storm.)
        gate.released.notify_all();
        outcome?;
        if let Err(e) = check_admission_memory() {
            let mut state = gate.lock();
            state.active = state.active.saturating_sub(1);
            drop(state);
            gate.released.notify_all();
            return Err(e);
        }
        Ok(Self { gate })
    }
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        let mut state = self.gate.lock();
        state.active = state.active.saturating_sub(1);
        drop(state);
        self.gate.released.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn in_flight_guard_caps_and_releases() {
        let gate = AdmissionGate::new();
        // Fill to the cap of 2.
        let a = InFlightGuard::acquire(&gate, 2, Duration::ZERO).expect("first permit");
        let b = InFlightGuard::acquire(&gate, 2, Duration::ZERO).expect("second permit");
        // Third is rejected as Overloaded, and the count is not left inflated.
        match InFlightGuard::acquire(&gate, 2, Duration::ZERO) {
            Err(JoshuaError::Overloaded(_)) => {}
            Err(e) => panic!("expected Overloaded, got {e:?}"),
            Ok(_) => panic!("expected Overloaded, got a permit"),
        }
        assert_eq!(gate.active(), 2);
        // Dropping a permit frees a slot for the next request.
        drop(a);
        let _c =
            InFlightGuard::acquire(&gate, 2, Duration::ZERO).expect("permit after release");
        drop(b);
        drop(_c);
        assert_eq!(gate.active(), 0);
    }

    #[test]
    fn queued_request_waits_for_a_permit() {
        let gate = Arc::new(AdmissionGate::new());
        let held = InFlightGuard::acquire(&gate, 1, Duration::ZERO).expect("first permit");
        let waiter = {
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || {
                let started = Instant::now();
                let permit = InFlightGuard::acquire(&gate, 1, Duration::from_secs(2))
                    .expect("queued permit");
                assert_eq!(gate.active(), 1);
                drop(permit);
                started.elapsed()
            })
        };
        std::thread::sleep(Duration::from_millis(40));
        drop(held);
        let waited = waiter.join().expect("waiter thread");
        assert!(waited >= Duration::from_millis(30), "waited only {waited:?}");
        assert_eq!(gate.active(), 0);
    }

    #[test]
    fn admission_queue_is_bounded() {
        let gate = Arc::new(AdmissionGate::new());
        let held = InFlightGuard::acquire(&gate, 1, Duration::ZERO).expect("first permit");
        let waiter = {
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || {
                let permit = InFlightGuard::acquire_with(
                    &gate,
                    1,
                    1,
                    Duration::from_secs(2),
                    None,
                )
                .expect("queued permit");
                drop(permit);
            })
        };
        // Wait until the one queue slot is occupied.
        for _ in 0..200 {
            if gate.waiting() == 1 {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(gate.waiting(), 1);
        match InFlightGuard::acquire_with(&gate, 1, 1, Duration::from_millis(10), None) {
            Err(JoshuaError::Overloaded(msg)) => {
                assert!(msg.contains("queue is full"), "got: {msg}");
            }
            Err(e) => panic!("expected Overloaded, got {e:?}"),
            Ok(_) => panic!("expected the full queue to reject"),
        }
        assert_eq!(gate.active(), 1, "rejected waiter must not take a slot");
        drop(held);
        waiter.join().expect("waiter thread");
        assert_eq!(gate.active(), 0);
        assert_eq!(gate.waiting(), 0);
    }

    #[test]
    fn cancelled_waiter_leaves_the_queue() {
        let gate = Arc::new(AdmissionGate::new());
        let held = InFlightGuard::acquire(&gate, 1, Duration::ZERO).expect("first permit");
        let cancel = Arc::new(AtomicBool::new(false));
        let waiter = {
            let gate = Arc::clone(&gate);
            let cancel = Arc::clone(&cancel);
            std::thread::spawn(move || {
                InFlightGuard::acquire_with(
                    &gate,
                    1,
                    4,
                    Duration::from_secs(5),
                    Some(&cancel),
                )
                .map(|_| ())
            })
        };
        for _ in 0..200 {
            if gate.waiting() == 1 {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(gate.waiting(), 1);
        cancel.store(true, Ordering::Relaxed);
        match waiter.join().expect("waiter thread") {
            Err(JoshuaError::Cancelled) => {}
            other => panic!("expected Cancelled, got {other:?}"),
        }
        assert_eq!(gate.waiting(), 0);
        assert_eq!(gate.active(), 1);
        drop(held);
        assert_eq!(gate.active(), 0);
    }

    #[test]
    fn queued_request_times_out() {
        let gate = AdmissionGate::new();
        let _held = InFlightGuard::acquire(&gate, 1, Duration::ZERO).expect("first permit");
        let started = Instant::now();
        match InFlightGuard::acquire(&gate, 1, Duration::from_millis(30)) {
            Err(JoshuaError::Overloaded(_)) => {}
            Err(e) => panic!("expected Overloaded, got {e:?}"),
            Ok(_) => panic!("expected Overloaded, got a permit"),
        }
        assert!(started.elapsed() >= Duration::from_millis(20));
        // The rejected waiter left the count alone.
        assert_eq!(gate.active(), 1);
    }
}
