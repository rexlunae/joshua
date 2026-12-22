//! Opt-in cache-aware expert routing (`--cache-aware-routing`).
//!
//! On a model larger than the accelerator's memory, a decode step that
//! routes to an expert outside the VRAM expert cache runs that expert on the
//! host (or waits for an upload), which costs far more than a cache hit.
//! Router scores are often close between the k-th pick and the next few
//! experts, so swapping a near-tied miss for a resident expert changes the
//! output very little and saves most of that cost (arXiv 2412.00099 reports
//! ~2x on phones; CECAR, arXiv 2611.20119, up to 4.5x at about -0.5 points
//! average accuracy).
//!
//! The rule, applied per token row after the normal selection:
//!
//! * the top-1 pick (more generally the first [`CacheAwareRouting::keep`]
//!   picks) is never replaced;
//! * a picked expert that is not resident may be swapped for a resident
//!   expert ranked just below the top-k (within
//!   [`CacheAwareRouting::window`] extra ranks of the selection scores);
//! * only when the substitute's unbiased gating score is at least
//!   [`CacheAwareRouting::min_ratio`] times the displaced expert's score.
//!
//! The routing weights are then recomputed from the unbiased scores of the
//! final picks, renormalised as the model asks.  This changes outputs, so it
//! is off unless the operator turns it on; with no device expert cache it is
//! a no-op.
//!
//! The setting belongs to one loaded model ([`Policy`], set from that
//! engine's [`crate::EngineOptions::cache_aware_routing`]) and is read per
//! routed layer, so models loaded side by side in one process (several
//! embedded servers, say) each keep their own.  Only the counters below are
//! process-wide.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::RwLock;

use candle_core::{Result, Tensor, D};

/// Tunables for cache-aware routing.  See the module docs for the rule.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CacheAwareRouting {
    /// Extra ranks below the top-k that may stand in for a miss.
    pub window: usize,
    /// A substitute's unbiased score must be at least this fraction of the
    /// displaced expert's score (`0..=1`; `1` swaps only exact ties).
    pub min_ratio: f32,
    /// The first `keep` picks are never swapped (at least 1).
    pub keep: usize,
    /// A cap on the rows of one rerouted batch (reading the scores back to
    /// the host grows with it).  Callers pass a residency check only for
    /// decode steps (and, where the loader can tell, verification), so a
    /// prefill keeps exact routing however short the prompt.
    pub max_tokens: usize,
}

impl Default for CacheAwareRouting {
    fn default() -> Self {
        Self { window: 2, min_ratio: 0.75, keep: 1, max_tokens: 64 }
    }
}

static ROWS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static SWAPS: AtomicU64 = AtomicU64::new(0);

/// One model's cache-aware routing setting, shared by its routed layers:
/// `Some` reroutes near-tied cache misses, `None` (the default) keeps exact
/// routing.
#[derive(Debug, Default)]
pub struct Policy(RwLock<Option<CacheAwareRouting>>);

impl Policy {
    /// Turn cache-aware routing on (`Some`) or off (`None`) for this model.
    pub fn set(&self, setting: Option<CacheAwareRouting>) {
        *self.0.write().unwrap_or_else(|e| e.into_inner()) = setting;
    }

    /// This model's current setting.
    pub fn get(&self) -> Option<CacheAwareRouting> {
        *self.0.read().unwrap_or_else(|e| e.into_inner())
    }
}

/// Log a model's setting once at load.
pub(crate) fn log_setting(setting: Option<CacheAwareRouting>) {
    if let Some(s) = setting {
        tracing::info!(
            "cache-aware expert routing on: window {}, min score ratio {}, keep top {}, rows <= {} tokens \
             (outputs may differ slightly from exact routing)",
            s.window, s.min_ratio, s.keep.max(1), s.max_tokens
        );
    }
}

/// Cumulative counters since start: rows rerouted, non-resident picks seen
/// in them (outside the kept top picks), and of those, how many were swapped.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheAwareStats {
    pub rows: u64,
    pub misses: u64,
    pub swaps: u64,
}

pub fn stats() -> CacheAwareStats {
    CacheAwareStats {
        rows: ROWS.load(Ordering::Relaxed),
        misses: MISSES.load(Ordering::Relaxed),
        swaps: SWAPS.load(Ordering::Relaxed),
    }
}

/// Group-limit masks push excluded experts to about `-1e30`; anything below
/// this is not a candidate.
const MASKED: f32 = -1e20;

/// Reroute one token row in place.  `picks` is the exact top-k by `sel`
/// (descending); `sel` the selection values and `score` the unbiased gating
/// scores of the row.  Returns `(misses, swaps)`.
pub(crate) fn reroute_row(
    picks: &mut [u32],
    sel: &[f32],
    score: &[f32],
    cfg: &CacheAwareRouting,
    resident: &dyn Fn(u32) -> bool,
) -> (u64, u64) {
    let k = picks.len();
    let keep = cfg.keep.max(1).min(k);
    if keep == k || cfg.window == 0 {
        return (0, 0);
    }
    // Candidates: the next `window` eligible experts by selection value
    // that are resident, best first.
    let mut ranked: Vec<u32> = (0..sel.len() as u32)
        .filter(|e| !picks.contains(e))
        .filter(|&e| sel[e as usize].is_finite() && sel[e as usize] > MASKED)
        .collect();
    ranked.sort_by(|&a, &b| sel[b as usize].total_cmp(&sel[a as usize]).then(a.cmp(&b)));
    ranked.truncate(cfg.window);
    let mut candidates: Vec<u32> = ranked.into_iter().filter(|&e| resident(e)).collect();

    let (mut misses, mut swaps) = (0, 0);
    // Weakest misses first: they are the cheapest to give up.
    for slot in (keep..k).rev() {
        let miss = picks[slot];
        if resident(miss) {
            continue;
        }
        misses += 1;
        let floor = score[miss as usize] * cfg.min_ratio;
        if let Some(pos) = candidates.iter().position(|&c| score[c as usize] >= floor) {
            picks[slot] = candidates.remove(pos);
            swaps += 1;
        }
    }
    (misses, swaps)
}

/// Apply cache-aware rerouting to an exact top-k `idx` (`[n_tokens, k]`).
/// `selection` is what the top-k ran on and `scores` the unbiased gating
/// scores (both `[n_tokens, n_expert]`).  Returns `None` when nothing
/// changed, so the caller keeps its tensors (and its weights) as they are.
pub(crate) fn reroute(
    cfg: &CacheAwareRouting,
    selection: &Tensor,
    scores: &Tensor,
    idx: &Tensor,
    resident: &dyn Fn(u32) -> bool,
) -> Result<Option<Tensor>> {
    let (n_tokens, k) = idx.dims2()?;
    if n_tokens == 0 || n_tokens > cfg.max_tokens || k <= cfg.keep.max(1) {
        return Ok(None);
    }
    let n_expert = scores.dim(D::Minus1)?;
    let to_host = |t: &Tensor| -> Result<Vec<f32>> {
        t.to_dtype(candle_core::DType::F32)?.flatten_all()?.to_vec1::<f32>()
    };
    let sel = to_host(selection)?;
    let score = to_host(scores)?;
    let mut ids: Vec<u32> = idx.flatten_all()?.to_vec1()?;
    let (mut misses, mut swaps) = (0, 0);
    for row in 0..n_tokens {
        let r = row * n_expert..(row + 1) * n_expert;
        let (m, s) = reroute_row(
            &mut ids[row * k..(row + 1) * k],
            &sel[r.clone()],
            &score[r],
            cfg,
            resident,
        );
        misses += m;
        swaps += s;
    }
    ROWS.fetch_add(n_tokens as u64, Ordering::Relaxed);
    MISSES.fetch_add(misses, Ordering::Relaxed);
    SWAPS.fetch_add(swaps, Ordering::Relaxed);
    if swaps == 0 {
        return Ok(None);
    }
    Tensor::from_vec(ids, (n_tokens, k), idx.device()).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> CacheAwareRouting {
        CacheAwareRouting { window: 2, min_ratio: 0.75, keep: 1, max_tokens: 16 }
    }

    #[test]
    fn swaps_near_tied_miss_for_resident_expert() {
        // Picks 0,1 (top-2); expert 2 is resident and close to expert 1.
        let sel = [0.9, 0.5, 0.45, 0.1];
        let mut picks = [0, 1];
        let resident = |e: u32| e == 2;
        assert_eq!(reroute_row(&mut picks, &sel, &sel, &cfg(), &resident), (1, 1));
        assert_eq!(picks, [0, 2]);
    }

    #[test]
    fn never_swaps_the_top_pick() {
        let sel = [0.9, 0.5, 0.89, 0.1];
        let mut picks = [0, 2];
        let resident = |e: u32| e == 1 || e == 2;
        // 0 is a miss but kept; 2 is resident.
        assert_eq!(reroute_row(&mut picks, &sel, &sel, &cfg(), &resident), (0, 0));
        assert_eq!(picks, [0, 2]);
    }

    #[test]
    fn keeps_miss_when_substitute_is_too_weak() {
        let sel = [0.9, 0.5, 0.3, 0.1];
        let mut picks = [0, 1];
        let resident = |e: u32| e == 2;
        // 0.3 < 0.75 * 0.5.
        assert_eq!(reroute_row(&mut picks, &sel, &sel, &cfg(), &resident), (1, 0));
        assert_eq!(picks, [0, 1]);
    }

    #[test]
    fn candidates_stay_inside_the_window() {
        let sel = [0.9, 0.5, 0.49, 0.48, 0.47];
        let mut picks = [0, 1];
        // Only expert 4 is resident, but it is three ranks below the top-k.
        let resident = |e: u32| e == 4;
        assert_eq!(reroute_row(&mut picks, &sel, &sel, &cfg(), &resident), (1, 0));
        assert_eq!(picks, [0, 1]);
    }

    #[test]
    fn masked_experts_are_never_candidates() {
        let sel = [0.9, 0.5, -1e30, 0.1];
        let score = [0.9, 0.5, 0.5, 0.1];
        let mut picks = [0, 1];
        let resident = |e: u32| e == 2;
        assert_eq!(reroute_row(&mut picks, &sel, &score, &cfg(), &resident), (1, 0));
    }

    #[test]
    fn ratio_uses_unbiased_scores() {
        // The bias lifts expert 2 into the window, but its unbiased score is
        // far below the miss's.
        let sel = [0.9, 0.5, 0.45, 0.1];
        let score = [0.9, 0.5, 0.05, 0.1];
        let mut picks = [0, 1];
        let resident = |e: u32| e == 2;
        assert_eq!(reroute_row(&mut picks, &sel, &score, &cfg(), &resident), (1, 0));
    }

    #[test]
    fn each_candidate_is_used_once() {
        let sel = [0.9, 0.5, 0.49, 0.48, 0.1];
        let mut picks = [0, 1, 2];
        let resident = |e: u32| e == 3;
        // Two misses (1, 2), one resident candidate: the weaker miss goes.
        assert_eq!(reroute_row(&mut picks, &sel, &sel, &cfg(), &resident), (2, 1));
        assert_eq!(picks, [0, 1, 3]);
    }

    #[test]
    fn reroute_skips_long_batches_and_reports_no_change() -> Result<()> {
        let dev = candle_core::Device::Cpu;
        let scores = Tensor::new(&[[0.9f32, 0.5, 0.45, 0.1]], &dev)?;
        let idx = Tensor::new(&[[0u32, 1]], &dev)?;
        let all = |_: u32| true;
        assert!(reroute(&cfg(), &scores, &scores, &idx, &all)?.is_none());
        let some = |e: u32| e == 2;
        let tight = CacheAwareRouting { max_tokens: 0, ..cfg() };
        assert!(reroute(&tight, &scores, &scores, &idx, &some)?.is_none());
        let out = reroute(&cfg(), &scores, &scores, &idx, &some)?.unwrap();
        assert_eq!(out.to_vec2::<u32>()?, vec![vec![0, 2]]);
        Ok(())
    }
}
