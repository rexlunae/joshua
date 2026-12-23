//! Which routed experts to fetch ahead of a decode step's expert matmuls.
//!
//! A model whose experts do not fit in RAM waits on the disk for every
//! routed expert that is not resident.  Issuing the read before the layer
//! that needs it gives the read a head start behind compute.  Two
//! predictors choose what to read:
//!
//! * **previous step** (the default, and what joshua did before this
//!   module): at the start of a decode step, fetch every layer's experts
//!   from the previous step.  Routing is temporally local, so many repeat,
//!   and every layer gets a whole step of lead time.
//! * **cross-layer** (opt-in): while layer `i` runs, apply the gates of
//!   layers `i + 1 ..= i + depth` to layer `i`'s FFN input and fetch their
//!   top-k.  The residual stream changes little from one layer to the next,
//!   so the next layer's gate on this layer's input picks most of the same
//!   experts (Fate, arXiv 2502.12224, reports ~79-97% one layer ahead).
//!   Lead time is one layer instead of a step, but the guess is about the
//!   current token rather than the previous one.
//!
//! Layers whose routing is a fixed table lookup on the token id (DeepSeek V4
//! hash layers) need no guess: with either predictor on, their experts are
//! known exactly at the start of the step.
//!
//! Prediction is advice only.  A wrong guess costs disk bandwidth, never
//! changes logits: the expert matmuls read whatever routing chose.
//!
//! Select with `JOSHUA_EXPERT_PREDICT` = `previous` (default), `cross`,
//! `both` or `off`, and the cross-layer lookahead with
//! `JOSHUA_EXPERT_PREDICT_DEPTH` (layers, default 1, at most
//! [`MAX_DEPTH`]).  Per-model setters override the environment.  The
//! counters in [`stats`] record how often each predictor named an expert
//! that routing then used.

use std::sync::atomic::{AtomicU64, Ordering};

/// Upper bound on the cross-layer lookahead.  Agreement falls with distance
/// and every extra layer of guesses competes for the same disk.
pub const MAX_DEPTH: usize = 4;

/// Which predictors run.  See the module docs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PredictMode {
    /// Nothing is fetched ahead; experts fault in when the dispatch needs
    /// them (the dispatch's own just-in-time prefetch still runs).
    Off,
    /// The previous decode step's experts, fetched at the start of a step.
    Previous,
    /// Next layers' gates on the current layer's input, plus the previous
    /// step's experts for layers no earlier layer can predict.
    CrossLayer,
    /// Both of the above for every layer.
    Both,
}

impl PredictMode {
    /// Parse a `JOSHUA_EXPERT_PREDICT` value; `None` for an unknown one.
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "0" => Some(Self::Off),
            "previous" | "prev" | "temporal" => Some(Self::Previous),
            "cross" | "cross-layer" | "crosslayer" | "gate" => Some(Self::CrossLayer),
            "both" | "all" => Some(Self::Both),
            _ => None,
        }
    }

    /// The mode the environment asks for (default [`PredictMode::Previous`]).
    pub fn from_env() -> Self {
        match std::env::var("JOSHUA_EXPERT_PREDICT") {
            Ok(v) => Self::parse(&v).unwrap_or_else(|| {
                tracing::warn!("JOSHUA_EXPERT_PREDICT={v:?} not understood (off, previous, cross, both); using previous");
                Self::Previous
            }),
            Err(_) => Self::Previous,
        }
    }

    /// Whether the previous step's routing is fetched for `layer`, given
    /// whether a cross-layer guess will cover it this step.
    pub fn previous_for(self, cross_covers: bool) -> bool {
        match self {
            Self::Off => false,
            Self::Previous | Self::Both => true,
            Self::CrossLayer => !cross_covers,
        }
    }

    /// Whether the cross-layer predictor runs.
    pub fn cross(self) -> bool {
        matches!(self, Self::CrossLayer | Self::Both)
    }

    /// Whether hash-routed layers' exact experts are fetched at step start.
    pub fn exact(self) -> bool {
        self != Self::Off
    }
}

/// The cross-layer lookahead the environment asks for (default 1).
pub fn depth_from_env() -> usize {
    std::env::var("JOSHUA_EXPERT_PREDICT_DEPTH")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(1, clamp_depth)
}

/// Clamp a lookahead to `1..=MAX_DEPTH`.
pub fn clamp_depth(depth: usize) -> usize {
    depth.clamp(1, MAX_DEPTH)
}

/// How many of `routed` appear in `predicted` (both small id sets; order
/// and duplicates in `predicted` don't matter).
pub fn hits(predicted: &[u32], routed: &[u32]) -> usize {
    routed.iter().filter(|e| predicted.contains(e)).count()
}

static ROUTED: AtomicU64 = AtomicU64::new(0);
static CROSS_ROUTED: AtomicU64 = AtomicU64::new(0);
static CROSS_HITS: AtomicU64 = AtomicU64::new(0);
static CROSS_FIRED: AtomicU64 = AtomicU64::new(0);
static PREV_ROUTED: AtomicU64 = AtomicU64::new(0);
static PREV_HITS: AtomicU64 = AtomicU64::new(0);
static EXACT: AtomicU64 = AtomicU64::new(0);

/// Cumulative decode-step counters since start (process-wide).
///
/// `*_routed` counts the routed experts of layers that predictor made a
/// guess for, `*_hits` how many of those it had guessed, so
/// `cross_hits / cross_routed` is the cross-layer recall.  `cross_fired`
/// counts the experts of its nearest (scored) guesses, device-resident ones
/// included, so its precision is `cross_hits / cross_fired`.  `exact`
/// counts hash-layer experts fetched exactly.  `routed` is every routed
/// expert of the learned-gate layers of every decode step.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PredictStats {
    pub routed: u64,
    pub cross_routed: u64,
    pub cross_hits: u64,
    pub cross_fired: u64,
    pub prev_routed: u64,
    pub prev_hits: u64,
    pub exact: u64,
}

impl PredictStats {
    /// One line for the logs.
    pub fn describe(&self) -> String {
        let pct = |a: u64, b: u64| if b == 0 { 0.0 } else { 100.0 * a as f64 / b as f64 };
        format!(
            "{} routed experts; cross-layer recall {:.1}% ({}/{}), precision {:.1}% of {} fetched; \
             previous-step recall {:.1}% ({}/{}); hash layers exact {}",
            self.routed,
            pct(self.cross_hits, self.cross_routed),
            self.cross_hits,
            self.cross_routed,
            pct(self.cross_hits, self.cross_fired),
            self.cross_fired,
            pct(self.prev_hits, self.prev_routed),
            self.prev_hits,
            self.prev_routed,
            self.exact,
        )
    }
}

pub fn stats() -> PredictStats {
    PredictStats {
        routed: ROUTED.load(Ordering::Relaxed),
        cross_routed: CROSS_ROUTED.load(Ordering::Relaxed),
        cross_hits: CROSS_HITS.load(Ordering::Relaxed),
        cross_fired: CROSS_FIRED.load(Ordering::Relaxed),
        prev_routed: PREV_ROUTED.load(Ordering::Relaxed),
        prev_hits: PREV_HITS.load(Ordering::Relaxed),
        exact: EXACT.load(Ordering::Relaxed),
    }
}

/// Score one decode layer's routing against the guesses made for it:
/// `cross` the cross-layer guess (if one ran), `previous` the previous
/// step's routing (if it was fetched).
pub fn record(routed: &[u32], cross: Option<&[u32]>, previous: Option<&[u32]>) {
    let n = routed.len() as u64;
    ROUTED.fetch_add(n, Ordering::Relaxed);
    if let Some(p) = cross {
        CROSS_ROUTED.fetch_add(n, Ordering::Relaxed);
        CROSS_HITS.fetch_add(hits(p, routed) as u64, Ordering::Relaxed);
    }
    if let Some(p) = previous.filter(|p| !p.is_empty()) {
        PREV_ROUTED.fetch_add(n, Ordering::Relaxed);
        PREV_HITS.fetch_add(hits(p, routed) as u64, Ordering::Relaxed);
    }
}

/// Count `n` experts of a scored (nearest) cross-layer guess.
pub fn record_fired(n: usize) {
    CROSS_FIRED.fetch_add(n as u64, Ordering::Relaxed);
}

/// Count `n` hash-layer experts fetched exactly.
pub fn record_exact(n: usize) {
    EXACT.fetch_add(n as u64, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_modes() {
        assert_eq!(PredictMode::parse("cross"), Some(PredictMode::CrossLayer));
        assert_eq!(PredictMode::parse(" Both "), Some(PredictMode::Both));
        assert_eq!(PredictMode::parse("previous"), Some(PredictMode::Previous));
        assert_eq!(PredictMode::parse("off"), Some(PredictMode::Off));
        assert_eq!(PredictMode::parse("sideways"), None);
    }

    #[test]
    fn previous_fills_only_uncovered_layers_in_cross_mode() {
        assert!(PredictMode::CrossLayer.previous_for(false));
        assert!(!PredictMode::CrossLayer.previous_for(true));
        assert!(PredictMode::Both.previous_for(true));
        assert!(PredictMode::Previous.previous_for(true));
        assert!(!PredictMode::Off.previous_for(false));
        assert!(!PredictMode::Previous.cross());
        assert!(!PredictMode::Off.exact());
    }

    #[test]
    fn depth_is_clamped() {
        assert_eq!(clamp_depth(0), 1);
        assert_eq!(clamp_depth(3), 3);
        assert_eq!(clamp_depth(99), MAX_DEPTH);
    }

    #[test]
    fn hits_count_routed_ids_that_were_guessed() {
        assert_eq!(hits(&[3, 7, 9], &[7, 8, 9, 10]), 2);
        assert_eq!(hits(&[], &[1]), 0);
    }
}
