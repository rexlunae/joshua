//! Shared logit-level correctness metrics, tolerance profiles, and gate evaluation.
//!
//! Used by both Tier 1 (`tests/backend_matrix.rs`) and Tier 2 (`src/verify.rs`)
//! to score candidate logits against a reference backend/precision without
//! duplicating divergence, similarity, or threshold logic.

use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt;
use std::str::FromStr;

/// Aggregated logit comparison metrics over one or more scored token rows.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct LogitMetrics {
    pub rows_scored: usize,
    pub non_finite_candidate: usize,
    pub non_finite_reference: usize,
    pub kl_div_mean: f64,
    pub kl_div_max: f64,
    pub js_div_mean: f64,
    pub js_div_max: f64,
    pub cosine_sim_min: f64,
    pub cosine_sim_mean: f64,
    pub max_abs_diff: f64,
    pub rms_diff_max: f64,
    pub top1_agree_rate: f64,
    pub top5_overlap_rate: f64,
    pub delta_nll_mean: Option<f64>,
    pub delta_nll_max: Option<f64>,
    pub greedy_sha256: String,
}

/// Named correctness tolerance profile presets.
#[derive(Serialize, Deserialize, Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub enum ProfileName {
    #[value(name = "exact-same-backend", alias = "exact_same_backend")]
    ExactSameBackend,
    #[value(name = "batched-decode-gpu-f32", alias = "batched_decode_gpu_f32")]
    BatchedDecodeGpuF32,
    #[value(name = "batched-decode-gpu-compressed", alias = "batched_decode_gpu_compressed")]
    BatchedDecodeGpuCompressed,
    #[value(name = "cross-backend-f32", alias = "cross_backend_f32")]
    CrossBackendF32,
    #[value(name = "compressed-kv-f16", alias = "compressed_kv_f16")]
    CompressedKvF16,
    #[value(name = "compressed-kv-q8", alias = "compressed_kv_q8")]
    CompressedKvQ8,
    #[value(name = "moe-cross-backend", alias = "moe_cross_backend")]
    MoeCrossBackend,
    #[value(name = "synthetic-moe-cross-backend", alias = "synthetic_moe_cross_backend")]
    SyntheticMoeCrossBackend,
}

impl ProfileName {
    /// All tolerance profile variants in canonical order.
    pub const ALL: [Self; 8] = [
        Self::ExactSameBackend,
        Self::BatchedDecodeGpuF32,
        Self::BatchedDecodeGpuCompressed,
        Self::CrossBackendF32,
        Self::CompressedKvF16,
        Self::CompressedKvQ8,
        Self::MoeCrossBackend,
        Self::SyntheticMoeCrossBackend,
    ];

    /// Canonical kebab-case identifier for this profile.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::ExactSameBackend => "exact-same-backend",
            Self::BatchedDecodeGpuF32 => "batched-decode-gpu-f32",
            Self::BatchedDecodeGpuCompressed => "batched-decode-gpu-compressed",
            Self::CrossBackendF32 => "cross-backend-f32",
            Self::CompressedKvF16 => "compressed-kv-f16",
            Self::CompressedKvQ8 => "compressed-kv-q8",
            Self::MoeCrossBackend => "moe-cross-backend",
            Self::SyntheticMoeCrossBackend => "synthetic-moe-cross-backend",
        }
    }
}

impl fmt::Display for ProfileName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ProfileName {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let normalized = s.trim().to_ascii_lowercase().replace('_', "-");
        Self::ALL
            .iter()
            .copied()
            .find(|p| p.as_str() == normalized)
            .ok_or_else(|| format!("unknown correctness profile '{s}'"))
    }
}

/// Numerical acceptance thresholds for a correctness gate.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct ToleranceProfile {
    pub name: ProfileName,
    pub max_abs_diff: Option<f64>,
    pub kl_div_mean: Option<f64>,
    pub kl_div_max: Option<f64>,
    pub js_div_mean: Option<f64>,
    pub cosine_sim_min: Option<f64>,
    pub top1_agree_rate: Option<f64>,
    pub delta_ppl_rel: Option<f64>,
}

impl ToleranceProfile {
    /// Return the built-in threshold preset for `name`.
    pub fn for_name(name: ProfileName) -> Self {
        match name {
            ProfileName::ExactSameBackend => Self {
                name,
                max_abs_diff: Some(1e-4),
                kl_div_mean: None,
                kl_div_max: Some(1e-6),
                js_div_mean: None,
                cosine_sim_min: None,
                top1_agree_rate: Some(1.0),
                delta_ppl_rel: None,
            },
            ProfileName::BatchedDecodeGpuF32 => Self {
                name,
                max_abs_diff: Some(1e-3),
                kl_div_mean: None,
                kl_div_max: Some(1e-4),
                js_div_mean: None,
                cosine_sim_min: Some(0.999),
                top1_agree_rate: None,
                delta_ppl_rel: None,
            },
            ProfileName::BatchedDecodeGpuCompressed => Self {
                name,
                max_abs_diff: Some(2e-3),
                kl_div_mean: None,
                kl_div_max: Some(1e-4),
                js_div_mean: None,
                cosine_sim_min: Some(0.999),
                top1_agree_rate: None,
                delta_ppl_rel: None,
            },
            ProfileName::CrossBackendF32 => Self {
                name,
                max_abs_diff: None,
                kl_div_mean: Some(1e-4),
                kl_div_max: Some(1e-3),
                js_div_mean: None,
                cosine_sim_min: Some(0.999),
                top1_agree_rate: Some(0.95),
                delta_ppl_rel: Some(0.001),
            },
            ProfileName::CompressedKvF16 => Self {
                name,
                max_abs_diff: None,
                kl_div_mean: Some(1e-3),
                kl_div_max: Some(1e-2),
                js_div_mean: None,
                cosine_sim_min: Some(0.995),
                top1_agree_rate: None,
                delta_ppl_rel: Some(0.002),
            },
            ProfileName::CompressedKvQ8 => Self {
                name,
                max_abs_diff: None,
                kl_div_mean: Some(5e-3),
                kl_div_max: Some(5e-2),
                js_div_mean: None,
                cosine_sim_min: Some(0.99),
                top1_agree_rate: None,
                delta_ppl_rel: Some(0.01),
            },
            ProfileName::MoeCrossBackend => Self {
                name,
                max_abs_diff: None,
                kl_div_mean: None,
                kl_div_max: None,
                js_div_mean: Some(2e-2),
                cosine_sim_min: Some(0.985),
                top1_agree_rate: None,
                delta_ppl_rel: Some(0.015),
            },
            ProfileName::SyntheticMoeCrossBackend => Self {
                name,
                max_abs_diff: None,
                kl_div_mean: None,
                kl_div_max: None,
                js_div_mean: Some(0.15),
                cosine_sim_min: Some(0.85),
                top1_agree_rate: None,
                delta_ppl_rel: None,
            },
        }
    }
}

/// Outcome of checking [`LogitMetrics`] against a [`ToleranceProfile`].
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum GateVerdict {
    Pass,
    Fail { reasons: Vec<String> },
}

/// Streaming accumulator for row-wise reference vs. candidate logit comparison.
#[derive(Debug, Clone)]
pub struct LogitAccumulator {
    rows_scored: usize,
    non_finite_candidate: usize,
    non_finite_reference: usize,
    kl_div_sum: f64,
    kl_div_max: f64,
    js_div_sum: f64,
    js_div_max: f64,
    cosine_sim_sum: f64,
    cosine_sim_min: f64,
    max_abs_diff: f64,
    rms_diff_max: f64,
    top1_agree_count: usize,
    top5_overlap_sum: f64,
    delta_nll_sum: f64,
    delta_nll_max: f64,
    delta_nll_count: usize,
    greedy_hasher: Sha256,
    ref_log_probs: Vec<f64>,
    cand_log_probs: Vec<f64>,
}

impl Default for LogitAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

impl LogitAccumulator {
    /// Create an empty logit comparison accumulator.
    pub fn new() -> Self {
        Self {
            rows_scored: 0,
            non_finite_candidate: 0,
            non_finite_reference: 0,
            kl_div_sum: 0.0,
            kl_div_max: 0.0,
            js_div_sum: 0.0,
            js_div_max: 0.0,
            cosine_sim_sum: 0.0,
            cosine_sim_min: f64::INFINITY,
            max_abs_diff: 0.0,
            rms_diff_max: 0.0,
            top1_agree_count: 0,
            top5_overlap_sum: 0.0,
            delta_nll_sum: 0.0,
            delta_nll_max: f64::NEG_INFINITY,
            delta_nll_count: 0,
            greedy_hasher: Sha256::new(),
            ref_log_probs: Vec::new(),
            cand_log_probs: Vec::new(),
        }
    }

    /// Compare one reference/candidate logit row and optionally score `target` NLL delta.
    pub fn push_row(
        &mut self,
        reference: &[f32],
        candidate: &[f32],
        target: Option<u32>,
    ) -> Result<(), &'static str> {
        if reference.is_empty() || candidate.is_empty() {
            return Err("logit row must not be empty");
        }
        if reference.len() != candidate.len() {
            return Err("logit row length mismatch");
        }

        let ref_finite = reference.iter().all(|v| v.is_finite());
        let cand_finite = candidate.iter().all(|v| v.is_finite());
        if !ref_finite {
            self.non_finite_reference += 1;
        }
        if !cand_finite {
            self.non_finite_candidate += 1;
        }
        if !ref_finite || !cand_finite {
            return Ok(());
        }

        log_softmax_into(reference, &mut self.ref_log_probs);
        log_softmax_into(candidate, &mut self.cand_log_probs);

        let (kl_div, js_div) =
            divergences(&self.ref_log_probs, &self.cand_log_probs);
        let cosine_sim = cosine_similarity(reference, candidate);
        let (row_max_abs, row_rms) = diff_norms(reference, candidate);

        let ref_top = top_k_indices(reference);
        let cand_top = top_k_indices(candidate);
        let k = ref_top.len();
        debug_assert_eq!(k, cand_top.len());

        let top1_agree = usize::from(ref_top[0] == cand_top[0]);
        let overlap = ref_top
            .iter()
            .filter(|id| cand_top.contains(id))
            .count();
        let top5_overlap = overlap as f64 / k as f64;

        self.greedy_hasher
            .update((cand_top[0] as u32).to_le_bytes());

        self.rows_scored += 1;
        self.kl_div_sum += kl_div;
        self.kl_div_max = self.kl_div_max.max(kl_div);
        self.js_div_sum += js_div;
        self.js_div_max = self.js_div_max.max(js_div);
        self.cosine_sim_sum += cosine_sim;
        self.cosine_sim_min = self.cosine_sim_min.min(cosine_sim);
        self.max_abs_diff = self.max_abs_diff.max(row_max_abs);
        self.rms_diff_max = self.rms_diff_max.max(row_rms);
        self.top1_agree_count += top1_agree;
        self.top5_overlap_sum += top5_overlap;

        if let Some(tok) = target {
            if let (Some(ref_nll), Some(cand_nll)) =
                (crate::ppl::nll(reference, tok), crate::ppl::nll(candidate, tok))
            {
                let delta = cand_nll - ref_nll;
                self.delta_nll_sum += delta;
                self.delta_nll_max = self.delta_nll_max.max(delta);
                self.delta_nll_count += 1;
            }
        }

        Ok(())
    }

    /// Finalize accumulated rows into summary [`LogitMetrics`].
    pub fn finish(self) -> LogitMetrics {
        let rows = self.rows_scored;
        let (kl_div_mean, js_div_mean, cosine_sim_mean, cosine_sim_min, top1_agree_rate, top5_overlap_rate) =
            if rows > 0 {
                let n = rows as f64;
                (
                    self.kl_div_sum / n,
                    self.js_div_sum / n,
                    self.cosine_sim_sum / n,
                    self.cosine_sim_min,
                    self.top1_agree_count as f64 / n,
                    self.top5_overlap_sum / n,
                )
            } else {
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            };

        let (delta_nll_mean, delta_nll_max) = if self.delta_nll_count > 0 {
            (
                Some(self.delta_nll_sum / self.delta_nll_count as f64),
                Some(self.delta_nll_max),
            )
        } else {
            (None, None)
        };

        LogitMetrics {
            rows_scored: rows,
            non_finite_candidate: self.non_finite_candidate,
            non_finite_reference: self.non_finite_reference,
            kl_div_mean,
            kl_div_max: self.kl_div_max,
            js_div_mean,
            js_div_max: self.js_div_max,
            cosine_sim_min,
            cosine_sim_mean,
            max_abs_diff: self.max_abs_diff,
            rms_diff_max: self.rms_diff_max,
            top1_agree_rate,
            top5_overlap_rate,
            delta_nll_mean,
            delta_nll_max,
            greedy_sha256: format!("{:x}", self.greedy_hasher.finalize()),
        }
    }
}

/// Evaluate [`LogitMetrics`] against a [`ToleranceProfile`].
///
/// Non-finite reference or candidate rows fail unconditionally under every profile.
/// `delta_nll_mean` and `delta_nll_max` are informational-only here.
pub fn evaluate_logits(metrics: &LogitMetrics, profile: &ToleranceProfile) -> GateVerdict {
    let mut reasons = Vec::new();

    if metrics.non_finite_candidate > 0 {
        reasons.push(format!(
            "non_finite_candidate={} (must be 0)",
            metrics.non_finite_candidate
        ));
    }
    if metrics.non_finite_reference > 0 {
        reasons.push(format!(
            "non_finite_reference={} (must be 0)",
            metrics.non_finite_reference
        ));
    }
    if metrics.rows_scored == 0 {
        reasons.push("rows_scored=0 (no finite rows scored)".to_string());
    }

    if let Some(limit) = profile.max_abs_diff {
        if !(metrics.max_abs_diff <= limit) {
            reasons.push(format!(
                "max_abs_diff={:.6e} > {limit:.6e}",
                metrics.max_abs_diff
            ));
        }
    }
    if let Some(limit) = profile.kl_div_mean {
        if !(metrics.kl_div_mean <= limit) {
            reasons.push(format!(
                "kl_div_mean={:.6e} > {limit:.6e}",
                metrics.kl_div_mean
            ));
        }
    }
    if let Some(limit) = profile.kl_div_max {
        if !(metrics.kl_div_max <= limit) {
            reasons.push(format!(
                "kl_div_max={:.6e} > {limit:.6e}",
                metrics.kl_div_max
            ));
        }
    }
    if let Some(limit) = profile.js_div_mean {
        if !(metrics.js_div_mean <= limit) {
            reasons.push(format!(
                "js_div_mean={:.6e} > {limit:.6e}",
                metrics.js_div_mean
            ));
        }
    }
    if let Some(limit) = profile.cosine_sim_min {
        if !(metrics.cosine_sim_min >= limit) {
            reasons.push(format!(
                "cosine_sim_min={:.6} < {limit:.6}",
                metrics.cosine_sim_min
            ));
        }
    }
    if let Some(limit) = profile.top1_agree_rate {
        if !(metrics.top1_agree_rate >= limit) {
            reasons.push(format!(
                "top1_agree_rate={:.6} < {limit:.6}",
                metrics.top1_agree_rate
            ));
        }
    }

    if reasons.is_empty() {
        GateVerdict::Pass
    } else {
        GateVerdict::Fail { reasons }
    }
}

/// Shift by row max in `f64` before exponentiating so extreme magnitudes stay well-conditioned.
fn log_softmax_into(logits: &[f32], out: &mut Vec<f64>) {
    out.clear();
    out.reserve(logits.len());

    let mut max_val = f64::NEG_INFINITY;
    for &v in logits {
        let vf = v as f64;
        if vf > max_val {
            max_val = vf;
        }
    }

    let mut sum_exp = 0.0f64;
    for &v in logits {
        let shifted = (v as f64) - max_val;
        sum_exp += shifted.exp();
        out.push(shifted);
    }

    let log_sum_exp = sum_exp.ln();
    for lp in out.iter_mut() {
        *lp -= log_sum_exp;
    }
}

fn divergences(ref_log_probs: &[f64], cand_log_probs: &[f64]) -> (f64, f64) {
    let mut kl = 0.0f64;
    let mut js = 0.0f64;

    for (&lr, &lc) in ref_log_probs.iter().zip(cand_log_probs.iter()) {
        let p_ref = lr.exp();
        if p_ref > 0.0 {
            kl += p_ref * (lr - lc);
        }

        let p_cand = lc.exp();
        if p_ref > 0.0 || p_cand > 0.0 {
            // Compute ln((p_ref + p_cand) / 2) in log-space so lr == lc gives exact 0.0.
            let hi = lr.max(lc);
            let lo = lr.min(lc);
            let log_m = hi + (lo - hi).exp().ln_1p() - std::f64::consts::LN_2;
            if p_ref > 0.0 {
                js += p_ref * (lr - log_m);
            }
            if p_cand > 0.0 {
                js += p_cand * (lc - log_m);
            }
        }
    }

    (kl.max(0.0), (0.5 * js).max(0.0))
}

fn cosine_similarity(reference: &[f32], candidate: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut norm_r_sq = 0.0f64;
    let mut norm_c_sq = 0.0f64;

    for (&r, &c) in reference.iter().zip(candidate.iter()) {
        let rf = r as f64;
        let cf = c as f64;
        dot += rf * cf;
        norm_r_sq += rf * rf;
        norm_c_sq += cf * cf;
    }

    if norm_r_sq == 0.0 && norm_c_sq == 0.0 {
        1.0
    } else if norm_r_sq == 0.0 || norm_c_sq == 0.0 {
        0.0
    } else if reference == candidate {
        1.0
    } else {
        (dot / (norm_r_sq.sqrt() * norm_c_sq.sqrt())).clamp(-1.0, 1.0)
    }
}

fn diff_norms(reference: &[f32], candidate: &[f32]) -> (f64, f64) {
    let mut max_abs = 0.0f64;
    let mut sq_sum = 0.0f64;

    for (&r, &c) in reference.iter().zip(candidate.iter()) {
        let diff = (r as f64) - (c as f64);
        let abs_diff = diff.abs();
        if abs_diff > max_abs {
            max_abs = abs_diff;
        }
        sq_sum += diff * diff;
    }

    let rms = (sq_sum / reference.len() as f64).sqrt();
    (max_abs, rms)
}

/// Top `min(5, len)` token IDs ordered by descending value, breaking ties by lowest index.
fn top_k_indices(logits: &[f32]) -> Vec<usize> {
    let k = logits.len().min(5);
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(k);

    let better = |a: (usize, f32), b: (usize, f32)| -> bool {
        a.1 > b.1 || (a.1 == b.1 && a.0 < b.0)
    };

    for (idx, &val) in logits.iter().enumerate() {
        let entry = (idx, val);
        if top.len() < k {
            top.push(entry);
            let mut j = top.len() - 1;
            while j > 0 && better(top[j], top[j - 1]) {
                top.swap(j, j - 1);
                j -= 1;
            }
        } else if better(entry, top[k - 1]) {
            top[k - 1] = entry;
            let mut j = k - 1;
            while j > 0 && better(top[j], top[j - 1]) {
                top.swap(j, j - 1);
                j -= 1;
            }
        }
    }

    top.into_iter().map(|(idx, _)| idx).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::ValueEnum;
    use sha2::{Digest, Sha256};

    fn sha256_ids(ids: &[u32]) -> String {
        let mut h = Sha256::new();
        for &id in ids {
            h.update(id.to_le_bytes());
        }
        format!("{:x}", h.finalize())
    }

    #[test]
    fn identical_rows_zero_divergence() {
        let mut acc1 = LogitAccumulator::new();
        acc1.push_row(&[0.5, 2.0, -1.0, 0.0, 1.5, 0.1], &[0.5, 2.0, -1.0, 0.0, 1.5, 0.1], Some(1))
            .unwrap();
        acc1.push_row(&[-3.0, 0.0, 4.0, 1.0, 2.0, -0.5], &[-3.0, 0.0, 4.0, 1.0, 2.0, -0.5], Some(2))
            .unwrap();
        let m1 = acc1.finish();

        let mut acc2 = LogitAccumulator::new();
        acc2.push_row(&[0.5, 2.0, -1.0, 0.0, 1.5, 0.1], &[0.5, 2.0, -1.0, 0.0, 1.5, 0.1], Some(1))
            .unwrap();
        acc2.push_row(&[-3.0, 0.0, 4.0, 1.0, 2.0, -0.5], &[-3.0, 0.0, 4.0, 1.0, 2.0, -0.5], Some(2))
            .unwrap();
        let m2 = acc2.finish();

        assert_eq!(m1.rows_scored, 2);
        assert_eq!(m1.non_finite_candidate, 0);
        assert_eq!(m1.non_finite_reference, 0);
        assert_eq!(m1.kl_div_mean, 0.0);
        assert_eq!(m1.kl_div_max, 0.0);
        assert_eq!(m1.js_div_mean, 0.0);
        assert_eq!(m1.js_div_max, 0.0);
        assert_eq!(m1.cosine_sim_min, 1.0);
        assert_eq!(m1.cosine_sim_mean, 1.0);
        assert_eq!(m1.max_abs_diff, 0.0);
        assert_eq!(m1.rms_diff_max, 0.0);
        assert_eq!(m1.top1_agree_rate, 1.0);
        assert_eq!(m1.top5_overlap_rate, 1.0);
        assert_eq!(m1.delta_nll_mean, Some(0.0));
        assert_eq!(m1.delta_nll_max, Some(0.0));
        assert_eq!(m1.greedy_sha256, sha256_ids(&[1, 2]));
        assert_eq!(m1.greedy_sha256, m2.greedy_sha256);
        assert_eq!(
            evaluate_logits(&m1, &ToleranceProfile::for_name(ProfileName::ExactSameBackend)),
            GateVerdict::Pass
        );
    }

    #[test]
    fn nan_and_inf_always_fail_every_profile() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut acc = LogitAccumulator::new();
            acc.push_row(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0], None).unwrap();
            acc.push_row(&[1.0, 2.0, 3.0], &[1.0, bad, 3.0], None).unwrap();
            let metrics = acc.finish();
            assert_eq!(metrics.non_finite_candidate, 1);
            assert_eq!(metrics.non_finite_reference, 0);

            for &name in ProfileName::ALL.iter() {
                let profile = ToleranceProfile::for_name(name);
                match evaluate_logits(&metrics, &profile) {
                    GateVerdict::Fail { reasons } => {
                        assert!(!reasons.is_empty(), "expected failure reason for {name:?}");
                    }
                    GateVerdict::Pass => panic!("expected {name:?} to fail on {bad}"),
                }
            }
        }

        let mut ref_bad = LogitAccumulator::new();
        ref_bad.push_row(&[1.0, f32::NAN, 3.0], &[1.0, 2.0, 3.0], None).unwrap();
        let ref_metrics = ref_bad.finish();
        assert_eq!(ref_metrics.non_finite_reference, 1);
        assert!(matches!(
            evaluate_logits(
                &ref_metrics,
                &ToleranceProfile::for_name(ProfileName::SyntheticMoeCrossBackend)
            ),
            GateVerdict::Fail { .. }
        ));
    }

    #[test]
    fn degenerate_and_extreme_logits() {
        // All-equal [2.0; 8]
        let mut eq_acc = LogitAccumulator::new();
        eq_acc.push_row(&[2.0; 8], &[2.0; 8], None).unwrap();
        let eq_m = eq_acc.finish();
        assert_eq!(eq_m.kl_div_mean, 0.0);
        assert_eq!(eq_m.js_div_mean, 0.0);
        assert_eq!(eq_m.cosine_sim_min, 1.0);
        assert_eq!(eq_m.top1_agree_rate, 1.0);
        assert_eq!(eq_m.top5_overlap_rate, 1.0);
        assert_eq!(eq_m.greedy_sha256, sha256_ids(&[0]));

        // Shifted extreme [1e30, 1e30 - 1.0, 1e30 - 2.0, ...]
        let extreme = [1e30_f32, 1e30_f32 - 1.0, 1e30_f32 - 2.0, 1e30_f32 - 3.0];
        let mut ext_acc = LogitAccumulator::new();
        ext_acc.push_row(&extreme, &extreme, Some(0)).unwrap();
        let ext_m = ext_acc.finish();
        assert_eq!(ext_m.kl_div_mean, 0.0);
        assert_eq!(ext_m.js_div_mean, 0.0);
        assert_eq!(ext_m.cosine_sim_min, 1.0);
        assert!(ext_m.delta_nll_mean.unwrap().is_finite());

        // Extreme logits that differ, ensuring no overflow/NaN
        let mut ext_diff = LogitAccumulator::new();
        ext_diff
            .push_row(&[1e30_f32, 0.0, 0.0, 0.0], &[1e30_f32, 1.0, 0.0, 0.0], None)
            .unwrap();
        let ext_diff_m = ext_diff.finish();
        assert!(ext_diff_m.kl_div_mean.is_finite());
        assert!(ext_diff_m.js_div_mean.is_finite());
        assert!(ext_diff_m.cosine_sim_min.is_finite());

        // Zero-norm [0.0; 4]: both zero -> 1.0, one zero -> 0.0, never NaN
        let mut zero_both = LogitAccumulator::new();
        zero_both.push_row(&[0.0; 4], &[0.0; 4], None).unwrap();
        let zb_m = zero_both.finish();
        assert_eq!(zb_m.cosine_sim_min, 1.0);
        assert!(!zb_m.cosine_sim_min.is_nan());

        let mut zero_one = LogitAccumulator::new();
        zero_one.push_row(&[0.0; 4], &[1.0, 0.0, 0.0, 0.0], None).unwrap();
        let zo_m = zero_one.finish();
        assert_eq!(zo_m.cosine_sim_min, 0.0);
        assert!(!zo_m.cosine_sim_min.is_nan());

        // Tied argmax [1.0, 1.0, 0.0] picks lowest index 0 for greedy_sha256
        let mut tie_acc = LogitAccumulator::new();
        tie_acc.push_row(&[1.0, 1.0, 0.0], &[1.0, 1.0, 0.0], None).unwrap();
        let tie_m = tie_acc.finish();
        assert_eq!(tie_m.greedy_sha256, sha256_ids(&[0]));
        assert_eq!(tie_m.top5_overlap_rate, 1.0);
    }

    #[test]
    fn tolerance_profile_thresholds() {
        let p = ToleranceProfile::for_name(ProfileName::ExactSameBackend);
        assert_eq!(p.max_abs_diff, Some(1e-4));
        assert_eq!(p.kl_div_mean, None);
        assert_eq!(p.kl_div_max, Some(1e-6));
        assert_eq!(p.js_div_mean, None);
        assert_eq!(p.cosine_sim_min, None);
        assert_eq!(p.top1_agree_rate, Some(1.0));
        assert_eq!(p.delta_ppl_rel, None);

        let p = ToleranceProfile::for_name(ProfileName::BatchedDecodeGpuF32);
        assert_eq!(p.max_abs_diff, Some(1e-3));
        assert_eq!(p.kl_div_mean, None);
        assert_eq!(p.kl_div_max, Some(1e-4));
        assert_eq!(p.js_div_mean, None);
        assert_eq!(p.cosine_sim_min, Some(0.999));
        assert_eq!(p.top1_agree_rate, None);
        assert_eq!(p.delta_ppl_rel, None);

        let p = ToleranceProfile::for_name(ProfileName::BatchedDecodeGpuCompressed);
        assert_eq!(p.max_abs_diff, Some(2e-3));
        assert_eq!(p.kl_div_mean, None);
        assert_eq!(p.kl_div_max, Some(1e-4));
        assert_eq!(p.js_div_mean, None);
        assert_eq!(p.cosine_sim_min, Some(0.999));
        assert_eq!(p.top1_agree_rate, None);
        assert_eq!(p.delta_ppl_rel, None);

        let p = ToleranceProfile::for_name(ProfileName::CrossBackendF32);
        assert_eq!(p.max_abs_diff, None);
        assert_eq!(p.kl_div_mean, Some(1e-4));
        assert_eq!(p.kl_div_max, Some(1e-3));
        assert_eq!(p.js_div_mean, None);
        assert_eq!(p.cosine_sim_min, Some(0.999));
        assert_eq!(p.top1_agree_rate, Some(0.95));
        assert_eq!(p.delta_ppl_rel, Some(0.001));

        let p = ToleranceProfile::for_name(ProfileName::CompressedKvF16);
        assert_eq!(p.max_abs_diff, None);
        assert_eq!(p.kl_div_mean, Some(1e-3));
        assert_eq!(p.kl_div_max, Some(1e-2));
        assert_eq!(p.js_div_mean, None);
        assert_eq!(p.cosine_sim_min, Some(0.995));
        assert_eq!(p.top1_agree_rate, None);
        assert_eq!(p.delta_ppl_rel, Some(0.002));

        let p = ToleranceProfile::for_name(ProfileName::CompressedKvQ8);
        assert_eq!(p.max_abs_diff, None);
        assert_eq!(p.kl_div_mean, Some(5e-3));
        assert_eq!(p.kl_div_max, Some(5e-2));
        assert_eq!(p.js_div_mean, None);
        assert_eq!(p.cosine_sim_min, Some(0.99));
        assert_eq!(p.top1_agree_rate, None);
        assert_eq!(p.delta_ppl_rel, Some(0.01));

        let p = ToleranceProfile::for_name(ProfileName::MoeCrossBackend);
        assert_eq!(p.max_abs_diff, None);
        assert_eq!(p.kl_div_mean, None);
        assert_eq!(p.kl_div_max, None);
        assert_eq!(p.js_div_mean, Some(2e-2));
        assert_eq!(p.cosine_sim_min, Some(0.985));
        assert_eq!(p.top1_agree_rate, None);
        assert_eq!(p.delta_ppl_rel, Some(0.015));

        let p = ToleranceProfile::for_name(ProfileName::SyntheticMoeCrossBackend);
        assert_eq!(p.max_abs_diff, None);
        assert_eq!(p.kl_div_mean, None);
        assert_eq!(p.kl_div_max, None);
        assert_eq!(p.js_div_mean, Some(0.15));
        assert_eq!(p.cosine_sim_min, Some(0.85));
        assert_eq!(p.top1_agree_rate, None);
        assert_eq!(p.delta_ppl_rel, None);

        // Kebab and snake parsing via as_str(), FromStr, and clap::ValueEnum
        for &variant in ProfileName::ALL.iter() {
            let kebab = variant.as_str();
            let snake = kebab.replace('-', "_");
            assert_eq!(kebab.parse::<ProfileName>().unwrap(), variant);
            assert_eq!(snake.parse::<ProfileName>().unwrap(), variant);
            assert_eq!(<ProfileName as ValueEnum>::from_str(kebab, false).unwrap(), variant);
            assert_eq!(<ProfileName as ValueEnum>::from_str(&snake, false).unwrap(), variant);
        }
    }

    #[test]
    fn empty_and_mismatched_rows_return_err() {
        let mut acc = LogitAccumulator::new();
        assert!(acc.push_row(&[], &[], None).is_err());
        assert!(acc.push_row(&[1.0, 2.0], &[1.0], None).is_err());
    }

    #[test]
    fn top5_tie_break_and_partial_overlap() {
        // Vocab 7: ref top-5 by lowest-ID tie break is [0, 1, 2, 3, 4].
        let ref_row = [5.0, 5.0, 4.0, 3.0, 2.0, 2.0, 1.0];
        // Cand shifts index 5 above index 4 and flips top-1 tie to index 1:
        // top-5 is [1, 0, 2, 3, 5] -> 4/5 overlap with ref, top-1 disagrees.
        let cand_row = [4.9, 5.0, 4.0, 3.0, 1.0, 2.5, 0.5];

        let mut acc = LogitAccumulator::new();
        acc.push_row(&ref_row, &cand_row, None).unwrap();
        let m = acc.finish();
        assert_eq!(m.top1_agree_rate, 0.0);
        assert!((m.top5_overlap_rate - 0.8).abs() < 1e-12);
        assert_eq!(m.greedy_sha256, sha256_ids(&[1]));
    }

    #[test]
    fn evaluate_logits_checks_thresholds_and_ignores_delta_nll() {
        let metrics = LogitMetrics {
            rows_scored: 2,
            non_finite_candidate: 0,
            non_finite_reference: 0,
            kl_div_mean: 5e-5,
            kl_div_max: 5e-7,
            js_div_mean: 1e-6,
            js_div_max: 1e-6,
            cosine_sim_min: 0.9999,
            cosine_sim_mean: 0.99995,
            max_abs_diff: 5e-5,
            rms_diff_max: 2e-5,
            top1_agree_rate: 1.0,
            top5_overlap_rate: 1.0,
            delta_nll_mean: Some(5.0),
            delta_nll_max: Some(10.0),
            greedy_sha256: sha256_ids(&[0, 1]),
        };

        assert_eq!(
            evaluate_logits(&metrics, &ToleranceProfile::for_name(ProfileName::ExactSameBackend)),
            GateVerdict::Pass
        );

        let mut bad = metrics.clone();
        bad.max_abs_diff = 2e-4;
        assert!(matches!(
            evaluate_logits(&bad, &ToleranceProfile::for_name(ProfileName::ExactSameBackend)),
            GateVerdict::Fail { .. }
        ));

        let empty = LogitAccumulator::new().finish();
        assert!(matches!(
            evaluate_logits(&empty, &ToleranceProfile::for_name(ProfileName::SyntheticMoeCrossBackend)),
            GateVerdict::Fail { .. }
        ));
    }
}
