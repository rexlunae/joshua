//! Speculative token generation (draft-and-verify decoding).
//!
//! A single-token decode step is dominated by reading the weights (and, for a
//! sparse MoE model, faulting in the routed experts), not by arithmetic.
//! Speculative decoding exploits that: a cheap *drafter* proposes the next
//! `k` tokens, the target model scores all of them in **one** forward pass of
//! `k + 1` tokens, and every prefix of the draft that the target agrees with
//! is emitted at once.  A rejected token is replaced by a correction sampled
//! from the target, and the KV cache is truncated back to the accepted
//! prefix, so the output is exactly what plain decoding would produce:
//!
//! * greedy (`temperature <= 0`) — a draft token is accepted iff it is the
//!   target's argmax, so the text is token-for-token identical;
//! * sampled — the target token is drawn with the same position-keyed
//!   `(seed, position)` stream plain decoding uses; a draft is accepted only
//!   when it matches that token, and otherwise the target token corrects it.
//!   The emitted tokens are therefore identical to plain decoding for a fixed
//!   seed, not merely identically distributed.  [`TokenDist::sample`] and
//!   [`verify_token`] keep the standard distribution-preserving residual
//!   sampler for callers that own an RNG.
//!
//! The drafter here is **prompt lookup** ([`NgramDrafter`]): it finds the most
//! recent earlier occurrence of the context's trailing n-gram and proposes the
//! tokens that followed it.  It needs no draft model and costs a hash lookup
//! per step, and it is very effective on the agentic workloads joshua targets
//! — code edits, tool-call arguments and summaries that quote the prompt
//! repeat long spans verbatim.
//!
//! The engine enables this only for sessions that can both score every
//! position of a multi-token input and truncate their KV cache (see
//! `QuantizedModel::supports_speculative`); everything else keeps the plain
//! one-token loop.
//!
//! A verification pass is not free.  On a sparse MoE model the `k + 1` rows
//! route to the union of their experts, so a pass can read several times the
//! expert bytes of a one-token step; when the drafts are mostly rejected it
//! produces fewer tokens per second than plain decoding.  [`SpeculationGate`]
//! measures both — seconds per plain step and tokens per second over
//! verification passes — and stops drafting while speculation is the slower
//! of the two, re-probing now and then (the cost-aware back-off DwarfStar's
//! and Strata's drafters use).  It changes only *when* drafts are tried, never
//! which tokens are emitted.

use rand::Rng;

use crate::error::{JoshuaError, Result};

/// Default maximum number of draft tokens verified per step.
pub const DEFAULT_MAX_DRAFT: usize = 8;
/// Most MTP drafts per step: each chained draft is one more sequential pass
/// through the block, and its acceptance falls with depth.
pub const MAX_MTP_DRAFT: usize = 7;
/// Most cached-experts drafts per step (see
/// [`crate::engine::EngineOptions::cached_draft`]): each draft is one more
/// sequential pass of the whole model, and the drafts drift from the full
/// model's picks with depth.
pub const MAX_CACHED_DRAFT: usize = 8;
/// Maximum verification block length (`1` current token + drafts) supported by
/// batched CUDA MoE verification. Covers MTP (`MAX_MTP_DRAFT + 1 = 8`),
/// cached-experts drafting (`MAX_CACHED_DRAFT + 1 = 9`), default prompt lookup
/// (`DEFAULT_MAX_DRAFT + 1 = 9`), and custom prompt-lookup drafts up to 15.
pub const MAX_VERIFY_TOKENS: usize = 16;
/// Default longest n-gram the drafter tries to match.
pub const DEFAULT_MAX_NGRAM: usize = 4;
/// Default shortest n-gram the drafter accepts as a match.
pub const DEFAULT_MIN_NGRAM: usize = 2;

/// Speculative decoding settings (see [`crate::EngineOptions::speculative`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeculativeConfig {
    /// Upper bound on draft tokens verified per forward pass.  The engine
    /// adapts the live draft length between 1 and this bound from the
    /// acceptance it observes.
    pub max_draft: usize,
    /// Longest trailing n-gram the drafter tries to match (tried first).
    pub max_ngram: usize,
    /// Shortest trailing n-gram accepted as a match.  `1` drafts more often
    /// at a lower acceptance rate.
    pub min_ngram: usize,
    /// Stop drafting while measured speculation is slower than plain
    /// decoding ([`SpeculationGate`]).  On by default; off drafts whenever
    /// the drafter has a match, as before.
    pub cost_gate: bool,
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self {
            max_draft: DEFAULT_MAX_DRAFT,
            max_ngram: DEFAULT_MAX_NGRAM,
            min_ngram: DEFAULT_MIN_NGRAM,
            cost_gate: true,
        }
    }
}

impl SpeculativeConfig {
    /// Settings with an explicit draft bound and the default n-gram range.
    pub fn with_max_draft(max_draft: usize) -> Self {
        Self {
            max_draft,
            ..Self::default()
        }
    }

    /// Clamp the settings into a usable range: at least one draft token and
    /// `1 <= min_ngram <= max_ngram`.
    pub fn normalized(self) -> Self {
        let min_ngram = self.min_ngram.max(1);
        Self {
            max_draft: self.max_draft.max(1),
            max_ngram: self.max_ngram.max(min_ngram),
            min_ngram,
            cost_gate: self.cost_gate,
        }
    }
}

/// Aggregate speculative-decoding counters (see
/// [`crate::Engine::speculative_stats`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpeculativeStats {
    /// Draft tokens sent to the target model for verification.
    pub drafted: u64,
    /// Draft tokens the target model accepted.
    pub accepted: u64,
    /// Multi-token verification passes run.
    pub verify_steps: u64,
}

impl SpeculativeStats {
    /// Fraction of drafted tokens that were accepted (0 when nothing was
    /// drafted).
    pub fn acceptance_rate(&self) -> f64 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.drafted as f64
        }
    }
}

// ─── Drafter ────────────────────────────────────────────────────────────────

/// Maximum total bytes across all n-gram hash tables in one [`NgramDrafter`].
/// Keeps memory strictly bounded even on 128K+ token contexts while staying
/// exact over typical working windows.
const MAX_INDEX_BYTES: usize = 4 * 1024 * 1024;
const MIN_TABLE_SLOTS: usize = 256;

#[derive(Clone, Copy, Default)]
struct NgramSlot {
    tag: u32,
    /// 1-based exclusive end position in `tokens`; `0` means empty.
    end: u32,
}

/// Flat open-addressed table keyed by exact n-gram slices in `tokens`.
/// Resolves hash collisions by comparing the underlying token slice so a
/// colliding n-gram never overwrites a distinct n-gram.
#[derive(Clone)]
struct FlatNgramTable {
    slots: Vec<NgramSlot>,
    len: usize,
    max_slots: usize,
}

impl FlatNgramTable {
    fn new(max_slots: usize) -> Self {
        Self {
            slots: Vec::new(),
            len: 0,
            max_slots: max_slots.max(MIN_TABLE_SLOTS),
        }
    }

    #[cfg(test)]
    fn byte_len(&self) -> usize {
        self.slots.capacity() * std::mem::size_of::<NgramSlot>()
    }

    fn clear(&mut self) {
        self.slots.fill(NgramSlot::default());
        self.len = 0;
    }

    fn ensure_cap(&mut self, desired_entries: usize) {
        if !self.slots.is_empty() {
            return;
        }
        let needed = desired_entries.saturating_mul(10) / 7 + 1;
        let cap = needed
            .next_power_of_two()
            .clamp(MIN_TABLE_SLOTS, self.max_slots);
        self.slots = vec![NgramSlot::default(); cap];
    }

    #[inline]
    fn get(&self, tokens: &[u32], n: usize, h: u64, suffix: &[u32]) -> Option<usize> {
        let cap = self.slots.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let tag = (h >> 32) as u32;
        let mut idx = (h as usize) & mask;
        loop {
            let s = self.slots[idx];
            if s.end == 0 {
                return None;
            }
            if s.tag == tag {
                let end = s.end as usize;
                if end >= n && end <= tokens.len() && &tokens[end - n..end] == suffix {
                    return Some(end);
                }
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Insert or update `(suffix -> end)`. Returns `false` if inserting a new
    /// entry would exceed `max_slots`'s 70% load bound (caller rotates).
    #[inline]
    fn insert_or_update(&mut self, tokens: &[u32], n: usize, h: u64, end: u32) -> bool {
        if self.slots.is_empty() {
            self.ensure_cap(MIN_TABLE_SLOTS / 2);
        }
        let suffix = &tokens[end as usize - n..end as usize];
        let tag = (h >> 32) as u32;
        loop {
            let mask = self.slots.len() - 1;
            let mut idx = (h as usize) & mask;
            loop {
                let s = self.slots[idx];
                if s.end == 0 {
                    // Check load factor before inserting a brand-new key.
                    if (self.len + 1) * 10 > self.slots.len() * 7 {
                        if self.slots.len() < self.max_slots {
                            self.grow(tokens, n);
                            break;
                        }
                        return false;
                    }
                    self.slots[idx] = NgramSlot { tag, end };
                    self.len += 1;
                    return true;
                }
                if s.tag == tag {
                    let prev_end = s.end as usize;
                    if prev_end >= n && &tokens[prev_end - n..prev_end] == suffix {
                        self.slots[idx].end = end;
                        return true;
                    }
                }
                idx = (idx + 1) & mask;
            }
        }
    }

    fn grow(&mut self, tokens: &[u32], n: usize) {
        let new_cap = (self.slots.len() * 2).min(self.max_slots);
        let mask = new_cap - 1;
        let mut next = vec![NgramSlot::default(); new_cap];
        for s in &self.slots {
            if s.end == 0 {
                continue;
            }
            let end = s.end as usize;
            let h = hash_ngram(&tokens[end - n..end]);
            let mut idx = (h as usize) & mask;
            while next[idx].end != 0 {
                idx = (idx + 1) & mask;
            }
            next[idx] = *s;
        }
        self.slots = next;
    }
}

/// Two-generation bounded O(1) n-gram index: `current` holds the newest keys
/// and rotates into `previous` when its bounded slot table fills, so memory
/// stays strictly capped while recent occurrences always win.
#[derive(Clone)]
struct BoundedNgramIndex {
    current: FlatNgramTable,
    previous: FlatNgramTable,
}

impl BoundedNgramIndex {
    fn new(max_slots_per_gen: usize) -> Self {
        Self {
            current: FlatNgramTable::new(max_slots_per_gen),
            previous: FlatNgramTable::new(max_slots_per_gen),
        }
    }

    fn preallocate(&mut self, entries: usize) {
        self.current.ensure_cap(entries);
    }

    #[cfg(test)]
    fn byte_len(&self) -> usize {
        self.current.byte_len() + self.previous.byte_len()
    }

    #[inline]
    fn get(&self, tokens: &[u32], n: usize, h: u64, suffix: &[u32]) -> Option<usize> {
        self.current
            .get(tokens, n, h, suffix)
            .or_else(|| self.previous.get(tokens, n, h, suffix))
    }

    #[inline]
    fn insert(&mut self, tokens: &[u32], n: usize, h: u64, end: u32) {
        if !self.current.insert_or_update(tokens, n, h, end) {
            std::mem::swap(&mut self.previous, &mut self.current);
            self.current.clear();
            let ok = self.current.insert_or_update(tokens, n, h, end);
            debug_assert!(ok, "freshly cleared table must accept insert");
        }
    }
}

/// Prompt-lookup drafter: proposes the continuation of the most recent
/// earlier occurrence of the context's trailing n-gram.
///
/// The context is the prompt followed by every emitted token.  A bounded
/// open-addressed index from each n-gram (for every `n` in
/// `min_ngram..=max_ngram`) to the position just past its latest occurrence is
/// maintained incrementally, so drafting costs `O(max_ngram)` flat table
/// lookups per step with bounded memory instead of scanning the context.  The
/// n-gram ending at the very end of the context is indexed only once another
/// token follows it, so a lookup never finds the suffix itself.
pub struct NgramDrafter {
    config: SpeculativeConfig,
    tokens: Vec<u32>,
    /// One bounded two-generation table per n-gram length (`index[n - min_ngram]`).
    index: Vec<BoundedNgramIndex>,
    /// Number of end positions indexed so far (positions `1..=indexed`).
    indexed: usize,
}

impl NgramDrafter {
    /// A drafter over `context` (typically the prompt tokens).
    pub fn new(config: SpeculativeConfig, context: &[u32]) -> Self {
        let config = config.normalized();
        let n_maps = config.max_ngram - config.min_ngram + 1;
        let max_slots_per_gen = floor_pow2(
            MAX_INDEX_BYTES / (n_maps.saturating_mul(2 * std::mem::size_of::<NgramSlot>())).max(1),
        )
        .max(MIN_TABLE_SLOTS);
        Self {
            config,
            tokens: context.to_vec(),
            index: vec![BoundedNgramIndex::new(max_slots_per_gen); n_maps],
            indexed: 0,
        }
    }

    /// Append an emitted token to the context.
    pub fn push(&mut self, token: u32) {
        self.tokens.push(token);
    }

    /// The context the drafter matches against.
    pub fn context(&self) -> &[u32] {
        &self.tokens
    }

    /// Propose `max_tokens` tokens continuing the context, or none when no
    /// trailing n-gram of at least `min_ngram` tokens has occurred before.
    pub fn draft(&mut self, max_tokens: usize) -> Vec<u32> {
        let mut draft = Vec::new();
        self.draft_into(max_tokens, &mut draft);
        draft
    }

    /// Replace `draft` with the next proposal, retaining its allocation.
    pub fn draft_into(&mut self, max_tokens: usize, draft: &mut Vec<u32>) {
        draft.clear();
        if max_tokens == 0 {
            return;
        }
        self.index_pending();
        let len = self.tokens.len();
        let cfg = self.config;
        for n in (cfg.min_ngram..=cfg.max_ngram).rev() {
            if n > len {
                continue;
            }
            let suffix = &self.tokens[len - n..];
            let h = hash_ngram(suffix);
            let Some(end) = self.index[n - cfg.min_ngram].get(&self.tokens, n, h, suffix) else {
                continue;
            };
            if end < n || end >= len {
                continue;
            }
            // Continue from the match.  When the continuation runs into the
            // end of the context it carries on through the draft itself, so
            // a periodic tail (`x y x y` → `x y x y …`) drafts a full run
            // instead of a single token.
            draft.reserve(max_tokens);
            for j in 0..max_tokens {
                let i = end + j;
                let t = if i < len { self.tokens[i] } else { draft[i - len] };
                draft.push(t);
            }
            return;
        }
    }

    /// Index every n-gram ending before the last context position.
    fn index_pending(&mut self) {
        let len = self.tokens.len();
        if self.indexed == 0 && len > 1 {
            let pending = len - 1;
            for table in &mut self.index {
                table.preallocate(pending);
            }
        }
        // End positions `1..len` are safe to index; `len` itself (the
        // suffix being looked up) is not.
        while self.indexed + 1 < len {
            let end = self.indexed + 1;
            if let Ok(end_u32) = u32::try_from(end) {
                for n in self.config.min_ngram..=self.config.max_ngram {
                    if n > end {
                        break;
                    }
                    let h = hash_ngram(&self.tokens[end - n..end]);
                    // Later occurrences overwrite earlier ones: the most recent
                    // match is the best predictor of what comes next.
                    self.index[n - self.config.min_ngram].insert(&self.tokens, n, h, end_u32);
                }
            }
            self.indexed = end;
        }
    }

    #[cfg(test)]
    fn index_bytes(&self) -> usize {
        self.index.iter().map(BoundedNgramIndex::byte_len).sum()
    }
}

fn floor_pow2(x: usize) -> usize {
    if x == 0 {
        0
    } else {
        1usize << (usize::BITS - 1 - x.leading_zeros())
    }
}

/// Fast word-at-a-time hash over token ids with SplitMix64 avalanche.
#[inline]
fn hash_ngram(tokens: &[u32]) -> u64 {
    let mut h: u64 = (tokens.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for &t in tokens {
        h ^= (t as u64).wrapping_add(0x517C_C1B7_2722_0A95);
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 27;
    }
    h = (h ^ (h >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

// ─── Verification ───────────────────────────────────────────────────────────

/// The target model's next-token distribution after the request's sampling
/// transforms (repetition penalty, temperature, top-k, min-p, top-p).
#[derive(Debug, Clone, PartialEq)]
pub enum TokenDist {
    /// Deterministic choice (greedy decoding, or a degenerate distribution).
    Greedy(u32),
    /// Normalised probabilities over the vocabulary.
    Probs(Vec<f32>),
}

impl TokenDist {
    /// Draw a token.
    pub fn sample(&self, rng: &mut impl Rng) -> Result<u32> {
        self.as_ref().sample(rng)
    }

    pub(crate) fn as_ref(&self) -> TokenDistRef<'_> {
        match self {
            Self::Greedy(t) => TokenDistRef::Greedy(*t),
            Self::Probs(p) => TokenDistRef::Probs(p),
        }
    }
}

/// A distribution borrowed from a reusable sampling workspace.
#[derive(Debug, Clone, Copy)]
pub(crate) enum TokenDistRef<'a> {
    Greedy(u32),
    Probs(&'a [f32]),
}

impl TokenDistRef<'_> {
    pub(crate) fn sample(self, rng: &mut impl Rng) -> Result<u32> {
        // A greedy draw needs no randomness; keep the caller's RNG untouched
        // so a later sampled draw does not shift.
        match self {
            Self::Greedy(t) => Ok(t),
            Self::Probs(p) => sample_slice(p, None, rng.gen::<f64>()),
        }
    }

    /// Draw a token from `seed` and absolute `pos` only.
    ///
    /// Unlike a sequential RNG, the stream does not depend on how many drafts
    /// were verified before this position — enabling speculation, changing
    /// the draft length, or batching requests leaves the token at `pos`
    /// unchanged.  This is the engine's decode-time entry point.
    pub(crate) fn sample_at(self, seed: u64, pos: u64) -> Result<u32> {
        self.sample_with(splitmix_uniform(seed, pos, SAMPLE_STREAM))
    }

    fn sample_with(self, u: f64) -> Result<u32> {
        match self {
            Self::Greedy(t) => Ok(t),
            Self::Probs(p) => sample_slice(p, None, u),
        }
    }

    pub(crate) fn verify(self, draft: u32, rng: &mut impl Rng) -> Result<Verdict> {
        // As in `sample`, the deterministic path must not consume caller
        // randomness: verifying a greedy draft costs no draw.
        match self {
            Self::Greedy(t) => Ok(if t == draft {
                Verdict::Accept
            } else {
                Verdict::Reject(t)
            }),
            Self::Probs(_) => self.verify_with(draft, rng.gen::<f64>(), rng.gen::<f64>()),
        }
    }

    /// Verify `draft` against the exact token plain sampling would emit at
    /// `(seed, pos)`.
    ///
    /// Standard speculative sampling preserves the output *distribution*, but
    /// its accept and residual streams are independent of the plain sample's
    /// stream, so one fixed seed can take a different path.  The engine's
    /// contract is stronger: enabling speculation must not change the tokens.
    /// Draw the target with [`SAMPLE_STREAM`] — exactly what `sample_at` does —
    /// accept only a matching draft, and otherwise correct to that token.
    pub(crate) fn verify_at(self, draft: u32, seed: u64, pos: u64) -> Result<Verdict> {
        match self {
            Self::Greedy(t) => Ok(if t == draft {
                Verdict::Accept
            } else {
                Verdict::Reject(t)
            }),
            Self::Probs(p) => {
                let target = sample_slice(p, None, splitmix_uniform(seed, pos, SAMPLE_STREAM))?;
                Ok(if target == draft {
                    Verdict::Accept
                } else {
                    Verdict::Reject(target)
                })
            }
        }
    }

    fn verify_with(self, draft: u32, u_accept: f64, u_residual: f64) -> Result<Verdict> {
        match self {
            Self::Greedy(t) => Ok(if t == draft {
                Verdict::Accept
            } else {
                Verdict::Reject(t)
            }),
            Self::Probs(p) => {
                let p_draft = p.get(draft as usize).copied().unwrap_or(0.0) as f64;
                if p_draft > 0.0 && u_accept < p_draft {
                    return Ok(Verdict::Accept);
                }
                // Reject: sample proportional to `p` with `draft` removed,
                // without allocating a vocabulary-sized residual vector.
                if residual_total(p, draft) <= 0.0 {
                    // Only reachable through rounding when p(draft) ≈ 1.
                    return Ok(Verdict::Accept);
                }
                Ok(Verdict::Reject(sample_slice(p, Some(draft), u_residual)?))
            }
        }
    }
}

/// The random stream used by a decode step's plain sample (and therefore by
/// verification, which must reproduce it exactly).
const SAMPLE_STREAM: u64 = 0;

/// A SplitMix64 hash of `(seed, pos, stream)` mapped to `[0, 1)`.
///
/// Sampling from `(seed, position)` rather than a mutable RNG makes the token
/// stream reproducible across batch composition, backend, and speculative
/// draft policy.
pub(crate) fn splitmix_uniform(seed: u64, pos: u64, stream: u64) -> f64 {
    fn mix(mut z: u64) -> u64 {
        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    // Mix sequentially rather than xor-ing three independent hashes: xor is
    // commutative, so `(pos=0, stream=1)` and `(pos=1, stream=0)` would
    // collide.  Each step is a bijection for a fixed previous value, so the
    // whole map is injective in `(pos, stream)` for a fixed seed.
    let z = mix(mix(seed ^ pos.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ stream.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    // 53 bits is the full precision of an f64 mantissa; the result is in
    // [0, 1), so a zero-probability token is never selected at u = 1.
    (z >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// Sum of `p` excluding `skip`.
fn residual_total(p: &[f32], skip: u32) -> f64 {
    p.iter()
        .enumerate()
        .filter(|(i, _)| *i != skip as usize)
        .map(|(_, &x)| x as f64)
        .sum()
}

/// Inverse-CDF draw over `p`, optionally skipping one index.
///
/// `p` is already filtered and normalized by the sampler; this scans it
/// without allocating a cumulative vector or a `WeightedIndex`.  Returns the
/// last positive index on rounding overshoot.
fn sample_slice(p: &[f32], skip: Option<u32>, u: f64) -> Result<u32> {
    let skip = skip.map(|s| s as usize);
    sample_entries(
        p.iter()
            .copied()
            .enumerate()
            .filter(move |&(i, _)| Some(i) != skip),
        u,
    )
}

/// [`TokenDistRef::sample_at`] over `p` when every non-zero entry's id is
/// in `support` (ascending).  The zero entries add exactly nothing to the
/// running sums and are never chosen, so this draws the same token as the
/// dense scan without visiting the whole vocabulary.
pub(crate) fn sample_support_at(p: &[f32], support: &[u32], seed: u64, pos: u64) -> Result<u32> {
    sample_entries(
        support.iter().map(|&i| (i as usize, p[i as usize])),
        splitmix_uniform(seed, pos, SAMPLE_STREAM),
    )
}

/// Inverse-CDF draw over `(token_id, probability)` pairs sorted in ascending
/// token ID order, matching [`sample_support_at`] bit-for-bit.
pub(crate) fn sample_pairs_at(pairs: &[(u32, f32)], seed: u64, pos: u64) -> Result<u32> {
    sample_entries(
        pairs.iter().map(|&(id, p)| (id as usize, p)),
        splitmix_uniform(seed, pos, SAMPLE_STREAM),
    )
}

/// Inverse-CDF draw over `(id, probability)` pairs in ascending id order.
fn sample_entries(entries: impl Iterator<Item = (usize, f32)> + Clone, u: f64) -> Result<u32> {
    let total: f64 = entries.clone().map(|(_, x)| x as f64).sum();
    if !(total > 0.0) {
        return Err(JoshuaError::Inference(
            "sampling from an empty distribution".to_string(),
        ));
    }
    let target = u * total;
    let mut acc = 0.0;
    let mut last = None;
    for (i, x) in entries {
        if x <= 0.0 {
            continue;
        }
        acc += x as f64;
        last = Some(i as u32);
        if acc > target {
            return Ok(i as u32);
        }
    }
    last.ok_or_else(|| JoshuaError::Inference("sampling from an empty distribution".to_string()))
}

/// Outcome of verifying one draft token against the target distribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// The draft token is emitted as is.
    Accept,
    /// The draft token is rejected; emit this correction instead and discard
    /// the rest of the draft.
    Reject(u32),
}

/// Verify a (deterministically drafted) token against the target's
/// distribution with speculative sampling.
///
/// The draft distribution is a point mass on `draft`, so the acceptance
/// probability `min(1, p(x) / q(x))` is just `p(draft)`, and on rejection
/// the residual `max(0, p - q)` is `p` with `draft` removed.  Together they
/// emit exactly one token distributed as `p`.
pub fn verify_token(dist: &TokenDist, draft: u32, rng: &mut impl Rng) -> Result<Verdict> {
    dist.as_ref().verify(draft, rng)
}

/// Weight of the newest sample in the gate's moving averages.
const GATE_EWMA: f64 = 0.25;
/// While the gate holds drafting off, let every this-many-th opportunity
/// through so the speculation rate is re-measured (acceptance changes with
/// the text: a reply that starts quoting its context pays again).
const GATE_PROBE_EVERY: u32 = 16;
/// While drafts keep coming, take a plain step after this many verification
/// passes so the baseline they are compared against stays current.
const GATE_REMEASURE_EVERY: u32 = 64;

/// Cost-aware back-off for speculative decoding (see the module docs).
///
/// A plain step turns one fed token into one new prediction; a verification
/// pass turns it into `accepted + 1`.  The gate keeps a moving average of the
/// seconds per plain step and of the tokens per second over verification
/// passes, and holds drafting off while `rate × step < 1` — speculation
/// producing fewer tokens per second than plain decoding.  Once a pass has
/// been measured it needs a plain baseline too, so it holds one draft back
/// to take one (and again every [`GATE_REMEASURE_EVERY`] passes).
///
/// Ask it only when there is a draft to verify: every call counts as an
/// opportunity towards the next probe.
#[derive(Debug, Clone, Default)]
pub struct SpeculationGate {
    plain_secs: Option<f64>,
    spec_rate: Option<f64>,
    held: u32,
    since_plain: u32,
}

impl SpeculationGate {
    /// Whether to verify the draft on hand now.
    pub fn allow(&mut self) -> bool {
        match (self.plain_secs, self.spec_rate) {
            // No baseline to compare against: measure one.
            (None, Some(_)) => false,
            (Some(step), Some(rate)) if rate * step < 1.0 => {
                self.held += 1;
                if self.held >= GATE_PROBE_EVERY {
                    self.held = 0;
                    true
                } else {
                    false
                }
            }
            (Some(_), Some(_)) if self.since_plain >= GATE_REMEASURE_EVERY => false,
            _ => {
                self.held = 0;
                self.since_plain += 1;
                true
            }
        }
    }

    /// A plain one-token step took `secs`.
    pub fn record_plain(&mut self, secs: f64) {
        self.plain_secs = Some(ewma(self.plain_secs, secs));
        self.since_plain = 0;
    }

    /// A verification pass took `secs` and yielded `tokens` predictions (the
    /// accepted drafts plus the token after them).
    pub fn record_verify(&mut self, tokens: usize, secs: f64) {
        if secs > 0.0 {
            self.spec_rate = Some(ewma(self.spec_rate, tokens as f64 / secs));
        }
    }
}

fn ewma(prev: Option<f64>, x: f64) -> f64 {
    match prev {
        Some(p) => p + GATE_EWMA * (x - p),
        None => x,
    }
}

/// Every this-many-th step the [`DraftPlanner`] spends exploring: one draft
/// longer than its best length, or (while plain decoding looks best) the
/// best draft length, so acceptance and the pass costs it has not seen
/// lately are re-measured.
const PLAN_EXPLORE_EVERY: u64 = 8;
/// Weight a planner's acceptance counts keep per new pass: about the last
/// 50 passes decide the estimate, so it follows the text.
const PLAN_DECAY: f64 = 0.98;

/// Cost-aware draft length for a drafter that always has a draft (MTP, a
/// draft model, the cached experts).
///
/// [`SpeculationGate`] makes one yes/no call from two moving averages that
/// mix every draft length together, so it cannot tell "two drafts pay, five
/// don't" from "drafting doesn't pay", and a cold first pass (pages faulting
/// in, buffers growing) can hold drafting off for the rest of a reply while
/// it is only re-measured every sixteenth step.  The planner instead keeps,
/// for every pass length `n` (`0` = a plain step):
///
/// * the measured seconds of a step that drafts `n` tokens and verifies them
///   (drafting and rollback included), as a moving average, ignoring the
///   first sample of each length as warm-up;
/// * the acceptance at every draft depth `d` given that drafts `1..d` were
///   accepted (chained drafts get worse with depth).
///
/// and picks the `n` with the most expected tokens per second,
/// `E(n) / cost(n)`, where `E(n) = 1 + Σ_{i≤n} Π_{d≤i} α_d`.  A length not
/// measured yet is priced on a line through the measured ones, which makes
/// the planner try it whenever that estimate looks best.  It changes only
/// how many tokens are drafted, never which are emitted.
#[derive(Debug, Clone)]
pub struct DraftPlanner {
    max: usize,
    /// Moving-average seconds per step drafting `n` tokens (`cost[0]`: plain).
    cost: Vec<Option<f64>>,
    /// Samples seen per length (the first is a warm-up and not averaged).
    seen: Vec<u32>,
    /// Decayed counts per depth `d` (index `d - 1`): drafts that reached the
    /// depth, and of those, accepted.
    reached: Vec<f64>,
    accepted: Vec<f64>,
    /// Steps planned (every [`Self::choose`] past the baseline).
    steps: u64,
    since_plain: u32,
}

impl DraftPlanner {
    /// A planner choosing between `0` and `max` drafts per step.
    pub fn new(max: usize) -> Self {
        let max = max.max(1);
        Self {
            max,
            cost: vec![None; max + 1],
            seen: vec![0; max + 1],
            reached: vec![0.0; max],
            accepted: vec![0.0; max],
            steps: 0,
            since_plain: 0,
        }
    }

    /// Acceptance at depth `d` (1-based) given the drafts before it were
    /// accepted; a weak 50% prior until it is measured.
    pub fn acceptance_at(&self, d: usize) -> f64 {
        let i = d - 1;
        (self.accepted[i] + 0.5) / (self.reached[i] + 1.0)
    }

    /// Expected tokens a step drafting `n` produces (the target's own token
    /// plus the accepted drafts).
    pub fn expected_tokens(&self, n: usize) -> f64 {
        let (mut total, mut run) = (1.0, 1.0);
        for d in 1..=n.min(self.max) {
            run *= self.acceptance_at(d);
            total += run;
        }
        total
    }

    /// Seconds a step drafting `n` costs: measured, else on the
    /// least-squares line through the measured lengths (never below a plain
    /// step), else `None` while not even a plain step is measured.
    pub fn estimated_cost(&self, n: usize) -> Option<f64> {
        if let Some(c) = self.cost[n] {
            return Some(c);
        }
        let plain = self.cost[0]?;
        let pts: Vec<(f64, f64)> = self
            .cost
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.map(|c| (i as f64, c)))
            .collect();
        let est = if pts.len() < 2 {
            // Only a plain step is known: assume each draft adds a quarter
            // step (a verification row costs far less than a step, since the
            // weights are read once), so drafting gets measured.
            plain * (1.0 + 0.25 * n as f64)
        } else {
            let k = pts.len() as f64;
            let mx = pts.iter().map(|p| p.0).sum::<f64>() / k;
            let my = pts.iter().map(|p| p.1).sum::<f64>() / k;
            let sxx: f64 = pts.iter().map(|p| (p.0 - mx).powi(2)).sum();
            let sxy: f64 = pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
            let slope = if sxx > 0.0 { (sxy / sxx).max(0.0) } else { 0.0 };
            my + slope * (n as f64 - mx)
        };
        Some(est.max(plain))
    }

    /// The draft length with the most expected tokens per second among
    /// `0..=limit`.
    fn best(&self, limit: usize) -> usize {
        let mut best = (0, 0.0);
        for n in 0..=limit {
            let Some(c) = self.estimated_cost(n) else { continue };
            let rate = self.expected_tokens(n) / c.max(f64::MIN_POSITIVE);
            if rate > best.1 {
                best = (n, rate);
            }
        }
        best.0
    }

    /// How many tokens to draft for the next step, at most `limit` (the
    /// room left in the reply and the context).  `0` means a plain step.
    pub fn choose(&mut self, limit: usize) -> usize {
        let limit = limit.min(self.max);
        if limit == 0 || self.cost[0].is_none() || self.since_plain >= GATE_REMEASURE_EVERY {
            // A plain baseline first (its first sample is a warm-up), and a
            // fresh one now and then.
            return 0;
        }
        let best = self.best(limit);
        self.steps += 1;
        if !self.steps.is_multiple_of(PLAN_EXPLORE_EVERY) {
            return best;
        }
        // Exploration: one longer than the best (its acceptance and cost may
        // have moved), or the best draft when plain looks best.
        if best == 0 {
            (1..=limit)
                .max_by(|&a, &b| {
                    let r = |n| self.expected_tokens(n) / self.estimated_cost(n).unwrap_or(f64::MAX);
                    r(a).total_cmp(&r(b))
                })
                .unwrap_or(0)
        } else {
            (best + 1).min(limit)
        }
    }

    /// A step drafted `drafted` tokens (`0`: a plain step), the target
    /// accepted the first `accepted` of them, and the step took `secs`.
    pub fn record(&mut self, drafted: usize, accepted: usize, secs: f64) {
        let n = drafted.min(self.max);
        self.seen[n] = self.seen[n].saturating_add(1);
        if self.seen[n] > 1 && secs > 0.0 {
            self.cost[n] = Some(ewma(self.cost[n], secs));
        }
        if n == 0 {
            self.since_plain = 0;
            return;
        }
        self.since_plain = self.since_plain.saturating_add(1);
        for (r, a) in self.reached.iter_mut().zip(self.accepted.iter_mut()) {
            *r *= PLAN_DECAY;
            *a *= PLAN_DECAY;
        }
        // Depths 1..=accepted were accepted; the next one, if drafted, was
        // the rejection.
        let accepted = accepted.min(n);
        for d in 0..accepted {
            self.reached[d] += 1.0;
            self.accepted[d] += 1.0;
        }
        if accepted < n {
            self.reached[accepted] += 1.0;
        }
    }
}

/// Adapt the live draft length to the acceptance just observed: grow after a
/// fully accepted draft, shrink after a fully rejected one.
pub fn next_draft_len(current: usize, drafted: usize, accepted: usize, max: usize) -> usize {
    if drafted == 0 {
        current
    } else if accepted == drafted {
        (current * 2).min(max).max(1)
    } else if accepted == 0 {
        (current / 2).max(1)
    } else {
        current
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    fn cfg(max_ngram: usize, min_ngram: usize) -> SpeculativeConfig {
        SpeculativeConfig {
            max_draft: 8,
            max_ngram,
            min_ngram,
            cost_gate: true,
        }
    }

    #[test]
    fn drafts_continuation_of_earlier_ngram() {
        // "1 2 3 4 5 ... 1 2 3" → propose "4 5 9".
        let mut d = NgramDrafter::new(cfg(3, 2), &[1, 2, 3, 4, 5, 9, 7, 1, 2, 3]);
        assert_eq!(d.draft(3), vec![4, 5, 9]);
        assert_eq!(d.draft(1), vec![4]);
    }

    #[test]
    fn no_draft_without_a_match() {
        let mut d = NgramDrafter::new(cfg(3, 2), &[1, 2, 3, 4, 5]);
        assert!(d.draft(4).is_empty());
        // A lone unigram match is below min_ngram.
        let mut d = NgramDrafter::new(cfg(3, 2), &[7, 1, 8, 1]);
        assert!(d.draft(4).is_empty());
        // ...but is enough with min_ngram = 1.
        let mut d = NgramDrafter::new(cfg(3, 1), &[7, 1, 8, 1]);
        assert_eq!(d.draft(4), vec![8, 1, 8, 1]);
    }

    #[test]
    fn prefers_most_recent_and_longest_match() {
        // [5 6] occurs twice; the later occurrence is followed by 8.
        let mut d = NgramDrafter::new(cfg(2, 2), &[5, 6, 7, 5, 6, 8, 0, 5, 6]);
        assert_eq!(d.draft(1), vec![8]);
        // Longest match wins: [3 5 6] only occurs once, followed by 7.
        let mut d = NgramDrafter::new(cfg(3, 2), &[3, 5, 6, 7, 5, 6, 8, 0, 3, 5, 6]);
        assert_eq!(d.draft(1), vec![7]);
    }

    #[test]
    fn index_tracks_pushed_tokens() {
        let mut d = NgramDrafter::new(cfg(2, 2), &[1, 2, 3]);
        assert!(d.draft(2).is_empty());
        d.push(1);
        d.push(2);
        assert_eq!(d.draft(2), vec![3, 1]);
        // A repeating pattern drafts through its own tail.
        let mut d = NgramDrafter::new(cfg(2, 2), &[4, 4, 4]);
        assert_eq!(d.draft(5), vec![4; 5]);
        let mut d = NgramDrafter::new(cfg(2, 2), &[9, 1, 2, 1, 2]);
        assert_eq!(d.draft(5), vec![1, 2, 1, 2, 1]);
    }

    #[test]
    fn draft_is_capped() {
        let mut d = NgramDrafter::new(cfg(2, 2), &[1, 2, 3, 4, 5, 6, 1, 2]);
        assert_eq!(d.draft(2), vec![3, 4]);
        assert!(d.draft(0).is_empty());
    }

    #[test]
    fn config_normalizes() {
        let c = SpeculativeConfig {
            max_draft: 0,
            max_ngram: 1,
            min_ngram: 0,
            cost_gate: true,
        }
        .normalized();
        assert_eq!(c.max_draft, 1);
        assert_eq!(c.min_ngram, 1);
        assert_eq!(c.max_ngram, 1);
    }

    #[test]
    fn greedy_verification_matches_argmax() {
        let mut rng = StdRng::seed_from_u64(0);
        let d = TokenDist::Greedy(3);
        assert_eq!(verify_token(&d, 3, &mut rng).unwrap(), Verdict::Accept);
        assert_eq!(verify_token(&d, 4, &mut rng).unwrap(), Verdict::Reject(3));
    }

    #[test]
    fn zero_probability_draft_is_always_rejected() {
        let mut rng = StdRng::seed_from_u64(1);
        let d = TokenDist::Probs(vec![0.5, 0.5, 0.0]);
        for _ in 0..100 {
            match verify_token(&d, 2, &mut rng).unwrap() {
                Verdict::Reject(t) => assert!(t < 2),
                Verdict::Accept => panic!("accepted a zero-probability token"),
            }
        }
    }

    #[test]
    fn speculative_sampling_preserves_the_distribution() {
        // Whatever the draft, the emitted token must be distributed as p.
        let p = vec![0.1_f32, 0.6, 0.3];
        let d = TokenDist::Probs(p.clone());
        let mut rng = StdRng::seed_from_u64(42);
        let trials = 200_000;
        for draft in 0..3u32 {
            let mut counts = [0usize; 3];
            for _ in 0..trials {
                let t = match verify_token(&d, draft, &mut rng).unwrap() {
                    Verdict::Accept => draft,
                    Verdict::Reject(t) => {
                        assert_ne!(t, draft);
                        t
                    }
                };
                counts[t as usize] += 1;
            }
            for (i, &c) in counts.iter().enumerate() {
                let freq = c as f32 / trials as f32;
                assert!(
                    (freq - p[i]).abs() < 0.01,
                    "draft {draft}: token {i} freq {freq} vs p {}",
                    p[i]
                );
            }
        }
    }

    #[test]
    fn borrowed_verification_matches_copying_reference() {
        /// Straightforward implementation over owned residuals, parameterised
        /// by the same uniforms as the borrowed path.
        fn reference(p: &[f32], draft: u32, u_accept: f64, u_residual: f64) -> Result<Verdict> {
            let p_draft = p.get(draft as usize).copied().unwrap_or(0.0) as f64;
            if p_draft > 0.0 && u_accept < p_draft {
                return Ok(Verdict::Accept);
            }
            let mut residual = p.to_vec();
            if let Some(p) = residual.get_mut(draft as usize) {
                *p = 0.0;
            }
            let total: f64 = residual.iter().map(|&x| x as f64).sum();
            if total == 0.0 {
                // Same rounding path as the borrowed implementation: a
                // distribution with no residual mass accepts the draft.
                return Ok(Verdict::Accept);
            }
            if !(total > 0.0) {
                return Err(JoshuaError::Inference("empty residual".to_string()));
            }
            let target = u_residual * total;
            let mut acc = 0.0;
            for (i, &x) in residual.iter().enumerate() {
                if x <= 0.0 {
                    continue;
                }
                acc += x as f64;
                if acc > target {
                    return Ok(Verdict::Reject(i as u32));
                }
            }
            Err(JoshuaError::Inference("empty residual".to_string()))
        }
        for p in [
            vec![],
            vec![1.0],
            vec![0.1, 0.6, 0.3],
            vec![0.0, 0.5, 0.5],
            vec![0.0, 0.0],
            vec![f32::NAN, 0.5],
            vec![-0.1, 1.1],
        ] {
            let original: Vec<_> = p.iter().map(|v| v.to_bits()).collect();
            for draft in 0..p.len() as u32 + 2 {
                for u_accept in [0.0, 0.05, 0.5, 0.95] {
                    for u_residual in [0.0, 0.25, 0.5, 0.99] {
                        let expected = reference(&p, draft, u_accept, u_residual).map_err(|_| ());
                        let actual = TokenDistRef::Probs(&p)
                            .verify_with(draft, u_accept, u_residual)
                            .map_err(|_| ());
                        assert_eq!(actual, expected, "draft {draft}, probabilities {p:?}");
                    }
                }
            }
            assert_eq!(p.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), original);
        }
    }

    #[test]
    fn draft_into_replaces_previous_proposals() {
        let mut d = NgramDrafter::new(cfg(2, 2), &[1, 2, 1, 2]);
        let mut out = vec![99; 8];
        d.draft_into(5, &mut out);
        assert_eq!(out, [1, 2, 1, 2, 1]);
        d.draft_into(1, &mut out);
        assert_eq!(out, [1]);
        d.draft_into(0, &mut out);
        assert!(out.is_empty());
        d.draft_into(3, &mut out);
        d.push(7);
        d.draft_into(3, &mut out);
        assert!(
            out.is_empty(),
            "a missing match must clear the old proposal"
        );
    }

    #[test]
    fn draft_length_adapts() {
        assert_eq!(next_draft_len(4, 4, 4, 8), 8);
        assert_eq!(next_draft_len(8, 8, 8, 8), 8);
        assert_eq!(next_draft_len(4, 4, 0, 8), 2);
        assert_eq!(next_draft_len(1, 1, 0, 8), 1);
        assert_eq!(next_draft_len(4, 4, 2, 8), 4);
        assert_eq!(next_draft_len(4, 0, 0, 8), 4);
    }

    #[test]
    fn stats_acceptance_rate() {
        assert_eq!(SpeculativeStats::default().acceptance_rate(), 0.0);
        let s = SpeculativeStats {
            drafted: 10,
            accepted: 7,
            verify_steps: 3,
        };
        assert!((s.acceptance_rate() - 0.7).abs() < 1e-9);
    }

    /// The gate drafts until both rates are measured, holds drafting off
    /// while speculation is slower, re-probes periodically, and resumes once
    /// a probe shows it paying again.
    #[test]
    fn speculation_gate_backs_off_and_reprobes() {
        let mut g = SpeculationGate::default();
        assert!(g.allow(), "unmeasured: draft");
        g.record_plain(0.1); // 10 tokens/s plain
        assert!(g.allow(), "speculation not measured yet");
        // A rejected draft: one token in 0.25 s (4 tokens/s) — slower.
        g.record_verify(1, 0.25);
        let allowed = (0..GATE_PROBE_EVERY).filter(|_| g.allow()).count();
        assert_eq!(allowed, 1, "only the periodic probe gets through");
        // The probe accepts a long run: 6 tokens in 0.2 s, pulling the
        // average above the plain rate again.
        for _ in 0..4 {
            g.record_verify(6, 0.2);
        }
        assert!(g.allow() && g.allow(), "paying again: draft every step");
    }

    /// A draft at every step still gets a plain baseline: the gate holds one
    /// back once a pass is measured, then periodically to refresh it.
    #[test]
    fn speculation_gate_measures_its_baseline() {
        let mut g = SpeculationGate::default();
        assert!(g.allow(), "nothing measured: draft");
        g.record_verify(1, 0.25);
        assert!(!g.allow(), "a pass but no baseline: take a plain step");
        g.record_plain(0.1);
        assert!(!g.allow(), "slower than plain: held");
        let mut g = SpeculationGate::default();
        g.record_plain(0.1);
        g.record_verify(4, 0.2);
        let allowed = (0..GATE_REMEASURE_EVERY).filter(|_| g.allow()).count();
        assert_eq!(allowed as u32, GATE_REMEASURE_EVERY);
        assert!(!g.allow(), "baseline due for a refresh");
        g.record_plain(0.1);
        assert!(g.allow());
    }

    /// Feed a planner steps whose cost is `plain + per_draft * n` and whose
    /// drafts are accepted with the given per-depth chance (deterministically:
    /// a depth is accepted while the running product stays above one half).
    fn drive(p: &mut DraftPlanner, steps: usize, plain: f64, per_draft: f64, accept: &[f64]) -> Vec<usize> {
        let mut chosen = Vec::new();
        let mut credit = vec![0.0; accept.len()];
        for _ in 0..steps {
            let n = p.choose(usize::MAX);
            let mut accepted = 0;
            for (d, c) in credit.iter_mut().enumerate().take(n) {
                *c += accept[d];
                if *c >= 1.0 {
                    *c -= 1.0;
                    accepted += 1;
                } else {
                    break;
                }
            }
            p.record(n, accepted, plain + per_draft * n as f64);
            chosen.push(n);
        }
        chosen
    }

    /// Cheap drafts that are usually right: the planner settles on drafting.
    #[test]
    fn planner_drafts_when_it_pays() {
        let mut p = DraftPlanner::new(4);
        let chosen = drive(&mut p, 200, 0.10, 0.02, &[0.8, 0.8, 0.8, 0.8]);
        let late = &chosen[100..];
        let drafting = late.iter().filter(|&&n| n > 0).count();
        assert!(drafting > late.len() * 8 / 10, "{chosen:?}");
        assert!(p.acceptance_at(1) > 0.7, "{}", p.acceptance_at(1));
    }

    /// Drafts that cost as much as a step and are rarely right: plain
    /// decoding, with only the periodic exploration drafting.
    #[test]
    fn planner_holds_off_when_drafting_loses() {
        let mut p = DraftPlanner::new(4);
        let chosen = drive(&mut p, 200, 0.10, 0.10, &[0.2, 0.2, 0.2, 0.2]);
        let late = &chosen[100..];
        let drafting = late.iter().filter(|&&n| n > 0).count();
        assert!(drafting <= late.len() / PLAN_EXPLORE_EVERY as usize + 2, "{chosen:?}");
    }

    /// Acceptance that falls with depth caps the draft length where the next
    /// draft stops paying for itself, rather than at the maximum.
    #[test]
    fn planner_stops_where_deeper_drafts_stop_paying() {
        let mut p = DraftPlanner::new(6);
        let chosen = drive(&mut p, 300, 0.10, 0.03, &[0.9, 0.6, 0.1, 0.1, 0.1, 0.1]);
        let late = &chosen[150..];
        let mut counts = [0usize; 7];
        late.iter().for_each(|&n| counts[n] += 1);
        let mode = (0..7).max_by_key(|&n| counts[n]).unwrap();
        assert_eq!(mode, 2, "{counts:?}");
    }

    /// A slow first pass (cold pages) is a warm-up sample: it does not hold
    /// drafting off.
    #[test]
    fn planner_ignores_a_cold_first_pass() {
        let mut p = DraftPlanner::new(2);
        assert_eq!(p.choose(8), 0, "a plain baseline first");
        p.record(0, 0, 0.5); // cold plain step: warm-up
        assert_eq!(p.choose(8), 0, "warm-up only: still no baseline");
        p.record(0, 0, 0.1);
        let n = p.choose(8);
        assert!(n > 0, "drafting is worth a try");
        p.record(n, n, 5.0); // cold first pass: ignored
        assert!(p.choose(8) > 0, "the cold pass did not count against drafting");
    }

    /// The planner never drafts past the room it is given.
    #[test]
    fn planner_respects_the_limit() {
        let mut p = DraftPlanner::new(4);
        drive(&mut p, 50, 0.10, 0.01, &[1.0; 4]);
        assert!(p.choose(1) <= 1);
        assert_eq!(p.choose(0), 0);
    }

    /// Speculation exactly as fast as plain decoding keeps drafting.
    #[test]
    fn speculation_gate_keeps_drafting_at_break_even() {
        let mut g = SpeculationGate::default();
        g.record_plain(0.1);
        g.record_verify(2, 0.2);
        assert!(g.allow());
    }

    /// Greedy sampling and verification are deterministic, so they must not
    /// consume the caller's RNG.
    #[test]
    fn greedy_paths_leave_the_rng_untouched() {
        let mut rng = StdRng::seed_from_u64(7);
        let mut clone = rng.clone();
        assert_eq!(TokenDistRef::Greedy(3).sample(&mut rng).unwrap(), 3);
        assert_eq!(
            TokenDistRef::Greedy(3).verify(3, &mut rng).unwrap(),
            Verdict::Accept
        );
        assert_eq!(
            TokenDistRef::Greedy(3).verify(4, &mut rng).unwrap(),
            Verdict::Reject(3)
        );
        assert_eq!(rng.gen::<u64>(), clone.gen::<u64>());
    }

    /// Verification emits exactly the token plain sampling would at the same
    /// `(seed, position)`, whether the draft matches or not.
    #[test]
    fn verification_matches_plain_sample_at_the_same_position() {
        let p = [0.1_f32, 0.2, 0.3, 0.4];
        let dist = TokenDistRef::Probs(&p);
        for pos in 0..64 {
            let plain = dist.sample_at(99, pos).unwrap();
            for draft in 0..6 {
                match dist.verify_at(draft, 99, pos).unwrap() {
                    Verdict::Accept => assert_eq!(draft, plain),
                    Verdict::Reject(correction) => {
                        assert_ne!(draft, plain);
                        assert_eq!(correction, plain);
                    }
                }
            }
        }
    }

    #[test]
    fn position_keyed_verification_passes_distribution_goodness_of_fit() {
        let probabilities = [0.1_f32, 0.6, 0.3, 0.0];
        let distribution = TokenDistRef::Probs(&probabilities);
        let trials = 50_000;
        for draft in 0..4 {
            let mut counts = [0usize; 4];
            for seed in 0..trials {
                let token = match distribution.verify_at(draft, seed, 11).unwrap() {
                    Verdict::Accept => draft,
                    Verdict::Reject(token) => token,
                };
                assert_eq!(token, distribution.sample_at(seed, 11).unwrap());
                counts[token as usize] += 1;
            }
            assert_eq!(counts[3], 0);
            let chi_squared: f64 = counts[..3]
                .iter()
                .zip(&probabilities[..3])
                .map(|(&observed, &probability)| {
                    let expected = trials as f64 * probability as f64;
                    (observed as f64 - expected).powi(2) / expected
                })
                .sum();
            assert!(
                chi_squared < 27.631,
                "draft {draft}: chi-square {chi_squared} (2 df, alpha 1e-6)"
            );
        }
    }

    /// The position hash stays in `[0, 1)`, changes with every stream, and
    /// never selects a zero-probability token.
    #[test]
    fn position_hash_is_bounded_and_stream_separated() {
        let mut seen = std::collections::HashSet::new();
        for pos in 0..512 {
            for stream in [SAMPLE_STREAM, 1, 2] {
                let u = splitmix_uniform(7, pos, stream);
                assert!((0.0..1.0).contains(&u), "u = {u} at {pos}/{stream}");
                assert!(seen.insert(u.to_bits()), "collision at {pos}/{stream}");
            }
        }
        let p = [0.0_f32, 0.0, 1.0];
        let dist = TokenDistRef::Probs(&p);
        for pos in 0..256 {
            assert_eq!(dist.sample_at(123, pos).unwrap(), 2);
        }
    }

    /// `sample_at` is a pure function of `(seed, position, distribution)`;
    /// a different position may share the seed without changing the outcome
    /// of the earlier one.
    #[test]
    fn sample_at_is_position_keyed() {
        let p = [0.05_f32, 0.15, 0.3, 0.5];
        let dist = TokenDistRef::Probs(&p);
        let a: Vec<u32> = (0..64)
            .map(|pos| dist.sample_at(99, pos).unwrap())
            .collect();
        let b: Vec<u32> = (0..64)
            .rev()
            .map(|pos| dist.sample_at(99, pos).unwrap())
            .collect();
        assert_eq!(a, b.into_iter().rev().collect::<Vec<_>>());
        assert!(a.iter().all(|&t| (t as usize) < p.len()));
    }

    /// Reference O(N) linear-scan prompt-lookup oracle for exact parity checks.
    fn linear_scan_draft(
        tokens: &[u32],
        min_ngram: usize,
        max_ngram: usize,
        max_tokens: usize,
    ) -> Vec<u32> {
        if max_tokens == 0 {
            return Vec::new();
        }
        let len = tokens.len();
        for n in (min_ngram..=max_ngram).rev() {
            if n > len {
                continue;
            }
            let suffix = &tokens[len - n..];
            // Search backwards for the most recent earlier occurrence ending strictly before `len`.
            for end in (n..len).rev() {
                if &tokens[end - n..end] == suffix {
                    let mut out = Vec::with_capacity(max_tokens);
                    for j in 0..max_tokens {
                        let i = end + j;
                        let t = if i < len { tokens[i] } else { out[i - len] };
                        out.push(t);
                    }
                    return out;
                }
            }
        }
        Vec::new()
    }

    #[test]
    fn indexed_drafter_matches_linear_scan_oracle() {
        let mut rng = StdRng::seed_from_u64(0x5EED_1234);
        for (min_n, max_n, vocab) in [(1, 4, 8u32), (2, 4, 16), (2, 6, 6)] {
            let prompt: Vec<u32> = (0..128).map(|_| rng.gen_range(0..vocab)).collect();
            let mut drafter = NgramDrafter::new(cfg(max_n, min_n), &prompt);
            let mut ctx = prompt;
            let mut buf = Vec::new();
            for step in 0..400 {
                let max_toks = (step % 9) + 1;
                drafter.draft_into(max_toks, &mut buf);
                let want = linear_scan_draft(&ctx, min_n, max_n, max_toks);
                assert_eq!(
                    buf, want,
                    "mismatch at step {step} (min={min_n}, max={max_n}, vocab={vocab})"
                );
                // Mix random tokens with copied spans to exercise both hits & misses.
                let next = if step % 5 == 0 && ctx.len() > 20 {
                    ctx[ctx.len() - 17]
                } else {
                    rng.gen_range(0..vocab)
                };
                drafter.push(next);
                ctx.push(next);
            }
        }
    }

    #[test]
    fn indexed_drafter_bounded_memory_and_collision_safety() {
        // 1. Small table forced to collide and rotate across generations.
        let mut table = BoundedNgramIndex::new(MIN_TABLE_SLOTS);
        let tokens: Vec<u32> = (0..2000u32).collect();
        for end in 2..tokens.len() {
            // Deliberately force identical hash values on groups of 4 n-grams
            // to exercise linear probing + exact slice verification.
            let h = ((end / 4) as u64).wrapping_mul(0x1_0000_0001);
            table.insert(&tokens, 2, h, end as u32);
        }
        // Recent entries must be found exactly without being corrupted by collisions.
        for end in (tokens.len() - 64)..tokens.len() {
            let h = ((end / 4) as u64).wrapping_mul(0x1_0000_0001);
            assert_eq!(
                table.get(&tokens, 2, h, &tokens[end - 2..end]),
                Some(end),
                "recent key at end={end} must survive collisions"
            );
        }
        assert!(
            table.byte_len() <= MIN_TABLE_SLOTS * 2 * std::mem::size_of::<NgramSlot>(),
            "bounded table exceeded max slot budget"
        );

        // 2. Large 100K-token context stays strictly within MAX_INDEX_BYTES and
        //    still drafts recent continuations in O(1).
        let mut big_ctx: Vec<u32> = (0..100_000u32).collect();
        big_ctx.extend_from_slice(&[99_900, 99_901, 99_902, 99_903]);
        let mut drafter = NgramDrafter::new(SpeculativeConfig::default(), &big_ctx);
        let proposal = drafter.draft(DEFAULT_MAX_DRAFT);
        assert_eq!(
            proposal,
            vec![99_904, 99_905, 99_906, 99_907, 99_908, 99_909, 99_910, 99_911]
        );
        assert!(
            drafter.index_bytes() <= MAX_INDEX_BYTES,
            "index_bytes {} exceeded MAX_INDEX_BYTES {MAX_INDEX_BYTES}",
            drafter.index_bytes()
        );
        // Verify prompt-lookup default block fits batched CUDA verify window.
        assert!(DEFAULT_MAX_DRAFT + 1 <= MAX_VERIFY_TOKENS);
        assert!(MAX_MTP_DRAFT + 1 <= MAX_VERIFY_TOKENS);
        assert!(MAX_CACHED_DRAFT + 1 <= MAX_VERIFY_TOKENS);
    }
}
