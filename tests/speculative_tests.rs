//! Speculative token generation: the multi-position verification pass, KV
//! rollback, and end-to-end equivalence with plain decoding.

mod common;

use candle_core::{Device, Tensor};
use joshua::model::QuantizedModel;
use joshua::{Engine, EngineOptions, GenerationOptions, SpeculativeConfig};
use std::path::Path;

fn load(model: &Path) -> QuantizedModel {
    // The deepseek4 fixtures use raw dtypes candle's projection cannot name,
    // so go through the common loader (raw header + mmap borrow).
    common::load_model(model, true)
}

fn input(tokens: &[u32]) -> Tensor {
    Tensor::new(tokens, &Device::Cpu)
        .unwrap()
        .reshape((1, tokens.len()))
        .unwrap()
}

fn last_logits(model: &mut QuantizedModel, tokens: &[u32], offset: usize) -> Vec<f32> {
    model
        .forward(&input(tokens), offset)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap()
}

fn all_logits(model: &mut QuantizedModel, tokens: &[u32], offset: usize) -> Vec<Vec<f32>> {
    let out = model.forward_all_logits(&input(tokens), offset).unwrap();
    assert_eq!(out.dims()[..2], [1, tokens.len()]);
    out.squeeze(0).unwrap().to_vec2().unwrap()
}

fn assert_close(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() < 1e-4, "{what}: logit {i}: {x} vs {y}");
    }
}

/// Every row of a verification pass must equal the logits one-token decode
/// produces at that position, and truncating the rejected tail must leave a
/// cache that continues exactly like one that never saw it.
fn check_verification_and_rollback(model_path: &Path) {
    let prompt = [1u32, 4, 2, 7, 5];
    let block = [6u32, 9, 11, 4];

    let mut m = load(model_path);
    assert!(m.supports_speculative());
    let prefill = last_logits(&mut m, &prompt, 0);
    let mut verifier = load(model_path);
    let prefill_rows = all_logits(&mut verifier, &prompt, 0);
    assert_close(
        &prefill,
        prefill_rows.last().unwrap(),
        "prefill last vs all rows",
    );
    let rows = all_logits(&mut m, &block, prompt.len());

    let mut reference = load(model_path);
    last_logits(&mut reference, &prompt, 0);
    for (i, &t) in block.iter().enumerate() {
        let want = last_logits(&mut reference, &[t], prompt.len() + i);
        assert_close(&rows[i], &want, &format!("row {i}"));
    }

    // Keep the first two block tokens, drop the rest, and continue with a
    // different token: must match a cache that only ever saw the prefix.
    m.truncate_kv_cache(prompt.len() + 2).unwrap();
    let got = last_logits(&mut m, &[13], prompt.len() + 2);
    let mut fresh = load(model_path);
    last_logits(&mut fresh, &prompt, 0);
    last_logits(&mut fresh, &block[..2], prompt.len());
    let want = last_logits(&mut fresh, &[13], prompt.len() + 2);
    assert_close(&got, &want, "after rollback");
}

#[test]
fn qwen3moe_verification_rows_match_incremental_decode() {
    let dir = common::model_dir("spec-qwen3moe-rows");
    let model = dir.join("model.gguf");
    common::write_tiny_qwen3moe_gguf(&model);
    check_verification_and_rollback(&model);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn deepseek2_verification_rows_match_incremental_decode() {
    let dir = common::model_dir("spec-deepseek2-rows");
    let model = dir.join("model.gguf");
    common::write_tiny_deepseek2_gguf(&model);
    check_verification_and_rollback(&model);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn dense_candle_models_do_not_claim_speculative_support() {
    let dir = common::model_dir("spec-gemma3");
    let model = dir.join("model.gguf");
    common::write_tiny_gguf(&model, "gemma3");
    let m = load(&model);
    assert!(!m.supports_speculative());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn llama_qwen2_phi3_verification_rows_match_incremental_decode() {
    for arch in ["llama", "qwen2", "phi3"] {
        let dir = common::model_dir(&format!("spec-{arch}-rows"));
        let model = dir.join("model.gguf");
        common::write_tiny_gguf(&model, arch);
        check_verification_and_rollback(&model);
        std::fs::remove_dir_all(&dir).ok();
    }
}

fn greedy(max_tokens: u32) -> GenerationOptions {
    GenerationOptions {
        max_tokens,
        temperature: 0.0,
        ..GenerationOptions::default()
    }
}

fn engine(dir: &Path, speculative: Option<SpeculativeConfig>) -> Engine {
    Engine::with_options(
        dir,
        EngineOptions::with_n_ctx(128).speculative(speculative),
    )
    .expect("engine should load tiny model")
}

/// Greedy speculative decoding must be token-for-token identical to plain
/// decoding, across a follow-up request that reuses the pooled KV cache the
/// speculative run left behind.  `expect_rejections` asserts the rollback
/// path actually ran; the tiny deepseek4 fixture's drafter is perfect (its
/// output repeats the context faithfully, so prompt lookup never misses),
/// and its rollback is pinned by the model-level tests above instead.
fn check_engine_equivalence(dir: &Path, expect_rejections: bool) {
    // A repetitive prompt so prompt lookup has n-grams to match.
    let prompt = "a b c d a b c d a b c d a b c d a b";
    // The cost gate is off so the verification machinery runs on every
    // match, whatever the tiny fixture's timings say.
    let config = SpeculativeConfig {
        max_draft: 4,
        max_ngram: 3,
        min_ngram: 1,
        cost_gate: false,
    };

    let plain = engine(dir, None);
    let spec = engine(dir, Some(config));
    assert_eq!(spec.speculative_config(), Some(config));

    let (want, want_usage, _, _) = plain.complete_raw(prompt, &greedy(24)).unwrap();
    let (got, got_usage, _, _) = spec.complete_raw(prompt, &greedy(24)).unwrap();
    assert_eq!(got, want, "speculative output diverged from plain decoding");
    assert_eq!(got_usage.completion_tokens, want_usage.completion_tokens);

    // A prompt whose history predicts a continuation the model does not
    // produce, so drafts get rejected and the KV cache rolled back.
    let misleading = "a b k c d e k c d e a b";
    let (want_m, _, _, _) = plain.complete_raw(misleading, &greedy(24)).unwrap();
    let (got_m, _, _, _) = spec.complete_raw(misleading, &greedy(24)).unwrap();
    assert_eq!(got_m, want_m, "speculative output diverged after rejections");

    let stats = spec.speculative_stats();
    assert!(stats.drafted > 0, "nothing was drafted: {stats:?}");
    assert!(stats.accepted > 0, "nothing was accepted: {stats:?}");
    if expect_rejections {
        assert!(stats.accepted < stats.drafted, "nothing was rejected: {stats:?}");
    }
    assert!(stats.verify_steps > 0);
    assert_eq!(plain.speculative_stats().drafted, 0);

    // Follow-up turn extending prompt + response: the speculative engine
    // continues from its pooled cache, which must hold exactly the tokens
    // it reported.
    let follow = format!("{prompt} {got} c d");
    let (want2, _, _, _) = plain.complete_raw(&follow, &greedy(16)).unwrap();
    let (got2, _, _, _) = spec.complete_raw(&follow, &greedy(16)).unwrap();
    assert_eq!(got2, want2, "follow-up diverged after speculative decoding");
}

#[test]
fn qwen3moe_speculative_greedy_matches_plain_decoding() {
    let dir = common::model_dir("spec-qwen3moe-engine");
    common::write_tiny_qwen3moe_gguf(&dir.join("model.gguf"));
    check_engine_equivalence(&dir, true);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn deepseek2_speculative_greedy_matches_plain_decoding() {
    let dir = common::model_dir("spec-deepseek2-engine");
    common::write_tiny_deepseek2_gguf(&dir.join("model.gguf"));
    check_engine_equivalence(&dir, true);
    std::fs::remove_dir_all(&dir).ok();
}

/// A reasoning budget forces tokens only on a model with reasoning tags;
/// on one without (the tiny vocabulary has none) it changes nothing, so it
/// must not switch drafting off.
#[test]
fn reasoning_budget_keeps_drafting_on_a_model_without_reasoning_tags() {
    let dir = common::model_dir("spec-budget-no-tags");
    common::write_tiny_qwen3moe_gguf(&dir.join("model.gguf"));
    let config = SpeculativeConfig {
        max_draft: 4,
        max_ngram: 3,
        min_ngram: 1,
        cost_gate: false,
    };
    let plain = engine(&dir, None);
    let spec = engine(&dir, Some(config));
    let options = GenerationOptions {
        reasoning_budget: Some(4),
        ..greedy(24)
    };
    let prompt = "a b c d a b c d a b c d a b c d a b";
    let (want, _, _, _) = plain.complete_raw(prompt, &options).unwrap();
    let (got, _, _, _) = spec.complete_raw(prompt, &options).unwrap();
    assert_eq!(got, want);
    let stats = spec.speculative_stats();
    assert!(
        stats.drafted > 0,
        "the budget switched drafting off: {stats:?}"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// The deepseek4 loader (window-only layers): the verification pass and the
/// ring rollback must match incremental decoding.
#[test]
fn deepseek4_verification_rows_match_incremental_decode() {
    let dir = common::model_dir("spec-ds4-rows");
    let model = dir.join("model.gguf");
    common::write_tiny_deepseek4_gguf(&model);
    check_verification_and_rollback(&model);
    std::fs::remove_dir_all(&dir).ok();
}

/// The deepseek4 loader with a CSA layer (ratio 4, overlap 2) plus its
/// indexer compressor: the streaming compressor states are snapshotted and
/// the accepted prefix replayed on rollback, and a stale compressed row
/// written for a block the pass completed is rewritten before it is read.
#[test]
fn deepseek4_compressed_verification_rows_match_incremental_decode() {
    let dir = common::model_dir("spec-ds4c-rows");
    let model = dir.join("model.gguf");
    common::write_tiny_deepseek4_gguf_compress(&model);
    check_verification_and_rollback(&model);
    std::fs::remove_dir_all(&dir).ok();
}

/// Same with an HCA layer (ratio 128, no overlap): the compressor only
/// accumulates inside the verification span, so the rollback replays the
/// accumulator without emitting rows.
#[test]
fn deepseek4_hca_verification_rows_match_incremental_decode() {
    let dir = common::model_dir("spec-ds4h-rows");
    let model = dir.join("model.gguf");
    common::write_tiny_deepseek4_gguf_compress_hca(&model);
    check_verification_and_rollback(&model);
    std::fs::remove_dir_all(&dir).ok();
}

/// V4.1: engram lookback (the token history rolls back too), ratio-2 gated
/// and ratio-1 compressors, and the shared key-owner streams.
#[test]
fn deepseek41_verification_rows_match_incremental_decode() {
    let dir = common::model_dir("spec-ds41-rows");
    let model = dir.join("model.gguf");
    common::write_tiny_deepseek41_gguf(&model);
    check_verification_and_rollback(&model);
    std::fs::remove_dir_all(&dir).ok();
}

/// The engine path end to end on the deepseek4 loader, including rejections
/// (the misleading prompt), KV reuse across a follow-up request, and the
/// non-zero drafted/accepted/rejected counters the issue calls for.
#[test]
fn deepseek4_speculative_greedy_matches_plain_decoding() {
    let dir = common::model_dir("spec-ds4c-engine");
    common::write_tiny_deepseek4_gguf_compress(&dir.join("model.gguf"));
    check_engine_equivalence(&dir, false);
    std::fs::remove_dir_all(&dir).ok();
}

/// The benchmark shape from the issue: on output that repeats its context,
/// speculative decoding must actually be faster — the drafted tokens the
/// model accepts are decoded in one sweep.  Wall-clock on a tiny fixture
/// is noisy, so this compares the engine's own decode-throughput figures
/// (best of several runs each) and prints the speedup and the hit rate.
#[test]
fn deepseek4_speculative_speeds_up_repetitive_output() {
    let dir = common::model_dir("spec-ds4c-bench");
    common::write_tiny_deepseek4_gguf_compress(&dir.join("model.gguf"));
    // A long repetitive tail so prompt lookup drafts long accepted runs.
    let prompt = "a b c d ".repeat(6);

    let plain = engine(&dir, None);
    let spec = engine(&dir, Some(SpeculativeConfig::with_max_draft(8)));

    // Warm both paths once (allocator, page cache) before measuring.
    let _ = plain.complete_raw(&prompt, &greedy(32)).unwrap();
    let _ = spec.complete_raw(&prompt, &greedy(32)).unwrap();

    let best = |e: &Engine| {
        (0..3)
            .map(|_| e.complete_raw(&prompt, &greedy(32)).unwrap().3)
            .fold(f64::MIN, f64::max)
    };
    let plain_tps = best(&plain);
    let spec_tps = best(&spec);
    let stats = spec.speculative_stats();
    println!(
        "deepseek4 speculative bench: plain {plain_tps:.1} t/s, spec {spec_tps:.1} t/s, speedup {:.2}x, acceptance {:.0}% (drafted {}, accepted {})",
        spec_tps / plain_tps,
        stats.acceptance_rate() * 100.0,
        stats.drafted,
        stats.accepted,
    );
    assert!(stats.drafted > 0, "nothing was drafted: {stats:?}");
    assert!(
        spec_tps > plain_tps,
        "speculative decoding must be faster on repetitive output: plain {plain_tps:.1} t/s, spec {spec_tps:.1} t/s"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// The fixed-seed contract also holds on the sampled path, including a
/// correction after a rejected draft.  `top_k = 1` keeps the sampled token
/// deterministic so the repetitive fixture still drafts, while the sampling
/// workspace (and `verify_at`) takes the `Probs` path rather than the greedy
/// shortcut.
#[test]
fn speculative_sampling_matches_plain_for_a_fixed_seed() {
    let dir = common::model_dir("spec-qwen3moe-sampled");
    common::write_tiny_qwen3moe_gguf(&dir.join("model.gguf"));
    let spec = engine(
        &dir,
        Some(SpeculativeConfig {
            cost_gate: false,
            ..SpeculativeConfig::with_max_draft(6)
        }),
    );
    let plain = engine(&dir, None);
    let options = GenerationOptions {
        max_tokens: 24,
        temperature: 0.8,
        top_k: 1,
        seed: Some(1234),
        ..GenerationOptions::default()
    };

    // A repetitive prompt: the drafter proposes and the target accepts.
    let repeat = "a b c a b c a b c a b c a b c";
    let (want, _, _, _) = plain.complete_raw(repeat, &options).unwrap();
    let (got, _, _, _) = spec.complete_raw(repeat, &options).unwrap();
    assert_eq!(got, want, "sampled output diverged from plain decoding");

    // A misleading prompt: the lookup proposes a continuation the model does
    // not choose, so verification rejects and corrects.
    let misleading = "a b k c d e k c d e a b";
    let (want_m, _, _, _) = plain.complete_raw(misleading, &options).unwrap();
    let (got_m, _, _, _) = spec.complete_raw(misleading, &options).unwrap();
    assert_eq!(got_m, want_m, "sampled output diverged after a correction");

    let stats = spec.speculative_stats();
    assert!(stats.drafted > 0, "nothing was drafted: {stats:?}");
    assert!(stats.accepted > 0, "nothing was accepted: {stats:?}");
    assert!(
        stats.accepted < stats.drafted,
        "expected a rejected draft: {stats:?}"
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn unsupported_architecture_falls_back_to_plain_decoding() {
    let dir = common::model_dir("spec-gemma3-engine");
    common::write_tiny_gguf(&dir.join("model.gguf"), "gemma3");
    let plain = engine(&dir, None);
    let spec = engine(&dir, Some(SpeculativeConfig::default()));
    // Not silently ignored: the effective configuration reads back `None`
    // (the load logs a warning naming the architecture).
    assert!(
        spec.speculative_config().is_none(),
        "an unsupported architecture must not keep a speculative configuration"
    );
    let prompt = "a b c a b c a b";
    let (want, _, _, _) = plain.complete_raw(prompt, &greedy(12)).unwrap();
    let (got, _, _, _) = spec.complete_raw(prompt, &greedy(12)).unwrap();
    assert_eq!(got, want);
    assert_eq!(spec.speculative_stats().drafted, 0);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn recurrent_hybrid_speculates_without_changing_output() {
    // A Gated DeltaNet hybrid's state is running, not append-only, so it can
    // only be rewound inside the span of the verification pass that produced
    // it: the layer snapshots its matrices and conv tail beforehand and
    // replays the accepted prefix on rollback.  Speculation must therefore be
    // *enabled* here, and — the part that matters — must not change a token.
    let dir = common::model_dir("spec-qwen3next-engine");
    common::write_tiny_qwen_gguf(&dir.join("model.gguf"), "qwen3next");
    let plain = engine(&dir, None);
    let spec = engine(&dir, Some(SpeculativeConfig::default()));
    assert!(
        spec.speculative_config().is_some(),
        "a snapshotting hybrid must keep the speculative configuration"
    );
    let prompt = "a b c a b c a b";
    let (want, _, _, _) = plain.complete_raw(prompt, &greedy(12)).unwrap();
    let (got, _, _, _) = spec.complete_raw(prompt, &greedy(12)).unwrap();
    assert_eq!(got, want, "speculation must not change the output");
    std::fs::remove_dir_all(&dir).ok();
}

/// The KDA hybrids speculate too: their recurrent state is *running*, not
/// append-only, so the layer snapshots its delta-rule matrices and its three
/// causal-conv tails before the pass and replays the accepted prefix on
/// rollback.  Speculation must therefore be *enabled* here and — the part that
/// matters — must not change a token.
#[test]
fn kda_hybrid_speculates_without_changing_output() {
    // `kimi-linear` is the plain KDA+NoPE-MLA hybrid; `glm5next` adds
    // hyper-connection streams and a k-pool sparse-attention indexer around the
    // same KDA layers.
    // `kimi-linear` is the plain KDA + NoPE-MLA hybrid; `glm5next` wraps the
    // same KDA layers in hyper-connection streams and a k-pool sparse-attention
    // indexer.
    let dir = common::model_dir("spec-kimi-linear-engine");
    common::write_tiny_kimi_gguf(&dir.join("model.gguf"), "kimi-linear", false);
    check_engine_equivalence(&dir, true);
    std::fs::remove_dir_all(&dir).ok();

    let dir = common::model_dir("spec-glm5next-engine");
    common::write_tiny_glm5next_gguf(&dir.join("model.gguf"), "glm5next");
    check_engine_equivalence(&dir, true);
    std::fs::remove_dir_all(&dir).ok();
}

/// The static per-architecture map must classify every supported name: the
/// plain-attention qwen and deepseek2 families plus deepseek4 decode
/// speculatively; so do the recurrent hybrids — the DeltaNet ones
/// (qwen3next, qwen35), the PLE/QSA one (qwen4exp) and the KDA ones
/// (glm5next, kimi-linear, kimi-k3), which snapshot their running state and
/// replay the accepted prefix.  Only the stock candle loaders do not.
#[test]
fn architecture_speculative_map_covers_every_name() {
    use joshua::model::Architecture;

    let supported = [
        "llama",
        "phi3",
        "qwen",
        "qwen2",
        "qwen2moe",
        "qwen2vl",
        "qwen3",
        "qwen3moe",
        "qwen3vl",
        "qwen3vlmoe",
        "qwen3next",
        "qwen35",
        "qwen35moe",
        "qwen4exp",
        "chatglm",
        "glm4",
        "glm4moe",
        "deepseek",
        "deepseek2",
        "glm-dsa",
        "glm5next",
        "glm5-next",
        "kimi-linear",
        "kimi-k3",
        "deepseek4",
        "deepseek41",
    ];
    let unsupported = [
        "gemma",
        "gemma2",
        "gemma3",
        "gemma-embedding",
        "lfm2",
        "phi2",
    ];
    for name in supported {
        let arch = Architecture::from_name(name).expect("listed name resolves");
        assert!(
            arch.supports_speculative_decoding(),
            "{name} should support speculative decoding"
        );
        assert!(
            arch.unsupported_speculative_reason().is_none(),
            "{name} should have no refusal reason"
        );
    }
    for name in unsupported {
        let arch = Architecture::from_name(name).expect("listed name resolves");
        assert!(
            !arch.supports_speculative_decoding(),
            "{name} should not support speculative decoding"
        );
        assert!(
            arch.unsupported_speculative_reason().is_some(),
            "{name} should carry a refusal reason"
        );
    }
    // Every name in the registry is classified (no name falls through a
    // stale map), and the reason strings are non-empty.
    for name in Architecture::supported_names() {
        let arch = Architecture::from_name(name).expect("listed name resolves");
        if let Some(reason) = arch.unsupported_speculative_reason() {
            assert!(!reason.is_empty(), "{name}: empty refusal reason");
        }
    }
}

// ─── Draft-model speculative decoding ───────────────────────────────────────

fn draft_engine(dir: &Path, draft: &Path, draft_max: usize) -> Engine {
    // The cost gate is off so every step drafts, whatever the timings.
    let gate_off = SpeculativeConfig {
        cost_gate: false,
        ..SpeculativeConfig::default()
    };
    Engine::with_options(
        dir,
        EngineOptions::with_n_ctx(128)
            .speculative(Some(gate_off))
            .draft_model(Some(draft.to_path_buf()))
            .draft_max(draft_max),
    )
    .expect("engine should load tiny model with a draft model")
}

/// Greedy draft-model decoding must be token-for-token identical to plain
/// decoding, including a follow-up turn that continues the pooled target and
/// draft caches.  `expect_rejections` asserts the rollback path ran.
fn check_draft_model_equivalence(dir: &Path, draft: &Path, expect_rejections: bool) {
    let plain = engine(dir, None);
    let spec = draft_engine(dir, draft, 4);
    for prompt in ["a b c d e f", "hello world k j i", "a a a a"] {
        let (want, want_usage, _, _) = plain.complete_raw(prompt, &greedy(24)).unwrap();
        let (got, got_usage, _, _) = spec.complete_raw(prompt, &greedy(24)).unwrap();
        assert_eq!(got, want, "draft-model output diverged from plain decoding on {prompt:?}");
        assert_eq!(got_usage.completion_tokens, want_usage.completion_tokens);

        let follow = format!("{prompt} {got} c d");
        let (want2, _, _, _) = plain.complete_raw(&follow, &greedy(16)).unwrap();
        let (got2, _, _, _) = spec.complete_raw(&follow, &greedy(16)).unwrap();
        assert_eq!(got2, want2, "follow-up diverged after draft-model decoding");
    }
    let stats = spec.speculative_stats();
    assert!(stats.drafted > 0, "nothing was drafted: {stats:?}");
    assert!(stats.verify_steps > 0);
    if expect_rejections {
        assert!(stats.accepted < stats.drafted, "nothing was rejected: {stats:?}");
    } else {
        assert_eq!(stats.accepted, stats.drafted, "a self-draft must always be accepted");
    }
}

#[test]
fn draft_model_greedy_matches_plain_decoding_qwen3moe() {
    let dir = common::model_dir("draft-qwen3moe");
    common::write_tiny_qwen3moe_gguf(&dir.join("model.gguf"));
    let draft_dir = common::model_dir("draft-qwen3moe-draft");
    let draft = draft_dir.join("draft.gguf");
    common::write_tiny_qwen_gguf(&draft, "qwen3");
    check_draft_model_equivalence(&dir, &draft, true);
    std::fs::remove_dir_all(&dir).ok();
    std::fs::remove_dir_all(&draft_dir).ok();
}

#[test]
fn draft_model_greedy_matches_plain_decoding_deepseek2() {
    let dir = common::model_dir("draft-deepseek2");
    common::write_tiny_deepseek2_gguf(&dir.join("model.gguf"));
    let draft_dir = common::model_dir("draft-deepseek2-draft");
    let draft = draft_dir.join("draft.gguf");
    common::write_tiny_qwen_gguf(&draft, "qwen3");
    check_draft_model_equivalence(&dir, &draft, true);
    std::fs::remove_dir_all(&dir).ok();
    std::fs::remove_dir_all(&draft_dir).ok();
}

#[test]
fn self_draft_is_always_accepted() {
    // The target drafting for itself predicts every token exactly.
    let dir = common::model_dir("draft-self");
    let model = dir.join("model.gguf");
    common::write_tiny_qwen3moe_gguf(&model);
    check_draft_model_equivalence(&dir, &model, false);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn draft_model_sampling_matches_plain_sampling_distribution() {
    // Over many seeds, the tokens a sampled draft-model run emits after the
    // first (the first comes straight from the prefill logits) must be
    // distributed as plain sampling's.  Each run emits 3 tokens; compare the
    // per-position token histograms.  The low temperature sharpens the tiny
    // fixtures' near-flat logits until target and draft disagree: accepting
    // every draft instead of verifying it moves position 1's top token from
    // ~0.77 to ~0.92, which this check catches.
    let dir = common::model_dir("draft-sampled");
    common::write_tiny_qwen3moe_gguf(&dir.join("model.gguf"));
    let draft_dir = common::model_dir("draft-sampled-draft");
    let draft = draft_dir.join("draft.gguf");
    common::write_tiny_qwen_gguf(&draft, "qwen3");
    let plain = engine(&dir, None);
    let spec = draft_engine(&dir, &draft, 3);
    // The fixture's word-level tokenizer decodes token by token with no
    // separator; its multi-letter words contain letters that are not tokens
    // of their own, so the text splits back into ids unambiguously.
    let vocab = [
        "<unk>", "hello", "world", "</s>", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j",
        "k", "l",
    ];
    let split = |mut text: &str| {
        let mut ids = Vec::new();
        while !text.is_empty() {
            let (id, word) = vocab
                .iter()
                .enumerate()
                .filter(|(_, w)| text.starts_with(**w))
                .max_by_key(|(_, w)| w.len())
                .unwrap_or_else(|| panic!("cannot split {text:?}"));
            ids.push(id);
            text = &text[word.len()..];
        }
        ids
    };

    let runs = 600u64;
    let histogram = |engine: &Engine, seed_base: u64| {
        let mut counts = vec![[0usize; 16]; 3];
        for i in 0..runs {
            let options = GenerationOptions {
                max_tokens: 3,
                temperature: 0.03,
                seed: Some(seed_base + i),
                ..GenerationOptions::default()
            };
            let (text, _, _, _) = engine.complete_raw("a b c", &options).unwrap();
            for (pos, id) in split(&text).into_iter().take(3).enumerate() {
                counts[pos][id] += 1;
            }
        }
        counts
    };
    let want = histogram(&plain, 1_000);
    let got = histogram(&spec, 50_000);
    let stats = spec.speculative_stats();
    assert!(stats.drafted > 0, "nothing was drafted: {stats:?}");
    for pos in 0..3 {
        for t in 0..16 {
            let (a, b) = (want[pos][t] as f64 / runs as f64, got[pos][t] as f64 / runs as f64);
            // ~5 standard deviations of a 600-sample frequency difference.
            let sd = ((a * (1.0 - a) + b * (1.0 - b)) / runs as f64).sqrt();
            assert!(
                (a - b).abs() <= 5.0 * sd + 0.02,
                "position {pos} token {t}: plain {a:.3} vs draft-model {b:.3}"
            );
        }
    }
    std::fs::remove_dir_all(&dir).ok();
    std::fs::remove_dir_all(&draft_dir).ok();
}

#[test]
fn draft_model_on_a_stock_loader_is_refused() {
    let dir = common::model_dir("draft-refused");
    common::write_tiny_qwen3moe_gguf(&dir.join("model.gguf"));
    let draft_dir = common::model_dir("draft-refused-draft");
    let draft = draft_dir.join("draft.gguf");
    common::write_tiny_gguf(&draft, "gemma3");
    let err = Engine::with_options(
        &dir,
        EngineOptions::with_n_ctx(128).draft_model(Some(draft.clone())),
    )
    .err()
    .expect("a gemma3 draft model cannot cut its KV cache back");
    assert!(err.to_string().contains("draft model"), "{err}");
    std::fs::remove_dir_all(&dir).ok();
    std::fs::remove_dir_all(&draft_dir).ok();
}

#[test]
fn sampled_self_draft_matches_plain_token_for_token() {
    // Accepted drafts advance the verification position; emitting a later
    // draft must still be checked against the target's draw for *its* position,
    // not one shifted by the number of earlier acceptances.  A self-draft at a
    // non-zero temperature exercises that with a fixed seed.
    let dir = common::model_dir("draft-sampled-exact");
    let model = dir.join("model.gguf");
    common::write_tiny_qwen3moe_gguf(&model);
    let plain = engine(&dir, None);
    let spec = draft_engine(&dir, &model, 4);
    for seed in 1..=24u64 {
        let options = GenerationOptions {
            max_tokens: 8,
            temperature: 0.8,
            seed: Some(seed),
            ..GenerationOptions::default()
        };
        let (want, _, _, _) = plain.complete_raw("a b c", &options).unwrap();
        let (got, _, _, _) = spec.complete_raw("a b c", &options).unwrap();
        assert_eq!(got, want, "seed {seed}: sampled self-draft diverged from plain decoding");
    }
    let stats = spec.speculative_stats();
    assert!(stats.drafted > 0, "nothing was drafted: {stats:?}");
    // The position shift only appears after an accepted draft advances
    // `n_cur`; without an acceptance the test would pass on the broken code.
    assert!(stats.accepted > 0, "no draft was accepted: {stats:?}");
    std::fs::remove_dir_all(&dir).ok();
}
