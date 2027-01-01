//! Cached-experts drafting (`--draft-cached`) end to end: the engine's
//! output must equal plain decoding whatever the drafts were.
//!
//! Its own test binary, with one test, because the drop-all hook it flips
//! is process-wide: a parallel test would see it.

mod common;

use joshua::{Engine, EngineOptions, GenerationOptions, SpeculativeConfig};
use std::path::Path;
use std::sync::atomic::Ordering;

fn greedy(max_tokens: u32) -> GenerationOptions {
    GenerationOptions {
        max_tokens,
        temperature: 0.0,
        ..GenerationOptions::default()
    }
}

fn engine(dir: &Path, cached_draft: usize) -> Engine {
    // The cost gate is off so every step drafts, whatever the tiny
    // fixture's timings say.
    let gate_off = SpeculativeConfig {
        cost_gate: false,
        ..SpeculativeConfig::default()
    };
    let opts = EngineOptions::with_n_ctx(128).cached_draft(cached_draft);
    let opts = if cached_draft > 0 {
        opts.speculative(Some(gate_off))
    } else {
        opts
    };
    Engine::with_options(dir, opts).expect("engine should load tiny model")
}

/// Greedy output with cached-experts drafting equals plain decoding, both
/// when every expert is cached (every draft accepted) and when none is (the
/// drafts come from the residual and shared experts alone, so most are
/// rejected and rolled back), across a follow-up request on the pooled KV.
/// `expect_rejections`: the fixture's greedy output depends on its routed
/// experts (the tiny qwen and deepseek2 fixtures repeat one token with or
/// without them, so their drafts are right either way).
fn check_engine_equivalence(dir: &Path, expect_rejections: bool) {
    let prompt = "a b c d a b k c d e";
    let plain = engine(dir, 0);
    let (want, want_usage, _, _) = plain.complete_raw(prompt, &greedy(20)).unwrap();
    let follow = format!("{prompt} {want} c d");
    let (want2, _, _, _) = plain.complete_raw(&follow, &greedy(12)).unwrap();

    for drop_all in [false, true] {
        joshua::moe::CACHED_DRAFT_DROP_ALL.store(drop_all, Ordering::Relaxed);
        let spec = engine(dir, 4);
        let got = spec.complete_raw(prompt, &greedy(20));
        let got2 = spec.complete_raw(&follow, &greedy(12));
        joshua::moe::CACHED_DRAFT_DROP_ALL.store(false, Ordering::Relaxed);
        let (got, got_usage, _, _) = got.unwrap();
        let (got2, _, _, _) = got2.unwrap();
        assert_eq!(
            got, want,
            "drop_all={drop_all}: output diverged from plain decoding"
        );
        assert_eq!(got_usage.completion_tokens, want_usage.completion_tokens);
        assert_eq!(got2, want2, "drop_all={drop_all}: follow-up diverged");

        let stats = spec.speculative_stats();
        assert!(
            stats.drafted > 0,
            "drop_all={drop_all}: nothing drafted: {stats:?}"
        );
        if drop_all && expect_rejections {
            assert!(
                stats.accepted < stats.drafted,
                "nothing was rejected: {stats:?}"
            );
        } else if !drop_all {
            assert_eq!(
                stats.accepted, stats.drafted,
                "a full-model draft was rejected: {stats:?}"
            );
        }
    }
}

#[test]
fn cached_draft_matches_plain_decoding() {
    let dir = common::model_dir("cdraft-qwen3moe-engine");
    common::write_tiny_qwen3moe_gguf(&dir.join("model.gguf"));
    check_engine_equivalence(&dir, false);
    std::fs::remove_dir_all(&dir).ok();

    let dir = common::model_dir("cdraft-qwen3next-engine");
    common::write_tiny_qwen_gguf(&dir.join("model.gguf"), "qwen3next");
    check_engine_equivalence(&dir, false);
    std::fs::remove_dir_all(&dir).ok();

    let dir = common::model_dir("cdraft-deepseek2-engine");
    common::write_tiny_deepseek2_gguf(&dir.join("model.gguf"));
    check_engine_equivalence(&dir, false);
    std::fs::remove_dir_all(&dir).ok();

    let dir = common::model_dir("cdraft-ds4c-engine");
    common::write_tiny_deepseek4_gguf_compress(&dir.join("model.gguf"));
    check_engine_equivalence(&dir, true);
    std::fs::remove_dir_all(&dir).ok();

    // A dense model has no experts to cache: cached drafting is ignored and
    // decoding stays plain (do not enable prompt-lookup speculation here,
    // which native `llama` now supports).
    let dir = common::model_dir("cdraft-llama");
    common::write_tiny_llama_gguf(&dir.join("model.gguf"));
    let spec = Engine::with_options(&dir, EngineOptions::with_n_ctx(128).cached_draft(4))
        .expect("engine should load tiny model");
    spec.complete_raw("a b c", &greedy(6)).unwrap();
    assert_eq!(spec.speculative_stats().drafted, 0);
    std::fs::remove_dir_all(&dir).ok();
}
