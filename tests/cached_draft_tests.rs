//! Cached-experts drafting (`--draft-cached`): the model drafts with only
//! the routed experts it holds in fast memory, and the full model verifies.
//! The drafts must leave the session exactly as they found it (the engine
//! path is in `cached_draft_engine_tests.rs`).

mod common;

use candle_core::{Device, Tensor};
use joshua::model::QuantizedModel;
use std::path::Path;

fn load(model: &Path) -> QuantizedModel {
    common::load_model(model, true)
}

fn last_logits(model: &mut QuantizedModel, tokens: &[u32], offset: usize) -> Vec<f32> {
    let input = Tensor::new(tokens, &Device::Cpu)
        .unwrap()
        .reshape((1, tokens.len()))
        .unwrap();
    model
        .forward(&input, offset)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap()
}

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap()
}

fn assert_close(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() < 1e-4, "{what}: logit {i}: {x} vs {y}");
    }
}

/// Drafting must leave the session as it was: decoding on after a draft
/// matches a session that never drafted, step after step.  With every
/// expert cached (the tiny fixtures sit in RAM) a draft pass *is* the full
/// model, so the drafts must also be the model's own greedy continuation.
fn check_draft_leaves_state(model_path: &Path) {
    let prompt = [1u32, 4, 2, 7, 5, 3];
    let mut m = load(model_path);
    assert!(
        m.supports_cached_draft(),
        "fixture should support cached drafting"
    );
    let mut reference = load(model_path);
    let mut logits = last_logits(&mut m, &prompt, 0);
    let want_prefill = last_logits(&mut reference, &prompt, 0);
    assert_close(&logits, &want_prefill, "prefill");

    for step in 0..4 {
        let pos = prompt.len() + step;
        let next = argmax(&logits);
        let drafts = m.cached_draft(next, pos, 3).unwrap();
        assert_eq!(drafts.len(), 3, "step {step}: draft length");

        // The drafts are the full model's greedy picks.
        let mut probe = load(model_path);
        let mut p = last_logits(&mut probe, &prompt, 0);
        let mut fed = prompt.to_vec();
        // Replay what `m` has been fed since the prompt.
        let mut t = argmax(&p);
        for _ in 0..step {
            p = last_logits(&mut probe, &[t], fed.len());
            fed.push(t);
            t = argmax(&p);
        }
        assert_eq!(t, next);
        let mut greedy = Vec::new();
        let mut q = last_logits(&mut probe, &[t], fed.len());
        for d in 0..3 {
            let pick = argmax(&q);
            greedy.push(pick);
            if d < 2 {
                q = last_logits(&mut probe, &[pick], fed.len() + 1 + d);
            }
        }
        assert_eq!(drafts, greedy, "step {step}: drafts vs greedy");

        // And the session continues exactly like one that never drafted.
        logits = last_logits(&mut m, &[next], pos);
        let want = last_logits(&mut reference, &[next], pos);
        assert_close(&logits, &want, &format!("step {step} after drafting"));
    }
}

#[test]
fn qwen3moe_cached_draft_leaves_state() {
    let dir = common::model_dir("cdraft-qwen3moe");
    let model = dir.join("model.gguf");
    common::write_tiny_qwen3moe_gguf(&model);
    check_draft_leaves_state(&model);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn qwen3next_cached_draft_restores_recurrent_state() {
    let dir = common::model_dir("cdraft-qwen3next");
    let model = dir.join("model.gguf");
    common::write_tiny_qwen_gguf(&model, "qwen3next");
    check_draft_leaves_state(&model);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn deepseek2_cached_draft_leaves_state() {
    let dir = common::model_dir("cdraft-deepseek2");
    let model = dir.join("model.gguf");
    common::write_tiny_deepseek2_gguf(&model);
    check_draft_leaves_state(&model);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn deepseek4_cached_draft_restores_compressors() {
    let dir = common::model_dir("cdraft-ds4c");
    let model = dir.join("model.gguf");
    common::write_tiny_deepseek4_gguf_compress(&model);
    check_draft_leaves_state(&model);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn deepseek41_cached_draft_restores_history() {
    let dir = common::model_dir("cdraft-ds41");
    let model = dir.join("model.gguf");
    common::write_tiny_deepseek41_gguf(&model);
    check_draft_leaves_state(&model);
    std::fs::remove_dir_all(&dir).ok();
}
