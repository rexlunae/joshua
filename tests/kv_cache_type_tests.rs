//! `--kv-cache-type`: the loaders that use the shared attention cache
//! (qwen, deepseek2, nemotron) honour a compressed type set at load, keep
//! prefill/decode consistency with it, and stay close to the f32 cache.

mod common;

use common::{assert_close, logits};
use joshua::kv_compress::{with_kv_cache_type, KvCacheType};

/// Logits after a prefill and after each of several decode steps (the
/// decode steps take the fused CPU kernel over the compressed rows).
fn run(model: &std::path::Path, ty: KvCacheType) -> Vec<Vec<f32>> {
    let mut m = with_kv_cache_type(ty, || common::load_model(model, false));
    let prompt = [1u32, 4, 2, 7, 5, 9];
    let mut out = vec![logits(&mut m, &prompt, 0)];
    for (i, tok) in [3u32, 8, 6, 11, 2].into_iter().enumerate() {
        out.push(logits(&mut m, &[tok], prompt.len() + i));
    }
    // A session derived from the weights keeps the model's cache type and
    // reproduces the same first logits.
    let mut session = m.new_session().expect("native loaders share weights");
    assert_close(
        &out[0],
        &logits(&mut session, &prompt, 0),
        1e-5,
        &format!("{ty} session"),
    );
    out
}

fn check(name: &str, write: impl Fn(&std::path::Path)) {
    let dir = common::model_dir(&format!("kv-cache-type-{name}"));
    let model = dir.join("model.gguf");
    write(&model);
    let exact = run(&model, KvCacheType::F32);
    // The f32 type is the default path, bit for bit.
    let mut plain = common::load_model(&model, false);
    assert_eq!(
        exact[0],
        logits(&mut plain, &[1, 4, 2, 7, 5, 9], 0),
        "{name}: f32 type changed output"
    );
    for (ty, tol) in [(KvCacheType::F16, 1e-3), (KvCacheType::Q8, 2e-2)] {
        let got = run(&model, ty);
        // The type reached the attention layers: some logit moved.
        let moved = exact
            .iter()
            .flatten()
            .zip(got.iter().flatten())
            .any(|(a, b)| a != b);
        assert!(
            moved,
            "{name} {ty}: output identical to f32, so the cache type was not applied"
        );
        for (step, (a, b)) in exact.iter().zip(&got).enumerate() {
            assert!(
                b.iter().all(|v| v.is_finite()),
                "{name} {ty} step {step}: non-finite logits"
            );
            assert_close(a, b, tol, &format!("{name} {ty} step {step}"));
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn qwen_attention_layers_take_the_cache_type() {
    for arch in ["qwen3", "qwen3moe", "qwen35"] {
        check(arch, |p| common::write_tiny_qwen_gguf(p, arch));
    }
}

#[test]
fn deepseek2_gqa_and_mla_take_the_cache_type() {
    check("deepseek", common::write_tiny_deepseek_gguf);
    check("deepseek2", common::write_tiny_deepseek2_gguf);
}

#[test]
fn nemotron_attention_takes_the_cache_type() {
    check("nemotron", common::write_tiny_nemotron_h_gguf);
}
