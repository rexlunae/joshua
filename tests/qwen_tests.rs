//! Native (pure-Rust) validation for the Qwen family loader
//! (`quantized_qwen`) across every architecture it serves, the GLM ones
//! (`chatglm`, `glm4`, `glm4moe`) included.  These run on the
//! default `cargo test` — no llama.cpp, no network.

mod common;

use candle_core::{Device, Tensor};
use common::{assert_close, logits};
use joshua::model::Architecture;

fn load(model: &std::path::Path) -> joshua::model::QuantizedModel {
    common::load_model(model, false)
}

/// Every architecture the Qwen loader serves, with whether its layers
/// include recurrent (Gated DeltaNet) state.
const ARCHES: &[(&str, bool)] = &[
    ("qwen", false),
    ("qwen2moe", false),
    ("qwen2vl", false),
    ("qwen3", false),
    ("qwen3moe", false),
    ("qwen3vl", false),
    ("qwen3vlmoe", false),
    ("qwen3next", true),
    ("qwen35", true),
    ("qwen35moe", true),
    ("qwen4exp", true),
    ("chatglm", false),
    ("glm4", false),
    ("glm4moe", false),
];

#[test]
fn every_qwen_architecture_is_supported() {
    for &(name, _) in ARCHES {
        let arch = Architecture::from_name(name).unwrap_or_else(|| panic!("{name} unsupported"));
        assert!(
            arch.is_native(),
            "{name} should load through the native Qwen loader"
        );
        assert!(arch.shares_weights(), "{name}");
    }
    // The remaining Qwen-branded registry entries are recognised with a
    // specific "known but not loadable" error rather than "unrecognised".
    for name in ["qwen3tts", "rwkv6qwen2"] {
        assert_eq!(Architecture::from_name(name), None, "{name}");
        assert!(Architecture::is_known_llama_cpp_arch(name), "{name}");
    }
}

/// Every architecture loads, produces finite non-degenerate logits, and
/// gives the same next-token logits whether the prompt is prefilled at once
/// or fed token by token through the cache / recurrent state — across a
/// fresh session derived from the same weights.
#[test]
fn qwen_family_prefill_matches_incremental_decode() {
    for &(arch, _) in ARCHES {
        let dir = common::model_dir(&format!("qwen-family-{arch}"));
        let model = dir.join("model.gguf");
        common::write_tiny_qwen_gguf(&model, arch);
        let tokens = [1u32, 4, 2, 7, 5, 9];

        let mut prefill_model = load(&model);
        let prefill = logits(&mut prefill_model, &tokens, 0);
        assert_eq!(
            prefill.len(),
            16,
            "{arch}: logits must cover the 16-token vocab"
        );
        assert!(
            prefill.iter().all(|v| v.is_finite()),
            "{arch}: logits not finite: {prefill:?}"
        );
        let first = prefill[0];
        assert!(
            prefill.iter().any(|v| (v - first).abs() > 1e-6),
            "{arch}: logits are degenerate"
        );

        let mut step_model = prefill_model
            .new_session()
            .expect("native loaders share weights");
        let mut last = Vec::new();
        for (pos, &tok) in tokens.iter().enumerate() {
            last = logits(&mut step_model, &[tok], pos);
        }
        assert_close(
            &prefill,
            &last,
            1e-4,
            &format!("{arch} prefill vs incremental"),
        );

        // Two-part prefill (a chunk boundary mid-prompt) agrees as well.
        let mut chunked = prefill_model.new_session().unwrap();
        let _ = logits(&mut chunked, &tokens[..4], 0);
        let tail = logits(&mut chunked, &tokens[4..], 4);
        assert_close(&prefill, &tail, 1e-4, &format!("{arch} chunked prefill"));

        std::fs::remove_dir_all(&dir).ok();
    }
}

/// Clearing the cache resets recurrent state too, so an unrelated prompt
/// gets exactly a fresh model's logits.
#[test]
fn qwen_family_clear_resets_all_state() {
    for &(arch, _) in ARCHES {
        let dir = common::model_dir(&format!("qwen-family-clear-{arch}"));
        let model = dir.join("model.gguf");
        common::write_tiny_qwen_gguf(&model, arch);

        let mut m = load(&model);
        assert!(m.supports_kv_clear(), "{arch}");
        let fresh = logits(&mut m, &[3, 8, 1], 0);
        let _ = logits(&mut m, &[5, 6], 3);
        assert!(m.clear_kv_cache());
        let again = logits(&mut m, &[3, 8, 1], 0);
        assert_close(&fresh, &again, 1e-5, &format!("{arch} after clear"));

        std::fs::remove_dir_all(&dir).ok();
    }
}

/// Rolling a verification pass back to `keep` must leave the recurrent layers
/// in exactly the state plain incremental decoding would have produced.
///
/// This is the invariant the whole snapshot/replay path exists to protect: a
/// DeltaNet layer's matrices *and* its causal conv tail are running state, and
/// a rollback that restores only the pre-pass copy would also discard the
/// tokens that were accepted.  Unlike an end-to-end generation test it forces
/// the case deterministically, because the draft only has to be *checked* and
/// then rolled back — nothing has to guess it.
///
/// For each `keep` in `0..=n` the test runs one multi-position pass over `n`
/// draft tokens, rolls back to `keep`, then decodes `alt` — a token stream that
/// shares nothing with the draft tail — and compares against a reference model
/// fed the same tokens one at a time.  The replacement tokens matter: re-feeding
/// the *same* token the draft held would leave every cached derived state (the
/// QSA indexer's pooled block keys, whose blocks straddle the rewind point)
/// numerically unchanged, so a rollback that kept them stale would still pass.
/// Comparing several positions past the rewind does exercise them, because a
/// stale pooled block only shows up once the indexer has to choose between
/// blocks again.
#[test]
fn qwen_recurrent_verify_rollback_matches_incremental_decode() {
    for &(arch, recurrent) in ARCHES {
        if !recurrent {
            continue;
        }
        let dir = common::model_dir(&format!("qwen-verify-rollback-{arch}"));
        let model = dir.join("model.gguf");
        common::write_tiny_qwen_gguf(&model, arch);
        // No capability-based skip: every recurrent architecture here rewinds,
        // and if one ever stops, this test must fail loudly rather than quietly
        // stop checking its rollback.  `qwen_family_truncation_support_matches_
        // state_kind` covers the capability predicate separately.
        assert!(
            load(&model).supports_speculative(),
            "{arch} must be able to roll a verification pass back"
        );
        // The draft the target model rejects...
        let draft: [u32; 6] = [1, 4, 2, 7, 3, 5];
        // ...and the continuation it actually walks after the rollback.
        let alt: [u32; 3] = [6, 9, 1];
        let n = draft.len();
        // How many positions past the rewind to compare.
        let steps = alt.len();

        for keep in 0..=n {
            // Reference: plain incremental decode of exactly the retained
            // prefix, then of the continuation.
            let mut reference = load(&model);
            for (i, &t) in draft.iter().take(keep).enumerate() {
                common::logits(&mut reference, &[t], i);
            }
            let mut want = Vec::new();
            for (i, &t) in alt.iter().take(steps).enumerate() {
                want = common::logits(&mut reference, &[t], keep + i);
            }

            // Subject: one multi-position verification pass over all `n` draft
            // tokens, roll it back to `keep`, then decode the same continuation.
            let mut m = load(&model);
            let input = Tensor::new(&draft[..n], &Device::Cpu).unwrap().unsqueeze(0).unwrap();
            m.forward_all_logits(&input, 0).unwrap();
            assert!(
                m.truncate_kv_cache(keep).unwrap(),
                "{arch}: a pending verification pass must be rollable back"
            );
            let mut got = Vec::new();
            for (i, &t) in alt.iter().take(steps).enumerate() {
                got = common::logits(&mut m, &[t], keep + i);
            }
            common::assert_close(&want, &got, 1e-4, &format!("{arch} rollback to {keep}"));
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// reuse, speculative rollback); recurrent models report that they cannot
/// and refuse rather than silently keeping stale state.
///
/// Speculative decoding is the one exception: a *just-run* verification pass
/// is always rolled back inside its own span, and a recurrent layer snapshots
/// its running state and replays the accepted prefix, so every architecture
/// here can verify and reject a draft.  An *arbitrary* backward rewind is a
/// different request and stays refused for recurrent models.
#[test]
fn qwen_family_truncation_support_matches_state_kind() {
    for &(arch, recurrent) in ARCHES {
        let dir = common::model_dir(&format!("qwen-family-trunc-{arch}"));
        let model = dir.join("model.gguf");
        common::write_tiny_qwen_gguf(&model, arch);

        let mut m = load(&model);
        assert_eq!(m.supports_kv_truncate(), !recurrent, "{arch}");
        // Every architecture here snapshots its running state — the DeltaNet
        // matrices, the PLE conv window, the QSA indexer keys — so all of them
        // can roll back their own verification pass.
        assert!(m.supports_speculative(), "{arch}");
        let full = logits(&mut m, &[1, 4, 2, 7], 0);
        if recurrent {
            assert!(
                !m.truncate_kv_cache(2).unwrap(),
                "{arch}: truncation must be refused"
            );
        } else {
            // Rewind to the shared 2-token prefix and diverge from there.
            assert!(m.truncate_kv_cache(2).unwrap());
            let edited = logits(&mut m, &[2, 7], 2);
            assert_close(&full, &edited, 1e-4, &format!("{arch} truncate + re-feed"));
        }

        std::fs::remove_dir_all(&dir).ok();
    }
}

/// Every recurrent architecture rewinds an edited conversation to a prefix
/// checkpoint and continues exactly like a session that never saw the
/// discarded tokens (see `common::check_prefix_checkpoint_rewind`).
#[test]
fn qwen_recurrent_prefix_checkpoint_rewind_matches_fresh() {
    for &(arch, recurrent) in ARCHES {
        if !recurrent {
            continue;
        }
        let dir = common::model_dir(&format!("qwen-prefix-checkpoint-{arch}"));
        let model = dir.join("model.gguf");
        common::write_tiny_qwen_gguf(&model, arch);
        common::check_prefix_checkpoint_rewind(&load(&model), arch);
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// Every architecture's state survives the prefix cache's snapshot round
/// trip (see `common::check_snapshot_restore`).
#[test]
fn qwen_snapshot_restore_matches_fresh() {
    for &(arch, _) in ARCHES {
        let dir = common::model_dir(&format!("qwen-snapshot-{arch}"));
        let model = dir.join("model.gguf");
        common::write_tiny_qwen_gguf(&model, arch);
        common::check_snapshot_restore(&load(&model), arch);
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// Every architecture's logits match golden values from an independent
/// float64 NumPy transcription of llama.cpp's `src/models/qwen*.cpp` graphs
/// (`tests/data/qwen_family_reference_logits.txt`), run on the same tiny
/// fixtures.  The fixtures are built so each architecture's distinguishing
/// feature moves the logits well past the tolerance (the M-RoPE sections
/// freeze a frequency; the DeltaNet layers have more key heads than one, so
/// grouped vs tiled head sharing differ; …).
#[test]
fn qwen_family_matches_llama_cpp_reference() {
    let golden = include_str!("data/qwen_family_reference_logits.txt");
    let mut checked = 0;
    for line in golden
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
    {
        let mut parts = line.split_whitespace();
        let arch = parts.next().unwrap();
        let want: Vec<f32> = parts.map(|x| x.parse().unwrap()).collect();

        let dir = common::model_dir(&format!("qwen-family-ref-{arch}"));
        let model = dir.join("model.gguf");
        common::write_tiny_qwen_gguf(&model, arch);
        let got = logits(&mut load(&model), &[1, 4, 2, 7, 5, 9], 0);
        assert_close(&got, &want, 1e-6, &format!("{arch} vs llama.cpp reference"));
        checked += 1;
        std::fs::remove_dir_all(&dir).ok();
    }
    // qwen4exp has its own all-position reference below.
    assert_eq!(checked, ARCHES.len() - 1, "every architecture has a reference");
}

/// `qwen4exp` (hyper-connections, QSA block-sparse attention, PLE n-gram
/// hash embeddings) matches an independent float64 NumPy transcription of
/// llama.cpp's `src/models/qwen4exp.cpp` at **every** position
/// (`tests/data/qwen4exp_reference_logits.txt`).  The prompt is longer than
/// the fixture's QSA budget (2 cells + tail), so most queries attend
/// sparsely, and it contains an EOS to exercise the PLE hash reset.  Every
/// position is checked because the QSA layer is the last layer: only the
/// earlier rows expose each query's own selection.
#[test]
fn qwen4exp_matches_llama_cpp_reference_at_every_position() {
    let tokens = [1u32, 4, 2, 7, 5, 9, 3, 6, 8, 4, 1];
    let golden = include_str!("data/qwen4exp_reference_logits.txt");
    let want: Vec<Vec<f32>> = golden
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .map(|l| l.split_whitespace().map(|x| x.parse().unwrap()).collect())
        .collect();
    assert_eq!(want.len(), tokens.len());

    let dir = common::model_dir("qwen4exp-ref");
    let model = dir.join("model.gguf");
    common::write_tiny_qwen_gguf(&model, "qwen4exp");
    let mut m = load(&model);
    let input = Tensor::new(&tokens[..], &Device::Cpu).unwrap().unsqueeze(0).unwrap();
    let got: Vec<Vec<f32>> = m
        .forward_all_logits(&input, 0)
        .unwrap()
        .squeeze(0)
        .unwrap()
        .to_vec2()
        .unwrap();
    for (pos, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_close(g, w, 1e-6, &format!("qwen4exp position {pos} vs llama.cpp reference"));
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// Rewrite the tiny `qwen4exp` fixture the way llama.cpp's Qwen4 converter
/// lays out the same weights: matmuls that read one input stacked into a
/// single tensor (`hc_*_down_inject` on every mixer, `attn_qkv_gate` and
/// `ssm_beta_alpha` on the DeltaNet layer), and the PLE table stored scaled
/// down with a `per_layer_token_embd.scale` that restores it.
fn write_qwen4_converter_layout(src: &std::path::Path, dst: &std::path::Path) {
    use candle_core::quantized::{gguf_file, GgmlDType, QTensor};
    use std::collections::BTreeMap;

    const PLE_SCALE: f32 = 4.0;
    let mut file = std::fs::File::open(src).unwrap();
    let content = gguf_file::Content::read(&mut file).unwrap();
    let mut tensors: BTreeMap<String, Tensor> = BTreeMap::new();
    for name in content.tensor_infos.keys() {
        let qt = content.tensor(&mut file, name, &Device::Cpu).unwrap();
        tensors.insert(name.clone(), qt.dequantize(&Device::Cpu).unwrap());
    }
    let mut merge = |merged: String, parts: [String; 2]| {
        let a = tensors.remove(&parts[0]).unwrap_or_else(|| panic!("{} missing", parts[0]));
        let b = tensors.remove(&parts[1]).unwrap_or_else(|| panic!("{} missing", parts[1]));
        tensors.insert(merged, Tensor::cat(&[&a, &b], 0).unwrap());
    };
    for layer in 0..2 {
        let p = format!("blk.{layer}");
        for m in ["hc_attn", "hc_ffn"] {
            merge(
                format!("{p}.{m}_down_inject.weight"),
                [format!("{p}.{m}_down.weight"), format!("{p}.{m}_inject.weight")],
            );
        }
    }
    merge(
        "blk.0.attn_qkv_gate.weight".into(),
        ["blk.0.attn_qkv.weight".into(), "blk.0.attn_gate.weight".into()],
    );
    merge(
        "blk.0.ssm_beta_alpha.weight".into(),
        ["blk.0.ssm_beta.weight".into(), "blk.0.ssm_alpha.weight".into()],
    );
    let table = tensors.remove("per_layer_token_embd.weight").unwrap();
    tensors.insert(
        "per_layer_token_embd.weight".into(),
        (table / PLE_SCALE as f64).unwrap(),
    );
    tensors.insert(
        "per_layer_token_embd.scale".into(),
        Tensor::new(&[PLE_SCALE], &Device::Cpu).unwrap(),
    );

    let qtensors: Vec<(String, QTensor)> = tensors
        .into_iter()
        .map(|(name, t)| (name, QTensor::quantize(&t, GgmlDType::F32).unwrap()))
        .collect();
    let refs: Vec<(&str, &QTensor)> = qtensors.iter().map(|(n, q)| (n.as_str(), q)).collect();
    let metadata: Vec<(&str, &gguf_file::Value)> = content
        .metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v))
        .collect();
    gguf_file::write(&mut std::fs::File::create(dst).unwrap(), &metadata, &refs).unwrap();
}

/// Rewrite `src` (the [`write_qwen4_converter_layout`] file) twice: `fp8`
/// with the PLE table re-encoded as `F8_E4M3` bytes (nearest value, its
/// existing scale kept), and `decoded` with an f32 table holding exactly
/// what those bytes decode to, times the scale, and no scale tensor.
fn write_fp8_ple_table(src: &std::path::Path, fp8: &std::path::Path, decoded: &std::path::Path) {
    use candle_core::quantized::gguf_file;
    use common::RawTensor;
    use joshua::mxfp4::f8_e4m3_to_f32;

    let mut file = std::fs::File::open(src).unwrap();
    let content = gguf_file::Content::read(&mut file).unwrap();
    let metadata: Vec<(String, gguf_file::Value)> = content
        .metadata
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let mut plain = Vec::new();
    let (mut table, mut dims, mut scale) = (Vec::new(), Vec::new(), 0f32);
    for name in content.tensor_infos.keys() {
        let t = content
            .tensor(&mut file, name, &Device::Cpu)
            .unwrap()
            .dequantize(&Device::Cpu)
            .unwrap();
        let values: Vec<f32> = t.flatten_all().unwrap().to_vec1().unwrap();
        match name.as_str() {
            "per_layer_token_embd.weight" => {
                dims = t.dims().to_vec();
                table = values;
            }
            "per_layer_token_embd.scale" => scale = values[0],
            _ => plain.push(RawTensor::f32(name, values, t.dims())),
        }
    }
    assert!(scale > 1.0 && !table.is_empty(), "fixture has a scaled PLE table");
    let nearest = |v: f32| -> u8 {
        (0..=255u8)
            .filter(|&b| !f8_e4m3_to_f32(b).is_nan())
            .min_by(|&x, &y| {
                (f8_e4m3_to_f32(x) - v)
                    .abs()
                    .total_cmp(&(f8_e4m3_to_f32(y) - v).abs())
            })
            .unwrap()
    };
    let bytes: Vec<u8> = table.iter().map(|&v| nearest(v)).collect();
    assert!(
        bytes.iter().any(|&b| f8_e4m3_to_f32(b) != table[0]),
        "table values are not all equal"
    );

    let mut with_fp8: Vec<RawTensor> = plain
        .iter()
        .map(|t| RawTensor { name: t.name.clone(), dtype: t.dtype, dims: t.dims.clone(), data: t.data.clone() })
        .collect();
    with_fp8.push(RawTensor { name: "per_layer_token_embd.weight".into(), dtype: 43, dims: dims.clone(), data: bytes.clone() });
    with_fp8.push(RawTensor::f32("per_layer_token_embd.scale", vec![scale], &[1]));
    common::write_raw_gguf(fp8, &metadata, &with_fp8);

    let mut with_f32 = plain;
    let values = bytes.iter().map(|&b| f8_e4m3_to_f32(b) * scale).collect();
    with_f32.push(RawTensor::f32("per_layer_token_embd.weight", values, &dims));
    common::write_raw_gguf(decoded, &metadata, &with_f32);
}

/// Qwen4 GGUFs from llama.cpp's converter (`qwen4exp`, with the merged
/// projections and a scaled PLE table) give the same logits at every
/// position as the split layout, so they also match the llama.cpp reference.
#[test]
fn qwen4_converter_layout_matches_llama_cpp_reference() {
    let tokens = [1u32, 4, 2, 7, 5, 9, 3, 6, 8, 4, 1];
    let golden = include_str!("data/qwen4exp_reference_logits.txt");
    let want: Vec<Vec<f32>> = golden
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .map(|l| l.split_whitespace().map(|x| x.parse().unwrap()).collect())
        .collect();

    let dir = common::model_dir("qwen4-converter-layout");
    let split = dir.join("split.gguf");
    let merged = dir.join("model.gguf");
    common::write_tiny_qwen_gguf(&split, "qwen4exp");
    write_qwen4_converter_layout(&split, &merged);
    let mut m = load(&merged);
    let input = Tensor::new(&tokens[..], &Device::Cpu).unwrap().unsqueeze(0).unwrap();
    let got: Vec<Vec<f32>> = m
        .forward_all_logits(&input, 0)
        .unwrap()
        .squeeze(0)
        .unwrap()
        .to_vec2()
        .unwrap();
    assert_eq!(got.len(), want.len());
    for (pos, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_close(g, w, 1e-5, &format!("Qwen4 layout position {pos} vs llama.cpp reference"));
    }

    // The same table kept as llama.cpp's FP8 export keeps it: `F8_E4M3`
    // bytes (ggml type 43) plus the scale.  It must give the logits of an
    // f32 table holding exactly those decoded values times the scale.
    let fp8 = dir.join("fp8.gguf");
    let decoded = dir.join("fp8-decoded.gguf");
    write_fp8_ple_table(&merged, &fp8, &decoded);
    let mut a = load(&fp8);
    let mut b = load(&decoded);
    let fa = logits(&mut a, &tokens, 0);
    let fb = logits(&mut b, &tokens, 0);
    assert_close(&fa, &fb, 1e-5, "FP8 PLE table vs its f32 decode");

    // Prefill then decode through the merged layout agrees with one pass.
    let mut fresh = load(&merged);
    let prefix = logits(&mut fresh, &tokens[..6], 0);
    assert_close(&prefix, &got[5], 1e-5, "Qwen4 layout prefill");
    for (i, &t) in tokens[6..].iter().enumerate() {
        let step = logits(&mut fresh, &[t], 6 + i);
        assert_close(&step, &got[6 + i], 1e-4, &format!("Qwen4 layout decode {}", 6 + i));
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// The layer-streaming prefill (layer-outer, chunk-inner) reproduces a
/// single forward for every architecture — including the ones whose layers
/// carry recurrent state and read the token history (qwen4exp's PLE), which
/// the sweep feeds chunk by chunk.
#[test]
fn qwen_family_streamed_prefill_matches_forward() {
    use joshua::stream_prefill::Chunk;
    let tokens = [1u32, 4, 2, 7, 5, 9, 3, 6, 8, 4, 1];
    for &(arch, _) in ARCHES {
        let dir = common::model_dir(&format!("qwen-family-stream-{arch}"));
        let model = dir.join("model.gguf");
        common::write_tiny_qwen_gguf(&model, arch);

        let mut single = load(&model);
        let want = logits(&mut single, &tokens, 0);
        let mut streamed = single.new_session().unwrap();
        let chunks = [
            Chunk { tokens: &tokens[..4], pos: 0 },
            Chunk { tokens: &tokens[4..7], pos: 4 },
            Chunk { tokens: &tokens[7..], pos: 7 },
        ];
        let got: Vec<f32> = streamed
            .prefill_streamed(&chunks, &Device::Cpu)
            .unwrap()
            .squeeze(0)
            .unwrap()
            .to_vec1()
            .unwrap();
        assert_close(&want, &got, 1e-4, &format!("{arch} streamed prefill"));
        // The streamed session continues decoding like the single one.
        let a = logits(&mut single, &[2], tokens.len());
        let b = logits(&mut streamed, &[2], tokens.len());
        assert_close(&a, &b, 1e-4, &format!("{arch} decode after streamed prefill"));
        std::fs::remove_dir_all(&dir).ok();
    }
}
