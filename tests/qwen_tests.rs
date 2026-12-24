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

        let mut m = common::load_model(&model, true);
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
            let mut m = common::load_model(&model, true);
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

#[cfg(feature = "cuda")]
#[test]
fn cuda_delta_verify_and_snapshot_continue_like_plain_decode() -> anyhow::Result<()> {
    let dev = Device::new_cuda(0)?;
    for &(arch, recurrent) in ARCHES {
        if !recurrent {
            continue;
        }
        let dir = common::model_dir(&format!("cuda-delta-{arch}"));
        let path = dir.join("model.gguf");
        common::write_tiny_qwen_gguf(&path, arch);
        let mut file = std::fs::File::open(&path)?;
        let ct = joshua::gguf_ext::read_header(&mut file)?.to_candle_content()?;
        let mut model = joshua::model::QuantizedModel::from_gguf_mmap_placed(
            ct, &mut file, &dev, &Device::Cpu, None, None, 16, None, joshua::EngramTier::Auto,
        )?;
        let mut reference = load(&path);
        let tokens = [1u32, 4, 2, 7, 5, 9];
        common::logits_dev(&mut model, &tokens[..2], 0, &dev)?;
        let bytes = model.state_bytes();
        let parked = model.snapshot(2, 2, &Device::Cpu)?.unwrap();
        assert_eq!(parked.bytes(), bytes);
        let input = Tensor::new(&tokens[2..], &dev)?.unsqueeze(0)?;
        let all = model.forward_all_logits(&input, 2)?;
        assert_eq!(all.dims(), [1, 4, 16]);
        let rows = all.squeeze(0)?.to_vec2::<f32>()?;
        for (i, &token) in tokens.iter().enumerate() {
            let want = logits(&mut reference, &[token], i);
            if i >= 2 {
                assert_close(&rows[i - 2], &want, 1e-4, arch);
            }
        }
        assert!(model.truncate_kv_cache(4)?);
        let got = common::logits_dev(&mut model, &[6], 4, &dev)?;
        assert!(model.restore_snapshot(parked)?);
        common::logits_dev(&mut model, &tokens[2..4], 2, &dev)?;
        let want = common::logits_dev(&mut model, &[6], 4, &dev)?;
        assert_close(&got, &want, 1e-4, arch);
        std::fs::remove_dir_all(dir)?;
    }
    Ok(())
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

        let mut m = common::load_model(&model, true);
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

/// `qwen4exp` with merged weights (`hc_*_down_inject`, `attn_qkv_gate`,
/// `ssm_beta_alpha`, plus optional fused full-attention `attn_qkv`, matching
/// llama.cpp #31028/#33853) must match `qwen4exp_reference_logits.txt` at
/// every position.
#[test]
fn qwen4exp_merged_tensors_match_reference_at_every_position() {
    let tokens = [1u32, 4, 2, 7, 5, 9, 3, 6, 8, 4, 1];
    let golden = include_str!("data/qwen4exp_reference_logits.txt");
    let want: Vec<Vec<f32>> = golden
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .map(|l| l.split_whitespace().map(|x| x.parse().unwrap()).collect())
        .collect();

    for fused_full_qkv in [false, true] {
        let dir = common::model_dir(&format!("qwen4exp-merged-{fused_full_qkv}"));
        let model = dir.join("model.gguf");
        common::write_tiny_qwen4exp_merged_gguf(&model, fused_full_qkv);
        let mut m = common::load_model(&model, true);
        let input = Tensor::new(&tokens[..], &Device::Cpu).unwrap().unsqueeze(0).unwrap();
        let got: Vec<Vec<f32>> = m
            .forward_all_logits(&input, 0)
            .unwrap()
            .squeeze(0)
            .unwrap()
            .to_vec2()
            .unwrap();
        assert_eq!(
            got.len(),
            want.len(),
            "qwen4exp merged(fused_qkv={fused_full_qkv}) row count"
        );
        for (pos, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_close(
                g,
                w,
                1e-6,
                &format!("qwen4exp merged(fused_qkv={fused_full_qkv}) pos {pos}"),
            );
        }
        // Engram / PLE residency must report the mapped PLE table separately.
        let report = m.engram_residency().expect("qwen4exp PLE residency");
        assert_eq!(report.layers, 1);
        assert!(report.bytes_total > 0, "mapped PLE bytes must be positive");
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// Dense `qwen4exp` (`expert_count = 0`, llama.cpp #33626) and raw-block
/// `IQ4_NL` PLE (with `.scale`) + `IQ4_NL` `token_embd` + `IQ4_NL` routed
/// experts all produce identical logits across prefill and incremental decode.
#[test]
fn qwen4exp_dense_and_raw_experts_prefill_matches_decode() {
    let tokens = [1u32, 4, 2, 7, 5, 9, 3, 6];

    // Dense qwen4exp.
    let dir = common::model_dir("qwen4exp-dense");
    let model = dir.join("model.gguf");
    common::write_tiny_qwen4exp_dense_gguf(&model);
    let mut whole = load(&model);
    let want = logits(&mut whole, &tokens, 0);
    let mut step = whole.new_session().unwrap();
    let mut last = Vec::new();
    for (i, &t) in tokens.iter().enumerate() {
        last = logits(&mut step, &[t], i);
    }
    assert_close(&last, &want, 1e-5, "qwen4exp dense prefill vs decode");
    std::fs::remove_dir_all(&dir).ok();

    // Raw IQ4_NL token_embd + IQ4_NL PLE (with scale) + IQ4_NL routed experts.
    let dir_a = common::model_dir("qwen4exp-raw-unscaled");
    let model_a = dir_a.join("model.gguf");
    common::write_tiny_qwen4exp_raw_gguf(&model_a, None);
    let mut raw_a = common::load_model(&model_a, true);
    let want_a = logits(&mut raw_a, &tokens, 0);
    let mut step_a = raw_a.new_session().unwrap();
    let mut last_a = Vec::new();
    for (i, &t) in tokens.iter().enumerate() {
        last_a = logits(&mut step_a, &[t], i);
    }
    assert_close(&last_a, &want_a, 1e-5, "qwen4exp raw prefill vs decode");
    let report = raw_a.engram_residency().expect("raw PLE residency");
    assert_eq!(report.layers, 1);
    assert!(report.bytes_total > 0);

    // Non-unit `per_layer_token_embd.scale` must measurably change outputs.
    let dir_b = common::model_dir("qwen4exp-raw-scaled");
    let model_b = dir_b.join("model.gguf");
    common::write_tiny_qwen4exp_raw_gguf(&model_b, Some(2.5));
    let mut raw_b = common::load_model(&model_b, true);
    let want_b = logits(&mut raw_b, &tokens, 0);
    let max_diff = want_a
        .iter()
        .zip(&want_b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff > 1e-3,
        "per_layer_token_embd.scale must affect logits (max_diff={max_diff})"
    );
    std::fs::remove_dir_all(&dir_a).ok();
    std::fs::remove_dir_all(&dir_b).ok();
}

/// A 2-part split `qwen4exp` GGUF (`-00001-of-00002.gguf` + `-00002-of-00002.gguf`
/// holding `per_layer_token_embd.weight`) matches `qwen4exp_reference_logits.txt`
/// at every position and loads through `Engine::new` (both by shard-1 path and
/// by directory).
#[test]
fn qwen4exp_split_gguf_matches_single_file_reference() {
    use joshua::{Engine, GenerationOptions};
    let tokens = [1u32, 4, 2, 7, 5, 9, 3, 6, 8, 4, 1];
    let golden = include_str!("data/qwen4exp_reference_logits.txt");
    let want: Vec<Vec<f32>> = golden
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .map(|l| l.split_whitespace().map(|x| x.parse().unwrap()).collect())
        .collect();

    let dir = common::model_dir("qwen4exp-split");
    let (shard1, shard2, _) = common::write_tiny_qwen4exp_split_gguf(&dir);
    // Remove the root tokenizer.json written by `common::model_dir` so this
    // test proves `tokenizer-compat/tokenizer.json` fallback is actually used.
    std::fs::remove_file(dir.join("tokenizer.json")).unwrap();
    std::fs::create_dir_all(dir.join("tokenizer-compat")).unwrap();
    std::fs::write(
        dir.join("tokenizer-compat").join("tokenizer.json"),
        common::TOKENIZER_JSON,
    )
    .unwrap();

    // Direct QuantizedModel multi-shard load matches golden logits to 1e-6.
    let f1 = std::fs::File::open(&shard1).unwrap();
    let m1 = std::sync::Arc::new(unsafe { memmap2::Mmap::map(&f1).unwrap() });
    let f2 = std::fs::File::open(&shard2).unwrap();
    let m2 = std::sync::Arc::new(unsafe { memmap2::Mmap::map(&f2).unwrap() });
    let mut cur = std::io::Cursor::new(&m1[..]);
    let ct = candle_core::quantized::gguf_file::Content::read(&mut cur).unwrap();
    let extra = vec![joshua::tensor_source::ExtraShard::from_mmap(m2, false).unwrap()];
    let mut model = joshua::model::QuantizedModel::from_gguf_mmap_placed_with_shards(
        ct,
        &mut cur,
        &Device::Cpu,
        &Device::Cpu,
        Some(std::sync::Arc::clone(&m1)),
        None,
        512,
        None,
        joshua::placement::EngramTier::Auto,
        joshua::placement::SsdExpertCache::Unset,
        extra,
    )
    .unwrap();
    let input = Tensor::new(&tokens[..], &Device::Cpu).unwrap().unsqueeze(0).unwrap();
    let got: Vec<Vec<f32>> = model
        .forward_all_logits(&input, 0)
        .unwrap()
        .squeeze(0)
        .unwrap()
        .to_vec2()
        .unwrap();
    assert_eq!(got.len(), want.len(), "split qwen4exp row count");
    for (pos, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_close(g, w, 1e-6, &format!("split qwen4exp pos {pos}"));
    }
    let report = model.engram_residency().expect("split PLE residency");
    assert_eq!(report.layers, 1);
    assert!(report.bytes_total > 0);

    // Engine::new works via shard-1 path and via directory discovery, and
    // matches a single-file Engine bit-for-bit.
    let single_dir = common::model_dir("qwen4exp-split-single");
    let single_path = single_dir.join("model.gguf");
    common::write_tiny_qwen4exp_merged_gguf(&single_path, false);
    std::fs::write(single_dir.join("tokenizer.json"), common::TOKENIZER_JSON).unwrap();
    let single_eng = Engine::new(&single_path).unwrap();
    let split_eng_file = Engine::new(&shard1).unwrap();
    let split_eng_dir = Engine::new(&dir).unwrap();
    let opts = GenerationOptions {
        max_tokens: 6,
        temperature: 0.0,
        ..GenerationOptions::default()
    };
    let a = single_eng.complete_raw("a b c", &opts).unwrap().0;
    let b = split_eng_file.complete_raw("a b c", &opts).unwrap().0;
    let c = split_eng_dir.complete_raw("a b c", &opts).unwrap().0;
    assert_eq!(a, b);
    assert_eq!(a, c);

    // Passing shard 2 directly is refused with a clear hint to pass part 1.
    let err = Engine::new(&shard2)
        .err()
        .expect("shard 2 alone must fail")
        .to_string();
    assert!(err.contains("pass part 1"), "unexpected error: {err}");

    std::fs::remove_dir_all(&dir).ok();
    std::fs::remove_dir_all(&single_dir).ok();
}

/// `--ple <sidecar.gguf_file>` overrides `per_layer_token_embd.weight` when
/// shard 2 is present AND allows loading shard 1 when shard 2 is absent on
/// disk; without `--ple`, a missing shard 2 fails naming the missing file.
#[test]
fn qwen4exp_ple_sidecar_overrides_and_works_without_shard_2() {
    use joshua::{Engine, EngineOptions, GenerationOptions};

    let dir = common::model_dir("qwen4exp-ple-sidecar");
    let (shard1, shard2, _) = common::write_tiny_qwen4exp_split_gguf(&dir);
    // Remove the root tokenizer.json written by `common::model_dir` so this
    // test proves `tokenizer-compat/tokenizer.json` fallback is actually used.
    std::fs::remove_file(dir.join("tokenizer.json")).unwrap();
    std::fs::create_dir_all(dir.join("tokenizer-compat")).unwrap();
    std::fs::write(
        dir.join("tokenizer-compat").join("tokenizer.json"),
        common::TOKENIZER_JSON,
    )
    .unwrap();
    let sidecar = dir.join("Qwen4-tiny-engram-custom.gguf_file");
    common::write_scaled_ple_sidecar(&shard2, &sidecar, 3.0);

    let opts = GenerationOptions {
        max_tokens: 6,
        temperature: 0.0,
        ..GenerationOptions::default()
    };
    let with_both = Engine::with_options(
        &shard1,
        EngineOptions::default().ple_path(Some(sidecar.clone())),
    )
    .unwrap();
    let out_override = with_both.complete_raw("a b c", &opts).unwrap().0;

    // Remove shard 2: without --ple, Engine::new fails naming shard 2.
    std::fs::remove_file(&shard2).unwrap();
    let err = Engine::new(&shard1)
        .err()
        .expect("missing shard 2 without --ple must fail")
        .to_string();
    assert!(
        err.contains("missing split GGUF part 2 of 2"),
        "unexpected missing-shard error: {err}"
    );

    // With --ple, shard 1 alone succeeds and produces identical output.
    let without_shard2 = Engine::with_options(
        &shard1,
        EngineOptions::default().ple_path(Some(sidecar.clone())),
    )
    .unwrap();
    let out_no_shard2 = without_shard2.complete_raw("a b c", &opts).unwrap().0;
    assert_eq!(out_override, out_no_shard2);

    // A `--ple` sidecar that carries an explicit `per_layer_token_embd.scale`
    // alongside the table must load cleanly on an unscaled split model (not
    // rejected by `split.tensors.count`) and apply the scale.
    let scaled_sidecar = dir.join("a_scaled_engram.gguf");
    {
        use candle_core::quantized::{gguf_file, GgmlDType, QTensor};
        let mut f = std::fs::File::open(&sidecar).unwrap();
        let ct = gguf_file::Content::read(&mut f).unwrap();
        let w = ct.tensor(&mut f, "per_layer_token_embd.weight", &Device::Cpu).unwrap();
        let scale_t = Tensor::from_vec(vec![0.5f32], &[1], &Device::Cpu).unwrap();
        let scale_qt = QTensor::quantize(&scale_t, GgmlDType::F32).unwrap();
        let md: Vec<(&str, &gguf_file::Value)> =
            ct.metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
        gguf_file::write(
            &mut std::fs::File::create(&scaled_sidecar).unwrap(),
            &md,
            &[
                ("per_layer_token_embd.weight", &w),
                ("per_layer_token_embd.scale", &scale_qt),
            ],
        )
        .unwrap();
    }
    let scaled_eng = Engine::with_options(
        &shard1,
        EngineOptions::default().ple_path(Some(scaled_sidecar.clone())),
    )
    .unwrap();
    let _ = scaled_eng.complete_raw("a b c", &opts).unwrap();

    // Directory discovery with `--ple` pointing to a `.gguf` sidecar that sorts
    // alphabetically before a single-file model must skip the sidecar and select
    // the model, AND an unscaled sidecar replacing a scaled base table must not
    // inherit the base table's stale scale.
    let dir_single = common::model_dir("qwen4exp-dir-ple-exclude");
    let base_scaled = dir_single.join("z_model.gguf");
    common::write_tiny_qwen4exp_raw_gguf(&base_scaled, Some(4.0));
    let unscaled_sidecar = dir_single.join("a_engram.gguf");
    {
        use candle_core::quantized::{gguf_file, GgmlDType, QTensor};
        let t = Tensor::zeros((16, 32), candle_core::DType::F32, &Device::Cpu).unwrap();
        let qt = QTensor::quantize(&t, GgmlDType::F32).unwrap();
        gguf_file::write(
            &mut std::fs::File::create(&unscaled_sidecar).unwrap(),
            &[],
            &[("per_layer_token_embd.weight", &qt)],
        )
        .unwrap();
    }
    let dir_eng = Engine::with_options(
        &dir_single,
        EngineOptions::default().ple_path(Some(unscaled_sidecar.clone())),
    )
    .unwrap();
    let _ = dir_eng.complete_raw("a b c", &opts).unwrap();

    // Verify stale scale clearing via `TensorSource::has`: when an unscaled
    // `--ple` sidecar overrides a scaled base, `per_layer_token_embd.scale` is
    // reported absent rather than falling back to the base's scale.
    {
        let bf = std::fs::File::open(&base_scaled).unwrap();
        let bm = std::sync::Arc::new(unsafe { memmap2::Mmap::map(&bf).unwrap() });
        let sf = std::fs::File::open(&unscaled_sidecar).unwrap();
        let sm = std::sync::Arc::new(unsafe { memmap2::Mmap::map(&sf).unwrap() });
        let mut cur = std::io::Cursor::new(&bm[..]);
        let raw_base = joshua::gguf_ext::read_header(&mut cur).unwrap();
        assert!(raw_base.tensors.contains_key("per_layer_token_embd.scale"));
        let ct = raw_base.to_candle_content().unwrap();
        let extra = vec![joshua::tensor_source::ExtraShard::from_mmap(sm, true).unwrap()];
        let src = joshua::tensor_source::TensorSource {
            ct,
            raw: Some(raw_base),
            reader: bf,
            device: Device::Cpu,
            mmap: Some(std::sync::Arc::clone(&bm)),
            file_backed: false,
            arch: "qwen4exp",
            extra,
        };
        assert!(src.has("per_layer_token_embd.weight"));
        assert!(
            !src.has("per_layer_token_embd.scale"),
            "unscaled --ple override must not inherit base per_layer_token_embd.scale"
        );
    }

    std::fs::remove_dir_all(&dir_single).ok();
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
