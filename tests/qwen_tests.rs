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
    ("llama", false),
    ("phi3", false),
    ("qwen", false),
    ("qwen2", false),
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
    // qwen4exp has its own all-position reference below; llama, qwen2, and
    // phi3 are verified directly against stock candle loaders below.
    assert_eq!(checked, ARCHES.len() - 4, "every architecture has a reference");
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
        if matches!(arch, "llama" | "qwen2" | "phi3") {
            common::write_tiny_gguf(&model, arch);
        } else {
            common::write_tiny_qwen_gguf(&model, arch);
        }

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

fn write_tiny_mixtral_gguf(path: &std::path::Path, stacked_3d: bool) {
    use candle_core::quantized::{gguf_file, QTensor};
    const VOCAB: usize = 16;
    const EMB: usize = 8;
    const FFN: usize = 16;
    const HEADS: usize = 2;
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 4;
    const N_EXPERT: usize = 4;
    const N_USED: usize = 2;

    let det_weights = |n: usize, seed: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 37 + seed * 131 + 11) % 97) as f32 - 48.0) / 160.0)
            .collect()
    };
    let qt = |data: Vec<f32>, shape: &[usize]| -> QTensor {
        let t = Tensor::from_vec(data, shape, &Device::Cpu).unwrap();
        QTensor::quantize(&t, candle_core::quantized::GgmlDType::F32).unwrap()
    };
    let q_dim = HEADS * HEAD_DIM;
    let kv_dim = KV_HEADS * HEAD_DIM;
    let metadata: Vec<(&str, gguf_file::Value)> = vec![
        ("general.architecture", gguf_file::Value::String("llama".into())),
        ("llama.attention.head_count", gguf_file::Value::U32(HEADS as u32)),
        ("llama.attention.head_count_kv", gguf_file::Value::U32(KV_HEADS as u32)),
        ("llama.block_count", gguf_file::Value::U32(1)),
        ("llama.embedding_length", gguf_file::Value::U32(EMB as u32)),
        ("llama.context_length", gguf_file::Value::U32(256)),
        ("llama.attention.layer_norm_rms_epsilon", gguf_file::Value::F32(1e-5)),
        ("llama.rope.freq_base", gguf_file::Value::F32(10_000.0)),
        ("llama.rope.dimension_count", gguf_file::Value::U32(HEAD_DIM as u32)),
        ("llama.feed_forward_length", gguf_file::Value::U32(FFN as u32)),
        ("llama.expert_count", gguf_file::Value::U32(N_EXPERT as u32)),
        ("llama.expert_used_count", gguf_file::Value::U32(N_USED as u32)),
    ];
    let mut tensors: Vec<(String, QTensor)> = vec![
        ("token_embd.weight".into(), qt(det_weights(VOCAB * EMB, 1), &[VOCAB, EMB])),
        ("output_norm.weight".into(), qt(vec![1.0; EMB], &[EMB])),
        ("blk.0.attn_norm.weight".into(), qt(vec![1.0; EMB], &[EMB])),
        ("blk.0.ffn_norm.weight".into(), qt(vec![1.0; EMB], &[EMB])),
        ("blk.0.attn_q.weight".into(), qt(det_weights(q_dim * EMB, 2), &[q_dim, EMB])),
        ("blk.0.attn_k.weight".into(), qt(det_weights(kv_dim * EMB, 3), &[kv_dim, EMB])),
        ("blk.0.attn_v.weight".into(), qt(det_weights(kv_dim * EMB, 4), &[kv_dim, EMB])),
        ("blk.0.attn_output.weight".into(), qt(det_weights(EMB * q_dim, 5), &[EMB, q_dim])),
        ("blk.0.ffn_gate_inp.weight".into(), qt(det_weights(N_EXPERT * EMB, 6), &[N_EXPERT, EMB])),
    ];
    if stacked_3d {
        let mut gate_all = Vec::with_capacity(N_EXPERT * FFN * EMB);
        let mut up_all = Vec::with_capacity(N_EXPERT * FFN * EMB);
        let mut down_all = Vec::with_capacity(N_EXPERT * EMB * FFN);
        for e in 0..N_EXPERT {
            gate_all.extend(det_weights(FFN * EMB, 10 + e * 3));
            up_all.extend(det_weights(FFN * EMB, 11 + e * 3));
            down_all.extend(det_weights(EMB * FFN, 12 + e * 3));
        }
        tensors.push(("blk.0.ffn_gate_exps.weight".into(), qt(gate_all, &[N_EXPERT, FFN, EMB])));
        tensors.push(("blk.0.ffn_up_exps.weight".into(), qt(up_all, &[N_EXPERT, FFN, EMB])));
        tensors.push(("blk.0.ffn_down_exps.weight".into(), qt(down_all, &[N_EXPERT, EMB, FFN])));
    } else {
        for e in 0..N_EXPERT {
            tensors.push((
                format!("blk.0.ffn_gate.{e}.weight"),
                qt(det_weights(FFN * EMB, 10 + e * 3), &[FFN, EMB]),
            ));
            tensors.push((
                format!("blk.0.ffn_up.{e}.weight"),
                qt(det_weights(FFN * EMB, 11 + e * 3), &[FFN, EMB]),
            ));
            tensors.push((
                format!("blk.0.ffn_down.{e}.weight"),
                qt(det_weights(EMB * FFN, 12 + e * 3), &[EMB, FFN]),
            ));
        }
    }
    let mrefs: Vec<(&str, &gguf_file::Value)> = metadata.iter().map(|(k, v)| (*k, v)).collect();
    let refs: Vec<(&str, &QTensor)> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let mut file = std::fs::File::create(path).unwrap();
    gguf_file::write(&mut file, &mrefs, &refs).unwrap();
}

#[test]
fn migrated_llama_qwen2_phi3_match_stock_candle() {
    use candle_core::quantized::gguf_file;
    use candle_transformers::models::{quantized_llama, quantized_phi3, quantized_qwen2};

    let prompt = [1u32, 4, 2, 7, 5, 9];
    let step_toks = [3u32, 6, 8];

    // Dense architectures: llama, qwen2, phi3.
    for arch in ["llama", "qwen2", "phi3"] {
        let dir = common::model_dir(&format!("native-parity-{arch}"));
        let model_path = dir.join("model.gguf");
        common::write_tiny_gguf(&model_path, arch);

        let mut native = load(&model_path);
        assert!(native.supports_shared_weights(), "{arch} must share weights");
        assert!(native.supports_kv_truncate(), "{arch} must support kv truncate");
        assert!(native.supports_speculative(), "{arch} must support speculative");
        assert!(native.supports_batch_decode(), "{arch} must support batch decode");
        assert!(native.new_session().is_some(), "{arch} must create new_session");

        let mut file = std::fs::File::open(&model_path).unwrap();
        let ct = gguf_file::Content::read(&mut file).unwrap();
        let input_p = Tensor::new(&prompt[..], &Device::Cpu).unwrap().unsqueeze(0).unwrap();

        let (want_p, mut want_steps): (Vec<f32>, Vec<Vec<f32>>) = match arch {
            "llama" => {
                let mut m = quantized_llama::ModelWeights::from_gguf(ct, &mut file, &Device::Cpu).unwrap();
                let wp = m.forward(&input_p, 0).unwrap().squeeze(0).unwrap().to_vec1().unwrap();
                let ws = step_toks
                    .iter()
                    .enumerate()
                    .map(|(i, &t)| {
                        let inp = Tensor::new(&[t], &Device::Cpu).unwrap().unsqueeze(0).unwrap();
                        m.forward(&inp, prompt.len() + i).unwrap().squeeze(0).unwrap().to_vec1().unwrap()
                    })
                    .collect();
                (wp, ws)
            }
            "qwen2" => {
                let mut m = quantized_qwen2::ModelWeights::from_gguf(ct, &mut file, &Device::Cpu).unwrap();
                let wp = m.forward(&input_p, 0).unwrap().squeeze(0).unwrap().to_vec1().unwrap();
                let ws = step_toks
                    .iter()
                    .enumerate()
                    .map(|(i, &t)| {
                        let inp = Tensor::new(&[t], &Device::Cpu).unwrap().unsqueeze(0).unwrap();
                        m.forward(&inp, prompt.len() + i).unwrap().squeeze(0).unwrap().to_vec1().unwrap()
                    })
                    .collect();
                (wp, ws)
            }
            "phi3" => {
                let mut m = quantized_phi3::ModelWeights::from_gguf(false, ct, &mut file, &Device::Cpu).unwrap();
                let wp = m.forward(&input_p, 0).unwrap().squeeze(0).unwrap().to_vec1().unwrap();
                let ws = step_toks
                    .iter()
                    .enumerate()
                    .map(|(i, &t)| {
                        let inp = Tensor::new(&[t], &Device::Cpu).unwrap().unsqueeze(0).unwrap();
                        m.forward(&inp, prompt.len() + i).unwrap().squeeze(0).unwrap().to_vec1().unwrap()
                    })
                    .collect();
                (wp, ws)
            }
            _ => unreachable!(),
        };

        let got_p = logits(&mut native, &prompt, 0);
        assert_close(&got_p, &want_p, 1e-4, &format!("{arch} prefill vs stock candle"));
        for (i, (&t, want)) in step_toks.iter().zip(want_steps.drain(..)).enumerate() {
            let got = logits(&mut native, &[t], prompt.len() + i);
            assert_close(&got, &want, 1e-4, &format!("{arch} step {i} vs stock candle"));
        }

        // Also verify CUDA parity + F16/Q8 KV cache when compiled with `--features cuda`.
        #[cfg(feature = "cuda")]
        if let Ok(cuda_dev) = Device::new_cuda(0) {
            for kv_ty in [
                joshua::kv_compress::KvCacheType::F32,
                joshua::kv_compress::KvCacheType::F16,
                joshua::kv_compress::KvCacheType::Q8,
            ] {
                joshua::kv_compress::with_kv_cache_type(kv_ty, || {
                    let mut f = std::fs::File::open(&model_path).unwrap();
                    let c = gguf_file::Content::read(&mut f).unwrap();
                    let mut m_cuda = joshua::model::QuantizedModel::from_gguf(c, &mut f, &cuda_dev).unwrap();
                    let ip = Tensor::new(&prompt[..], &cuda_dev).unwrap().unsqueeze(0).unwrap();
                    let gp: Vec<f32> = m_cuda.forward(&ip, 0).unwrap().squeeze(0).unwrap().to_vec1().unwrap();
                    let tol = if kv_ty == joshua::kv_compress::KvCacheType::F32 { 1e-3 } else { 5e-3 };
                    assert_close(&gp, &want_p, tol, &format!("{arch} cuda {kv_ty:?} prefill"));
                    assert_eq!(m_cuda.effective_kv_cache_type(), Some(kv_ty));
                });
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    // Mixtral MoE: per-expert 2D (`ffn_*.{e}.weight`) matches stock `quantized_llama`,
    // and stacked 3D (`ffn_*_exps.weight`) matches per-expert 2D exactly.
    let dir = common::model_dir("native-parity-mixtral");
    let per_expert_path = dir.join("mixtral_2d.gguf");
    let stacked_path = dir.join("mixtral_3d.gguf");
    write_tiny_mixtral_gguf(&per_expert_path, false);
    write_tiny_mixtral_gguf(&stacked_path, true);

    let mut f_ref = std::fs::File::open(&per_expert_path).unwrap();
    let ct_ref = gguf_file::Content::read(&mut f_ref).unwrap();
    let mut ref_m = quantized_llama::ModelWeights::from_gguf(ct_ref, &mut f_ref, &Device::Cpu).unwrap();
    let ip = Tensor::new(&prompt[..], &Device::Cpu).unwrap().unsqueeze(0).unwrap();
    let want_p: Vec<f32> = ref_m.forward(&ip, 0).unwrap().squeeze(0).unwrap().to_vec1().unwrap();
    let want_s: Vec<f32> = ref_m
        .forward(&Tensor::new(&[3u32], &Device::Cpu).unwrap().unsqueeze(0).unwrap(), prompt.len())
        .unwrap()
        .squeeze(0)
        .unwrap()
        .to_vec1()
        .unwrap();

    let mut m_2d = load(&per_expert_path);
    let mut m_3d = load(&stacked_path);
    let got_2d_p = logits(&mut m_2d, &prompt, 0);
    let got_2d_s = logits(&mut m_2d, &[3], prompt.len());
    let got_3d_p = logits(&mut m_3d, &prompt, 0);
    let got_3d_s = logits(&mut m_3d, &[3], prompt.len());
    assert_close(&got_2d_p, &want_p, 1e-4, "mixtral 2D prefill vs stock candle");
    assert_close(&got_2d_s, &want_s, 1e-4, "mixtral 2D decode vs stock candle");
    assert_close(&got_3d_p, &want_p, 1e-4, "mixtral 3D prefill vs stock candle");
    assert_close(&got_3d_s, &want_s, 1e-4, "mixtral 3D decode vs stock candle");
    std::fs::remove_dir_all(&dir).ok();
}

fn write_bench_gguf(path: &std::path::Path, arch: &str, dtype: candle_core::quantized::GgmlDType) {
    use candle_core::quantized::{gguf_file, GgmlDType, QTensor};
    const N_LAYER: usize = 8;
    const VOCAB: usize = 4096;
    const EMB: usize = 1024;
    const FFN: usize = 2816;
    const HEADS: usize = 16;
    const KV_HEADS: usize = 4;
    const HEAD_DIM: usize = 64;
    let q_dim = HEADS * HEAD_DIM;
    let kv_dim = KV_HEADS * HEAD_DIM;
    let det = |n: usize, seed: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 29 + seed * 131 + 7) % 101) as f32 - 50.0) / 1000.0)
            .collect()
    };
    let q4k = |seed: usize, shape: &[usize]| -> QTensor {
        let n: usize = shape.iter().product();
        let t = Tensor::from_vec(det(n, seed), shape, &Device::Cpu).unwrap();
        QTensor::quantize(&t, dtype).unwrap()
    };
    let f32t = |data: Vec<f32>, shape: &[usize]| -> QTensor {
        let t = Tensor::from_vec(data, shape, &Device::Cpu).unwrap();
        QTensor::quantize(&t, GgmlDType::F32).unwrap()
    };
    let key = |s: &str| format!("{arch}.{s}");
    let mut metadata: Vec<(String, gguf_file::Value)> = vec![
        ("general.architecture".into(), gguf_file::Value::String(arch.into())),
        (key("attention.head_count"), gguf_file::Value::U32(HEADS as u32)),
        (key("attention.head_count_kv"), gguf_file::Value::U32(KV_HEADS as u32)),
        (key("block_count"), gguf_file::Value::U32(N_LAYER as u32)),
        (key("embedding_length"), gguf_file::Value::U32(EMB as u32)),
        (key("context_length"), gguf_file::Value::U32(2048)),
        (key("attention.layer_norm_rms_epsilon"), gguf_file::Value::F32(1e-5)),
        (key("rope.freq_base"), gguf_file::Value::F32(10_000.0)),
        (key("feed_forward_length"), gguf_file::Value::U32(FFN as u32)),
    ];
    if matches!(arch, "llama" | "phi3") {
        metadata.push((key("rope.dimension_count"), gguf_file::Value::U32(HEAD_DIM as u32)));
    }
    let mut tensors: Vec<(String, QTensor)> = vec![
        ("token_embd.weight".into(), q4k(1, &[VOCAB, EMB])),
        ("output_norm.weight".into(), f32t(vec![1.0; EMB], &[EMB])),
    ];
    if arch == "phi3" {
        tensors.push(("output.weight".into(), q4k(2, &[VOCAB, EMB])));
    }
    for l in 0..N_LAYER {
        let p = format!("blk.{l}");
        let s = 100 + l * 20;
        tensors.push((format!("{p}.attn_norm.weight"), f32t(vec![1.0; EMB], &[EMB])));
        tensors.push((format!("{p}.ffn_norm.weight"), f32t(vec![1.0; EMB], &[EMB])));
        if arch == "phi3" {
            tensors.push((format!("{p}.attn_qkv.weight"), q4k(s, &[q_dim + 2 * kv_dim, EMB])));
            tensors.push((format!("{p}.ffn_up.weight"), q4k(s + 1, &[2 * FFN, EMB])));
        } else {
            tensors.push((format!("{p}.attn_q.weight"), q4k(s, &[q_dim, EMB])));
            tensors.push((format!("{p}.attn_k.weight"), q4k(s + 1, &[kv_dim, EMB])));
            tensors.push((format!("{p}.attn_v.weight"), q4k(s + 2, &[kv_dim, EMB])));
            tensors.push((format!("{p}.ffn_gate.weight"), q4k(s + 3, &[FFN, EMB])));
            tensors.push((format!("{p}.ffn_up.weight"), q4k(s + 4, &[FFN, EMB])));
            if arch == "qwen2" {
                tensors.push((format!("{p}.attn_q.bias"), f32t(det(q_dim, s + 10), &[q_dim])));
                tensors.push((format!("{p}.attn_k.bias"), f32t(det(kv_dim, s + 11), &[kv_dim])));
                tensors.push((format!("{p}.attn_v.bias"), f32t(det(kv_dim, s + 12), &[kv_dim])));
            }
        }
        tensors.push((format!("{p}.attn_output.weight"), q4k(s + 5, &[EMB, q_dim])));
        tensors.push((format!("{p}.ffn_down.weight"), q4k(s + 6, &[EMB, FFN])));
    }
    let mrefs: Vec<(&str, &gguf_file::Value)> = metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let trefs: Vec<(&str, &QTensor)> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let mut file = std::fs::File::create(path).unwrap();
    gguf_file::write(&mut file, &mrefs, &trefs).unwrap();
}

#[test]
#[ignore]
fn bench_native_vs_stock_candle() {
    use candle_core::quantized::gguf_file;
    use candle_transformers::models::{quantized_llama, quantized_phi3, quantized_qwen2};
    use std::time::Instant;

    let prompt: Vec<u32> = (0..512).map(|i| (i % 4096) as u32).collect();
    let decode_steps = 64usize;
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut devices = vec![("cpu", Device::Cpu)];
    #[cfg(feature = "cuda")]
    if let Ok(c) = Device::new_cuda(0) {
        devices.push(("cuda", c));
    }

    eprintln!("arch  | dt  | dev  | stock_prefill_ms | native_prefill_ms | pf_speedup | stock_decode_ms | native_decode_ms | dec_speedup | max_diff");
    for (arch, dt) in [
        ("llama", candle_core::quantized::GgmlDType::F32),
        ("llama", candle_core::quantized::GgmlDType::Q4K),
        ("qwen2", candle_core::quantized::GgmlDType::Q4K),
        ("phi3", candle_core::quantized::GgmlDType::Q4K),
    ] {
        let dir = common::model_dir(&format!("bench-native-{arch}-{dt:?}"));
        let path = dir.join("model.gguf");
        write_bench_gguf(&path, arch, dt);
        for (dname, dev) in &devices {
            let sync = || {
                #[cfg(feature = "cuda")]
                {
                    use candle_core::backend::BackendDevice;
                    if let Ok(c) = dev.as_cuda_device() {
                        let _ = c.synchronize();
                    }
                }
            };
            let ip = Tensor::new(&prompt[..], dev).unwrap().unsqueeze(0).unwrap();
            let mut f_s = std::fs::File::open(&path).unwrap();
            let ct_s = gguf_file::Content::read(&mut f_s).unwrap();
            let mut f_n = std::fs::File::open(&path).unwrap();
            let ct_n = gguf_file::Content::read(&mut f_n).unwrap();
            let mut native = joshua::model::QuantizedModel::from_gguf(ct_n, &mut f_n, dev).unwrap();

            let (stock_pf_ms, stock_dec_ms, want_last): (f64, f64, Vec<f32>) = match arch {
                "llama" => {
                    let mut m = quantized_llama::ModelWeights::from_gguf(ct_s, &mut f_s, dev).unwrap();
                    let _ = m.forward(&ip, 0).unwrap();
                    sync();
                    let t0 = Instant::now();
                    let _ = m.forward(&ip, 0).unwrap();
                    sync();
                    let pf = t0.elapsed().as_secs_f64() * 1e3;
                    let t1 = Instant::now();
                    let mut last = Tensor::zeros(1, candle_core::DType::F32, dev).unwrap();
                    for s in 0..decode_steps {
                        let tok = Tensor::new(&[((s * 7) % 4096) as u32], dev).unwrap().unsqueeze(0).unwrap();
                        last = m.forward(&tok, prompt.len() + s).unwrap();
                    }
                    sync();
                    let dec = t1.elapsed().as_secs_f64() * 1e3;
                    (pf, dec, last.squeeze(0).unwrap().to_vec1().unwrap())
                }
                "qwen2" => {
                    let mut m = quantized_qwen2::ModelWeights::from_gguf(ct_s, &mut f_s, dev).unwrap();
                    let _ = m.forward(&ip, 0).unwrap();
                    sync();
                    let t0 = Instant::now();
                    let _ = m.forward(&ip, 0).unwrap();
                    sync();
                    let pf = t0.elapsed().as_secs_f64() * 1e3;
                    let t1 = Instant::now();
                    let mut last = Tensor::zeros(1, candle_core::DType::F32, dev).unwrap();
                    for s in 0..decode_steps {
                        let tok = Tensor::new(&[((s * 7) % 4096) as u32], dev).unwrap().unsqueeze(0).unwrap();
                        last = m.forward(&tok, prompt.len() + s).unwrap();
                    }
                    sync();
                    let dec = t1.elapsed().as_secs_f64() * 1e3;
                    (pf, dec, last.squeeze(0).unwrap().to_vec1().unwrap())
                }
                "phi3" => {
                    let mut m = quantized_phi3::ModelWeights::from_gguf(false, ct_s, &mut f_s, dev).unwrap();
                    let _ = m.forward(&ip, 0).unwrap();
                    sync();
                    let t0 = Instant::now();
                    let _ = m.forward(&ip, 0).unwrap();
                    sync();
                    let pf = t0.elapsed().as_secs_f64() * 1e3;
                    let t1 = Instant::now();
                    let mut last = Tensor::zeros(1, candle_core::DType::F32, dev).unwrap();
                    for s in 0..decode_steps {
                        let tok = Tensor::new(&[((s * 7) % 4096) as u32], dev).unwrap().unsqueeze(0).unwrap();
                        last = m.forward(&tok, prompt.len() + s).unwrap();
                    }
                    sync();
                    let dec = t1.elapsed().as_secs_f64() * 1e3;
                    (pf, dec, last.squeeze(0).unwrap().to_vec1().unwrap())
                }
                _ => unreachable!(),
            };

            let _ = native.forward(&ip, 0).unwrap();
            sync();
            let t0 = Instant::now();
            let _ = native.forward(&ip, 0).unwrap();
            sync();
            let native_pf_ms = t0.elapsed().as_secs_f64() * 1e3;
            let t1 = Instant::now();
            let mut last = Tensor::zeros(1, candle_core::DType::F32, dev).unwrap();
            for s in 0..decode_steps {
                let tok = Tensor::new(&[((s * 7) % 4096) as u32], dev).unwrap().unsqueeze(0).unwrap();
                last = native.forward(&tok, prompt.len() + s).unwrap();
            }
            sync();
            let native_dec_ms = t1.elapsed().as_secs_f64() * 1e3;
            let got_last: Vec<f32> = last.squeeze(0).unwrap().to_vec1().unwrap();
            let max_val = want_last.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let max_diff = want_last
                .iter()
                .zip(&got_last)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let mean_diff = want_last
                .iter()
                .zip(&got_last)
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>() / want_last.len() as f32;
            eprintln!(
                "{arch:5} | {dt:?} | {dname:4} | {stock_pf_ms:16.2} | {native_pf_ms:17.2} | {:9.2}x | {stock_dec_ms:15.2} | {native_dec_ms:16.2} | {:10.2}x | {max_diff:.2e} (mean={mean_diff:.2e}, max_val={max_val:.2})",
                stock_pf_ms / native_pf_ms,
                stock_dec_ms / native_dec_ms
            );
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}
