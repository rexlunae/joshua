//! Native (pure-Rust) validation for the `deepseek2` quantized loader:
//! DeepSeek-V2/V3 and Kimi-K2, plus DeepSeek-MoE (`deepseek`), which the same
//! loader serves with GQA attention. These run on the default `cargo test` — no
//! llama.cpp, no network. A numeric cross-check against llama.cpp lives in
//! `llamacpp_adapter_tests.rs` (gated on the built adapter plugin).

mod common;

use candle_core::Device;
use common::logits;
use joshua::model::{Architecture, QuantizedModel};

fn load(model: &std::path::Path) -> QuantizedModel {
    common::load_model(model, false)
}


#[test]
fn deepseek2_is_a_supported_architecture() {
    // No longer reported as "known but unimplemented".
    assert_eq!(
        Architecture::from_name("deepseek2"),
        Some(Architecture::DeepSeek2)
    );
}

#[test]
fn deepseek2_loads_and_produces_finite_logits() {
    let dir = common::model_dir("deepseek2-load");
    let model = dir.join("model.gguf");
    common::write_tiny_deepseek2_gguf(&model);

    let mut m = load(&model);
    let out = logits(&mut m, &[1, 4, 2, 7, 5], 0);
    assert_eq!(out.len(), 16, "logits must cover the 16-token vocab");
    assert!(
        out.iter().all(|v| v.is_finite()),
        "all logits must be finite: {out:?}"
    );
    // Not all equal — the model actually did something.
    let first = out[0];
    assert!(
        out.iter().any(|v| (v - first).abs() > 1e-6),
        "logits are degenerate"
    );

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn deepseek2_prefill_matches_incremental_decode() {
    // Feeding a prompt all at once must give the same next-token logits as
    // feeding it token by token through the KV cache. This exercises MLA
    // attention, the RoPE split, and the cache across the MoE + dense layers.
    let dir = common::model_dir("deepseek2-cache");
    let model = dir.join("model.gguf");
    common::write_tiny_deepseek2_gguf(&model);
    let tokens = [1u32, 4, 2, 7, 5, 9];

    let mut prefill_model = load(&model);
    let prefill = logits(&mut prefill_model, &tokens, 0);

    let mut step_model = load(&model);
    let mut last = Vec::new();
    for (pos, &tok) in tokens.iter().enumerate() {
        last = logits(&mut step_model, &[tok], pos);
    }

    assert_eq!(prefill.len(), last.len());
    for (i, (a, b)) in prefill.iter().zip(&last).enumerate() {
        assert!(
            (a - b).abs() < 1e-3,
            "prefill vs incremental logit {i} diverges: {a} vs {b}"
        );
    }

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn deepseek2_mla_split_matches_legacy_form() {
    // The two GGUF encodings of the KV up-projection — legacy combined
    // `attn_kv_b` and modern pre-split `attn_k_b`/`attn_v_b` (Kimi-K2) — are
    // written from the *same* source weights, so they are the same model.
    // Joshua reconstructs the combined projection from the split tensors; its
    // logits must match the legacy path exactly. Since the legacy path is
    // cross-checked against llama.cpp, this validates the reconstruction
    // numerically without depending on llama.cpp's (tiny-model-fragile) MLA.
    let dir = common::model_dir("deepseek2-equiv");
    let legacy = dir.join("legacy.gguf");
    let split = dir.join("split.gguf");
    common::write_tiny_deepseek2_gguf(&legacy);
    common::write_tiny_deepseek2_mla_gguf(&split);
    let tokens = [1u32, 4, 2, 7, 5];

    let legacy_logits = logits(&mut load(&legacy), &tokens, 0);
    let split_logits = logits(&mut load(&split), &tokens, 0);

    assert_eq!(legacy_logits.len(), split_logits.len());
    for (i, (a, b)) in legacy_logits.iter().zip(&split_logits).enumerate() {
        assert!(
            (a - b).abs() < 1e-4,
            "split vs legacy KV encoding diverges at logit {i}: {a} vs {b}"
        );
    }

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn deepseek2_v2_softmax_group_routing_loads_and_is_consistent() {
    // DeepSeek-V2 variant: softmax gating, no selection bias, and
    // group_limited_greedy routing (group score = best single expert). This
    // exercises the V2 branch of group_limit; llama.cpp can't serve as an
    // oracle here (it applies the V3 sum-of-top-2 rule to V2 too), so we check
    // the loader runs and is prefill-vs-incremental consistent.
    let dir = common::model_dir("deepseek2-v2");
    let model = dir.join("model.gguf");
    common::write_tiny_deepseek2_v2_gguf(&model);
    let tokens = [1u32, 4, 2, 7, 5];

    let mut prefill_model = load(&model);
    let prefill = logits(&mut prefill_model, &tokens, 0);
    assert_eq!(prefill.len(), 16);
    assert!(
        prefill.iter().all(|v| v.is_finite()),
        "logits not finite: {prefill:?}"
    );

    let mut step_model = load(&model);
    let mut last = Vec::new();
    for (pos, &tok) in tokens.iter().enumerate() {
        last = logits(&mut step_model, &[tok], pos);
    }
    for (i, (a, b)) in prefill.iter().zip(&last).enumerate() {
        assert!(
            (a - b).abs() < 1e-3,
            "v2 prefill vs incremental logit {i} diverges: {a} vs {b}"
        );
    }

    std::fs::remove_dir_all(&dir).ok();
}

/// A reader that refuses to rewind to offset 0, so re-parsing the header
/// from the start fails.
struct NoRewind<R>(R);

impl<R: std::io::Read> std::io::Read for NoRewind<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.0.read(buf)
    }
}

impl<R: std::io::Seek> std::io::Seek for NoRewind<R> {
    fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
        if matches!(pos, std::io::SeekFrom::Start(0)) {
            return Err(std::io::Error::other("header re-read attempted"));
        }
        self.0.seek(pos)
    }
}

#[test]
fn deepseek2_loads_when_the_raw_header_cannot_be_reread() {
    // The native loaders re-read the header with raw dtype ids to find
    // tensors in formats candle cannot name (Q1_0, MXFP4, …).  A file
    // candle parsed has none, and because `read_header` is stricter than
    // candle's parser in places, a failed re-read must never reject a file
    // candle accepts: deepseek2 must load exactly as candle parsed it.
    let dir = common::model_dir("deepseek2-no-reread");
    let model = dir.join("model.gguf");
    common::write_tiny_deepseek2_gguf(&model);

    let bytes = std::fs::read(&model).unwrap();
    let mut cursor = std::io::Cursor::new(&bytes[..]);
    let content = candle_core::quantized::gguf_file::Content::read(&mut cursor).unwrap();

    // The re-read rewinds to 0, which this reader refuses.
    let mut no_rewind = NoRewind(std::io::Cursor::new(bytes));
    let mut m = QuantizedModel::from_gguf_mmap(content, &mut no_rewind, &Device::Cpu, None, None, 0)
        .expect("a failed raw-header re-read must not fail deepseek2");
    // And the loaded model must actually work.
    let logits = logits(&mut m, &[1u32, 4, 2, 7, 5], 0);
    assert!(logits.iter().all(|l| l.is_finite()));

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn deepseek2_mmap_borrowed_load_matches_copied_load() {
    // Loading with a mapping borrows weights (and every MoE expert) in place
    // instead of copying them onto the heap. It is the same bytes fed to the
    // same kernels, so the logits must agree exactly — any drift would mean
    // the borrow is pointing at the wrong offset.
    let dir = common::model_dir("deepseek2-mmap");
    let model = dir.join("model.gguf");
    common::write_tiny_deepseek2_gguf(&model);
    let tokens = [1u32, 4, 2, 7, 5];

    let copied = logits(&mut load(&model), &tokens, 0);

    let file = std::fs::File::open(&model).unwrap();
    let mmap = std::sync::Arc::new(unsafe { memmap2::Mmap::map(&file) }.unwrap());
    let mut cursor = std::io::Cursor::new(&mmap[..]);
    let content = candle_core::quantized::gguf_file::Content::read(&mut cursor).unwrap();
    let mut borrowed_model = QuantizedModel::from_gguf_mmap(
        content,
        &mut cursor,
        &Device::Cpu,
        Some(std::sync::Arc::clone(&mmap)),
        None,
        0,
    )
    .unwrap();
    let borrowed = logits(&mut borrowed_model, &tokens, 0);

    assert_eq!(copied.len(), borrowed.len());
    for (i, (a, b)) in copied.iter().zip(&borrowed).enumerate() {
        assert_eq!(
            a, b,
            "mmap-borrowed logit {i} differs from copied: {a} vs {b}"
        );
    }

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn deepseek2_kv_cache_clear_allows_reuse() {
    let dir = common::model_dir("deepseek2-reset");
    let model = dir.join("model.gguf");
    common::write_tiny_deepseek2_gguf(&model);

    let mut m = load(&model);
    assert!(m.supports_kv_clear());
    let first = logits(&mut m, &[1, 4, 2], 0);
    assert!(m.clear_kv_cache());
    let again = logits(&mut m, &[1, 4, 2], 0);
    for (a, b) in first.iter().zip(&again) {
        assert!((a - b).abs() < 1e-4, "reset run diverged: {a} vs {b}");
    }

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn deepseek_moe_is_a_supported_architecture() {
    assert_eq!(
        Architecture::from_name("deepseek"),
        Some(Architecture::DeepSeek)
    );
    assert!(Architecture::DeepSeek.shares_weights());
}

#[test]
fn deepseek_moe_loads_and_produces_finite_logits() {
    let dir = common::model_dir("deepseek-load");
    let model = dir.join("model.gguf");
    common::write_tiny_deepseek_gguf(&model);

    let mut m = load(&model);
    let out = logits(&mut m, &[1, 4, 2, 7, 5], 0);
    assert_eq!(out.len(), 16, "logits must cover the 16-token vocab");
    assert!(
        out.iter().all(|v| v.is_finite()),
        "all logits must be finite: {out:?}"
    );
    let first = out[0];
    assert!(
        out.iter().any(|v| (v - first).abs() > 1e-6),
        "logits are degenerate"
    );

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn deepseek_moe_prefill_matches_incremental_decode() {
    // GQA attention (2 query heads sharing 1 KV head), the grouped cache and
    // softmax routing with a shared expert must agree between one prefill and
    // token-by-token decode, and a fresh session must reproduce the result.
    let dir = common::model_dir("deepseek-cache");
    let model = dir.join("model.gguf");
    common::write_tiny_deepseek_gguf(&model);
    let tokens = [1u32, 4, 2, 7, 5, 9];

    let mut prefill_model = load(&model);
    let prefill = logits(&mut prefill_model, &tokens, 0);

    let mut step_model = prefill_model.new_session().expect("deepseek shares weights");
    let mut last = Vec::new();
    for (pos, &tok) in tokens.iter().enumerate() {
        last = logits(&mut step_model, &[tok], pos);
    }

    assert_eq!(prefill.len(), last.len());
    for (i, (a, b)) in prefill.iter().zip(&last).enumerate() {
        assert!(
            (a - b).abs() < 1e-3,
            "prefill vs incremental logit {i} diverges: {a} vs {b}"
        );
    }

    std::fs::remove_dir_all(&dir).ok();
}

/// `deepseek2` (MLA) state survives the prefix cache's snapshot round trip
/// (see `common::check_snapshot_restore`).
#[test]
fn deepseek2_snapshot_restore_matches_fresh() {
    for (name, write) in [
        ("deepseek2-snapshot", common::write_tiny_deepseek2_gguf as fn(&std::path::Path)),
        ("deepseek2-mla-snapshot", common::write_tiny_deepseek2_mla_gguf),
    ] {
        let dir = common::model_dir(name);
        let model = dir.join("model.gguf");
        write(&model);
        common::check_snapshot_restore(&load(&model), name);
        std::fs::remove_dir_all(&dir).ok();
    }
}

#[cfg(feature = "cuda")]
#[test]
fn deepseek_and_deepseek2_cuda_match_cpu_prefill_and_decode() {
    use joshua::kv_compress::{with_kv_cache_type, KvCacheType};

    let Ok(cuda) = Device::new_cuda(0) else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    let prompt = [1u32, 4, 2, 7];
    let decode = [5u32, 9, 3];

    for (name, write, types) in [
        (
            "deepseek-gqa-cuda",
            common::write_tiny_deepseek_gguf as fn(&std::path::Path),
            &[(KvCacheType::F32, 5e-3f32), (KvCacheType::F16, 1e-2), (KvCacheType::Q8, 5e-2)][..],
        ),
        (
            "deepseek2-mla-cuda",
            common::write_tiny_deepseek2_gguf as fn(&std::path::Path),
            &[(KvCacheType::F32, 5e-3f32), (KvCacheType::F16, 1e-2)][..],
        ),
    ] {
        let dir = common::model_dir(name);
        let model = dir.join("model.gguf");
        write(&model);

        let mut cpu = common::try_load_model_on(&model, &Device::Cpu, false).unwrap();
        let cpu_prefill = common::logits_dev(&mut cpu, &prompt, 0, &Device::Cpu).unwrap();
        let mut cpu_steps = Vec::with_capacity(decode.len());
        for (i, &tok) in decode.iter().enumerate() {
            cpu_steps.push(common::logits_dev(&mut cpu, &[tok], prompt.len() + i, &Device::Cpu).unwrap());
        }

        for &(ty, tol) in types {
            let mut gpu =
                with_kv_cache_type(ty, || common::try_load_model_on(&model, &cuda, false)).unwrap();
            let gpu_prefill = common::logits_dev(&mut gpu, &prompt, 0, &cuda).unwrap();
            common::assert_close(&cpu_prefill, &gpu_prefill, tol, &format!("{name} {ty} prefill"));
            for (i, &tok) in decode.iter().enumerate() {
                let got = common::logits_dev(&mut gpu, &[tok], prompt.len() + i, &cuda).unwrap();
                common::assert_close(&cpu_steps[i], &got, tol, &format!("{name} {ty} decode {i}"));
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}
