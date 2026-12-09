//! MTP drafting from a GGUF's own NextN block (`blk.{n_layer}.nextn.*`):
//! the block's state follows the trunk however the trunk was fed, rolls back
//! with a verification pass, survives a snapshot, and never changes what the
//! trunk outputs.  CPU, tiny fixtures.

mod common;

use candle_core::{Device, Tensor};
use common::{assert_close, logits};
use joshua::model::QuantizedModel;
use joshua::stream_prefill::Chunk;

/// Fixtures with a NextN block: the Qwen ones written with one, and the GLM
/// ones, which carry one without `shared_head_norm`.
const ARCHES: &[&str] = &["qwen3moe", "qwen35moe", "qwen3next", "qwen4exp", "glm4", "glm4moe"];

fn mtp_model(arch: &str, test: &str) -> QuantizedModel {
    // One file per test: tests run in parallel, and rewriting a file another
    // test has mapped would fault it.
    let dir = common::model_dir(&format!("mtp-{test}-{arch}"));
    let path = dir.join("model.gguf");
    match arch {
        "glm4" | "glm4moe" => common::write_tiny_qwen_gguf(&path, arch),
        _ => common::write_tiny_qwen_mtp_gguf(&path, arch),
    }
    let mut m = joshua::quantized_qwen::with_mtp_block(|| common::load_model(&path, true));
    assert!(m.set_mtp(true), "{arch}: the NextN block loads");
    m
}

const PROMPT: [u32; 8] = [1, 4, 2, 7, 5, 9, 3, 6];
const NEXT: u32 = 11;

fn draft(m: &mut QuantizedModel, pos: usize) -> Vec<u32> {
    m.mtp_draft(NEXT, pos, 4).unwrap()
}

#[test]
fn mtp_block_follows_the_trunk_however_it_is_fed() {
    for &arch in ARCHES {
        let model = mtp_model(arch, "fed");
        let n = PROMPT.len();

        let mut whole = model.new_session().unwrap();
        logits(&mut whole, &PROMPT, 0);
        let want = draft(&mut whole, n);
        assert_eq!(want.len(), 4, "{arch}");
        // Drafting leaves the session as it was: the same draft again.
        assert_eq!(
            draft(&mut whole, n),
            want,
            "{arch}: drafting is side-effect free"
        );
        // The block is at `n`; any other position drafts nothing.
        assert!(draft(&mut whole, n + 1).is_empty(), "{arch}");

        let mut steps = model.new_session().unwrap();
        for (i, &t) in PROMPT.iter().enumerate() {
            logits(&mut steps, &[t], i);
        }
        assert_eq!(draft(&mut steps, n), want, "{arch}: token by token");

        let mut chunked = model.new_session().unwrap();
        logits(&mut chunked, &PROMPT[..3], 0);
        logits(&mut chunked, &PROMPT[3..], 3);
        assert_eq!(draft(&mut chunked, n), want, "{arch}: two chunks");

        let mut streamed = model.new_session().unwrap();
        streamed
            .prefill_streamed(
                &[
                    Chunk {
                        tokens: &PROMPT[..5],
                        pos: 0,
                    },
                    Chunk {
                        tokens: &PROMPT[5..],
                        pos: 5,
                    },
                ],
                &Device::Cpu,
            )
            .unwrap();
        assert_eq!(
            draft(&mut streamed, n),
            want,
            "{arch}: layer-streamed prefill"
        );

        // A cleared session starts over.
        whole.clear_kv_cache();
        logits(&mut whole, &PROMPT, 0);
        assert_eq!(draft(&mut whole, n), want, "{arch}: after a clear");
    }
}

#[test]
fn mtp_block_rolls_back_with_a_verification_pass() {
    for &arch in ARCHES {
        let model = mtp_model(arch, "rollback");
        let n = PROMPT.len();
        // Verify [x, d1, d2, d3] and keep x and d1.
        let block = [NEXT, 8, 10, 12];
        let mut m = model.new_session().unwrap();
        logits(&mut m, &PROMPT, 0);
        let input = Tensor::new(&block[..], &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        m.forward_all_logits(&input, n).unwrap();
        assert!(m.truncate_kv_cache(n + 2).unwrap(), "{arch}");

        let mut plain = model.new_session().unwrap();
        logits(&mut plain, &PROMPT, 0);
        logits(&mut plain, &block[..2], n);
        assert_eq!(
            draft(&mut m, n + 2),
            draft(&mut plain, n + 2),
            "{arch}: rolled back"
        );

        // Accepting the whole pass needs no rollback.
        let mut all = model.new_session().unwrap();
        logits(&mut all, &PROMPT, 0);
        all.forward_all_logits(&input, n).unwrap();
        all.discard_verify();
        let mut plain = model.new_session().unwrap();
        logits(&mut plain, &PROMPT, 0);
        logits(&mut plain, &block, n);
        assert_eq!(
            draft(&mut all, n + 4),
            draft(&mut plain, n + 4),
            "{arch}: all accepted"
        );
    }
}

#[test]
fn mtp_block_state_travels_with_a_snapshot() {
    for &arch in ARCHES {
        let model = mtp_model(arch, "snapshot");
        let n = PROMPT.len();
        let mut m = model.new_session().unwrap();
        logits(&mut m, &PROMPT, 0);
        let want = draft(&mut m, n);
        let snap = m.snapshot(n, n, &Device::Cpu).unwrap().unwrap();
        let copy = snap.duplicate(&Device::Cpu).unwrap();
        for snap in [snap, copy] {
            let mut r = model.new_session().unwrap();
            assert!(r.restore_snapshot(snap).unwrap(), "{arch}");
            assert_eq!(draft(&mut r, n), want, "{arch}: restored");
        }
    }
}

#[test]
fn mtp_leaves_the_trunk_output_unchanged() {
    for &arch in ARCHES {
        let on = mtp_model(arch, "trunk");
        let mut off = on.new_session().unwrap();
        off.set_mtp(false);
        let mut on = on.new_session().unwrap();
        assert!(on.mtp_enabled() && !off.mtp_enabled(), "{arch}");
        let (a, b) = (logits(&mut on, &PROMPT, 0), logits(&mut off, &PROMPT, 0));
        assert_close(&a, &b, 1e-6, &format!("{arch}: prefill logits with MTP on"));
        let (a, b) = (logits(&mut on, &[NEXT], 8), logits(&mut off, &[NEXT], 8));
        assert_close(&a, &b, 1e-6, &format!("{arch}: decode logits with MTP on"));
        let input = Tensor::new(&[3u32, 5, 7][..], &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let a = on
            .forward_all_logits(&input, 9)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let b = off
            .forward_all_logits(&input, 9)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_close(&a, &b, 1e-6, &format!("{arch}: all-row logits with MTP on"));
    }
}

#[test]
fn models_without_a_nextn_block_do_not_draft() {
    let dir = common::model_dir("mtp-none-qwen3moe");
    let path = dir.join("model.gguf");
    common::write_tiny_qwen_gguf(&path, "qwen3moe");
    let mut m = common::load_model(&path, true);
    assert!(!m.set_mtp(true));
    assert!(!m.mtp_enabled());
    logits(&mut m, &PROMPT, 0);
    assert!(m.mtp_draft(NEXT, PROMPT.len(), 3).unwrap().is_empty());
}

#[test]
fn the_nextn_block_is_not_loaded_unless_asked_for() {
    let dir = common::model_dir("mtp-unasked-qwen3moe");
    let path = dir.join("model.gguf");
    common::write_tiny_qwen_mtp_gguf(&path, "qwen3moe");
    let mut m = common::load_model(&path, true);
    assert!(!m.set_mtp(true), "loaded outside with_mtp_block");
    assert!(m.mtp_draft(NEXT, 0, 3).unwrap().is_empty());
}

/// `qwen4exp` built-in QSA + hyper-connection MTP drafter (`blk.2` / `nextn.*`)
/// matches an independent float64 NumPy transcription of llama.cpp's
/// `src/models/qwen4exp.cpp::graph_mtp` (full-width `hnorm`, per-stream
/// `eh_proj`, active QSA block-sparse attention on `blk.2`, un-normed chained
/// seeds, and `nextn.hc_head_*` logit collapse) across all 4 chained draft steps.
#[test]
fn qwen4exp_mtp_matches_llama_cpp_reference() {
    use candle_core::quantized::gguf_file;
    use joshua::native_session::{LayerInput, LayerStack};
    use joshua::quantized_qwen::{LayerState, ModelWeights};

    let golden = include_str!("data/qwen4exp_mtp_reference_logits.txt");
    let want: Vec<Vec<f32>> = golden
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .map(|l| l.split_whitespace().map(|x| x.parse().unwrap()).collect())
        .collect();
    assert_eq!(want.len(), 4);

    let dir = common::model_dir("mtp-qwen4exp-ref");
    let path = dir.join("model.gguf");
    common::write_tiny_qwen_mtp_gguf(&path, "qwen4exp");

    // 1. End-to-end `QuantizedModel::mtp_draft` picks match reference argmaxes.
    let mut qm = joshua::quantized_qwen::with_mtp_block(|| common::load_model(&path, true));
    assert!(qm.set_mtp(true));
    logits(&mut qm, &PROMPT, 0);
    let picks = qm.mtp_draft(NEXT, PROMPT.len(), 4).unwrap();
    let want_picks: Vec<u32> = want
        .iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32
        })
        .collect();
    assert_eq!(picks, want_picks, "qwen4exp MTP greedy draft tokens vs llama.cpp reference");

    // 2. Direct per-step logit check against the float64 reference.
    let mut file = std::fs::File::open(&path).unwrap();
    let ct = gguf_file::Content::read(&mut file).unwrap();
    let session = joshua::quantized_qwen::with_mtp_block(|| {
        ModelWeights::from_gguf_mmap(ct, &mut file, &Device::Cpu, None).unwrap()
    });
    let w = session.weights();
    assert!(w.has_mtp() && w.mtp_uses_raw_seed());

    let n = PROMPT.len();
    let emb_tbl = w.tok_embeddings();
    let hidden = emb_tbl.hidden().unwrap();
    let prompt_ids = Tensor::new(&PROMPT[..], &Device::Cpu).unwrap();
    let prompt_emb = emb_tbl.forward(&prompt_ids).unwrap().reshape((1, n, hidden)).unwrap();
    let mut xs = w.lift(prompt_emb.clone()).unwrap();
    let mask = joshua::moe::causal_mask(n, 0, &Device::Cpu).unwrap();
    let mut states = vec![LayerState::default(); w.n_layers()];
    let input = LayerInput {
        mask: Some(&mask),
        offset: 0,
        tokens: &PROMPT,
        verify: false,
        lora: None,
    };
    for l in 0..w.n_layers() {
        xs = w.layer(l, &mut states, &xs, &input).unwrap().0;
    }

    // Advance MTP over the prompt.
    let mut mtp_state = LayerState::default();
    let z0 = xs.narrow(1, 0, 1).unwrap().zeros_like().unwrap();
    let prompt_seeds = Tensor::cat(&[&z0, &xs.narrow(1, 0, n - 1).unwrap()], 1).unwrap();
    let mtp_in = LayerInput {
        mask: Some(&mask),
        offset: 0,
        tokens: &[],
        verify: false,
        lora: None,
    };
    w.mtp_forward(&mut mtp_state, &prompt_emb, &prompt_seeds, &mtp_in)
        .unwrap();

    // Run 4 chained draft steps and compare every logit against the reference.
    let mut tok = NEXT;
    let mut seed = xs.narrow(1, n - 1, 1).unwrap();
    for (d, want_row) in want.iter().enumerate() {
        let id = Tensor::new(&[tok], &Device::Cpu).unwrap();
        let emb = emb_tbl.forward(&id).unwrap().reshape((1, 1, hidden)).unwrap();
        let step_in = LayerInput {
            mask: None,
            offset: n + d,
            tokens: &[],
            verify: false,
            lora: None,
        };
        let out = w.mtp_forward(&mut mtp_state, &emb, &seed, &step_in).unwrap();
        let lg: Vec<f32> = w
            .mtp_logits(&out)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        assert_close(
            &lg,
            want_row,
            1e-6,
            &format!("qwen4exp MTP draft step {d} logits vs llama.cpp reference"),
        );
        tok = lg
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        seed = out;
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// End-to-end speculative decoding with `--mtp 3` on `qwen4exp` produces
/// token-identical greedy output to plain decoding (`--mtp 0`) and actually
/// drafts through the `qwen4exp` NextN block.
#[test]
fn qwen4exp_engine_speculative_mtp_matches_plain_decode() {
    use joshua::{Engine, EngineOptions, GenerationOptions, SpeculativeConfig};

    let dir = common::model_dir("mtp-qwen4exp-engine");
    common::write_tiny_qwen_mtp_gguf(&dir.join("model.gguf"), "qwen4exp");

    let plain = Engine::with_options(&dir, EngineOptions::with_n_ctx(128)).unwrap();
    let mut spec_opts = EngineOptions::with_n_ctx(128);
    spec_opts.mtp = 3;
    spec_opts.speculative = Some(SpeculativeConfig {
        cost_gate: false,
        ..SpeculativeConfig::default()
    });
    let spec = Engine::with_options(&dir, spec_opts).unwrap();

    let gen = GenerationOptions {
        max_tokens: 10,
        temperature: 0.0,
        ..GenerationOptions::default()
    };
    let (want, _, _, _) = plain.complete_raw("hello world a b c d", &gen).unwrap();
    let (got, _, _, _) = spec.complete_raw("hello world a b c d", &gen).unwrap();
    assert_eq!(got, want, "qwen4exp --mtp 3 must match plain greedy decode");
    let stats = spec.speculative_stats();
    assert!(
        stats.drafted > 0,
        "qwen4exp --mtp 3 should propose drafts: {stats:?}"
    );
    std::fs::remove_dir_all(&dir).ok();
}
