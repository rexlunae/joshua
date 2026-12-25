//! Shared helpers for integration tests: synthesise tiny but structurally
//! valid GGUF models plus a matching `tokenizer.json`, so the full engine
//! pipeline can be exercised without network access or model downloads.
#![allow(dead_code)]

use candle_core::quantized::{gguf_file, GgmlDType, QTensor};
use candle_core::{Device, Tensor};
use std::fs::File;
use std::path::{Path, PathBuf};

/// Deterministic pseudo-random weights in roughly [-0.1, 0.1].
pub fn weights(n: usize, seed: u32) -> Vec<f32> {
    let mut state = seed | 1;
    (0..n)
        .map(|_| {
            // xorshift32
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            ((state % 2000) as f32 / 1000.0 - 1.0) * 0.1
        })
        .collect()
}

pub fn qtensor(data: Vec<f32>, shape: &[usize]) -> QTensor {
    let t = Tensor::from_vec(data, shape, &Device::Cpu).unwrap();
    QTensor::quantize(&t, GgmlDType::F32).unwrap()
}

/// Q4_K quantized tensor — used by writers that exercise the K-quant matmul
/// paths (Metal needs dims that are multiples of 256 for Q4_K blocks).
pub fn qtensor_q4k(data: Vec<f32>, shape: &[usize]) -> QTensor {
    let t = Tensor::from_vec(data, shape, &Device::Cpu).unwrap();
    QTensor::quantize(&t, GgmlDType::Q4K).unwrap()
}

/// Load a GGUF on the CPU the way the engine does: the tolerant header (raw
/// dtype ids) projected onto candle's `Content` — `Content::read` itself
/// rejects a file holding a dtype candle cannot name (IQ2_XXS, Q1_0, …) —
/// with the weights borrowed from a memory mapping when `mmap` is set, else
/// streamed from the reader.  The loader re-reads the raw header from the
/// reader for the tensors the projection drops.
pub fn load_model(path: &Path, mmap: bool) -> joshua::model::QuantizedModel {
    try_load_model(path, mmap).unwrap()
}

pub fn try_load_model(path: &Path, mmap: bool) -> candle_core::Result<joshua::model::QuantizedModel> {
    try_load_model_on(path, &Device::Cpu, mmap)
}

pub fn try_load_model_on(
    path: &Path,
    device: &Device,
    mmap: bool,
) -> candle_core::Result<joshua::model::QuantizedModel> {
    let bytes = std::fs::read(path).unwrap();
    let content = joshua::gguf_ext::read_header(&mut std::io::Cursor::new(&bytes[..]))
        .unwrap()
        .to_candle_content()
        .unwrap();
    let mmap = mmap.then(|| {
        // Safety: the file is read-only for the lifetime of the mapping.
        std::sync::Arc::new(unsafe { memmap2::Mmap::map(&File::open(path).unwrap()) }.unwrap())
    });
    let mut cursor = std::io::Cursor::new(&bytes[..]);
    joshua::model::QuantizedModel::from_gguf_mmap(content, &mut cursor, device, mmap, None, 0)
}

/// Last-position logits for `tokens` fed at `offset` (CPU).
pub fn logits(model: &mut joshua::model::QuantizedModel, tokens: &[u32], offset: usize) -> Vec<f32> {
    let input = Tensor::new(tokens, &Device::Cpu).unwrap().unsqueeze(0).unwrap();
    model
        .forward(&input, offset)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap()
}

/// Element-wise `|a - b| < tol`, naming the first diverging logit.
/// [`logits`] on an explicit device — for the tests that load a model onto a
/// GPU and compare it with the CPU reference.
pub fn logits_dev(
    model: &mut joshua::model::QuantizedModel,
    tokens: &[u32],
    offset: usize,
    device: &Device,
) -> candle_core::Result<Vec<f32>> {
    let input = Tensor::new(tokens, device)?.unsqueeze(0)?;
    model
        .forward(&input, offset)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1()
}

pub fn assert_close(a: &[f32], b: &[f32], tol: f32, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() < tol, "{what}: logit {i} diverges: {x} vs {y}");
    }
}

/// Check a speculative *rollback* of a model whose layers carry running
/// (recurrent) state: for each `keep`, one multi-position verification pass
/// over `draft` is rolled back to `keep` and the session then decodes `tail`,
/// one token per step, against a reference session that only ever decoded the
/// retained prefix followed by that same `tail`.
///
/// The continuation is **disjoint** from the draft, and that is the whole
/// point.  Re-feeding the same token at the rewound position would leave every
/// cached derived value numerically identical, so a rollback that kept stale
/// recurrent state could still pass; a different token makes a leftover
/// delta-rule matrix, conv tail or KV row show up in the very next logits.
///
/// `keeps` must land inside the pass's span, `prompt.len()..=prompt.len() +
/// draft.len()`.  `what` names the architecture in failure messages.
pub fn check_recurrent_verify_rollback(
    model: &joshua::model::QuantizedModel,
    what: &str,
    prompt: &[u32],
    draft: &[u32],
    keeps: &[usize],
    tails: &[&[u32]],
) {
    assert!(
        model.supports_speculative(),
        "{what}: must be able to roll a verification pass back"
    );
    assert!(
        !model.supports_kv_truncate(),
        "{what}: running state cannot rewind to an arbitrary prefix"
    );
    for &keep in keeps {
        assert!(
            (prompt.len()..=prompt.len() + draft.len()).contains(&keep),
            "{what}: keep {keep} lies outside the verification pass"
        );
        for tail in tails {
            // Reference: plain incremental decode of the retained prefix only.
            let mut reference = model.new_session().expect("native loaders share weights");
            for (i, &t) in prompt.iter().enumerate() {
                logits(&mut reference, &[t], i);
            }
            for (i, &t) in draft.iter().take(keep - prompt.len()).enumerate() {
                logits(&mut reference, &[t], prompt.len() + i);
            }
            let want: Vec<Vec<f32>> = tail
                .iter()
                .enumerate()
                .map(|(i, &t)| logits(&mut reference, &[t], keep + i))
                .collect();

            // Subject: one pass over the whole draft, rolled back to `keep`,
            // then the same continuation.
            let mut m = model.new_session().expect("native loaders share weights");
            for (i, &t) in prompt.iter().enumerate() {
                logits(&mut m, &[t], i);
            }
            let input = Tensor::new(draft, &Device::Cpu)
                .unwrap()
                .unsqueeze(0)
                .unwrap();
            m.forward_all_logits(&input, prompt.len()).unwrap();
            assert!(
                m.truncate_kv_cache(keep).unwrap(),
                "{what}: a pending verification pass must be rollable back to {keep}"
            );
            for (i, (&t, w)) in tail.iter().zip(&want).enumerate() {
                let got = logits(&mut m, &[t], keep + i);
                assert_close(
                    &got,
                    w,
                    1e-5,
                    &format!("{what} rollback to {keep}, continuation step {i}"),
                );
            }
        }
    }
    // A pass that *starts* at position 0 and is rejected outright: the layer
    // state is reset wholesale by `truncate_state(0)`, so the restore path has
    // to re-seed the recurrent state from its pre-pass copy instead of leaving
    // the layer cleared.
    for tail in tails {
        let mut m = model.new_session().expect("native loaders share weights");
        let input = Tensor::new(draft, &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        m.forward_all_logits(&input, 0).unwrap();
        assert!(
            m.truncate_kv_cache(0).unwrap(),
            "{what}: a first-position rollback must be rollable back"
        );
        let mut reference = model.new_session().expect("native loaders share weights");
        for (i, &t) in tail.iter().enumerate() {
            let want = logits(&mut reference, &[t], i);
            let got = logits(&mut m, &[t], i);
            assert_close(
                &got,
                &want,
                1e-5,
                &format!("{what} rollback to 0, step {i}"),
            );
        }
    }
}

/// A model with recurrent layers rewinds an edited conversation to its
/// latest **prefix checkpoint** — a copy of the running state taken at the
/// end of a prefill — and continues exactly as a session that never saw the
/// discarded tokens.
///
/// The session walks a two-turn chat: turn 1 through the layer-streaming
/// prefill, a reply decoded token by token, turn 2 through an ordinary
/// chunked forward.  Each prefill leaves a checkpoint at its end (5 and 11);
/// decode steps leave none.  The subject then rewinds to each checkpoint and
/// feeds a different continuation, and must match a reference that fed the
/// retained prefix the same way (same chunks, so the comparison is exact)
/// followed by that continuation.  A position without a checkpoint is
/// refused rather than served from stale running state.
pub fn check_prefix_checkpoint_rewind(model: &joshua::model::QuantizedModel, what: &str) {
    use joshua::stream_prefill::Chunk;
    const TURN1: [u32; 5] = [1, 4, 2, 7, 5];
    const REPLY: [u32; 2] = [9, 3];
    const TURN2: [u32; 4] = [6, 8, 4, 1];
    const EDIT: [u32; 3] = [11, 2, 6];

    assert!(!model.supports_kv_truncate(), "{what}: expected running state");
    // Feed the conversation up to `upto` tokens the way the subject did.
    let replay = |m: &mut joshua::model::QuantizedModel, upto: usize| {
        m.prefill_streamed(
            &[Chunk { tokens: &TURN1[..3], pos: 0 }, Chunk { tokens: &TURN1[3..], pos: 3 }],
            &Device::Cpu,
        )
        .unwrap();
        if upto > TURN1.len() {
            for (i, &t) in REPLY.iter().enumerate() {
                logits(m, &[t], TURN1.len() + i);
            }
            logits(m, &TURN2, TURN1.len() + REPLY.len());
        }
    };
    let n2 = TURN1.len() + REPLY.len() + TURN2.len();

    let mut m = model.new_session().unwrap();
    replay(&mut m, n2);
    logits(&mut m, &[2], n2);

    assert_eq!(m.kv_rewind_target(4), 0, "{what}: nothing before the first prompt");
    assert_eq!(m.kv_rewind_target(TURN1.len()), TURN1.len(), "{what}");
    assert_eq!(m.kv_rewind_target(n2 - 1), TURN1.len(), "{what}: decode steps leave none");
    assert_eq!(m.kv_rewind_target(n2), n2, "{what}");
    assert_eq!(m.kv_rewind_target(n2 + 1), n2, "{what}");
    assert!(
        !m.truncate_kv_cache(n2 - 1).unwrap(),
        "{what}: a position without a checkpoint must be refused"
    );

    for keep in [n2, TURN1.len()] {
        assert!(m.truncate_kv_cache(keep).unwrap(), "{what}: rewind to {keep}");
        let got = [logits(&mut m, &EDIT, keep), logits(&mut m, &[7], keep + EDIT.len())];

        let mut reference = model.new_session().unwrap();
        replay(&mut reference, keep);
        let want = [
            logits(&mut reference, &EDIT, keep),
            logits(&mut reference, &[7], keep + EDIT.len()),
        ];
        for (w, g) in want.iter().zip(&got) {
            assert_close(w, g, 1e-6, &format!("{what}: rewind to checkpoint {keep}"));
        }
    }
}


/// Check the prefix cache's snapshot round trip: a snapshot of a session's
/// state (at its end, and — where the state allows — at an earlier prompt
/// boundary) restored into a fresh session continues exactly like a session
/// that only ever saw those tokens; the session it was taken from keeps
/// decoding exactly as if no snapshot had been taken (the copy shares no
/// buffer either writes to); and a duplicate of the snapshot does the same.
pub fn check_snapshot_restore(model: &joshua::model::QuantizedModel, what: &str) {
    check_snapshot_restore_with(model, what, &|_| {});
}

/// [`check_snapshot_restore`] with every session `prepare`d first (e.g. set
/// to run a LoRA adapter set).
pub fn check_snapshot_restore_with(
    model: &joshua::model::QuantizedModel,
    what: &str,
    prepare: &dyn Fn(&mut joshua::model::QuantizedModel),
) {
    use joshua::stream_prefill::Chunk;
    const TURN1: [u32; 5] = [1, 4, 2, 7, 5];
    const REPLY: [u32; 2] = [9, 3];
    const TURN2: [u32; 4] = [6, 8, 4, 1];
    const NEXT: [u32; 3] = [11, 2, 6];
    let n2 = TURN1.len() + REPLY.len() + TURN2.len();

    let replay = |m: &mut joshua::model::QuantizedModel, upto: usize| {
        m.prefill_streamed(
            &[Chunk { tokens: &TURN1[..3], pos: 0 }, Chunk { tokens: &TURN1[3..], pos: 3 }],
            &Device::Cpu,
        )
        .unwrap();
        if upto > TURN1.len() {
            for (i, &t) in REPLY.iter().enumerate() {
                logits(m, &[t], TURN1.len() + i);
            }
            logits(m, &TURN2, TURN1.len() + REPLY.len());
        }
    };
    let continue_from = |m: &mut joshua::model::QuantizedModel, at: usize| {
        [logits(m, &NEXT, at), logits(m, &[7], at + NEXT.len())]
    };
    let fresh = || {
        let mut m = model.new_session().unwrap();
        prepare(&mut m);
        m
    };

    let mut m = fresh();
    replay(&mut m, n2);
    // TURN1's end is a prompt boundary, so even a recurrent model holds a
    // checkpoint there.
    for keep in [n2, TURN1.len()] {
        let snap = m
            .snapshot(keep, n2, &Device::Cpu)
            .unwrap()
            .unwrap_or_else(|| panic!("{what}: no snapshot at {keep}"));
        assert_eq!(snap.len(), keep, "{what}");
        assert!(snap.bytes() > 0, "{what}");
        let copy = snap.duplicate(&Device::Cpu).unwrap();

        let mut reference = fresh();
        replay(&mut reference, keep);
        let want = continue_from(&mut reference, keep);
        for (label, snap) in [("restored", snap), ("duplicate", copy)] {
            let mut r = fresh();
            assert!(r.restore_snapshot(snap).unwrap(), "{what}: restore at {keep}");
            let got = continue_from(&mut r, keep);
            for (w, g) in want.iter().zip(&got) {
                assert_close(w, g, 1e-6, &format!("{what}: {label} snapshot at {keep}"));
            }
        }
    }
    if m.supports_kv_truncate() {
        // An attention-only model is cut back anywhere.
        assert!(m.snapshot(3, n2, &Device::Cpu).unwrap().is_some(), "{what}");
    } else {
        assert!(
            m.snapshot(n2 - 1, n2, &Device::Cpu).unwrap().is_none(),
            "{what}: no checkpoint there"
        );
    }
    // The source session decodes on as if nothing happened.
    let got = continue_from(&mut m, n2);
    let mut reference = fresh();
    replay(&mut reference, n2);
    let want = continue_from(&mut reference, n2);
    for (w, g) in want.iter().zip(&got) {
        assert_close(w, g, 1e-6, &format!("{what}: source after snapshots"));
    }
}

/// A minimal WordLevel tokenizer with a 16-token vocabulary.
pub const TOKENIZER_JSON: &str = r#"{
    "version": "1.0",
    "truncation": null,
    "padding": null,
    "added_tokens": [
        {"id": 3, "content": "</s>", "single_word": false, "lstrip": false,
         "rstrip": false, "normalized": false, "special": true}
    ],
    "normalizer": null,
    "pre_tokenizer": {"type": "Whitespace"},
    "post_processor": null,
    "decoder": null,
    "model": {
        "type": "WordLevel",
        "vocab": {"<unk>": 0, "hello": 1, "world": 2, "</s>": 3,
                  "a": 4, "b": 5, "c": 6, "d": 7, "e": 8, "f": 9,
                  "g": 10, "h": 11, "i": 12, "j": 13, "k": 14, "l": 15},
        "unk_token": "<unk>"
    }
}"#;

/// A WordLevel tokenizer whose vocabulary is the characters of `{"a":1}`
/// plus a few fillers.  Id 3 is EOS, matching the tiny GGUF fixture; the
/// absence of whitespace tokens makes a constrained JSON document exact.
pub const JSON_TOKENIZER_JSON: &str = r#"{
    "version": "1.0",
    "truncation": null,
    "padding": null,
    "added_tokens": [
        {"id": 3, "content": "</s>", "single_word": false, "lstrip": false,
         "rstrip": false, "normalized": false, "special": true}
    ],
    "normalizer": null,
    "pre_tokenizer": {"type": "Whitespace"},
    "post_processor": null,
    "decoder": null,
    "model": {
        "type": "WordLevel",
        "vocab": {"<unk>": 0, "{": 1, "\"": 2, "</s>": 3,
                  "a": 4, ":": 5, "1": 6, "}": 7, ",": 8, "[": 9,
                  "]": 10, "b": 11, "2": 12, "x": 13, "true": 14, "null": 15},
        "unk_token": "<unk>"
    }
}"#;

/// Write a tiny but structurally valid GGUF for the given architecture:
/// 16-token vocab, 8-dim embedding, 2 heads, 1 transformer block, tied
/// output head.  Per-arch quirks are exercised deliberately: qwen2 uses
/// grouped-query attention plus QKV biases, qwen3 uses GQA, a head_dim
/// decoupled from the embedding width, Q/K norms, and last-token pooling.
pub fn write_tiny_gguf(path: &Path, arch: &str) {
    write_tiny_gguf_with(path, arch, &[]);
}

/// [`write_tiny_gguf`] with extra metadata; an entry replaces a same-named
/// default (e.g. `tokenizer.chat_template`).
pub fn write_tiny_gguf_with(path: &Path, arch: &str, extra: &[(String, gguf_file::Value)]) {
    const VOCAB: usize = 16;
    const EMB: usize = 8;
    const FFN: usize = 16;
    let (heads, kv_heads, head_dim) = match arch {
        "llama" => (2usize, 2usize, 4usize),
        "qwen2" => (2, 1, 4),
        "qwen3" => (2, 1, 6),
        "gemma3" => (2, 1, 4),
        "phi3" => (2, 2, 4),
        other => panic!("unsupported synthetic arch {other}"),
    };

    let key = |suffix: &str| format!("{arch}.{suffix}");
    let mut metadata: Vec<(String, gguf_file::Value)> = vec![
        (
            "general.architecture".to_string(),
            gguf_file::Value::String(arch.to_string()),
        ),
        (
            key("attention.head_count"),
            gguf_file::Value::U32(heads as u32),
        ),
        (
            key("attention.head_count_kv"),
            gguf_file::Value::U32(kv_heads as u32),
        ),
        (key("block_count"), gguf_file::Value::U32(1)),
        (key("embedding_length"), gguf_file::Value::U32(EMB as u32)),
        (key("context_length"), gguf_file::Value::U32(512)),
        (
            key("attention.layer_norm_rms_epsilon"),
            gguf_file::Value::F32(1e-5),
        ),
        (key("rope.freq_base"), gguf_file::Value::F32(10_000.0)),
        (
            key("feed_forward_length"),
            gguf_file::Value::U32(FFN as u32),
        ),
        (
            "tokenizer.ggml.eos_token_id".to_string(),
            gguf_file::Value::U32(3),
        ),
        (
            "tokenizer.ggml.bos_token_id".to_string(),
            gguf_file::Value::U32(3),
        ),
        (
            "tokenizer.ggml.unknown_token_id".to_string(),
            gguf_file::Value::U32(0),
        ),
        // Embedded SPM-style vocab so external GGUF consumers (llama.cpp via
        // the joshua-llamacpp-npu adapter) can load the file too.  Joshua's
        // own engine tokenises with tokenizer.json instead.
        (
            "tokenizer.ggml.model".to_string(),
            gguf_file::Value::String("llama".to_string()),
        ),
        (
            "tokenizer.ggml.tokens".to_string(),
            gguf_file::Value::Array(
                [
                    "<unk>", "hello", "world", "</s>", "a", "b", "c", "d", "e", "f", "g", "h", "i",
                    "j", "k", "l",
                ]
                .iter()
                .map(|s| gguf_file::Value::String(s.to_string()))
                .collect(),
            ),
        ),
        (
            "tokenizer.ggml.scores".to_string(),
            gguf_file::Value::Array(
                (0..16)
                    .map(|i| gguf_file::Value::F32(-(i as f32)))
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.token_type".to_string(),
            gguf_file::Value::Array(
                // 2 = unknown, 3 = control, 1 = normal (llama.cpp encoding).
                [2, 1, 1, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
                    .iter()
                    .map(|&t| gguf_file::Value::I32(t))
                    .collect(),
            ),
        ),
        // A minimal chat template so complete() renders through the
        // GGUF-template path.  "hello" stands in for a turn delimiter so
        // the tiny WordLevel vocab can tokenise the rendered prompt.
        (
            "tokenizer.chat_template".to_string(),
            gguf_file::Value::String(
                "{% for message in messages %}hello {{ message.content }} \
                 {% endfor %}{% if add_generation_prompt %}world{% endif %}"
                    .to_string(),
            ),
        ),
    ];
    match arch {
        "llama" => {
            metadata.push((
                key("rope.dimension_count"),
                gguf_file::Value::U32(head_dim as u32),
            ));
        }
        "qwen3" => {
            metadata.push((
                key("attention.key_length"),
                gguf_file::Value::U32(head_dim as u32),
            ));
            // F32 activations so parity with the F32 test weights is exact.
            metadata.push(("general.dtype".to_string(), gguf_file::Value::U32(0)));
            // Qwen3-Embedding style last-token pooling.
            metadata.push((key("pooling_type"), gguf_file::Value::U32(3)));
        }
        "gemma3" => {
            for k in ["attention.key_length", "attention.value_length"] {
                metadata.push((key(k), gguf_file::Value::U32(head_dim as u32)));
            }
            metadata.push((key("attention.sliding_window"), gguf_file::Value::U32(512)));
        }
        "phi3" => {
            metadata.push((
                key("rope.dimension_count"),
                gguf_file::Value::U32(head_dim as u32),
            ));
        }
        _ => {}
    }

    let q_dim = heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    let ones = |n: usize| vec![1.0f32; n];
    let mut tensors: Vec<(String, QTensor)> = vec![
        (
            "token_embd.weight".to_string(),
            qtensor(weights(VOCAB * EMB, 1), &[VOCAB, EMB]),
        ),
        ("output_norm.weight".to_string(), qtensor(ones(EMB), &[EMB])),
        (
            "blk.0.attn_norm.weight".to_string(),
            qtensor(ones(EMB), &[EMB]),
        ),
        (
            "blk.0.ffn_norm.weight".to_string(),
            qtensor(ones(EMB), &[EMB]),
        ),
        (
            "blk.0.attn_q.weight".to_string(),
            qtensor(weights(q_dim * EMB, 2), &[q_dim, EMB]),
        ),
        (
            "blk.0.attn_k.weight".to_string(),
            qtensor(weights(kv_dim * EMB, 3), &[kv_dim, EMB]),
        ),
        (
            "blk.0.attn_v.weight".to_string(),
            qtensor(weights(kv_dim * EMB, 4), &[kv_dim, EMB]),
        ),
        (
            "blk.0.attn_output.weight".to_string(),
            qtensor(weights(EMB * q_dim, 5), &[EMB, q_dim]),
        ),
        (
            "blk.0.ffn_gate.weight".to_string(),
            qtensor(weights(FFN * EMB, 6), &[FFN, EMB]),
        ),
        (
            "blk.0.ffn_down.weight".to_string(),
            qtensor(weights(EMB * FFN, 7), &[EMB, FFN]),
        ),
        (
            "blk.0.ffn_up.weight".to_string(),
            qtensor(weights(FFN * EMB, 8), &[FFN, EMB]),
        ),
    ];
    if arch == "qwen2" {
        tensors.push((
            "blk.0.attn_q.bias".to_string(),
            qtensor(weights(q_dim, 9), &[q_dim]),
        ));
        tensors.push((
            "blk.0.attn_k.bias".to_string(),
            qtensor(weights(kv_dim, 10), &[kv_dim]),
        ));
        tensors.push((
            "blk.0.attn_v.bias".to_string(),
            qtensor(weights(kv_dim, 11), &[kv_dim]),
        ));
    }
    if arch == "gemma3" {
        for (name, n, seed) in [
            ("attn_q_norm", head_dim, 14),
            ("attn_k_norm", head_dim, 15),
            ("post_attention_norm", EMB, 16),
            ("post_ffw_norm", EMB, 17),
        ] {
            tensors.push((format!("blk.0.{name}.weight"), qtensor(weights(n, seed), &[n])));
        }
    }
    if arch == "phi3" {
        // Fused `[q ‖ k ‖ v]` and `[gate ‖ up]`, and an untied output head.
        tensors.retain(|(name, _)| {
            !["attn_q.", "attn_k.", "attn_v.", "ffn_gate.", "ffn_up."]
                .iter()
                .any(|p| name.contains(p))
        });
        let qkv = q_dim + 2 * kv_dim;
        tensors.push((
            "blk.0.attn_qkv.weight".to_string(),
            qtensor(weights(qkv * EMB, 18), &[qkv, EMB]),
        ));
        tensors.push((
            "blk.0.ffn_up.weight".to_string(),
            qtensor(weights(2 * FFN * EMB, 19), &[2 * FFN, EMB]),
        ));
        tensors.push((
            "output.weight".to_string(),
            qtensor(weights(VOCAB * EMB, 20), &[VOCAB, EMB]),
        ));
    }
    if arch == "qwen3" {
        tensors.push((
            "blk.0.attn_q_norm.weight".to_string(),
            qtensor(weights(head_dim, 12), &[head_dim]),
        ));
        tensors.push((
            "blk.0.attn_k_norm.weight".to_string(),
            qtensor(weights(head_dim, 13), &[head_dim]),
        ));
    }
    for (key, value) in extra {
        metadata.retain(|(k, _)| k != key);
        metadata.push((key.clone(), value.clone()));
    }

    let metadata_refs: Vec<(&str, &gguf_file::Value)> =
        metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let tensor_refs: Vec<(&str, &QTensor)> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();

    let mut file = File::create(path).unwrap();
    gguf_file::write(&mut file, &metadata_refs, &tensor_refs).unwrap();
}

/// Back-compat wrapper: the original llama-arch test model.
pub fn write_tiny_llama_gguf(path: &Path) {
    write_tiny_gguf(path, "llama");
}

/// Like [`write_tiny_llama_gguf`] but with `EMB = 64` (2 heads → head_dim 32)
/// and small-integer weights.
///
/// Two reasons this variant exists:
/// - candle's Metal backend routes single-token decode through its SDPA kernel,
///   which only supports head dims ≥ 32 (real llama/qwen/gemma models all
///   qualify; the EMB=8 toy does not).
/// - small-integer weights quantise almost exactly in Q8_0, so the logits are
///   well-separated and greedy argmax is identical on CPU and Metal despite
///   different accumulation orders.
pub fn write_tiny_llama_gguf_hd32(path: &Path) {
    const VOCAB: usize = 16;
    const EMB: usize = 64;
    const FFN: usize = 16;
    const HEADS: usize = 2;
    const HEAD_DIM: usize = EMB / HEADS; // 32 — Metal SDPA's minimum
    const Q_DIM: usize = HEADS * HEAD_DIM;

    let key = |suffix: &str| format!("llama.{suffix}");
    let metadata: Vec<(String, gguf_file::Value)> = vec![
        (
            "general.architecture".to_string(),
            gguf_file::Value::String("llama".to_string()),
        ),
        (
            key("attention.head_count"),
            gguf_file::Value::U32(HEADS as u32),
        ),
        (
            key("attention.head_count_kv"),
            gguf_file::Value::U32(HEADS as u32),
        ),
        (key("block_count"), gguf_file::Value::U32(2)),
        (key("embedding_length"), gguf_file::Value::U32(EMB as u32)),
        (key("context_length"), gguf_file::Value::U32(512)),
        (
            key("attention.layer_norm_rms_epsilon"),
            gguf_file::Value::F32(1e-5),
        ),
        (key("rope.freq_base"), gguf_file::Value::F32(10_000.0)),
        (
            key("rope.dimension_count"),
            gguf_file::Value::U32(HEAD_DIM as u32),
        ),
        (
            key("feed_forward_length"),
            gguf_file::Value::U32(FFN as u32),
        ),
        (
            "tokenizer.ggml.eos_token_id".to_string(),
            gguf_file::Value::U32(3),
        ),
        (
            "tokenizer.ggml.bos_token_id".to_string(),
            gguf_file::Value::U32(3),
        ),
        (
            "tokenizer.ggml.unknown_token_id".to_string(),
            gguf_file::Value::U32(0),
        ),
        (
            "tokenizer.ggml.model".to_string(),
            gguf_file::Value::String("llama".to_string()),
        ),
        (
            "tokenizer.ggml.tokens".to_string(),
            gguf_file::Value::Array(
                [
                    "<unk>", "hello", "world", "</s>", "a", "b", "c", "d", "e", "f", "g", "h", "i",
                    "j", "k", "l",
                ]
                .iter()
                .map(|s| gguf_file::Value::String(s.to_string()))
                .collect(),
            ),
        ),
        (
            "tokenizer.ggml.scores".to_string(),
            gguf_file::Value::Array(
                (0..16)
                    .map(|i| gguf_file::Value::F32(-(i as f32)))
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.token_type".to_string(),
            gguf_file::Value::Array(
                [2, 1, 1, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
                    .iter()
                    .map(|&t| gguf_file::Value::I32(t))
                    .collect(),
            ),
        ),
    ];

    // Deterministic small integers in [-8, 8]: quantise almost exactly in Q8_0
    // (scale = 8/127) and keep logits well-separated, so greedy decoding is
    // stable across CPU/Metal accumulation-order differences.
    let w = |n: usize, seed: usize| {
        (0..n)
            .map(|i| ((((seed + 1) * 37 + i * 13) % 17) as i32 - 8) as f32)
            .collect::<Vec<f32>>()
    };
    let ones = |n: usize| vec![1.0f32; n];

    let mut tensors: Vec<(String, QTensor)> = vec![
        (
            "token_embd.weight".to_string(),
            qtensor(w(VOCAB * EMB, 1), &[VOCAB, EMB]),
        ),
        ("output_norm.weight".to_string(), qtensor(ones(EMB), &[EMB])),
        (
            "blk.0.attn_norm.weight".to_string(),
            qtensor(ones(EMB), &[EMB]),
        ),
        (
            "blk.0.ffn_norm.weight".to_string(),
            qtensor(ones(EMB), &[EMB]),
        ),
        (
            "blk.1.attn_norm.weight".to_string(),
            qtensor(ones(EMB), &[EMB]),
        ),
        (
            "blk.1.ffn_norm.weight".to_string(),
            qtensor(ones(EMB), &[EMB]),
        ),
    ];
    for (layer, seed) in [(0usize, 2usize), (1, 10)] {
        tensors.push((
            format!("blk.{layer}.attn_q.weight"),
            qtensor(w(Q_DIM * EMB, seed), &[Q_DIM, EMB]),
        ));
        tensors.push((
            format!("blk.{layer}.attn_k.weight"),
            qtensor(w(Q_DIM * EMB, seed + 1), &[Q_DIM, EMB]),
        ));
        tensors.push((
            format!("blk.{layer}.attn_v.weight"),
            qtensor(w(Q_DIM * EMB, seed + 2), &[Q_DIM, EMB]),
        ));
        tensors.push((
            format!("blk.{layer}.attn_output.weight"),
            qtensor(w(EMB * Q_DIM, seed + 3), &[EMB, Q_DIM]),
        ));
        tensors.push((
            format!("blk.{layer}.ffn_gate.weight"),
            qtensor(w(FFN * EMB, seed + 4), &[FFN, EMB]),
        ));
        tensors.push((
            format!("blk.{layer}.ffn_down.weight"),
            qtensor(w(EMB * FFN, seed + 5), &[EMB, FFN]),
        ));
        tensors.push((
            format!("blk.{layer}.ffn_up.weight"),
            qtensor(w(FFN * EMB, seed + 6), &[FFN, EMB]),
        ));
    }

    let metadata_refs: Vec<(&str, &gguf_file::Value)> =
        metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let tensor_refs: Vec<(&str, &QTensor)> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();

    let mut file = File::create(path).unwrap();
    gguf_file::write(&mut file, &metadata_refs, &tensor_refs).unwrap();
}

/// The 16-token SentencePiece-style vocabulary, special-token ids and
/// trivial chat template shared by the tiny MoE fixtures.
pub fn tiny_tokenizer_metadata() -> Vec<(String, gguf_file::Value)> {
    vec![
    (
        "tokenizer.ggml.eos_token_id".to_string(),
        gguf_file::Value::U32(3),
    ),
    (
        "tokenizer.ggml.bos_token_id".to_string(),
        gguf_file::Value::U32(3),
    ),
    (
        "tokenizer.ggml.unknown_token_id".to_string(),
        gguf_file::Value::U32(0),
    ),
    (
        "tokenizer.ggml.model".to_string(),
        gguf_file::Value::String("llama".to_string()),
    ),
    (
        "tokenizer.ggml.tokens".to_string(),
        gguf_file::Value::Array(
            [
                "<unk>", "hello", "world", "</s>", "a", "b", "c", "d", "e", "f", "g", "h", "i",
                "j", "k", "l",
            ]
            .iter()
            .map(|s| gguf_file::Value::String(s.to_string()))
            .collect(),
        ),
    ),
    (
        "tokenizer.ggml.scores".to_string(),
        gguf_file::Value::Array(
            (0..16)
                .map(|i| gguf_file::Value::F32(-(i as f32)))
                .collect(),
        ),
    ),
    (
        "tokenizer.ggml.token_type".to_string(),
        gguf_file::Value::Array(
            [2, 1, 1, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
                .iter()
                .map(|&t| gguf_file::Value::I32(t))
                .collect(),
        ),
    ),
    (
        "tokenizer.chat_template".to_string(),
        gguf_file::Value::String(
            "{% for message in messages %}hello {{ message.content }} \
             {% endfor %}{% if add_generation_prompt %}world{% endif %}"
                .to_string(),
        ),
    ),
    ]
}

/// Write a tiny `deepseek2` GGUF with the KV up-projection in the legacy
/// combined `attn_kv_b` form (both Joshua and llama.cpp take the unabsorbed
/// attention path). DeepSeek-V3 / Kimi-K2 style (sigmoid gating + selection
/// bias). See [`write_deepseek2_gguf`].
pub fn write_tiny_deepseek2_gguf(path: &Path) {
    write_deepseek2_gguf(path, false, false);
}

/// Write a tiny `deepseek2` GGUF in the modern MLA-split form (`attn_k_b` /
/// `attn_v_b`, `key_length_mla` / `value_length_mla` set) that recent
/// Kimi-K2 conversions ship. Joshua reconstructs the combined projection from
/// the split tensors; llama.cpp uses its absorbed MLA path — the two are
/// algebraically identical, so their logits must still agree.
pub fn write_tiny_deepseek2_mla_gguf(path: &Path) {
    write_deepseek2_gguf(path, true, false);
}

/// Write a tiny DeepSeek-V2-style `deepseek2` GGUF: softmax gating with no
/// selection bias and `group_limited_greedy` routing (group score = the best
/// single expert), exercising the V2 branch of the group router.
pub fn write_tiny_deepseek2_v2_gguf(path: &Path) {
    write_deepseek2_gguf(path, false, true);
}

/// Write a tiny but structurally valid `deepseek2` GGUF exercising the full
/// DeepSeek-V3 / Kimi-K2 feature set: MLA attention with Q-LoRA, a leading
/// dense layer plus a fine-grained MoE layer, sigmoid gating with a selection
/// bias, group-limited routing, and a shared expert.  `split_mla` chooses
/// between the pre-split (`attn_k_b`/`attn_v_b`) and legacy combined
/// (`attn_kv_b`) KV up-projection encodings.  `softmax_v2` selects DeepSeek-V2
/// style routing (softmax gating, no `exp_probs_b` selection bias) instead of
/// the DeepSeek-V3 / Kimi-K2 default (sigmoid gating with a bias).
pub fn write_deepseek2_gguf(path: &Path, split_mla: bool, softmax_v2: bool) {
    write_deepseek_family_gguf(path, false, split_mla, softmax_v2, false);
}

/// Write a tiny `glm-dsa` (GLM-5.x) GGUF: the split-MLA `deepseek2` stack
/// with DeepSeek Sparse Attention over four layers — full indexers on layers
/// 0 and 2, each shared by the layer after it (IndexShare) — with a top-k of
/// 3 so a six-token prompt is sparse from its fourth query, plus a trailing
/// NextN block the trunk must skip.
pub fn write_tiny_glm_dsa_gguf(path: &Path) {
    write_deepseek_family_gguf(path, false, true, false, true);
}

/// Write a tiny `deepseek` (DeepSeek-MoE) GGUF: GQA attention (2 query heads
/// over 1 KV head) with full-width RoPE, a leading dense layer, then a
/// softmax-routed MoE layer with a shared expert and no weight
/// normalisation — the same MoE stack as [`write_deepseek2_gguf`], minus MLA.
pub fn write_tiny_deepseek_gguf(path: &Path) {
    write_deepseek_family_gguf(path, true, false, true, false);
}

/// Shared body of the `deepseek` (`gqa`), `deepseek2` and `glm-dsa` (`dsa`)
/// fixture writers.
fn write_deepseek_family_gguf(path: &Path, gqa: bool, split_mla: bool, softmax_v2: bool, dsa: bool) {
    const VOCAB: usize = 16;
    const EMB: usize = 8;
    const H: usize = 2; // heads
    const R: usize = 4; // qk_rope_head_dim
    const NP: usize = 4; // qk_nope_head_dim
    const KH: usize = R + NP; // per-head key dim (8)
    const VH: usize = 4; // v_head_dim
    const LQ: usize = 6; // q_lora_rank
    const LKV: usize = 6; // kv_lora_rank
    const NFF: usize = 16; // dense ffn
    const NE: usize = 4; // experts
    const NFE: usize = 8; // expert ffn
    const KV: usize = 1; // GQA kv heads (`deepseek` only)
    const IH: usize = 2; // indexer heads (`glm-dsa`)
    const ID: usize = 6; // indexer head dim
    let n_layer = if dsa { 4 } else { 2 };
    let nextn = usize::from(dsa);
    let full = |i: usize| i.is_multiple_of(2); // glm-dsa layers running their own indexer

    let arch = if gqa {
        "deepseek"
    } else if dsa {
        "glm-dsa"
    } else {
        "deepseek2"
    };
    let u32v = |v: u32| gguf_file::Value::U32(v);
    let f32v = |v: f32| gguf_file::Value::F32(v);
    let key = |s: &str| format!("{arch}.{s}");
    let mut metadata: Vec<(String, gguf_file::Value)> = vec![
        (
            "general.architecture".to_string(),
            gguf_file::Value::String(arch.to_string()),
        ),
        (key("attention.head_count"), u32v(H as u32)),
        (key("block_count"), u32v((n_layer + nextn) as u32)),
        (key("embedding_length"), u32v(EMB as u32)),
        (key("context_length"), u32v(512)),
        (key("attention.layer_norm_rms_epsilon"), f32v(1e-5)),
        (key("attention.key_length"), u32v(KH as u32)),
        (key("rope.freq_base"), f32v(10_000.0)),
        (key("feed_forward_length"), u32v(NFF as u32)),
        (key("leading_dense_block_count"), u32v(1)),
        (key("expert_count"), u32v(NE as u32)),
        (key("expert_used_count"), u32v(2)),
        (key("expert_feed_forward_length"), u32v(NFE as u32)),
        (key("expert_shared_count"), u32v(1)),
    ];
    if gqa {
        // DeepSeek-MoE: plain GQA, RoPE over the whole head, softmax routing
        // without normalisation (llama.cpp defaults for `deepseek`).
        metadata.extend([
            (key("attention.head_count_kv"), u32v(KV as u32)),
            (key("attention.value_length"), u32v(KH as u32)),
            (key("rope.dimension_count"), u32v(KH as u32)),
            (key("expert_weights_scale"), f32v(1.0)),
        ]);
    } else {
        metadata.extend([
            (key("attention.head_count_kv"), u32v(H as u32)),
            (key("attention.value_length"), u32v(VH as u32)),
            (key("rope.dimension_count"), u32v(R as u32)),
            (key("attention.q_lora_rank"), u32v(LQ as u32)),
            (key("attention.kv_lora_rank"), u32v(LKV as u32)),
            (key("expert_weights_scale"), f32v(2.5)),
            (key("expert_weights_norm"), gguf_file::Value::Bool(true)),
            // 1 = softmax (DeepSeek-V2), 2 = sigmoid (DeepSeek-V3 / Kimi-K2).
            (
                key("expert_gating_func"),
                u32v(if softmax_v2 { 1 } else { 2 }),
            ),
            (key("expert_group_count"), u32v(2)),
            (key("expert_group_used_count"), u32v(1)),
        ]);
    }
    if dsa {
        metadata.extend([
            (key("nextn_predict_layers"), u32v(nextn as u32)),
            (key("attention.indexer.head_count"), u32v(IH as u32)),
            (key("attention.indexer.key_length"), u32v(ID as u32)),
            (key("attention.indexer.top_k"), u32v(3)),
            (
                key("attention.indexer.types"),
                gguf_file::Value::Array((0..n_layer).map(|i| gguf_file::Value::Bool(full(i))).collect()),
            ),
        ]);
    }
    metadata.extend(tiny_tokenizer_metadata());
    if split_mla {
        // Advertise the pre-split MLA head dims so llama.cpp reads attn_k_b /
        // attn_v_b and takes its absorbed MLA path.
        metadata.push((key("attention.key_length_mla"), u32v(KH as u32)));
        metadata.push((key("attention.value_length_mla"), u32v(VH as u32)));
    }

    let ones = |n: usize| vec![1.0f32; n];
    let mut tensors: Vec<(String, QTensor)> = vec![
        (
            "token_embd.weight".to_string(),
            qtensor(weights(VOCAB * EMB, 1), &[VOCAB, EMB]),
        ),
        ("output_norm.weight".to_string(), qtensor(ones(EMB), &[EMB])),
    ];

    let mut seed = 10u32;
    let mut next = |n: usize| {
        seed = seed.wrapping_add(7).wrapping_mul(2_654_435_761) | 1;
        weights(n, seed)
    };
    for i in 0..n_layer + nextn {
        let p = format!("blk.{i}");
        if i >= n_layer {
            // The NextN block: only its own inputs; never loaded.
            tensors.push((format!("{p}.nextn.eh_proj.weight"), qtensor(next(EMB * 2 * EMB), &[EMB, 2 * EMB])));
            tensors.push((format!("{p}.nextn.enorm.weight"), qtensor(ones(EMB), &[EMB])));
            continue;
        }
        if dsa && full(i) {
            // Scaled up so the indexer's choice visibly moves the logits.
            let big = |w: Vec<f32>| w.into_iter().map(|x| x * 10.0).collect::<Vec<f32>>();
            tensors.push((format!("{p}.indexer.attn_q_b.weight"), qtensor(big(next(IH * ID * LQ)), &[IH * ID, LQ])));
            tensors.push((format!("{p}.indexer.attn_k.weight"), qtensor(big(next(ID * EMB)), &[ID, EMB])));
            tensors.push((
                format!("{p}.indexer.k_norm.weight"),
                qtensor(next(ID).iter().map(|x| 1.0 + 3.0 * x).collect(), &[ID]),
            ));
            tensors.push((format!("{p}.indexer.k_norm.bias"), qtensor(next(ID), &[ID])));
            tensors.push((format!("{p}.indexer.proj.weight"), qtensor(big(next(IH * EMB)), &[IH, EMB])));
        }
        tensors.push((format!("{p}.attn_norm.weight"), qtensor(ones(EMB), &[EMB])));
        tensors.push((format!("{p}.ffn_norm.weight"), qtensor(ones(EMB), &[EMB])));
        if gqa {
            tensors.push((format!("{p}.attn_q.weight"), qtensor(next(H * KH * EMB), &[H * KH, EMB])));
            tensors.push((format!("{p}.attn_k.weight"), qtensor(next(KV * KH * EMB), &[KV * KH, EMB])));
            tensors.push((format!("{p}.attn_v.weight"), qtensor(next(KV * KH * EMB), &[KV * KH, EMB])));
            tensors.push((
                format!("{p}.attn_output.weight"),
                qtensor(next(EMB * H * KH), &[EMB, H * KH]),
            ));
        } else {
            // MLA attention (Q-LoRA + combined KV-B).
            tensors.push((
                format!("{p}.attn_q_a.weight"),
                qtensor(next(LQ * EMB), &[LQ, EMB]),
            ));
            tensors.push((
                format!("{p}.attn_q_a_norm.weight"),
                qtensor(ones(LQ), &[LQ]),
            ));
            tensors.push((
                format!("{p}.attn_q_b.weight"),
                qtensor(next(H * KH * LQ), &[H * KH, LQ]),
            ));
            tensors.push((
                format!("{p}.attn_kv_a_mqa.weight"),
                qtensor(next((LKV + R) * EMB), &[LKV + R, EMB]),
            ));
            tensors.push((
                format!("{p}.attn_kv_a_norm.weight"),
                qtensor(ones(LKV), &[LKV]),
            ));
            // Draw the KV up-projection from a single source (per head: A = [NP,LKV]
            // mapping the latent to k_nope, B = [VH,LKV] mapping it to v) regardless
            // of encoding, so the legacy and split forms are the *same* model — the
            // RNG stream stays identical either way — and can be compared directly.
            let a = next(H * NP * LKV); // head-major [H][NP][LKV]
            let bmat = next(H * VH * LKV); // head-major [H][VH][LKV]
            if split_mla {
                // attn_k_b: ggml {NP, LKV, H} → candle [H, LKV, NP], element[h][l][np] = A[h][np][l].
                let mut kb = vec![0f32; H * LKV * NP];
                for h in 0..H {
                    for l in 0..LKV {
                        for np in 0..NP {
                            kb[h * LKV * NP + l * NP + np] = a[h * NP * LKV + np * LKV + l];
                        }
                    }
                }
                tensors.push((format!("{p}.attn_k_b.weight"), qtensor(kb, &[H, LKV, NP])));
                // attn_v_b: ggml {LKV, VH, H} → candle [H, VH, LKV] = B directly.
                tensors.push((
                    format!("{p}.attn_v_b.weight"),
                    qtensor(bmat.clone(), &[H, VH, LKV]),
                ));
            } else {
                // Combined kv_b: per head, rows [A (NP×LKV); B (VH×LKV)].
                let mut kv = vec![0f32; H * (NP + VH) * LKV];
                for h in 0..H {
                    let base = h * (NP + VH) * LKV;
                    for r in 0..NP {
                        for l in 0..LKV {
                            kv[base + r * LKV + l] = a[h * NP * LKV + r * LKV + l];
                        }
                    }
                    for r in 0..VH {
                        for l in 0..LKV {
                            kv[base + (NP + r) * LKV + l] = bmat[h * VH * LKV + r * LKV + l];
                        }
                    }
                }
                tensors.push((
                    format!("{p}.attn_kv_b.weight"),
                    qtensor(kv, &[H * (NP + VH), LKV]),
                ));
            }
            tensors.push((
                format!("{p}.attn_output.weight"),
                qtensor(next(EMB * H * VH), &[EMB, H * VH]),
            ));
        }

        if i == 0 {
            // Dense SwiGLU layer.
            tensors.push((
                format!("{p}.ffn_gate.weight"),
                qtensor(next(NFF * EMB), &[NFF, EMB]),
            ));
            tensors.push((
                format!("{p}.ffn_up.weight"),
                qtensor(next(NFF * EMB), &[NFF, EMB]),
            ));
            tensors.push((
                format!("{p}.ffn_down.weight"),
                qtensor(next(EMB * NFF), &[EMB, NFF]),
            ));
        } else {
            // MoE layer: router (+ bias for V3/Kimi), routed experts, shared expert.
            tensors.push((
                format!("{p}.ffn_gate_inp.weight"),
                qtensor(next(NE * EMB), &[NE, EMB]),
            ));
            if !softmax_v2 && !gqa {
                tensors.push((format!("{p}.exp_probs_b.bias"), qtensor(next(NE), &[NE])));
            }
            tensors.push((
                format!("{p}.ffn_gate_exps.weight"),
                qtensor(next(NE * NFE * EMB), &[NE, NFE, EMB]),
            ));
            tensors.push((
                format!("{p}.ffn_up_exps.weight"),
                qtensor(next(NE * NFE * EMB), &[NE, NFE, EMB]),
            ));
            tensors.push((
                format!("{p}.ffn_down_exps.weight"),
                qtensor(next(NE * EMB * NFE), &[NE, EMB, NFE]),
            ));
            tensors.push((
                format!("{p}.ffn_gate_shexp.weight"),
                qtensor(next(NFE * EMB), &[NFE, EMB]),
            ));
            tensors.push((
                format!("{p}.ffn_up_shexp.weight"),
                qtensor(next(NFE * EMB), &[NFE, EMB]),
            ));
            tensors.push((
                format!("{p}.ffn_down_shexp.weight"),
                qtensor(next(EMB * NFE), &[EMB, NFE]),
            ));
        }
    }

    let metadata_refs: Vec<(&str, &gguf_file::Value)> =
        metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let tensor_refs: Vec<(&str, &QTensor)> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let mut file = File::create(path).unwrap();
    gguf_file::write(&mut file, &metadata_refs, &tensor_refs).unwrap();
}

/// Write a tiny GLM-5.3-Flash GGUF under either architecture name llama.cpp's
/// open pull requests use: `glm5-next` (with `indexer.types`: the second
/// sparse layer shares the first's selection across a KDA layer) or
/// `glm5next` (no types: every sparse layer runs its own indexer).  Four
/// layers — KDA, sparse NoPE MLA, KDA, sparse NoPE MLA — over four
/// hyper-connection streams, a k-pool indexer (pools of 2, top-k 2: one
/// pool plus the query's tail), a leading dense layer then sigmoid,
/// group-limited MoE with SwiGLU clamps tight enough to bite, and a trailing
/// NextN block the trunk must skip.
pub fn write_tiny_glm5next_gguf(path: &Path, arch: &str) {
    const VOCAB: usize = 16;
    const EMB: usize = 8;
    const H: usize = 2; // heads (KDA and MLA)
    const KD: usize = 4; // KDA head dim
    const INNER: usize = H * KD;
    const CONV: usize = 3;
    const LQ: usize = 6; // q_lora_rank
    const LKV: usize = 6; // kv_lora_rank
    const NP: usize = 4; // qk_nope (NoPE: the whole key)
    const VH: usize = 4;
    const IH: usize = 2; // indexer heads
    const ID: usize = 4; // indexer head dim
    const KPOOL: usize = 2;
    const HC: usize = 4;
    const NFF: usize = 16;
    const NE: usize = 4;
    const NFE: usize = 8;
    let n_layer = 4;
    let recurrent = |i: usize| i.is_multiple_of(2);
    let with_types = arch == "glm5-next";
    let full = |i: usize| !with_types || i != 3;

    let u32v = |v: u32| gguf_file::Value::U32(v);
    let f32v = |v: f32| gguf_file::Value::F32(v);
    let key = |s: &str| format!("{arch}.{s}");
    let arr = |v: Vec<gguf_file::Value>| gguf_file::Value::Array(v);
    let mut metadata: Vec<(String, gguf_file::Value)> = vec![
        ("general.architecture".to_string(), gguf_file::Value::String(arch.to_string())),
        (key("attention.head_count"), u32v(H as u32)),
        (
            key("attention.head_count_kv"),
            arr((0..=n_layer).map(|i| u32v(u32::from(i == n_layer || !recurrent(i)))).collect()),
        ),
        (key("block_count"), u32v(n_layer as u32 + 1)),
        (key("nextn_predict_layers"), u32v(1)),
        (key("embedding_length"), u32v(EMB as u32)),
        (key("context_length"), u32v(512)),
        (key("attention.layer_norm_rms_epsilon"), f32v(1e-5)),
        (key("attention.layer_norm_epsilon"), f32v(1e-6)),
        (key("attention.q_lora_rank"), u32v(LQ as u32)),
        (key("attention.kv_lora_rank"), u32v(LKV as u32)),
        (key("attention.key_length_mla"), u32v(NP as u32)),
        (key("attention.value_length_mla"), u32v(VH as u32)),
        (key("rope.dimension_count"), u32v(0)),
        (key("kda.head_dim"), u32v(KD as u32)),
        (key("kda.gate_lower_bound"), f32v(-5.0)),
        (key("ssm.conv_kernel"), u32v(CONV as u32)),
        (key("attention.indexer.head_count"), u32v(IH as u32)),
        (key("attention.indexer.key_length"), u32v(ID as u32)),
        (key("attention.indexer.top_k"), u32v(2)),
        (key("attention.indexer.kpool"), u32v(KPOOL as u32)),
        (key("hyper_connection.count"), u32v(HC as u32)),
        (key("hyper_connection.sinkhorn_iterations"), u32v(3)),
        (key("hyper_connection.epsilon"), f32v(1e-6)),
        (key("feed_forward_length"), u32v(NFF as u32)),
        (key("leading_dense_block_count"), u32v(1)),
        (key("expert_count"), u32v(NE as u32)),
        (key("expert_used_count"), u32v(2)),
        (key("expert_feed_forward_length"), u32v(NFE as u32)),
        (key("expert_shared_count"), u32v(1)),
        (key("expert_gating_func"), u32v(2)),
        (key("expert_weights_scale"), f32v(2.5)),
        (key("expert_weights_norm"), gguf_file::Value::Bool(true)),
        (key("expert_group_count"), u32v(2)),
        (key("expert_group_used_count"), u32v(1)),
        (key("swiglu_clamp_exp"), arr((0..=n_layer).map(|_| f32v(0.1)).collect())),
        (key("swiglu_clamp_shexp"), arr((0..=n_layer).map(|_| f32v(0.15)).collect())),
    ];
    if with_types {
        metadata.push((key("attention.indexer.kpool_select_tail"), gguf_file::Value::Bool(true)));
        metadata.push((
            key("attention.indexer.types"),
            arr((0..n_layer).map(|i| gguf_file::Value::Bool(full(i))).collect()),
        ));
    }
    metadata.extend(tiny_tokenizer_metadata());

    let mut seed = 20u32;
    let mut next = |n: usize| {
        seed = seed.wrapping_add(7).wrapping_mul(2_654_435_761) | 1;
        weights(n, seed)
    };
    let gamma = |w: Vec<f32>| w.into_iter().map(|x| 1.0 + 3.0 * x).collect::<Vec<f32>>();
    let big = |w: Vec<f32>| w.into_iter().map(|x| x * 10.0).collect::<Vec<f32>>();
    let mut tensors: Vec<(String, QTensor)> = vec![
        ("token_embd.weight".to_string(), qtensor(weights(VOCAB * EMB, 1), &[VOCAB, EMB])),
        ("output_norm.weight".to_string(), qtensor(gamma(next(EMB)), &[EMB])),
        ("output.weight".to_string(), qtensor(next(VOCAB * EMB), &[VOCAB, EMB])),
    ];
    for i in 0..=n_layer {
        let p = format!("blk.{i}");
        let mut push = |name: &str, data: Vec<f32>, shape: &[usize]| {
            tensors.push((format!("{p}.{name}"), qtensor(data, shape)));
        };
        if i == n_layer {
            push("nextn.eh_proj.weight", next(EMB * 2 * EMB), &[EMB, 2 * EMB]);
            continue;
        }
        push("attn_norm.weight", gamma(next(EMB)), &[EMB]);
        push("ffn_norm.weight", gamma(next(EMB)), &[EMB]);
        let mix = (2 + HC) * HC;
        for m in ["hc_attn", "hc_ffn"] {
            push(&format!("{m}_fn.weight"), big(next(mix * HC * EMB)), &[mix, HC * EMB]);
            push(&format!("{m}_base.weight"), big(next(mix)), &[mix]);
            push(&format!("{m}_scale.weight"), gamma(next(3)), &[3]);
        }
        if recurrent(i) {
            for c in ["q", "k", "v"] {
                push(&format!("attn_{c}.weight"), big(next(INNER * EMB)), &[INNER, EMB]);
                push(&format!("ssm_conv1d_{c}.weight"), big(next(INNER * CONV)), &[1, INNER, 1, CONV]);
            }
            push("ssm_f_a.weight", big(next(KD * EMB)), &[KD, EMB]);
            push("ssm_f_b.weight", big(next(INNER * KD)), &[INNER, KD]);
            push("ssm_dt.bias", next(INNER), &[INNER]);
            // −exp(A_log), as the converters store it.
            push("ssm_a", next(H).iter().map(|x| -(1.0 + 10.0 * x.abs())).collect(), &[H]);
            push("ssm_beta.weight", big(next(H * EMB)), &[H, EMB]);
            push("ssm_g_a.weight", big(next(KD * EMB)), &[KD, EMB]);
            push("ssm_g_b.weight", big(next(INNER * KD)), &[INNER, KD]);
            push("ssm_norm.weight", gamma(next(KD)), &[KD]);
            push("attn_output.weight", next(EMB * INNER), &[EMB, INNER]);
        } else {
            push("attn_q_a.weight", next(LQ * EMB), &[LQ, EMB]);
            push("attn_q_a_norm.weight", gamma(next(LQ)), &[LQ]);
            push("attn_q_b.weight", big(next(H * NP * LQ)), &[H * NP, LQ]);
            push("attn_kv_a_mqa.weight", next(LKV * EMB), &[LKV, EMB]);
            push("attn_kv_a_norm.weight", gamma(next(LKV)), &[LKV]);
            push("attn_k_b.weight", next(H * LKV * NP), &[H, LKV, NP]);
            push("attn_v_b.weight", next(H * VH * LKV), &[H, VH, LKV]);
            push("attn_output.weight", next(EMB * H * VH), &[EMB, H * VH]);
            if full(i) {
                push("indexer.attn_q_b.weight", big(next(IH * ID * LQ)), &[IH * ID, LQ]);
                push("indexer.attn_k.weight", big(next(ID * EMB)), &[ID, EMB]);
                push("indexer.k_norm.weight", gamma(next(ID)), &[ID]);
                push("indexer.k_norm.bias", next(ID), &[ID]);
                push("indexer.proj.weight", big(next(IH * EMB)), &[IH, EMB]);
                push("indexer_compressor_gate.weight", big(next(ID * EMB)), &[ID, EMB]);
                push("indexer_compressor_ape.weight", big(next(KPOOL * ID)), &[KPOOL, ID]);
            }
        }
        if i == 0 {
            push("ffn_gate.weight", next(NFF * EMB), &[NFF, EMB]);
            push("ffn_up.weight", next(NFF * EMB), &[NFF, EMB]);
            push("ffn_down.weight", next(EMB * NFF), &[EMB, NFF]);
        } else {
            push("ffn_gate_inp.weight", next(NE * EMB), &[NE, EMB]);
            push("exp_probs_b.bias", next(NE), &[NE]);
            push("ffn_gate_exps.weight", big(next(NE * NFE * EMB)), &[NE, NFE, EMB]);
            push("ffn_up_exps.weight", big(next(NE * NFE * EMB)), &[NE, NFE, EMB]);
            push("ffn_down_exps.weight", next(NE * EMB * NFE), &[NE, EMB, NFE]);
            push("ffn_gate_shexp.weight", big(next(NFE * EMB)), &[NFE, EMB]);
            push("ffn_up_shexp.weight", big(next(NFE * EMB)), &[NFE, EMB]);
            push("ffn_down_shexp.weight", next(EMB * NFE), &[EMB, NFE]);
        }
    }

    let metadata_refs: Vec<(&str, &gguf_file::Value)> = metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let tensor_refs: Vec<(&str, &QTensor)> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let mut file = File::create(path).unwrap();
    gguf_file::write(&mut file, &metadata_refs, &tensor_refs).unwrap();
}

/// Write a tiny `kimi-linear` or `kimi-k3` GGUF.  Five layers: KDA at 0, 1
/// and 3, NoPE MLA (with an unrotated two-wide rope slice) at 2 and 4; a
/// leading dense FFN, then sigmoid-routed MoE with a selection bias and a
/// shared expert.
///
/// * `kimi-linear` — low-rank `g_a`/`g_b` output gates, the softplus decay
///   gate, `ssm_a` padded to 4-D, a fused `attn_qkv` on layer 3, a plain Q
///   projection, a combined `attn_kv_b` on layer 2 and split `attn_k_b` /
///   `attn_v_b` on layer 4, SwiGLU, and no `expert_weights_norm` key (the
///   architecture always renormalises).
/// * `kimi-k3` — the lower-bounded sigmoid decay gate, full-rank `ssm_g`,
///   3-D conv kernels, a LoRA Q projection, MLA output gates, `situ`
///   activations, a latent MoE (32 wide, `ffn_routed_norm` on the even
///   layers only) and attention residuals checkpointed every two layers.
///   With `mxfp4` the routed experts are MXFP4 blocks; without, their exact
///   f32 decode — the two files describe the same model.
pub fn write_tiny_kimi_gguf(path: &Path, arch: &str, mxfp4: bool) {
    const VOCAB: usize = 16;
    const EMB: usize = 8;
    const H: usize = 2;
    const KD: usize = 4; // KDA head dim
    const INNER: usize = H * KD;
    const CONV: usize = 3;
    const LQ: usize = 6; // q_lora_rank (K3)
    const LKV: usize = 6; // kv_lora_rank
    const NP: usize = 4; // qk_nope
    const R: usize = 2; // the (unrotated) qk_rope slice
    const VH: usize = 4;
    const NFF: usize = 16;
    const NE: usize = 4;
    let k3 = arch == "kimi-k3";
    assert!(k3 || !mxfp4, "only the K3 fixture has MXFP4 experts");
    // MXFP4 blocks are 32 wide, so K3's expert dims are.
    let (nfe, lat) = if k3 { (32, 32) } else { (8, EMB) };
    let n_layer = 5;
    let recurrent = |i: usize| i != 2 && i != 4;

    let u32v = gguf_file::Value::U32;
    let f32v = gguf_file::Value::F32;
    let key = |s: &str| format!("{arch}.{s}");
    let mut metadata: Vec<(String, gguf_file::Value)> = vec![
        ("general.architecture".to_string(), gguf_file::Value::String(arch.to_string())),
        (key("attention.head_count"), u32v(H as u32)),
        (
            key("attention.head_count_kv"),
            gguf_file::Value::Array((0..n_layer).map(|i| u32v(if recurrent(i) { 0 } else { H as u32 })).collect()),
        ),
        (key("block_count"), u32v(n_layer as u32)),
        (key("embedding_length"), u32v(EMB as u32)),
        (key("context_length"), u32v(512)),
        (key("attention.layer_norm_rms_epsilon"), f32v(1e-5)),
        (key("attention.kv_lora_rank"), u32v(LKV as u32)),
        (key("attention.key_length_mla"), u32v((NP + R) as u32)),
        (key("attention.value_length_mla"), u32v(VH as u32)),
        (key("rope.dimension_count"), u32v(R as u32)),
        (key("kda.head_dim"), u32v(KD as u32)),
        (key("ssm.conv_kernel"), u32v(CONV as u32)),
        (key("feed_forward_length"), u32v(NFF as u32)),
        (key("leading_dense_block_count"), u32v(1)),
        (key("expert_count"), u32v(NE as u32)),
        (key("expert_used_count"), u32v(2)),
        (key("expert_feed_forward_length"), u32v(nfe as u32)),
        (key("expert_shared_count"), u32v(1)),
        (key("expert_gating_func"), u32v(2)),
        (key("expert_weights_scale"), f32v(2.5)),
    ];
    if k3 {
        metadata.extend([
            (key("attention.q_lora_rank"), u32v(LQ as u32)),
            (key("kda.gate_lower_bound"), f32v(-5.0)),
            (key("expert_weights_norm"), gguf_file::Value::Bool(true)),
            (key("expert_latent_length"), u32v(lat as u32)),
            (key("attn_res.block_size"), u32v(2)),
            (key("activation.situ_beta"), f32v(1.5)),
            (key("activation.situ_linear_beta"), f32v(2.0)),
        ]);
    }
    metadata.extend(tiny_tokenizer_metadata());

    let mut seed = 40u32;
    let mut next = |n: usize| {
        seed = seed.wrapping_add(7).wrapping_mul(2_654_435_761) | 1;
        weights(n, seed)
    };
    let gamma = |w: Vec<f32>| w.into_iter().map(|x| 1.0 + 3.0 * x).collect::<Vec<f32>>();
    let big = |w: Vec<f32>| w.into_iter().map(|x| x * 10.0).collect::<Vec<f32>>();
    let mut tensors = vec![
        RawTensor::f32("token_embd.weight", weights(VOCAB * EMB, 1), &[VOCAB, EMB]),
        RawTensor::f32("output_norm.weight", gamma(next(EMB)), &[EMB]),
        RawTensor::f32("output.weight", next(VOCAB * EMB), &[VOCAB, EMB]),
    ];
    if k3 {
        tensors.push(RawTensor::f32("output_res_score.weight", big(next(EMB)), &[EMB]));
    }
    // A routed-expert stack `[NE, rows, cols]`: random MXFP4 blocks, or
    // their exact f32 decode.
    let mut expert_seed = 900u32;
    let mut experts = |name: String, rows: usize, cols: usize| {
        expert_seed += 1;
        if !k3 {
            return RawTensor::f32(&name, weights(NE * rows * cols, expert_seed * 31), &[NE, rows, cols]);
        }
        let blocks = mxfp4_blocks(&weights(NE * rows * cols / 32 * 17, expert_seed * 31));
        if mxfp4 {
            RawTensor::mxfp4(&name, &blocks, &[NE, rows, cols])
        } else {
            let decoded = blocks
                .iter()
                .flat_map(|b| {
                    let mut out = [0f32; 32];
                    b.dequantize(&mut out);
                    out
                })
                .collect();
            RawTensor::f32(&name, decoded, &[NE, rows, cols])
        }
    };
    for i in 0..n_layer {
        let p = format!("blk.{i}");
        let mut push = |name: &str, data: Vec<f32>, shape: &[usize]| {
            tensors.push(RawTensor::f32(&format!("{p}.{name}"), data, shape));
        };
        push("attn_norm.weight", gamma(next(EMB)), &[EMB]);
        push("ffn_norm.weight", gamma(next(EMB)), &[EMB]);
        if k3 {
            push("attn_res_score.weight", big(next(EMB)), &[EMB]);
            push("ffn_res_score.weight", big(next(EMB)), &[EMB]);
        }
        if recurrent(i) {
            if !k3 && i == 3 {
                push("attn_qkv.weight", big(next(3 * INNER * EMB)), &[3 * INNER, EMB]);
            } else {
                for c in ["q", "k", "v"] {
                    push(&format!("attn_{c}.weight"), big(next(INNER * EMB)), &[INNER, EMB]);
                }
            }
            let conv: &[usize] = if k3 { &[INNER, 1, CONV] } else { &[1, INNER, 1, CONV] };
            for c in ["q", "k", "v"] {
                push(&format!("ssm_conv1d_{c}.weight"), big(next(INNER * CONV)), conv);
            }
            push("ssm_f_a.weight", big(next(KD * EMB)), &[KD, EMB]);
            push("ssm_f_b.weight", big(next(INNER * KD)), &[INNER, KD]);
            push("ssm_dt.bias", next(INNER), &[INNER]);
            // −exp(A_log), as the converters store it.
            let a: Vec<f32> = next(H).iter().map(|x| -(0.5 + 5.0 * x.abs())).collect();
            push("ssm_a", a, if k3 { &[H] } else { &[1, 1, H, 1] });
            push("ssm_beta.weight", big(next(H * EMB)), &[H, EMB]);
            if k3 {
                push("ssm_g.weight", big(next(INNER * EMB)), &[INNER, EMB]);
            } else {
                push("ssm_g_a.weight", big(next(KD * EMB)), &[KD, EMB]);
                push("ssm_g_b.weight", big(next(INNER * KD)), &[INNER, KD]);
            }
            push("ssm_norm.weight", gamma(next(KD)), &[KD]);
            push("attn_output.weight", next(EMB * INNER), &[EMB, INNER]);
        } else {
            let qd = H * (NP + R);
            if k3 {
                push("attn_q_a.weight", next(LQ * EMB), &[LQ, EMB]);
                push("attn_q_a_norm.weight", gamma(next(LQ)), &[LQ]);
                push("attn_q_b.weight", big(next(qd * LQ)), &[qd, LQ]);
                push("attn_gate.weight", big(next(H * VH * EMB)), &[H * VH, EMB]);
            } else {
                push("attn_q.weight", big(next(qd * EMB)), &[qd, EMB]);
            }
            push("attn_kv_a_mqa.weight", big(next((LKV + R) * EMB)), &[LKV + R, EMB]);
            push("attn_kv_a_norm.weight", gamma(next(LKV)), &[LKV]);
            if !k3 && i == 2 {
                push("attn_kv_b.weight", big(next(H * (NP + VH) * LKV)), &[H * (NP + VH), LKV]);
            } else {
                push("attn_k_b.weight", big(next(H * LKV * NP)), &[H, LKV, NP]);
                push("attn_v_b.weight", next(H * VH * LKV), &[H, VH, LKV]);
            }
            push("attn_output.weight", next(EMB * H * VH), &[EMB, H * VH]);
        }
        if i == 0 {
            push("ffn_gate.weight", big(next(NFF * EMB)), &[NFF, EMB]);
            push("ffn_up.weight", big(next(NFF * EMB)), &[NFF, EMB]);
            push("ffn_down.weight", next(EMB * NFF), &[EMB, NFF]);
            continue;
        }
        push("ffn_gate_inp.weight", big(next(NE * EMB)), &[NE, EMB]);
        push("exp_probs_b.bias", next(NE), &[NE]);
        push("ffn_gate_shexp.weight", big(next(nfe * EMB)), &[nfe, EMB]);
        push("ffn_up_shexp.weight", big(next(nfe * EMB)), &[nfe, EMB]);
        push("ffn_down_shexp.weight", next(EMB * nfe), &[EMB, nfe]);
        if k3 {
            push("ffn_routed_down.weight", big(next(lat * EMB)), &[lat, EMB]);
            push("ffn_routed_up.weight", next(EMB * lat), &[EMB, lat]);
            if i % 2 == 0 {
                push("ffn_routed_norm.weight", gamma(next(lat)), &[lat]);
            }
        }
        tensors.push(experts(format!("{p}.ffn_gate_exps.weight"), nfe, lat));
        tensors.push(experts(format!("{p}.ffn_up_exps.weight"), nfe, lat));
        tensors.push(experts(format!("{p}.ffn_down_exps.weight"), lat, nfe));
    }
    write_raw_gguf(path, &metadata, &tensors);
}

/// Write a tiny but structurally valid `qwen3moe` GGUF exercising the full
/// Qwen3-MoE feature set: GQA attention with per-head Q/K norms and a
/// half-split RoPE over a head_dim decoupled from the embedding width, plus a
/// fine-grained MoE (softmax router, `norm_topk_prob`, no shared experts).
pub fn write_tiny_qwen3moe_gguf(path: &Path) {
    write_tiny_qwen_gguf(path, "qwen3moe");
}

/// Write a tiny but structurally valid GGUF for any Qwen-family
/// architecture the native Qwen loader serves, with each architecture's
/// distinguishing features:
///
/// * `qwen` — fused `attn_qkv` + bias (MHA), dense FFN.
/// * `qwen2moe` — Q/K/V biases, MoE without top-k normalisation, a shared
///   expert gated by `ffn_gate_inp_shexp`.
/// * `qwen2vl` / `qwen3vl` / `qwen3vlmoe` — multi-section RoPE (sections
///   chosen so the text mask actually freezes a frequency),
///   Q/K norm for the Qwen3 generation.
/// * `qwen3moe` — byte-identical to the historical `qwen3moe` fixture.
/// * `qwen3next` / `qwen35` / `qwen35moe` — a Gated DeltaNet layer followed
///   by a gated-attention layer with partial RoPE and `post_attention_norm`;
///   `qwen3next` uses the fused `ssm_ba`, Qwen3.5 split `ssm_beta` /
///   `ssm_alpha`; four value heads share two key heads.
pub fn write_tiny_qwen_gguf(path: &Path, arch: &str) {
    write_tiny_qwen_layers::<8, 16>(path, arch, None, false, false);
}

/// [`write_tiny_qwen_gguf`] for `qwen4exp` with llama.cpp #31028/#33853 merged
/// weights (`hc_*_down_inject`, `attn_qkv_gate`, `ssm_beta_alpha`, and
/// optionally fused full-attention `attn_qkv`).  The weights are the exact
/// concatenations of the unmerged fixture, so logits match
/// `qwen4exp_reference_logits.txt` identically.
pub fn write_tiny_qwen4exp_merged_gguf(path: &Path, fused_full_qkv: bool) {
    write_tiny_qwen_gguf(path, "qwen4exp");
    let mut file = File::open(path).unwrap();
    let content = gguf_file::Content::read(&mut file).unwrap();
    let mut map: std::collections::BTreeMap<String, Tensor> = std::collections::BTreeMap::new();
    for name in content.tensor_infos.keys() {
        let qt = content.tensor(&mut file, name, &Device::Cpu).unwrap();
        map.insert(name.clone(), qt.dequantize(&Device::Cpu).unwrap());
    }
    let cat0 = |a: Tensor, b: Tensor| Tensor::cat(&[&a, &b], 0).unwrap();
    for i in 0..2 {
        for m in ["hc_attn", "hc_ffn"] {
            let down = map.remove(&format!("blk.{i}.{m}_down.weight")).unwrap();
            let inj = map.remove(&format!("blk.{i}.{m}_inject.weight")).unwrap();
            map.insert(format!("blk.{i}.{m}_down_inject.weight"), cat0(down, inj));
        }
    }
    let qkv = map.remove("blk.0.attn_qkv.weight").unwrap();
    let gate = map.remove("blk.0.attn_gate.weight").unwrap();
    map.insert("blk.0.attn_qkv_gate.weight".into(), cat0(qkv, gate));
    let beta = map.remove("blk.0.ssm_beta.weight").unwrap();
    let alpha = map.remove("blk.0.ssm_alpha.weight").unwrap();
    map.insert("blk.0.ssm_beta_alpha.weight".into(), cat0(beta, alpha));
    if fused_full_qkv {
        let q = map.remove("blk.1.attn_q.weight").unwrap();
        let k = map.remove("blk.1.attn_k.weight").unwrap();
        let v = map.remove("blk.1.attn_v.weight").unwrap();
        map.insert(
            "blk.1.attn_qkv.weight".into(),
            Tensor::cat(&[&q, &k, &v], 0).unwrap(),
        );
    }
    let qtensors: Vec<(String, QTensor)> = map
        .into_iter()
        .map(|(k, t)| (k, QTensor::quantize(&t, GgmlDType::F32).unwrap()))
        .collect();
    let refs: Vec<(&str, &QTensor)> = qtensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let metadata: Vec<(&str, &gguf_file::Value)> = content
        .metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v))
        .collect();
    gguf_file::write(&mut File::create(path).unwrap(), &metadata, &refs).unwrap();
}

/// Tiny dense (`expert_count = 0`) `qwen4exp` fixture with merged weights
/// (matching llama.cpp PR #33626 dense `qwen4exp` support).
pub fn write_tiny_qwen4exp_dense_gguf(path: &Path) {
    write_tiny_qwen4exp_merged_gguf(path, false);
    let mut file = File::open(path).unwrap();
    let content = gguf_file::Content::read(&mut file).unwrap();
    let mut md = content.metadata.clone();
    md.remove("qwen4exp.expert_count");
    md.remove("qwen4exp.expert_used_count");
    md.remove("qwen4exp.expert_feed_forward_length");
    md.remove("qwen4exp.expert_shared_feed_forward_length");
    md.insert(
        "qwen4exp.feed_forward_length".into(),
        gguf_file::Value::U32(16),
    );
    let mut tensors: Vec<(String, QTensor)> = Vec::new();
    for name in content.tensor_infos.keys() {
        if name.contains("_exps.") || name.contains("_shexp.") || name.contains("ffn_gate_inp.") {
            continue;
        }
        let qt = content.tensor(&mut file, name, &Device::Cpu).unwrap();
        tensors.push((name.clone(), qt));
    }
    let mut seed = 777u32;
    let mut next = |n: usize| {
        seed = seed.wrapping_add(13).wrapping_mul(2_654_435_761) | 1;
        weights(n, seed)
    };
    for i in 0..2 {
        tensors.push((format!("blk.{i}.ffn_gate.weight"), qtensor(next(16 * 8), &[16, 8])));
        tensors.push((format!("blk.{i}.ffn_up.weight"), qtensor(next(16 * 8), &[16, 8])));
        tensors.push((format!("blk.{i}.ffn_down.weight"), qtensor(next(8 * 16), &[8, 16])));
    }
    let refs: Vec<(&str, &QTensor)> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let metadata: Vec<(&str, &gguf_file::Value)> = md.iter().map(|(k, v)| (k.as_str(), v)).collect();
    gguf_file::write(&mut File::create(path).unwrap(), &metadata, &refs).unwrap();
}

/// Tiny `qwen4exp` fixture using raw-block `IQ4_NL` for `token_embd.weight`,
/// `per_layer_token_embd.weight` (plus optional `per_layer_token_embd.scale`),
/// and `ffn_{gate,up,down}_exps.weight`, exercising raw-block host embeddings,
/// PLE scaling, and `split_raw_experts` in `quantized_qwen`.
pub fn write_tiny_qwen4exp_raw_gguf(path: &Path, ple_scale: Option<f32>) {
    use joshua::iquants::BlockIq4Nl;
    use joshua::raw_block::RawBlock;
    const GGML_TYPE_IQ4_NL: u32 = BlockIq4Nl::GGML_TYPE;
    const VOCAB: usize = 16;
    const EMB: usize = 32;
    const NE: usize = 4;
    const NFE: usize = 32;
    const HC: usize = 2;
    const HC_RANK: usize = 4;
    const H: usize = 2;
    const KV: usize = 1;
    const HD: usize = 16;
    const IDX_H: usize = 2;
    const IDX_D: usize = 8;
    const NK: usize = 2;
    const NV: usize = 4;
    const SD: usize = 8;
    const D_CONV: usize = 4;
    const CONV_DIM: usize = 2 * NK * SD + NV * SD;
    const PLE_ROWS: usize = 16;
    const PLE_KERNEL: usize = 3;

    let u32v = gguf_file::Value::U32;
    let f32v = gguf_file::Value::F32;
    let i32s = |v: &[i32]| {
        gguf_file::Value::Array(v.iter().map(|&x| gguf_file::Value::I32(x)).collect())
    };
    let u64s = |v: &[u64]| {
        gguf_file::Value::Array(v.iter().map(|&x| gguf_file::Value::U64(x)).collect())
    };
    let sections = |s: [u32; 4]| {
        gguf_file::Value::Array(s.iter().map(|&x| gguf_file::Value::U32(x)).collect())
    };
    let mut metadata: Vec<(String, gguf_file::Value)> = vec![
        ("general.architecture".into(), gguf_file::Value::String("qwen4exp".into())),
        ("qwen4exp.attention.head_count".into(), u32v(H as u32)),
        ("qwen4exp.attention.head_count_kv".into(), u32v(KV as u32)),
        ("qwen4exp.block_count".into(), u32v(2)),
        ("qwen4exp.embedding_length".into(), u32v(EMB as u32)),
        ("qwen4exp.context_length".into(), u32v(128)),
        ("qwen4exp.attention.layer_norm_rms_epsilon".into(), f32v(1e-5)),
        ("qwen4exp.attention.key_length".into(), u32v(HD as u32)),
        ("qwen4exp.rope.freq_base".into(), f32v(10_000.0)),
        ("qwen4exp.rope.dimension_count".into(), u32v((HD / 2) as u32)),
        ("qwen4exp.rope.dimension_sections".into(), sections([2, 1, 1, 0])),
        ("qwen4exp.full_attention_interval".into(), u32v(2)),
        ("qwen4exp.ssm.conv_kernel".into(), u32v(D_CONV as u32)),
        ("qwen4exp.ssm.state_size".into(), u32v(SD as u32)),
        ("qwen4exp.ssm.group_count".into(), u32v(NK as u32)),
        ("qwen4exp.ssm.time_step_rank".into(), u32v(NV as u32)),
        ("qwen4exp.ssm.inner_size".into(), u32v((NV * SD) as u32)),
        ("qwen4exp.expert_count".into(), u32v(NE as u32)),
        ("qwen4exp.expert_used_count".into(), u32v(2)),
        ("qwen4exp.expert_feed_forward_length".into(), u32v(NFE as u32)),
        ("qwen4exp.expert_shared_feed_forward_length".into(), u32v(NFE as u32)),
        ("qwen4exp.hyper_connection.count".into(), u32v(HC as u32)),
        ("qwen4exp.hyper_connection.low_rank".into(), u32v(HC_RANK as u32)),
        ("qwen4exp.attention.indexer.head_count".into(), u32v(IDX_H as u32)),
        ("qwen4exp.attention.indexer.key_length".into(), u32v(IDX_D as u32)),
        ("qwen4exp.attention.indexer.top_k".into(), u32v(2)),
        ("qwen4exp.attention.compress_ratios".into(), i32s(&[0, 2])),
        ("qwen4exp.ple.layers".into(), i32s(&[0])),
        ("qwen4exp.ple.ngram_size".into(), u32v(2)),
        ("qwen4exp.ple.heads_per_ngram".into(), u32v(1)),
        ("qwen4exp.ple.conv_kernel".into(), u32v(PLE_KERNEL as u32)),
        ("qwen4exp.ple.eos_token_id".into(), u32v(3)),
        ("qwen4exp.ple.layer_multipliers".into(), u64s(&[3, 1_000_003])),
        ("qwen4exp.ple.head_offsets".into(), u64s(&[0])),
        ("qwen4exp.ple.head_vocab_sizes".into(), u64s(&[PLE_ROWS as u64])),
        ("qwen4exp.embedding_length_per_layer_input".into(), u32v(EMB as u32)),
    ];
    metadata.extend(tiny_tokenizer_metadata());

    let mut seed = 41u32;
    let mut next = |n: usize| {
        seed = seed.wrapping_add(17).wrapping_mul(2_654_435_761) | 1;
        weights(n, seed)
    };
    let gamma = |w: Vec<f32>| w.into_iter().map(|x| 1.0 + x).collect::<Vec<f32>>();
    let iq4_tensor = |name: &str, dims: &[usize], s: u32| -> RawTensor {
        let elems: usize = dims.iter().product();
        let bytes = joshua::raw_block::synthetic_bytes(GGML_TYPE_IQ4_NL, elems / 32, s)
            .expect("synthetic IQ4_NL");
        RawTensor {
            name: name.to_string(),
            dims: dims.to_vec(),
            dtype: GGML_TYPE_IQ4_NL,
            data: bytes,
        }
    };

    let wide = HC * EMB;
    let mut tensors: Vec<RawTensor> = vec![
        iq4_tensor("token_embd.weight", &[VOCAB, EMB], 101),
        iq4_tensor("per_layer_token_embd.weight", &[PLE_ROWS, EMB], 102),
        RawTensor::f32("output.weight", next(VOCAB * EMB), &[VOCAB, EMB]),
        RawTensor::f32("output_hc_norm.weight", gamma(next(wide)), &[HC, EMB]),
        RawTensor::f32("output_hc_down.weight", next(HC_RANK * wide), &[HC_RANK, wide]),
        RawTensor::f32("output_hc_up.weight", next(wide * HC_RANK), &[wide, HC_RANK]),
    ];
    if let Some(scale) = ple_scale {
        tensors.push(RawTensor::f32("per_layer_token_embd.scale", vec![scale], &[1]));
    }
    let q_dim = H * HD * 2;
    for i in 0..2 {
        let p = format!("blk.{i}");
        for m in ["hc_attn", "hc_ffn"] {
            tensors.push(RawTensor::f32(&format!("{p}.{m}_norm.weight"), gamma(next(wide)), &[HC, EMB]));
            tensors.push(RawTensor::f32(&format!("{p}.{m}_down_inject.weight"), next((HC_RANK + HC) * wide), &[HC_RANK + HC, wide]));
            tensors.push(RawTensor::f32(&format!("{p}.{m}_up.weight"), next(wide * HC_RANK), &[wide, HC_RANK]));
        }
        if i == 0 {
            tensors.push(RawTensor::f32(&format!("{p}.ple_key.weight"), next(wide * EMB), &[wide, EMB]));
            tensors.push(RawTensor::f32(&format!("{p}.ple_value.weight"), next(EMB * EMB), &[EMB, EMB]));
            for n in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
                tensors.push(RawTensor::f32(&format!("{p}.{n}.weight"), gamma(next(wide)), &[HC, EMB]));
            }
            tensors.push(RawTensor::f32(&format!("{p}.ple_conv1d.weight"), next(wide * PLE_KERNEL), &[wide, PLE_KERNEL]));
            tensors.push(RawTensor::f32(&format!("{p}.attn_qkv_gate.weight"), next((CONV_DIM + NV * SD) * EMB), &[CONV_DIM + NV * SD, EMB]));
            tensors.push(RawTensor::f32(&format!("{p}.ssm_conv1d.weight"), next(CONV_DIM * D_CONV), &[CONV_DIM, D_CONV]));
            tensors.push(RawTensor::f32(&format!("{p}.ssm_dt.bias"), next(NV), &[NV]));
            tensors.push(RawTensor::f32(&format!("{p}.ssm_a"), next(NV).into_iter().map(|x| -1.0 - x.abs()).collect(), &[NV]));
            tensors.push(RawTensor::f32(&format!("{p}.ssm_beta_alpha.weight"), next(2 * NV * EMB), &[2 * NV, EMB]));
            tensors.push(RawTensor::f32(&format!("{p}.ssm_norm.weight"), vec![1.0; SD], &[SD]));
            tensors.push(RawTensor::f32(&format!("{p}.ssm_out.weight"), next(EMB * NV * SD), &[EMB, NV * SD]));
        } else {
            tensors.push(RawTensor::f32(&format!("{p}.indexer.q_proj.weight"), next(IDX_H * IDX_D * EMB), &[IDX_H * IDX_D, EMB]));
            tensors.push(RawTensor::f32(&format!("{p}.indexer.k_proj.weight"), next(IDX_D * EMB), &[IDX_D, EMB]));
            tensors.push(RawTensor::f32(&format!("{p}.indexer.q_norm.weight"), gamma(next(IDX_D)), &[IDX_D]));
            tensors.push(RawTensor::f32(&format!("{p}.indexer.k_norm.weight"), gamma(next(IDX_D)), &[IDX_D]));
            tensors.push(RawTensor::f32(&format!("{p}.attn_q.weight"), next(q_dim * EMB), &[q_dim, EMB]));
            tensors.push(RawTensor::f32(&format!("{p}.attn_k.weight"), next(KV * HD * EMB), &[KV * HD, EMB]));
            tensors.push(RawTensor::f32(&format!("{p}.attn_v.weight"), next(KV * HD * EMB), &[KV * HD, EMB]));
            tensors.push(RawTensor::f32(&format!("{p}.attn_output.weight"), next(EMB * H * HD), &[EMB, H * HD]));
            tensors.push(RawTensor::f32(&format!("{p}.attn_q_norm.weight"), vec![1.0; HD], &[HD]));
            tensors.push(RawTensor::f32(&format!("{p}.attn_k_norm.weight"), vec![1.0; HD], &[HD]));
        }
        tensors.push(RawTensor::f32(&format!("{p}.ffn_gate_inp.weight"), next(NE * EMB), &[NE, EMB]));
        tensors.push(iq4_tensor(&format!("{p}.ffn_gate_exps.weight"), &[NE, NFE, EMB], 200 + i as u32 * 3));
        tensors.push(iq4_tensor(&format!("{p}.ffn_up_exps.weight"), &[NE, NFE, EMB], 201 + i as u32 * 3));
        tensors.push(iq4_tensor(&format!("{p}.ffn_down_exps.weight"), &[NE, EMB, NFE], 202 + i as u32 * 3));
        tensors.push(RawTensor::f32(&format!("{p}.ffn_gate_inp_shexp.weight"), next(EMB), &[EMB]));
        tensors.push(RawTensor::f32(&format!("{p}.ffn_gate_shexp.weight"), next(NFE * EMB), &[NFE, EMB]));
        tensors.push(RawTensor::f32(&format!("{p}.ffn_up_shexp.weight"), next(NFE * EMB), &[NFE, EMB]));
        tensors.push(RawTensor::f32(&format!("{p}.ffn_down_shexp.weight"), next(EMB * NFE), &[EMB, NFE]));
    }
    write_raw_gguf(path, &metadata, &tensors);
}

/// Write a 2-part split `qwen4exp` GGUF in `dir` matching Unsloth's layout:
/// `Qwen4-tiny-00001-of-00002.gguf` (all merged model weights) and
/// `Qwen4-tiny-00002-of-00002.gguf` (`per_layer_token_embd.weight` alone).
/// Returns `(shard1_path, shard2_path, total_tensors)`.
pub fn write_tiny_qwen4exp_split_gguf(dir: &Path) -> (PathBuf, PathBuf, u64) {
    let tmp = dir.join("_single_tmp.gguf");
    write_tiny_qwen4exp_merged_gguf(&tmp, false);
    let mut file = File::open(&tmp).unwrap();
    let content = gguf_file::Content::read(&mut file).unwrap();
    let total = content.tensor_infos.len() as u64;

    let mut shard1_tensors: Vec<(String, QTensor)> = Vec::new();
    let mut shard2_tensors: Vec<(String, QTensor)> = Vec::new();
    for name in content.tensor_infos.keys() {
        let qt = content.tensor(&mut file, name, &Device::Cpu).unwrap();
        if name == "per_layer_token_embd.weight" {
            shard2_tensors.push((name.clone(), qt));
        } else {
            shard1_tensors.push((name.clone(), qt));
        }
    }
    assert_eq!(shard2_tensors.len(), 1);

    let mut md1 = content.metadata.clone();
    md1.insert("split.no".into(), gguf_file::Value::U16(0));
    md1.insert("split.count".into(), gguf_file::Value::U16(2));
    md1.insert("split.tensors.count".into(), gguf_file::Value::U32(total as u32));
    let md2: Vec<(&str, gguf_file::Value)> = vec![
        ("split.no", gguf_file::Value::U16(1)),
        ("split.count", gguf_file::Value::U16(2)),
        ("split.tensors.count", gguf_file::Value::U32(total as u32)),
    ];

    let shard1 = dir.join("Qwen4-tiny-00001-of-00002.gguf");
    let shard2 = dir.join("Qwen4-tiny-00002-of-00002.gguf");
    let md1_refs: Vec<(&str, &gguf_file::Value)> = md1.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let t1_refs: Vec<(&str, &QTensor)> = shard1_tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
    gguf_file::write(&mut File::create(&shard1).unwrap(), &md1_refs, &t1_refs).unwrap();

    let md2_refs: Vec<(&str, &gguf_file::Value)> = md2.iter().map(|(k, v)| (*k, v)).collect();
    let t2_refs: Vec<(&str, &QTensor)> = shard2_tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
    gguf_file::write(&mut File::create(&shard2).unwrap(), &md2_refs, &t2_refs).unwrap();

    let _ = std::fs::remove_file(&tmp);
    (shard1, shard2, total)
}

/// Write a standalone `--ple` sidecar `.gguf_file` carrying a scaled copy of
/// `shard2`'s `per_layer_token_embd.weight` (with `split.no=1, split.count=2`,
/// matching Unsloth's `engram/*.gguf_file` format).
pub fn write_scaled_ple_sidecar(shard2: &Path, dst: &Path, scale: f32) {
    let mut file = File::open(shard2).unwrap();
    let content = gguf_file::Content::read(&mut file).unwrap();
    let qt = content
        .tensor(&mut file, "per_layer_token_embd.weight", &Device::Cpu)
        .unwrap();
    let scaled = (qt.dequantize(&Device::Cpu).unwrap() * scale as f64).unwrap();
    let qt_scaled = QTensor::quantize(&scaled, GgmlDType::F32).unwrap();
    let md_refs: Vec<(&str, &gguf_file::Value)> = content
        .metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v))
        .collect();
    gguf_file::write(
        &mut File::create(dst).unwrap(),
        &md_refs,
        &[("per_layer_token_embd.weight", &qt_scaled)],
    )
    .unwrap();
}

/// [`write_tiny_qwen_gguf`] with a NextN / MTP block after the trunk
/// (`blk.{n_layer}.nextn.*` plus an attention + FFN layer and a
/// `shared_head_norm`), as Qwen3.5/3.6 and GLM-4.5+ GGUFs carry it.  The
/// GLM fixtures have one already (without `shared_head_norm`).
pub fn write_tiny_qwen_mtp_gguf(path: &Path, arch: &str) {
    write_tiny_qwen_layers::<8, 16>(path, arch, None, false, true);
}

/// Qwen3 fixture with enough layers to exercise two/three pipeline stages.
pub fn write_tiny_qwen3_layers(path: &Path, layers: usize) {
    assert!(layers > 0);
    write_tiny_qwen_layers::<8, 16>(path, "qwen3", Some(layers), false, false);
}

/// Block-quantized Qwen3 fixture with 32-aligned matrix inputs.
pub fn write_tiny_qwen3_quantized_layers(path: &Path, layers: usize) {
    assert!(layers > 0);
    write_tiny_qwen_layers::<32, 64>(path, "qwen3", Some(layers), true, false);
}

/// Q4_K fixture for accelerator decode tests. Non-block-aligned projections
/// retain F32; all aligned matrices (including the head) stay packed on load.
pub fn write_tiny_qwen3_q4k_layers(path: &Path, layers: usize) {
    write_tiny_qwen_layers::<256, 512>(path, "qwen3", Some(layers), false, false);
    requantize_aligned_q4k(path);
}

/// A small synthetic model for end-to-end Q4_K decode timing (not a real-model
/// throughput claim). Uses the same inference code and GGUF loader as serving.
pub fn write_small_qwen3_q4k_layers(path: &Path, layers: usize) {
    write_tiny_qwen_layers::<512, 1536>(path, "qwen3", Some(layers), false, false);
    requantize_aligned_q4k(path);
}

fn requantize_aligned_q4k(path: &Path) {
    requantize_aligned(path, GgmlDType::Q4K);
}

pub fn write_tiny_qwen3_q6k_layers(path: &Path, layers: usize) {
    write_tiny_qwen_layers::<256, 512>(path, "qwen3", Some(layers), false, false);
    requantize_aligned(path, GgmlDType::Q6K);
}

fn requantize_aligned(path: &Path, dtype: GgmlDType) {
    rewrite_gguf(path, path, |_, qt| {
        if qt.shape().rank() == 2 && qt.shape().dims()[1] % 256 == 0 {
            QTensor::quantize(&qt.dequantize(&Device::Cpu).unwrap(), dtype).unwrap()
        } else {
            qt
        }
    });
}

/// Rewrite the GGUF at `src` to `dst` (which may be the same file) with every
/// tensor passed through `map` by name and the metadata unchanged.
fn rewrite_gguf(src: &Path, dst: &Path, mut map: impl FnMut(&str, QTensor) -> QTensor) {
    let mut file = File::open(src).unwrap();
    let content = gguf_file::Content::read(&mut file).unwrap();
    let mut tensors = Vec::new();
    for name in content.tensor_infos.keys() {
        let qt = content.tensor(&mut file, name, &Device::Cpu).unwrap();
        tensors.push((name.as_str(), map(name, qt)));
    }
    let refs: Vec<_> = tensors.iter().map(|(name, qt)| (*name, qt)).collect();
    let metadata: Vec<_> = content
        .metadata
        .iter()
        .map(|(key, value)| (key.as_str(), value))
        .collect();
    gguf_file::write(&mut File::create(dst).unwrap(), &metadata, &refs).unwrap();
}

fn write_tiny_qwen_layers<const EMB: usize, const NFF: usize>(path: &Path, arch: &str, layers: Option<usize>, quantized: bool, mtp: bool) {
    let qtensor = |data: Vec<f32>, shape: &[usize]| {
        if quantized && shape.len() > 1 {
            let t = Tensor::from_vec(data, shape, &Device::Cpu).unwrap();
            QTensor::quantize(&t, GgmlDType::Q8_0).unwrap()
        } else { self::qtensor(data, shape) }
    };
    const VOCAB: usize = 16;
    const NE: usize = 4; // experts
    const NFE: usize = 8; // expert ffn

    let hybrid = matches!(arch, "qwen3next" | "qwen35" | "qwen35moe" | "qwen4exp");
    let moe = matches!(
        arch,
        "qwen2moe" | "qwen3moe" | "qwen3vlmoe" | "qwen3next" | "qwen35moe" | "qwen4exp" | "glm4moe"
    );
    // GLM: partial rotary (half of each head), fused `[gate ‖ up]` FFN for
    // the dense generations, GLM-4's sandwich norms, and a trailing NextN
    // (MTP) block the trunk must skip.  glm4moe: dense layer 0, then a
    // sigmoid-routed MoE with a selection bias and an ungated shared expert.
    let glm = matches!(arch, "chatglm" | "glm4" | "glm4moe");
    let fused_ffn = matches!(arch, "chatglm" | "glm4");
    let sandwich = arch == "glm4";
    let nextn = if mtp || matches!(arch, "glm4" | "glm4moe") { 1 } else { 0 };
    let leading_dense = if arch == "glm4moe" { 1 } else { 0 };
    let shared_expert = matches!(arch, "qwen2moe" | "qwen3next" | "qwen35moe" | "qwen4exp");
    // qwen4exp: hyper-connections (2 streams, rank 3), QSA on the attention
    // layer (blocks of 2, budget 2 cells + tail) and PLE on the DeltaNet layer
    // (3-grams, 2 heads per n-gram, 2-wide rows, kernel 3).
    let hyper = arch == "qwen4exp";
    let (hc, hc_rank) = (2usize, 3usize);
    let (idx_heads, idx_dim) = (2usize, 6usize);
    let (ple_dim, ple_rows, ple_kernel) = (2usize, 40usize, 3usize);
    let qk_norm = arch.starts_with("qwen3") || arch == "qwen4exp" || arch == "glm4moe";
    let biases = matches!(arch, "qwen2moe" | "qwen2vl" | "glm4" | "glm4moe");
    let fused_qkv = arch == "qwen" || arch == "chatglm";
    let h = 2usize;
    let kv = if arch == "qwen" { 2 } else { 1 };
    let hd = if quantized { 32 } else if arch == "qwen3moe" || arch == "qwen" || arch == "qwen2moe" {
        4
    } else {
        8
    };
    let n_layer = layers.unwrap_or(if arch == "qwen3moe" { 1 } else { 2 });
    // Gated DeltaNet dims: 2 key heads shared by 4 value heads, so the
    // grouped (Qwen3-Next) and tiled (Qwen3.5) sharing layouts differ.
    let (nk, nv, sd, d_conv) = (2usize, 4usize, 4usize, 4usize);
    let conv_dim = 2 * nk * sd + nv * sd;

    let u32v = |v: u32| gguf_file::Value::U32(v);
    let f32v = |v: f32| gguf_file::Value::F32(v);
    let key = |s: &str| format!("{arch}.{s}");
    let mut metadata: Vec<(String, gguf_file::Value)> = vec![
        (
            "general.architecture".to_string(),
            gguf_file::Value::String(arch.to_string()),
        ),
        (key("attention.head_count"), u32v(h as u32)),
        (key("attention.head_count_kv"), u32v(kv as u32)),
        (key("block_count"), u32v((n_layer + nextn) as u32)),
        (key("embedding_length"), u32v(EMB as u32)),
        (key("context_length"), u32v(512)),
        (key("attention.layer_norm_rms_epsilon"), f32v(1e-5)),
        (key("attention.key_length"), u32v(hd as u32)),
        (key("rope.freq_base"), f32v(10_000.0)),
    ];
    if moe {
        metadata.extend([
            (key("expert_count"), u32v(NE as u32)),
            (key("expert_used_count"), u32v(2)),
            (key("expert_feed_forward_length"), u32v(NFE as u32)),
            (
                key("expert_shared_feed_forward_length"),
                u32v(if shared_expert { NFE as u32 } else { 0 }),
            ),
        ]);
    } else {
        // Qwen1 stores the doubled HF intermediate size (llama.cpp halves it).
        let ff = if arch == "qwen" { 2 * NFF } else { NFF };
        metadata.push((key("feed_forward_length"), u32v(ff as u32)));
    }
    if arch == "qwen3moe" {
        metadata.push((
            key("attention.norm_topk_prob"),
            gguf_file::Value::Bool(true),
        ));
    }
    if glm {
        metadata.push((key("rope.dimension_count"), u32v((hd / 2) as u32)));
    }
    if nextn > 0 {
        metadata.push((key("nextn_predict_layers"), u32v(nextn as u32)));
    }
    if arch == "glm4moe" {
        metadata.extend([
            (key("feed_forward_length"), u32v(NFF as u32)),
            (key("leading_dense_block_count"), u32v(leading_dense as u32)),
            (key("expert_shared_count"), u32v(1)),
            (key("expert_gating_func"), u32v(2)),
            (key("expert_weights_scale"), f32v(2.5)),
            (key("expert_weights_norm"), gguf_file::Value::Bool(true)),
        ]);
    }
    if hyper {
        // Python int lists convert to I32 arrays; the hash constants are U64.
        let i32s = |v: &[i32]| gguf_file::Value::Array(v.iter().map(|&x| gguf_file::Value::I32(x)).collect());
        let u64s = |v: &[u64]| gguf_file::Value::Array(v.iter().map(|&x| gguf_file::Value::U64(x)).collect());
        metadata.extend([
            (key("hyper_connection.count"), u32v(hc as u32)),
            (key("hyper_connection.low_rank"), u32v(hc_rank as u32)),
            (key("attention.indexer.head_count"), u32v(idx_heads as u32)),
            (key("attention.indexer.key_length"), u32v(idx_dim as u32)),
            (key("attention.indexer.top_k"), u32v(2)),
            (
                key("attention.compress_ratios"),
                i32s(if nextn > 0 { &[0, 2, 2] } else { &[0, 2] }),
            ),
            (key("ple.layers"), i32s(&[0])),
            (key("ple.ngram_size"), u32v(3)),
            (key("ple.heads_per_ngram"), u32v(2)),
            (key("ple.conv_kernel"), u32v(ple_kernel as u32)),
            (key("ple.eos_token_id"), u32v(3)),
            (key("ple.layer_multipliers"), u64s(&[3, 1_000_003, 24_000_000_000_017])),
            (key("ple.head_offsets"), u64s(&[0, 10, 20, 30])),
            (key("ple.head_vocab_sizes"), u64s(&[10, 9, 10, 7])),
            (key("embedding_length_per_layer_input"), u32v(ple_dim as u32)),
        ]);
    }
    let sections = |s: [u32; 4]| {
        gguf_file::Value::Array(s.iter().map(|&x| gguf_file::Value::U32(x)).collect())
    };
    match arch {
        // M-RoPE over 4 pairs with sections [1, 1, 0, 1]: pair 2 is frozen.
        "qwen2vl" => metadata.push((key("rope.dimension_sections"), sections([1, 1, 0, 1]))),
        // IM-RoPE over 4 pairs with sections [2, 1, 0, 0]: pair 2 is frozen.
        "qwen3vl" | "qwen3vlmoe" => {
            metadata.push((key("rope.dimension_sections"), sections([2, 1, 0, 0])))
        }
        "qwen35" | "qwen35moe" => {
            metadata.push((key("rope.dimension_sections"), sections([1, 1, 0, 0])))
        }
        // IM-RoPE over 2 pairs with sections [1, 0, 0, 1]: pair 1 is frozen.
        "qwen4exp" => metadata.push((key("rope.dimension_sections"), sections([1, 0, 0, 1]))),
        _ => {}
    }
    if hybrid {
        metadata.extend([
            (key("rope.dimension_count"), u32v((hd / 2) as u32)),
            (key("full_attention_interval"), u32v(2)),
            (key("ssm.conv_kernel"), u32v(d_conv as u32)),
            (key("ssm.state_size"), u32v(sd as u32)),
            (key("ssm.group_count"), u32v(nk as u32)),
            (key("ssm.time_step_rank"), u32v(nv as u32)),
            (key("ssm.inner_size"), u32v((nv * sd) as u32)),
        ]);
    }
    metadata.extend(tiny_tokenizer_metadata());

    let ones = |n: usize| vec![1.0f32; n];
    let mut tensors: Vec<(String, QTensor)> = vec![
        (
            "token_embd.weight".to_string(),
            qtensor(weights(VOCAB * EMB, 1), &[VOCAB, EMB]),
        ),
        ("output_norm.weight".to_string(), qtensor(ones(EMB), &[EMB])),
    ];
    if hyper {
        tensors.pop(); // the final hyper-connection mixer is the output norm
    }

    let mut seed = 10u32;
    let mut next = |n: usize| {
        seed = seed.wrapping_add(7).wrapping_mul(2_654_435_761) | 1;
        weights(n, seed)
    };
    // Gammas near 1 (the converter folds zero-centred ones to 1 + w).
    let gamma = |w: Vec<f32>| w.into_iter().map(|x| 1.0 + 3.0 * x).collect::<Vec<f32>>();
    let q_dim = h * hd * if hybrid { 2 } else { 1 };
    if hyper {
        let wide = hc * EMB;
        tensors.push(("output_hc_norm.weight".to_string(), qtensor(gamma(next(wide)), &[hc, EMB])));
        tensors.push(("output_hc_down.weight".to_string(), qtensor(next(hc_rank * wide).iter().map(|x| x * 10.0).collect(), &[hc_rank, wide])));
        tensors.push(("output_hc_up.weight".to_string(), qtensor(next(wide * hc_rank).iter().map(|x| x * 10.0).collect(), &[wide, hc_rank])));
        tensors.push((
            "per_layer_token_embd.weight".to_string(),
            qtensor(next(ple_rows * ple_dim).iter().map(|x| x * 10.0).collect(), &[ple_rows, ple_dim]),
        ));
    }
    for i in 0..n_layer + nextn {
        let p = format!("blk.{i}");
        let mut push = |name: &str, data: Vec<f32>, shape: &[usize]| {
            tensors.push((format!("{p}.{name}"), qtensor(data, shape)));
        };
        if i >= n_layer {
            // The NextN block's own inputs; its layer tensors follow below.
            push("nextn.eh_proj.weight", next(EMB * 2 * EMB), &[EMB, 2 * EMB]);
            push("nextn.enorm.weight", gamma(next(EMB)), &[EMB]);
            if hyper {
                let wide = hc * EMB;
                push("nextn.hnorm.weight", gamma(next(wide)), &[wide]);
                push("nextn.hc_head_norm.weight", gamma(next(wide)), &[hc, EMB]);
                push(
                    "nextn.hc_head_down.weight",
                    next(hc_rank * wide).iter().map(|x| x * 10.0).collect(),
                    &[hc_rank, wide],
                );
                push(
                    "nextn.hc_head_up.weight",
                    next(wide * hc_rank).iter().map(|x| x * 10.0).collect(),
                    &[wide, hc_rank],
                );
            } else {
                push("nextn.hnorm.weight", gamma(next(EMB)), &[EMB]);
                if mtp {
                    push("nextn.shared_head_norm.weight", gamma(next(EMB)), &[EMB]);
                }
            }
        }
        if hyper {
            let wide = hc * EMB;
            for m in ["hc_attn", "hc_ffn"] {
                push(&format!("{m}_norm.weight"), gamma(next(wide)), &[hc, EMB]);
                push(&format!("{m}_down.weight"), next(hc_rank * wide).iter().map(|x| x * 10.0).collect(), &[hc_rank, wide]);
                push(&format!("{m}_up.weight"), next(wide * hc_rank).iter().map(|x| x * 10.0).collect(), &[wide, hc_rank]);
                push(&format!("{m}_inject.weight"), next(hc * wide).iter().map(|x| x * 10.0).collect(), &[hc, wide]);
            }
            if i == 0 {
                push("ple_key.weight", next(wide * EMB).iter().map(|x| x * 10.0).collect(), &[wide, EMB]);
                push("ple_value.weight", next(EMB * EMB).iter().map(|x| x * 10.0).collect(), &[EMB, EMB]);
                for n in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
                    push(&format!("{n}.weight"), gamma(next(wide)), &[hc, EMB]);
                }
                push("ple_conv1d.weight", next(wide * ple_kernel).iter().map(|x| x * 10.0).collect(), &[wide, ple_kernel]);
            } else {
                push("indexer.q_proj.weight", next(idx_heads * idx_dim * EMB).iter().map(|x| x * 10.0).collect(), &[idx_heads * idx_dim, EMB]);
                push("indexer.k_proj.weight", next(idx_dim * EMB).iter().map(|x| x * 10.0).collect(), &[idx_dim, EMB]);
                push("indexer.q_norm.weight", gamma(next(idx_dim)), &[idx_dim]);
                push("indexer.k_norm.weight", gamma(next(idx_dim)), &[idx_dim]);
            }
        } else if sandwich {
            for n in ["attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"] {
                push(&format!("{n}.weight"), gamma(next(EMB)), &[EMB]);
            }
        } else {
            push("attn_norm.weight", ones(EMB), &[EMB]);
            push(
                if hybrid || arch == "glm4moe" {
                    "post_attention_norm.weight"
                } else {
                    "ffn_norm.weight"
                },
                ones(EMB),
                &[EMB],
            );
        }
        if hybrid && i == 0 {
            // Gated DeltaNet layer.
            push("attn_qkv.weight", next(conv_dim * EMB), &[conv_dim, EMB]);
            push("attn_gate.weight", next(nv * sd * EMB), &[nv * sd, EMB]);
            // Conv taps scaled up so the kernel visibly mixes positions.
            push(
                "ssm_conv1d.weight",
                next(conv_dim * d_conv).iter().map(|x| x * 10.0).collect(),
                &[conv_dim, d_conv],
            );
            push("ssm_dt.bias", next(nv), &[nv]);
            push(
                "ssm_a",
                next(nv).iter().map(|x| -1.0 - x.abs() * 10.0).collect(),
                &[nv],
            );
            if arch == "qwen3next" {
                push("ssm_ba.weight", next(2 * nv * EMB), &[2 * nv, EMB]);
            } else {
                push("ssm_beta.weight", next(nv * EMB), &[nv, EMB]);
                push("ssm_alpha.weight", next(nv * EMB), &[nv, EMB]);
            }
            push("ssm_norm.weight", ones(sd), &[sd]);
            push("ssm_out.weight", next(EMB * nv * sd), &[EMB, nv * sd]);
        } else {
            if fused_qkv {
                let n = q_dim + 2 * kv * hd;
                push("attn_qkv.weight", next(n * EMB), &[n, EMB]);
                push("attn_qkv.bias", next(n), &[n]);
            } else {
                push("attn_q.weight", next(q_dim * EMB), &[q_dim, EMB]);
                push("attn_k.weight", next(kv * hd * EMB), &[kv * hd, EMB]);
                push("attn_v.weight", next(kv * hd * EMB), &[kv * hd, EMB]);
                if biases {
                    push("attn_q.bias", next(q_dim), &[q_dim]);
                    push("attn_k.bias", next(kv * hd), &[kv * hd]);
                    push("attn_v.bias", next(kv * hd), &[kv * hd]);
                }
            }
            push("attn_output.weight", next(EMB * h * hd), &[EMB, h * hd]);
            if qk_norm {
                push("attn_q_norm.weight", ones(hd), &[hd]);
                push("attn_k_norm.weight", ones(hd), &[hd]);
            }
        }
        if moe && i >= leading_dense {
            push("ffn_gate_inp.weight", next(NE * EMB), &[NE, EMB]);
            if arch == "glm4moe" {
                push("exp_probs_b.bias", next(NE).iter().map(|x| x * 3.0).collect(), &[NE]);
            }
            push(
                "ffn_gate_exps.weight",
                next(NE * NFE * EMB),
                &[NE, NFE, EMB],
            );
            push("ffn_up_exps.weight", next(NE * NFE * EMB), &[NE, NFE, EMB]);
            push(
                "ffn_down_exps.weight",
                next(NE * EMB * NFE),
                &[NE, EMB, NFE],
            );
            if shared_expert || arch == "glm4moe" {
                if shared_expert {
                    push("ffn_gate_inp_shexp.weight", next(EMB), &[EMB]);
                }
                push("ffn_gate_shexp.weight", next(NFE * EMB), &[NFE, EMB]);
                push("ffn_up_shexp.weight", next(NFE * EMB), &[NFE, EMB]);
                push("ffn_down_shexp.weight", next(EMB * NFE), &[EMB, NFE]);
            }
        } else if fused_ffn {
            push("ffn_up.weight", next(2 * NFF * EMB), &[2 * NFF, EMB]);
            push("ffn_down.weight", next(EMB * NFF), &[EMB, NFF]);
        } else {
            push("ffn_gate.weight", next(NFF * EMB), &[NFF, EMB]);
            push("ffn_up.weight", next(NFF * EMB), &[NFF, EMB]);
            push("ffn_down.weight", next(EMB * NFF), &[EMB, NFF]);
        }
    }

    let metadata_refs: Vec<(&str, &gguf_file::Value)> =
        metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let tensor_refs: Vec<(&str, &QTensor)> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let mut file = File::create(path).unwrap();
    gguf_file::write(&mut file, &metadata_refs, &tensor_refs).unwrap();
}

/// Tiny `qwen3moe` GGUF scaled up enough to run on Metal.
///
/// The CPU writer above uses head_dim=4, which Metal rejects (head dims must
/// be >= 32).  This variant uses the real model's head_dim=128 and enough
/// width for Q4_K block alignment (last dim a multiple of 256), plus 128
/// experts with top-8 routing like the real Qwen3-30B-A3B.  Norms are F32
/// (they are not multiples of 256, so they cannot be Q4_K).
pub fn write_tiny_qwen3moe_metal_gguf(path: &Path) {
    write_quantized_qwen3moe::<128>(path);
}

pub fn write_tiny_qwen3moe_quantized_gguf(path: &Path) {
    write_quantized_qwen3moe::<4>(path);
}

fn write_quantized_qwen3moe<const NE: usize>(path: &Path) {
    const VOCAB: usize = 16;
    const EMB: usize = 256;
    const H: usize = 2; // heads (H*HD = 256)
    const KV: usize = 1; // kv heads
    const HD: usize = 128; // head_dim: real Qwen3-30B-A3B uses 128
    const NFE: usize = 256; // expert ffn (mult of 256 for Q4K)
    const NLAYER: usize = 2;

    let u32v = |v: u32| gguf_file::Value::U32(v);
    let f32v = |v: f32| gguf_file::Value::F32(v);
    let key = |s: &str| format!("qwen3moe.{s}");
    let mut metadata: Vec<(String, gguf_file::Value)> = vec![
        (
            "general.architecture".to_string(),
            gguf_file::Value::String("qwen3moe".to_string()),
        ),
        (key("attention.head_count"), u32v(H as u32)),
        (key("attention.head_count_kv"), u32v(KV as u32)),
        (key("block_count"), u32v(NLAYER as u32)),
        (key("embedding_length"), u32v(EMB as u32)),
        (key("context_length"), u32v(512)),
        (key("attention.layer_norm_rms_epsilon"), f32v(1e-5)),
        (key("attention.key_length"), u32v(HD as u32)),
        (key("rope.freq_base"), f32v(10_000.0)),
        (key("expert_count"), u32v(NE as u32)),
        (key("expert_used_count"), u32v(NE.min(8) as u32)),
        (key("expert_feed_forward_length"), u32v(NFE as u32)),
        (key("expert_shared_feed_forward_length"), u32v(0)),
        (
            key("attention.norm_topk_prob"),
            gguf_file::Value::Bool(true),
        ),
    ];
    metadata.extend(tiny_tokenizer_metadata());

    let ones = |n: usize| vec![1.0f32; n];
    let mut tensors: Vec<(String, QTensor)> = vec![
        (
            "token_embd.weight".to_string(),
            qtensor_q4k(weights(VOCAB * EMB, 1), &[VOCAB, EMB]),
        ),
        ("output_norm.weight".to_string(), qtensor(ones(EMB), &[EMB])),
    ];

    let mut seed = 10u32;
    let mut next = |n: usize| {
        seed = seed.wrapping_add(7).wrapping_mul(2_654_435_761) | 1;
        weights(n, seed)
    };
    for i in 0..NLAYER {
        let p = format!("blk.{i}");
        tensors.push((format!("{p}.attn_norm.weight"), qtensor(ones(EMB), &[EMB])));
        tensors.push((format!("{p}.ffn_norm.weight"), qtensor(ones(EMB), &[EMB])));
        tensors.push((
            format!("{p}.attn_q.weight"),
            qtensor_q4k(next(H * HD * EMB), &[H * HD, EMB]),
        ));
        tensors.push((
            format!("{p}.attn_k.weight"),
            qtensor_q4k(next(KV * HD * EMB), &[KV * HD, EMB]),
        ));
        tensors.push((
            format!("{p}.attn_v.weight"),
            qtensor_q4k(next(KV * HD * EMB), &[KV * HD, EMB]),
        ));
        tensors.push((
            format!("{p}.attn_output.weight"),
            qtensor_q4k(next(EMB * H * HD), &[EMB, H * HD]),
        ));
        tensors.push((format!("{p}.attn_q_norm.weight"), qtensor(ones(HD), &[HD])));
        tensors.push((format!("{p}.attn_k_norm.weight"), qtensor(ones(HD), &[HD])));
        tensors.push((
            format!("{p}.ffn_gate_inp.weight"),
            qtensor(next(NE * EMB), &[NE, EMB]),
        ));
        tensors.push((
            format!("{p}.ffn_gate_exps.weight"),
            qtensor_q4k(next(NE * NFE * EMB), &[NE, NFE, EMB]),
        ));
        tensors.push((
            format!("{p}.ffn_up_exps.weight"),
            qtensor_q4k(next(NE * NFE * EMB), &[NE, NFE, EMB]),
        ));
        tensors.push((
            format!("{p}.ffn_down_exps.weight"),
            qtensor_q4k(next(NE * EMB * NFE), &[NE, EMB, NFE]),
        ));
    }

    let metadata_refs: Vec<(&str, &gguf_file::Value)> =
        metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let tensor_refs: Vec<(&str, &QTensor)> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let mut file = File::create(path).unwrap();
    gguf_file::write(&mut file, &metadata_refs, &tensor_refs).unwrap();
}
pub fn write_unsupported_gguf(path: &Path) {
    let arch = gguf_file::Value::String("mamba".to_string());
    let metadata: Vec<(&str, &gguf_file::Value)> = vec![("general.architecture", &arch)];
    let mut file = File::create(path).unwrap();
    gguf_file::write(&mut file, &metadata, &[]).unwrap();
}

// ─── DeepSeek-V4 test writer ──────────────────────────────────────────────────
//
// The deepseek4 loader reads tensors candle cannot *name* (IQ2_XXS experts,
// I32 routed-id tables), so the tiny model is written by hand rather than via
// candle's `gguf_file::write`.  The layout below mirrors candle's writer
// exactly (version 2, 32-byte alignment, per-tensor data padding) so the
// same file parses identically through candle's reader and Joshua's.

/// GGUF dtype ids used by the hand-rolled writer.
const DTYPE_F32: u32 = 0;
const DTYPE_F16: u32 = 1;
const DTYPE_Q8_0: u32 = 8;
const DTYPE_Q2_K: u32 = 10;
const DTYPE_Q3_K: u32 = 11;
const DTYPE_Q4_K: u32 = 12;
const DTYPE_Q6_K: u32 = 14;
const DTYPE_IQ2_XXS: u32 = 16;
const DTYPE_I32: u32 = 26;
const DTYPE_BF16: u32 = 30;

/// A raw tensor for the hand-rolled writer: dtype id + candle-order dims +
/// exact file bytes (block layout included).
pub struct RawTensor {
    pub name: String,
    pub dtype: u32,
    pub dims: Vec<usize>,
    pub data: Vec<u8>,
}

/// Deterministic MXFP4 blocks: 17 seed values per block become its
/// exponent (2^-6 .. 2^-4, so decoded weights stay small) and its 16
/// packed nibble pairs.
pub fn mxfp4_blocks(seed: &[f32]) -> Vec<joshua::mxfp4::BlockMxfp4> {
    seed.chunks_exact(17)
        .map(|v| {
            let byte = |j: usize| ((v[j] + 0.1) * 1275.0) as u8;
            joshua::mxfp4::BlockMxfp4 {
                e: 121 + byte(0) % 3,
                qs: std::array::from_fn(|j| byte(j + 1)),
            }
        })
        .collect()
}

impl RawTensor {
    /// An MXFP4 tensor (a format candle cannot name) from its blocks.
    pub fn mxfp4(name: &str, blocks: &[joshua::mxfp4::BlockMxfp4], dims: &[usize]) -> Self {
        assert_eq!(blocks.len() * 32, dims.iter().product::<usize>(), "{name}: block count");
        Self {
            name: name.into(),
            dtype: joshua::mxfp4::GGML_TYPE_MXFP4,
            dims: dims.to_vec(),
            data: blocks.iter().flat_map(|b| std::iter::once(b.e).chain(b.qs)).collect(),
        }
    }

    pub fn f32(name: &str, data: Vec<f32>, dims: &[usize]) -> Self {
        let data = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        Self {
            name: name.into(),
            dtype: DTYPE_F32,
            dims: dims.to_vec(),
            data,
        }
    }

    pub fn f16(name: &str, data: Vec<f32>, dims: &[usize]) -> Self {
        let data = data
            .iter()
            .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
            .collect();
        Self {
            name: name.into(),
            dtype: DTYPE_F16,
            dims: dims.to_vec(),
            data,
        }
    }

    pub fn bf16(name: &str, data: Vec<f32>, dims: &[usize]) -> Self {
        let data = data
            .iter()
            .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
            .collect();
        Self {
            name: name.into(),
            dtype: DTYPE_BF16,
            dims: dims.to_vec(),
            data,
        }
    }

    pub fn i32(name: &str, data: Vec<i32>, dims: &[usize]) -> Self {
        let data = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        Self {
            name: name.into(),
            dtype: DTYPE_I32,
            dims: dims.to_vec(),
            data,
        }
    }

    /// Quantize f32 data to Q8_0 via candle (matches the other writers).
    pub fn q8_0(name: &str, data: Vec<f32>, dims: &[usize]) -> Self {
        let t = Tensor::from_vec(data, dims, &Device::Cpu).unwrap();
        let qt = QTensor::quantize(&t, GgmlDType::Q8_0).unwrap();
        Self {
            name: name.into(),
            dtype: DTYPE_Q8_0,
            dims: qt.shape().dims().to_vec(),
            data: qt.data().unwrap().to_vec(),
        }
    }

    /// Quantize f32 data to Q2_K via candle (the real DeepSeek-V4-Flash
    /// files store the routed down projections this way).  Same alignment
    /// contract as [`RawTensor::q4k`].
    pub fn q2k(name: &str, data: Vec<f32>, dims: &[usize]) -> Self {
        let t = Tensor::from_vec(data, dims, &Device::Cpu).unwrap();
        let qt = QTensor::quantize(&t, GgmlDType::Q2K).unwrap();
        Self {
            name: name.into(),
            dtype: DTYPE_Q2_K,
            dims: qt.shape().dims().to_vec(),
            data: qt.data().unwrap().to_vec(),
        }
    }

    /// Quantize f32 data to Q4_K via candle.
    ///
    /// The total element count must be a multiple of QK_K = 256 (candle's
    /// `QTensor::quantize` requires it), and the innermost dim must be
    /// block-aligned too for the matmul contract — the deepseek4 tiny-model
    /// weights chosen for this (attn_kv, shared-expert gate/up) satisfy both.
    pub fn q4k(name: &str, data: Vec<f32>, dims: &[usize]) -> Self {
        let t = Tensor::from_vec(data, dims, &Device::Cpu).unwrap();
        let qt = QTensor::quantize(&t, GgmlDType::Q4K).unwrap();
        Self {
            name: name.into(),
            dtype: DTYPE_Q4_K,
            dims: qt.shape().dims().to_vec(),
            data: qt.data().unwrap().to_vec(),
        }
    }

    /// Encode f32 data as IQ2_XXS blocks.
    ///
    /// The test model does not need *accurate* quantisation — it needs valid
    /// blocks that exercise the decode path with varied, deterministic data.
    /// Values must stay *realistic*, though: candle's Q8_0 matmul quantizes
    /// the activation side to f16, so if the synthetic IQ2_XXS weights decode
    /// to huge magnitudes the MoE products overflow to inf.  The codebook's
    /// largest byte is 43, so a block scale of 2^-10 caps decoded weights at
    /// 43 * 3.875 / 1024 ≈ 0.16 (real weights are ~±0.1), which keeps every
    /// intermediate under f16/f32 range.
    /// Layout matches llama.cpp: 2-byte fp16 scale, then 8 groups of 32
    /// values: 4 code bytes + one u32 of sign bits (7 per 8-value group) with
    /// the scale index in bits 28..31.
    pub fn iq2xxs(name: &str, data: Vec<f32>, dims: &[usize]) -> Self {
        assert!(
            data.len().is_multiple_of(256),
            "iq2xxs test writer needs a multiple of 256 elements"
        );
        let mut out = Vec::with_capacity(data.len() / 256 * 66);
        for (b, chunk) in data.chunks_exact(256).enumerate() {
            // fp16 scale 2^-10 keeps decoded values ~±0.16.
            out.extend_from_slice(&half::f16::from_f32(1.0 / 1024.0).to_le_bytes());
            for ib32 in 0..8usize {
                let base = ib32 * 32;
                let mut lo = [0u8; 4];
                for l in 0..4usize {
                    let group = &chunk[base + l * 8..base + l * 8 + 8];
                    let sum: u32 = group.iter().map(|x| x.abs() as u32).sum::<u32>();
                    let code = ((ib32 * 53 + l * 97 + b * 13) as u32 + sum) % 256;
                    lo[l] = code as u8;
                }
                let mut hi: u32 = 0;
                for l in 0..4usize {
                    let group = &chunk[base + l * 8..base + l * 8 + 8];
                    let mut sbits: u8 = 0;
                    for (j, &v) in group.iter().enumerate().take(7) {
                        if v < 0.0 {
                            sbits |= 1 << j;
                        }
                    }
                    hi |= (sbits as u32) << (7 * l);
                }
                hi |= ((b % 16) as u32) << 28;
                out.extend_from_slice(&lo);
                out.extend_from_slice(&hi.to_le_bytes());
            }
        }
        Self {
            name: name.into(),
            dtype: DTYPE_IQ2_XXS,
            dims: dims.to_vec(),
            data: out,
        }
    }
}

fn value_type_id(v: &gguf_file::Value) -> u32 {
    match v {
        gguf_file::Value::U8(_) => 0,
        gguf_file::Value::I8(_) => 1,
        gguf_file::Value::U16(_) => 2,
        gguf_file::Value::I16(_) => 3,
        gguf_file::Value::U32(_) => 4,
        gguf_file::Value::I32(_) => 5,
        gguf_file::Value::F32(_) => 6,
        gguf_file::Value::Bool(_) => 7,
        gguf_file::Value::String(_) => 8,
        gguf_file::Value::Array(_) => 9,
        gguf_file::Value::U64(_) => 10,
        gguf_file::Value::I64(_) => 11,
        gguf_file::Value::F64(_) => 12,
    }
}

fn write_value(w: &mut impl std::io::Write, v: &gguf_file::Value) {
    let write_string = |w: &mut dyn std::io::Write, s: &str| {
        let b = s.as_bytes();
        w.write_all(&(b.len() as u64).to_le_bytes()).unwrap();
        w.write_all(b).unwrap();
    };
    match v {
        gguf_file::Value::U8(x) => w.write_all(&[*x]).unwrap(),
        gguf_file::Value::I8(x) => w.write_all(&[*x as u8]).unwrap(),
        gguf_file::Value::U16(x) => w.write_all(&x.to_le_bytes()).unwrap(),
        gguf_file::Value::I16(x) => w.write_all(&x.to_le_bytes()).unwrap(),
        gguf_file::Value::U32(x) => w.write_all(&x.to_le_bytes()).unwrap(),
        gguf_file::Value::I32(x) => w.write_all(&x.to_le_bytes()).unwrap(),
        gguf_file::Value::U64(x) => w.write_all(&x.to_le_bytes()).unwrap(),
        gguf_file::Value::I64(x) => w.write_all(&x.to_le_bytes()).unwrap(),
        gguf_file::Value::F32(x) => w.write_all(&x.to_le_bytes()).unwrap(),
        gguf_file::Value::F64(x) => w.write_all(&x.to_le_bytes()).unwrap(),
        gguf_file::Value::Bool(x) => w.write_all(&[u8::from(*x)]).unwrap(),
        gguf_file::Value::String(s) => write_string(w, s),
        gguf_file::Value::Array(a) => {
            let vt: u32 = if a.is_empty() {
                4
            } else {
                match a[0] {
                    gguf_file::Value::U8(_) => 0,
                    gguf_file::Value::I8(_) => 1,
                    gguf_file::Value::U16(_) => 2,
                    gguf_file::Value::I16(_) => 3,
                    gguf_file::Value::U32(_) => 4,
                    gguf_file::Value::I32(_) => 5,
                    gguf_file::Value::F32(_) => 6,
                    gguf_file::Value::Bool(_) => 7,
                    gguf_file::Value::String(_) => 8,
                    gguf_file::Value::U64(_) => 10,
                    gguf_file::Value::I64(_) => 11,
                    gguf_file::Value::F64(_) => 12,
                    _ => panic!("nested arrays unsupported"),
                }
            };
            w.write_all(&vt.to_le_bytes()).unwrap();
            w.write_all(&(a.len() as u64).to_le_bytes()).unwrap();
            for e in a {
                write_value(w, e);
            }
        }
    }
}

/// Write a GGUF in candle's exact on-disk layout, but for arbitrary dtypes.
pub fn write_raw_gguf(path: &Path, metadata: &[(String, gguf_file::Value)], tensors: &[RawTensor]) {
    let mut w = Vec::new();
    w.extend_from_slice(&0x4655_4747u32.to_le_bytes()); // "GGUF"
    w.extend_from_slice(&2u32.to_le_bytes()); // version 2
    w.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    w.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    let write_string = |w: &mut Vec<u8>, s: &str| {
        let b = s.as_bytes();
        w.extend_from_slice(&(b.len() as u64).to_le_bytes());
        w.extend_from_slice(b);
    };
    for (k, v) in metadata {
        write_string(&mut w, k);
        w.extend_from_slice(&value_type_id(v).to_le_bytes());
        write_value(&mut w, v);
    }
    // Tensor infos: dims reversed (GGUF order), 32-byte-aligned offsets.
    let mut offset = 0usize;
    let mut data_offsets = Vec::with_capacity(tensors.len());
    for t in tensors {
        write_string(&mut w, &t.name);
        w.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in t.dims.iter().rev() {
            w.extend_from_slice(&(*d as u64).to_le_bytes());
        }
        w.extend_from_slice(&t.dtype.to_le_bytes());
        w.extend_from_slice(&(offset as u64).to_le_bytes());
        let size = t.data.len();
        let padding = 31 - (31 + size) % 32;
        data_offsets.push(offset);
        offset += size + padding;
    }
    // Header padded to 32 bytes before the data region.
    let padding = 31 - (31 + w.len()) % 32;
    w.resize(w.len() + padding, 0u8);
    let data_start = w.len();
    for (t, &off) in tensors.iter().zip(data_offsets.iter()) {
        assert_eq!(
            w.len() - data_start,
            off,
            "data offsets must be relative to the aligned data start"
        );
        w.extend_from_slice(&t.data);
        let padding = 31 - (31 + t.data.len()) % 32;
        w.resize(w.len() + padding, 0u8);
    }
    std::fs::write(path, w).unwrap();
}

/// Write a tiny but structurally valid `deepseek4` GGUF exercising the
/// dtypes candle cannot represent: IQ2_XXS routed experts and an I32
/// tid2eid table in the hash layer.
/// Options controlling which tensors the tiny `deepseek4` writer emits.
#[derive(Default, Clone, Copy)]
pub struct TinyDeepseek4Opts {
    /// Also emit `output.weight` as IQ2_XXS (a dtype candle cannot name).
    pub iq2xxs_output: bool,
    /// Layer 0 is a CSA layer (compressor + lightning indexer tensors).
    pub compress: bool,
    /// Layer 1 is an HCA layer (ratio-128 compressor, no indexer) and the
    /// context is long enough to cross two of its blocks.
    pub hca: bool,
    /// Emit K-quant (Q4_K) weights for the attention-KV and shared-expert
    /// projections instead of F16 — exercises the K-quant decode path on
    /// both the mmap and streamed loaders.
    pub kquant_weights: bool,
    /// Use only dtypes candle can name (Q8_0 experts, F32 id table instead of
    /// I32) so the model loads through `ModelWeights::from_gguf`, whose
    /// streamed entry point has no raw header.
    pub candle_only: bool,
    /// Store the routed down projections as Q2_K with a 256-wide expert
    /// (the real V4-Flash layout: IQ2_XXS gate/up, Q2_K down), instead of
    /// Q8_0 with a 128-wide one.
    pub q2k_down: bool,
    /// Override routed intermediate width for multi-block shard fixtures.
    pub expert_width: Option<usize>,
    /// Store the hash layers' routed experts as MXFP4, as the released V4
    /// GGUFs store their first layers' experts.  MXFP4 is a format only the
    /// host decodes, so a device expert cache must leave these on the host.
    pub mxfp4_hash_experts: bool,
    /// Emit a `deepseek41` file with **no `output.weight`** — the head is tied to
    /// `token_embd` exactly as DeepSeek-V4.1-Flash ships.  Only meaningful with
    /// `v41: true`.
    pub v41_tied_head: bool,
    pub router_shape: Option<[usize; 2]>,
    pub router_bias_shape: Option<&'static [usize]>,
    pub router_nonfinite: Option<f32>,
    pub ref41_dtype_mix: bool,
    /// Write a `deepseek41` (DeepSeek-V4.1) file instead: 4 layers with
    /// compress ratios [2, 2, 1, 0] — layer 0 a gated ratio-2 source that
    /// owns the index keys and scores top-k, layer 1 a reader that scores
    /// layer 0's keys (and carries the engram), layer 2 a gateless ratio-1
    /// source owning its keys, layer 3 window-only — no hyper-connection
    /// head, no hash layers, randomized norms.
    pub v41: bool,
    /// Packed attention output for native grouped projection coverage.
    pub grouped_q8: bool,
}

pub fn write_tiny_deepseek4_gguf(path: &Path) {
    write_tiny_deepseek4_gguf_opts(path, TinyDeepseek4Opts::default());
}

/// The tiny `deepseek41` (DeepSeek-V4.1) fixture; see [`TinyDeepseek4Opts::v41`].
pub fn write_tiny_deepseek41_gguf(path: &Path) {
    write_tiny_deepseek4_gguf_opts(
        path,
        TinyDeepseek4Opts {
            v41: true,
            ..Default::default()
        },
    );
}

/// The tiny `deepseek41` fixture with **no `output.weight`** — the head tied to
/// `token_embd`, which is how DeepSeek-V4.1-Flash actually ships.
pub fn write_tiny_deepseek41_gguf_tied(path: &Path) {
    write_tiny_deepseek4_gguf_opts(
        path,
        TinyDeepseek4Opts {
            v41: true,
            v41_tied_head: true,
            ..Default::default()
        },
    );
}

/// Like [`write_tiny_deepseek4_gguf`], but also emits `output.weight` as an
/// IQ2_XXS tensor (a dtype candle cannot name) so callers can verify the
/// loader's raw-header-aware presence check picks it up instead of silently
/// tying the output head to the input embeddings.
pub fn write_tiny_deepseek4_gguf_iq2xxs_output(path: &Path) {
    write_tiny_deepseek4_gguf_opts(
        path,
        TinyDeepseek4Opts {
            iq2xxs_output: true,
            ..Default::default()
        },
    );
}

/// Like [`write_tiny_deepseek4_gguf`], but layer 0 is a CSA layer
/// (`compress_ratios = [4, 0]`): emits the main compressor + lightning
/// indexer tensors so the compressed-KV cache write path (scatter into
/// `comp`/`lid`) is exercised by forward passes that span a full block.
pub fn write_tiny_deepseek4_gguf_compress(path: &Path) {
    write_tiny_deepseek4_gguf_opts(
        path,
        TinyDeepseek4Opts {
            compress: true,
            ..Default::default()
        },
    );
}

/// Like [`write_tiny_deepseek4_gguf_compress`], and layer 1 is an HCA layer
/// (`compress_ratios = [4, 128]`); the 512-token context lets prompts
/// cross the ratio-128 block boundary the real model crosses past 128 tokens.
pub fn write_tiny_deepseek4_gguf_compress_hca(path: &Path) {
    write_tiny_deepseek4_gguf_opts(
        path,
        TinyDeepseek4Opts {
            compress: true,
            hca: true,
            ..Default::default()
        },
    );
}

/// Like [`write_tiny_deepseek4_gguf`], but the attention-KV projection and
/// the shared-expert gate/up projections are Q4_K instead of F16.
pub fn write_tiny_deepseek4_gguf_kquant(path: &Path) {
    write_tiny_deepseek4_gguf_opts(
        path,
        TinyDeepseek4Opts {
            kquant_weights: true,
            ..Default::default()
        },
    );
}

/// Like [`write_tiny_deepseek4_gguf`], but every tensor uses a dtype candle's
/// `GgmlDType` can name (routed experts Q8_0 instead of IQ2_XXS, id table F32
/// instead of I32) so the file also loads through `ModelWeights::from_gguf`
/// (no raw header).
/// Like [`write_tiny_deepseek4_gguf`] with the real V4-Flash expert layout:
/// IQ2_XXS gate/up and a Q2_K down projection over a 256-wide expert.
pub fn write_tiny_deepseek4_gguf_q2k_down(path: &Path) {
    write_tiny_deepseek4_gguf_opts(
        path,
        TinyDeepseek4Opts {
            q2k_down: true,
            ..Default::default()
        },
    );
}

pub fn write_tiny_deepseek4_gguf_candle_only(path: &Path) {
    write_tiny_deepseek4_gguf_opts(
        path,
        TinyDeepseek4Opts {
            candle_only: true,
            ..Default::default()
        },
    );
}

pub fn write_tiny_deepseek4_gguf_opts(path: &Path, opts: TinyDeepseek4Opts) {
    let TinyDeepseek4Opts {
        router_shape,
        router_bias_shape,
        router_nonfinite,
        ref41_dtype_mix,
        v41_tied_head,
        iq2xxs_output,
        compress,
        hca,
        kquant_weights,
        grouped_q8,
        candle_only,
        q2k_down,
        expert_width,
        mxfp4_hash_experts,
        v41,
    } = opts;
    let arch = if v41 { "deepseek41" } else { "deepseek4" };
    const VOCAB: usize = 16;
    // EMB must be a multiple of the IQ2_XXS block size (256): each expert's
    // in-dimension is EMB, and candle requires the innermost dim of a QTensor
    // to be block-aligned.  The real DeepSeek-V4-Flash files satisfy this
    // with EMB = 4096.
    const EMB: usize = 256;
    let nlayer: usize = if v41 { 4 } else { 2 };
    const NHEAD: usize = 4;
    const HEAD_DIM: usize = 16;
    const ROPE_DIM: usize = 8;
    const Q_LORA: usize = 8;
    const O_GROUPS: usize = 2;
    const O_LORA: usize = 4;
    const NE: usize = 8;
    // Expert ffn width (out of gate/up, in of down): 256 so a Q2_K down
    // projection has a block-aligned contraction dim, 128 otherwise.
    let nfe: usize = expert_width.unwrap_or(if q2k_down || ref41_dtype_mix { 256 } else { 128 });
    const NUSED: usize = 2;
    const N_SHARED: usize = 1;
    const HC: usize = 2;
    let n_hash: usize = if v41 { 0 } else { 1 };
    // Lightning indexer (CSA layers only).
    const INDEX_NHEAD: usize = 4;
    const INDEX_HD: usize = 16;

    let u32v = |v: u32| gguf_file::Value::U32(v);
    let f32v = |v: f32| gguf_file::Value::F32(v);
    let key = |s: &str| format!("{arch}.{s}");
    let ratios: Vec<u32> = if v41 {
        vec![2, 2, 1, 0]
    } else {
        vec![if compress { 4 } else { 0 }, if hca { 128 } else { 0 }]
    };
    let mut metadata: Vec<(String, gguf_file::Value)> = vec![
        (
            "general.architecture".to_string(),
            gguf_file::Value::String(arch.to_string()),
        ),
        (
            "general.name".to_string(),
            gguf_file::Value::String(if v41 { "DeepSeek-V4.1" } else { "DeepSeek-V4" }.to_string()),
        ),
        (key("block_count"), u32v(nlayer as u32)),
        (key("attention.head_count"), u32v(NHEAD as u32)),
        (key("embedding_length"), u32v(EMB as u32)),
        (key("attention.layer_norm_rms_epsilon"), f32v(1e-5)),
        (key("attention.q_lora_rank"), u32v(Q_LORA as u32)),
        (key("attention.key_length"), u32v(HEAD_DIM as u32)),
        (key("rope.dimension_count"), u32v(ROPE_DIM as u32)),
        (
            key("attention.compress_ratios"),
            gguf_file::Value::Array(ratios.iter().map(|&r| u32v(r)).collect()),
        ),
        (key("attention.sliding_window"), u32v(8)),
        (key("attention.output_group_count"), u32v(O_GROUPS as u32)),
        (key("attention.output_lora_rank"), u32v(O_LORA as u32)),
        (key("hyper_connection.count"), u32v(HC as u32)),
        (key("hyper_connection.sinkhorn_iterations"), u32v(2)),
        (key("hyper_connection.epsilon"), f32v(1e-6)),
        (key("expert_count"), u32v(NE as u32)),
        (key("expert_used_count"), u32v(NUSED as u32)),
        (key("expert_shared_count"), u32v(N_SHARED as u32)),
        (key("hash_layer_count"), u32v(n_hash as u32)),
        (key("expert_weights_scale"), f32v(1.0)),
        (key("expert_gating_func"), u32v(2)),
        (key("rope.freq_base"), f32v(10_000.0)),
        // 512-token context: long-prefill engine tests (chunked vs single,
        // KV continuation) need headroom beyond the old 32-token cap.
        (key("context_length"), u32v(512)),
        ("tokenizer.ggml.eos_token_id".to_string(), u32v(3)),
        ("tokenizer.ggml.bos_token_id".to_string(), u32v(3)),
        ("tokenizer.ggml.unknown_token_id".to_string(), u32v(0)),
        (
            "tokenizer.ggml.model".to_string(),
            gguf_file::Value::String("llama".to_string()),
        ),
        (
            "tokenizer.ggml.tokens".to_string(),
            gguf_file::Value::Array(
                [
                    "<unk>", "hello", "world", "</s>", "a", "b", "c", "d", "e", "f", "g", "h", "i",
                    "j", "k", "l",
                ]
                .iter()
                .map(|s| gguf_file::Value::String(s.to_string()))
                .collect(),
            ),
        ),
        (
            "tokenizer.ggml.scores".to_string(),
            gguf_file::Value::Array(
                (0..16)
                    .map(|i| gguf_file::Value::F32(-(i as f32)))
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.token_type".to_string(),
            gguf_file::Value::Array(
                [2, 1, 1, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
                    .iter()
                    .map(|&t| gguf_file::Value::I32(t))
                    .collect(),
            ),
        ),
    ];
    if compress || v41 {
        metadata.extend([
            (
                key("attention.indexer.head_count"),
                u32v(INDEX_NHEAD as u32),
            ),
            (key("attention.indexer.key_length"), u32v(INDEX_HD as u32)),
            (key("attention.indexer.top_k"), u32v(2)),
        ]);
    }
    // Engram on layer 1: 3-grams, 2 heads per n-gram, 16-wide rows.
    const ENGRAM_KEY: usize = 16;
    let engram_primes: [u64; 4] = [5, 7, 11, 13];
    let engram_rows = engram_primes.iter().sum::<u64>() as usize;
    if v41 {
        let u64s = |v: &[u64]| gguf_file::Value::Array(v.iter().map(|&x| gguf_file::Value::U64(x)).collect());
        let offsets: Vec<u64> = engram_primes
            .iter()
            .scan(0, |acc, &p| {
                let o = *acc;
                *acc += p;
                Some(o)
            })
            .collect();
        metadata.extend([
            (key("attention.compress_rope_freq_base"), f32v(40_000.0)),
            (key("engram.layer_ids"), gguf_file::Value::Array(vec![gguf_file::Value::I32(1)])),
            (key("engram.head_count"), u32v(2)),
            (key("engram.key_length"), u32v(ENGRAM_KEY as u32)),
            (key("engram.max_ngram_size"), u32v(3)),
            (key("engram.multipliers"), u64s(&[1_000_003, 2_000_029, 3_000_017])),
            (key("engram.primes"), u64s(&engram_primes)),
            (key("engram.offsets"), u64s(&offsets)),
            // Case folding: tokens 4..=15 map pairwise onto one id.
            (
                key("engram.token_map"),
                gguf_file::Value::Array((0..VOCAB as i32).map(|t| gguf_file::Value::I32(if t < 4 { t } else { 4 + (t - 4) / 2 })).collect()),
            ),
            (key("engram.pad_id"), u32v(2)),
        ]);
    }

    // Norm gammas: ones for V4 (as it always was), randomized for V4.1 so a
    // misplaced norm moves the logits.
    let mut norm_seed = 500u32;
    let mut ones = |n: usize| {
        norm_seed += 1;
        if v41 {
            weights(n, norm_seed).iter().map(|w| 1.0 + 3.0 * w).collect()
        } else {
            vec![1.0f32; n]
        }
    };
    let mut seed = 10u32;
    let mut next = |n: usize| {
        seed = seed.wrapping_add(7).wrapping_mul(2_654_435_761) | 1;
        weights(n, seed)
    };

    let mut tensors: Vec<RawTensor> = vec![
        if ref41_dtype_mix {
            let tensor = Tensor::from_vec(weights(VOCAB * EMB, 1), (VOCAB, EMB), &Device::Cpu).unwrap();
            let quantized = QTensor::quantize(&tensor, GgmlDType::Q6K).unwrap();
            RawTensor {
                name: "token_embd.weight".into(),
                dtype: DTYPE_Q6_K,
                dims: vec![VOCAB, EMB],
                data: quantized.data().unwrap().to_vec(),
            }
        } else {
            RawTensor::f16("token_embd.weight", weights(VOCAB * EMB, 1), &[VOCAB, EMB])
        },
        RawTensor::f32("output_norm.weight", ones(EMB), &[EMB]),
    ];
    if v41 {
        // DeepSeek-V4.1-Flash ships no output.weight: the head is the tied
        // embedding.  When asked for that shape, omit it here so the loader's
        // tied-head path is what gets exercised.
        if !v41_tied_head {
            tensors.push(RawTensor::f16("output.weight", weights(VOCAB * EMB, 2), &[VOCAB, EMB]));
        }
    } else {
        tensors.extend([
            RawTensor::f16(
                "output_hc_fn.weight",
                next(HC * (HC * EMB)),
                &[HC, HC * EMB],
            ),
            RawTensor::f32("output_hc_base.weight", vec![1.0; HC], &[HC]),
            RawTensor::f32("output_hc_scale.weight", vec![1.0; HC], &[HC]),
        ]);
    }
    let o_group_dim = (NHEAD / O_GROUPS) * HEAD_DIM;
    for i in 0..nlayer {
        let p = format!("blk.{i}");
        tensors.push(RawTensor::f32(
            &format!("{p}.attn_norm.weight"),
            ones(EMB),
            &[EMB],
        ));
        tensors.push(RawTensor::f32(
            &format!("{p}.ffn_norm.weight"),
            ones(EMB),
            &[EMB],
        ));
        tensors.push(RawTensor::f16(
            &format!("{p}.attn_q_a.weight"),
            next(Q_LORA * EMB),
            &[Q_LORA, EMB],
        ));
        tensors.push(RawTensor::f32(
            &format!("{p}.attn_q_a_norm.weight"),
            ones(Q_LORA),
            &[Q_LORA],
        ));
        tensors.push(RawTensor::f16(
            &format!("{p}.attn_q_b.weight"),
            next(NHEAD * HEAD_DIM * Q_LORA),
            &[NHEAD * HEAD_DIM, Q_LORA],
        ));
        // Q4_K needs the innermost dim (the matmul contraction dim) to be a
        // multiple of QK_K = 256; EMB = 256 satisfies it.
        let kv_data = next(HEAD_DIM * EMB);
        tensors.push(if kquant_weights {
            RawTensor::q4k(&format!("{p}.attn_kv.weight"), kv_data, &[HEAD_DIM, EMB])
        } else {
            RawTensor::f16(&format!("{p}.attn_kv.weight"), kv_data, &[HEAD_DIM, EMB])
        });
        tensors.push(RawTensor::f32(
            &format!("{p}.attn_kv_a_norm.weight"),
            ones(HEAD_DIM),
            &[HEAD_DIM],
        ));
        let oa = next(O_GROUPS * O_LORA * o_group_dim);
        tensors.push(if grouped_q8 {
            RawTensor::q8_0(&format!("{p}.attn_output_a.weight"), oa, &[O_GROUPS * O_LORA, o_group_dim])
        } else {
            RawTensor::f16(&format!("{p}.attn_output_a.weight"), oa, &[O_GROUPS * O_LORA, o_group_dim])
        });
        tensors.push(RawTensor::f16(
            &format!("{p}.attn_output_b.weight"),
            next(EMB * O_GROUPS * O_LORA),
            &[EMB, O_GROUPS * O_LORA],
        ));
        tensors.push(RawTensor::f32(
            &format!("{p}.attn_sinks.weight"),
            if v41 { next(NHEAD) } else { vec![1.0; NHEAD] },
            &[NHEAD],
        ));

        if v41 {
            // Sources: layers 0 (ratio 2, gated) and 2 (ratio 1, no gate).
            if i == 0 || i == 2 {
                tensors.push(RawTensor::f16(
                    &format!("{p}.attn_compressor_kv.weight"),
                    next(HEAD_DIM * EMB),
                    &[HEAD_DIM, EMB],
                ));
                if i == 0 {
                    tensors.push(RawTensor::f16(
                        &format!("{p}.attn_compressor_gate.weight"),
                        next(HEAD_DIM * EMB),
                        &[HEAD_DIM, EMB],
                    ));
                }
                tensors.push(RawTensor::f32(
                    &format!("{p}.attn_compressor_norm.weight"),
                    ones(HEAD_DIM),
                    &[HEAD_DIM],
                ));
                // Index-key owners.
                tensors.push(RawTensor::f16(
                    &format!("{p}.indexer.attn_k.weight"),
                    next(INDEX_HD * HEAD_DIM),
                    &[INDEX_HD, HEAD_DIM],
                ));
                tensors.push(RawTensor::f32(
                    &format!("{p}.indexer.k_norm.weight"),
                    ones(INDEX_HD),
                    &[INDEX_HD],
                ));
            }
            // Index sources: every compressed layer but none of the window-only one.
            if i < 3 {
                tensors.push(RawTensor::f16(
                    &format!("{p}.indexer.proj.weight"),
                    next(INDEX_NHEAD * EMB),
                    &[INDEX_NHEAD, EMB],
                ));
                tensors.push(RawTensor::f16(
                    &format!("{p}.indexer.attn_q_b.weight"),
                    next(INDEX_NHEAD * INDEX_HD * Q_LORA),
                    &[INDEX_NHEAD * INDEX_HD, Q_LORA],
                ));
            }
            if i == 1 {
                let n_cols = 4;
                tensors.push(RawTensor::f16(
                    &format!("{p}.engram_embd.weight"),
                    next(engram_rows * ENGRAM_KEY),
                    &[engram_rows, ENGRAM_KEY],
                ));
                tensors.push(RawTensor::f16(
                    &format!("{p}.engram_wkv.weight"),
                    next((HC + 1) * EMB * n_cols * ENGRAM_KEY),
                    &[(HC + 1) * EMB, n_cols * ENGRAM_KEY],
                ));
                tensors.push(RawTensor::f32(&format!("{p}.engram_q.weight"), ones(HC * EMB), &[HC, EMB]));
                tensors.push(RawTensor::f32(&format!("{p}.engram_k.weight"), ones(HC * EMB), &[HC, EMB]));
            }
        }

        // CSA layer 0: main compressor + lightning indexer (and its own
        // ratio-4 compressor).  Both write their caches with a scatter whose
        // index is a broadcast view — see `deepseek4_compressed_layers_write_their_caches`.
        if compress && i == 0 {
            let cdim = 2 * HEAD_DIM; // coff=2 for CSA
            tensors.push(RawTensor::f16(
                &format!("{p}.attn_compressor_kv.weight"),
                next(cdim * EMB),
                &[cdim, EMB],
            ));
            tensors.push(RawTensor::f16(
                &format!("{p}.attn_compressor_gate.weight"),
                next(cdim * EMB),
                &[cdim, EMB],
            ));
            tensors.push(RawTensor::f32(
                &format!("{p}.attn_compressor_ape.weight"),
                next(4 * cdim),
                &[4, cdim],
            ));
            tensors.push(RawTensor::f32(
                &format!("{p}.attn_compressor_norm.weight"),
                ones(HEAD_DIM),
                &[HEAD_DIM],
            ));
            tensors.push(RawTensor::f16(
                &format!("{p}.indexer.proj.weight"),
                next(INDEX_NHEAD * EMB),
                &[INDEX_NHEAD, EMB],
            ));
            tensors.push(RawTensor::f16(
                &format!("{p}.indexer.attn_q_b.weight"),
                next(INDEX_NHEAD * INDEX_HD * Q_LORA),
                &[INDEX_NHEAD * INDEX_HD, Q_LORA],
            ));
            let icdim = 2 * INDEX_HD;
            tensors.push(RawTensor::f16(
                &format!("{p}.indexer_compressor_kv.weight"),
                next(icdim * EMB),
                &[icdim, EMB],
            ));
            tensors.push(RawTensor::f16(
                &format!("{p}.indexer_compressor_gate.weight"),
                next(icdim * EMB),
                &[icdim, EMB],
            ));
            tensors.push(RawTensor::f32(
                &format!("{p}.indexer_compressor_ape.weight"),
                next(4 * icdim),
                &[4, icdim],
            ));
            tensors.push(RawTensor::f32(
                &format!("{p}.indexer_compressor_norm.weight"),
                ones(INDEX_HD),
                &[INDEX_HD],
            ));
        }

        // HCA layer 1: a ratio-128 compressor (coff = 1), no indexer.
        if hca && i == 1 {
            tensors.push(RawTensor::f16(
                &format!("{p}.attn_compressor_kv.weight"),
                next(HEAD_DIM * EMB),
                &[HEAD_DIM, EMB],
            ));
            tensors.push(RawTensor::f16(
                &format!("{p}.attn_compressor_gate.weight"),
                next(HEAD_DIM * EMB),
                &[HEAD_DIM, EMB],
            ));
            tensors.push(RawTensor::f32(
                &format!("{p}.attn_compressor_ape.weight"),
                next(128 * HEAD_DIM),
                &[128, HEAD_DIM],
            ));
            tensors.push(RawTensor::f32(
                &format!("{p}.attn_compressor_norm.weight"),
                ones(HEAD_DIM),
                &[HEAD_DIM],
            ));
        }

        // MoE: routed experts (IQ2_XXS gate/up, Q8_0 down) + shared expert.
        let shape = router_shape.unwrap_or([NE, EMB]);
        let mut router = next(shape.iter().product());
        if i == 1 {
            if let Some(value) = router_nonfinite {
                router.fill(value);
            }
        }
        let name = format!("{p}.ffn_gate_inp.weight");
        tensors.push(if ref41_dtype_mix {
            RawTensor {
                name,
                dtype: DTYPE_BF16,
                dims: shape.to_vec(),
                data: router.iter().flat_map(|value| half::bf16::from_f32(*value).to_le_bytes()).collect(),
            }
        } else {
            RawTensor::f32(&name, router, &shape)
        });
        if i >= n_hash {
            let shape = router_bias_shape.as_deref().unwrap_or(&[NE]);
            tensors.push(RawTensor::f32(
                &format!("{p}.exp_probs_b.bias"),
                next(shape.iter().product()),
                shape,
            ));
        }
        let gate_up = next(NE * nfe * EMB);
        let up = next(NE * nfe * EMB);
        let down = next(NE * nfe * EMB);
        // `candle_only` uses Q8_0 for the routed experts so the whole file
        // stays loadable without the raw header (IQ2_XXS is not a dtype
        // candle's `Content` can carry).
        let mxfp4 = mxfp4_hash_experts && i < n_hash;
        let exps = |name: &str, data: Vec<f32>| {
            if mxfp4 {
                let seed: Vec<f32> = data.iter().cycle().take(data.len() / 32 * 17).copied().collect();
                RawTensor::mxfp4(name, &mxfp4_blocks(&seed), &[NE, nfe, EMB])
            } else if ref41_dtype_mix {
                let tensor = Tensor::from_vec(data, (NE, nfe, EMB), &Device::Cpu).unwrap();
                let quantized = QTensor::quantize(&tensor, GgmlDType::Q3K).unwrap();
                RawTensor {
                    name: name.into(),
                    dtype: DTYPE_Q3_K,
                    dims: vec![NE, nfe, EMB],
                    data: quantized.data().unwrap().to_vec(),
                }
            } else if candle_only {
                RawTensor::q8_0(name, data, &[NE, nfe, EMB])
            } else {
                RawTensor::iq2xxs(name, data, &[NE, nfe, EMB])
            }
        };
        tensors.push(exps(&format!("{p}.ffn_gate_exps.weight"), gate_up));
        tensors.push(exps(&format!("{p}.ffn_up_exps.weight"), up));
        tensors.push(if mxfp4 {
            let seed: Vec<f32> = down.iter().cycle().take(down.len() / 32 * 17).copied().collect();
            RawTensor::mxfp4(&format!("{p}.ffn_down_exps.weight"), &mxfp4_blocks(&seed), &[NE, EMB, nfe])
        } else if q2k_down || ref41_dtype_mix {
            RawTensor::q2k(&format!("{p}.ffn_down_exps.weight"), down, &[NE, EMB, nfe])
        } else {
            RawTensor::q8_0(&format!("{p}.ffn_down_exps.weight"), down, &[NE, EMB, nfe])
        });
        // Shared expert: F16 normally, Q4_K in the k-quant variant (gate/up
        // have EMB = 256 as their contraction dim; down's is nfe = 128, so it
        // stays F16).
        let shexp = |name: &str, data: Vec<f32>| {
            if kquant_weights {
                RawTensor::q4k(name, data, &[nfe, EMB])
            } else {
                RawTensor::f16(name, data, &[nfe, EMB])
            }
        };
        tensors.push(shexp(
            &format!("{p}.ffn_gate_shexp.weight"),
            next(nfe * EMB),
        ));
        tensors.push(shexp(&format!("{p}.ffn_up_shexp.weight"), next(nfe * EMB)));
        tensors.push(RawTensor::f16(
            &format!("{p}.ffn_down_shexp.weight"),
            next(EMB * nfe),
            &[EMB, nfe],
        ));
        if i < n_hash {
            // Routed-id table: I32, [vocab, n_expert_used], ids in [0, NE).
            let ids: Vec<i32> = (0..VOCAB).map(|t| ((t * 3 + 1) % NE) as i32).collect();
            let ids = [ids.clone(), ids.clone()].concat();
            // `candle_only` writes the same values as F32 — the loader reads
            // either (I32 goes through the raw header, F32 through candle).
            if candle_only {
                let f32ids: Vec<f32> = ids.iter().map(|&v| v as f32).collect();
                tensors.push(RawTensor::f32(
                    &format!("{p}.ffn_gate_tid2eid.weight"),
                    f32ids,
                    &[VOCAB, NUSED],
                ));
            } else {
                tensors.push(RawTensor::i32(
                    &format!("{p}.ffn_gate_tid2eid.weight"),
                    ids,
                    &[VOCAB, NUSED],
                ));
            }
        }

        // Hyper-connection mixing: [hc*d] → [(2+hc)*hc], plus scale/base.
        let hc_out = (2 + HC) * HC;
        tensors.push(RawTensor::f16(
            &format!("{p}.hc_attn_fn.weight"),
            next(hc_out * HC * EMB),
            &[hc_out, HC * EMB],
        ));
        tensors.push(RawTensor::f32(
            &format!("{p}.hc_attn_base.weight"),
            next(hc_out),
            &[hc_out],
        ));
        let hc_scale = if v41 { vec![0.7, 1.3, 0.9] } else { vec![1.0, 1.0, 1.0] };
        tensors.push(RawTensor::f32(
            &format!("{p}.hc_attn_scale.weight"),
            hc_scale.clone(),
            &[3],
        ));
        tensors.push(RawTensor::f16(
            &format!("{p}.hc_ffn_fn.weight"),
            next(hc_out * HC * EMB),
            &[hc_out, HC * EMB],
        ));
        tensors.push(RawTensor::f32(
            &format!("{p}.hc_ffn_base.weight"),
            next(hc_out),
            &[hc_out],
        ));
        tensors.push(RawTensor::f32(
            &format!("{p}.hc_ffn_scale.weight"),
            hc_scale,
            &[3],
        ));
    }

    if iq2xxs_output {
        // Distinct from token_embd (seed 1) so the test can tell which head
        // was actually used.
        tensors.push(RawTensor::iq2xxs(
            "output.weight",
            weights(VOCAB * EMB, 999),
            &[VOCAB, EMB],
        ));
    }

    write_raw_gguf(path, &metadata, &tensors);
}

/// How [`write_tiny_bonsai_gguf`] stores its matrices.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BonsaiWeights {
    /// Bonsai's formats: Q1_0 embedding + attention, Q2_0 FFN + head.
    LowBit,
    /// The same values dequantized to F32 (a candle-readable twin).
    Dequantized,
}

/// Write a tiny `qwen3` GGUF in the layout Bonsai models ship: Q1_0
/// (1-bit) token embedding and attention projections, Q2_0 (2-bit) FFN and
/// output head, F32 norms.  Widths are block multiples (128-dim embedding,
/// 2 heads of 64, one KV head, 128-wide FFN, 2 layers).  With
/// [`BonsaiWeights::Dequantized`] every matrix holds exactly the values its
/// low-bit blocks decode to, stored as F32.
pub fn write_tiny_bonsai_gguf(path: &Path, weights_as: BonsaiWeights) {
    use joshua::low_bit::{blocks_as_bytes, quantize_q1_0, quantize_q2_0, BlockQ1_0, BlockQ2_0};
    use joshua::raw_block::{dequantize, RawBlock};
    const VOCAB: usize = 16;
    const EMB: usize = 128;
    const HD: usize = 64;
    const NFF: usize = 128;
    let (h, kv, n_layer) = (2usize, 1usize, 2usize);

    let arch = "qwen3";
    let key = |s: &str| format!("{arch}.{s}");
    let u32v = gguf_file::Value::U32;
    let metadata = vec![
        ("general.architecture".to_string(), gguf_file::Value::String(arch.into())),
        (key("attention.head_count"), u32v(h as u32)),
        (key("attention.head_count_kv"), u32v(kv as u32)),
        (key("block_count"), u32v(n_layer as u32)),
        (key("embedding_length"), u32v(EMB as u32)),
        (key("feed_forward_length"), u32v(NFF as u32)),
        (key("context_length"), u32v(512)),
        (key("attention.layer_norm_rms_epsilon"), gguf_file::Value::F32(1e-6)),
        (key("attention.key_length"), u32v(HD as u32)),
        (key("rope.freq_base"), gguf_file::Value::F32(1_000_000.0)),
    ];

    let mut seed = 0u32;
    let mut tensors = Vec::new();
    let mut matrix = |name: String, dims: &[usize], q1: bool| {
        seed += 1;
        let w = weights(dims.iter().product(), seed * 7919);
        let (dtype, bytes, decoded) = if q1 {
            let b = quantize_q1_0(&w);
            let mut d = vec![0f32; w.len()];
            dequantize(&b, &mut d).unwrap();
            (BlockQ1_0::GGML_TYPE, blocks_as_bytes(&b).to_vec(), d)
        } else {
            let b = quantize_q2_0(&w);
            let mut d = vec![0f32; w.len()];
            dequantize(&b, &mut d).unwrap();
            (BlockQ2_0::GGML_TYPE, blocks_as_bytes(&b).to_vec(), d)
        };
        tensors.push(match weights_as {
            BonsaiWeights::LowBit => RawTensor {
                name,
                dtype,
                dims: dims.to_vec(),
                data: bytes,
            },
            BonsaiWeights::Dequantized => RawTensor::f32(&name, decoded, dims),
        });
    };
    matrix("token_embd.weight".into(), &[VOCAB, EMB], true);
    for l in 0..n_layer {
        let p = |n: &str| format!("blk.{l}.{n}.weight");
        matrix(p("attn_q"), &[h * HD, EMB], true);
        matrix(p("attn_k"), &[kv * HD, EMB], true);
        matrix(p("attn_v"), &[kv * HD, EMB], true);
        matrix(p("attn_output"), &[EMB, h * HD], true);
        matrix(p("ffn_gate"), &[NFF, EMB], false);
        matrix(p("ffn_up"), &[NFF, EMB], false);
        matrix(p("ffn_down"), &[EMB, NFF], false);
    }
    matrix("output.weight".into(), &[VOCAB, EMB], false);
    let norm = |name: String, n: usize, seed: u32| {
        RawTensor::f32(&name, weights(n, seed).iter().map(|v| 1.0 + 5.0 * v).collect(), &[n])
    };
    for l in 0..n_layer {
        tensors.push(norm(format!("blk.{l}.attn_norm.weight"), EMB, 101 + l as u32));
        tensors.push(norm(format!("blk.{l}.ffn_norm.weight"), EMB, 201 + l as u32));
        tensors.push(norm(format!("blk.{l}.attn_q_norm.weight"), HD, 301 + l as u32));
        tensors.push(norm(format!("blk.{l}.attn_k_norm.weight"), HD, 401 + l as u32));
    }
    tensors.push(norm("output_norm.weight".into(), EMB, 501));
    write_raw_gguf(path, &metadata, &tensors);
}

/// [`TOKENIZER_JSON`] with ids 14 and 15 as Qwen3-style `<think>` /
/// `</think>` added tokens (not `special`, like Qwen3's).
pub const THINK_TOKENIZER_JSON: &str = r#"{
    "version": "1.0",
    "truncation": null,
    "padding": null,
    "added_tokens": [
        {"id": 3, "content": "</s>", "single_word": false, "lstrip": false,
         "rstrip": false, "normalized": false, "special": true},
        {"id": 14, "content": "<think>", "single_word": false, "lstrip": false,
         "rstrip": false, "normalized": false, "special": false},
        {"id": 15, "content": "</think>", "single_word": false, "lstrip": false,
         "rstrip": false, "normalized": false, "special": false}
    ],
    "normalizer": null,
    "pre_tokenizer": {"type": "Whitespace"},
    "post_processor": null,
    "decoder": null,
    "model": {
        "type": "WordLevel",
        "vocab": {"<unk>": 0, "hello": 1, "world": 2, "</s>": 3,
                  "a": 4, "b": 5, "c": 6, "d": 7, "e": 8, "f": 9,
                  "g": 10, "h": 11, "i": 12, "j": 13, "<think>": 14, "</think>": 15},
        "unk_token": "<unk>"
    }
}"#;

/// A chat template that opens the reasoning block in its generation
/// prompt, as DeepSeek-R1's does.
pub const THINK_TEMPLATE: &str = "{% for message in messages %}hello {{ message.content }} \
     {% endfor %}{% if add_generation_prompt %}world <think>{% endif %}";

/// A model directory holding the tiny llama GGUF with
/// [`THINK_TOKENIZER_JSON`]; load it with [`THINK_TEMPLATE`] for a
/// reasoning model.
pub fn think_model_dir(name: &str) -> PathBuf {
    let dir = model_dir(name);
    std::fs::write(dir.join("tokenizer.json"), THINK_TOKENIZER_JSON).unwrap();
    write_tiny_llama_gguf(&dir.join("model.gguf"));
    dir
}

/// Rewrite `path` with a different `tokenizer.chat_template`, keeping every
/// other metadata entry and tensor.
pub fn replace_chat_template(path: &Path, template: &str) {
    let mut file = std::fs::File::open(path).unwrap();
    let content = gguf_file::Content::read(&mut file).unwrap();
    let mut metadata = content.metadata.clone();
    metadata.insert(
        "tokenizer.chat_template".to_string(),
        gguf_file::Value::String(template.to_string()),
    );
    let tensors: Vec<(String, _)> = content
        .tensor_infos
        .keys()
        .map(|name| {
            let t = content.tensor(&mut file, name, &Device::Cpu).unwrap();
            (name.clone(), t)
        })
        .collect();
    drop(file);
    let metadata_refs: Vec<(&str, &gguf_file::Value)> =
        metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let tensor_refs: Vec<(&str, &_)> = tensors.iter().map(|(k, t)| (k.as_str(), t)).collect();
    let mut out = std::fs::File::create(path).unwrap();
    gguf_file::write(&mut out, &metadata_refs, &tensor_refs).unwrap();
}

/// Create a fresh model directory under the target tmp area.
pub fn model_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir()
        .join("joshua-tests")
        .join(format!("{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("tokenizer.json"), TOKENIZER_JSON).unwrap();
    dir
}

/// Write a tiny `llama` (served by candle's stock loader) or `qwen3`
/// (Joshua's native Qwen loader) GGUF whose every matrix — token embedding,
/// attention and FFN projections, output head — is in raw block format
/// `dtype` ([`joshua::raw_block::synthetic_bytes`]), with F32 norms.  With
/// `decoded` each matrix instead holds exactly the values its blocks decode
/// to, stored as F32: the same model in a format candle reads natively.
/// Widths are 256 so every format's block divides every row.
pub fn write_tiny_raw_format_gguf(path: &Path, arch: &str, dtype: u32, decoded: bool) {
    const VOCAB: usize = 16;
    const EMB: usize = 256;
    const HD: usize = 64;
    const NFF: usize = 256;
    let (h, kv) = (4usize, 2usize);
    let key = |s: &str| format!("{arch}.{s}");
    let u32v = gguf_file::Value::U32;
    let mut metadata = vec![
        ("general.architecture".to_string(), gguf_file::Value::String(arch.into())),
        (key("attention.head_count"), u32v(h as u32)),
        (key("attention.head_count_kv"), u32v(kv as u32)),
        (key("block_count"), u32v(1)),
        (key("embedding_length"), u32v(EMB as u32)),
        (key("feed_forward_length"), u32v(NFF as u32)),
        (key("context_length"), u32v(512)),
        (key("attention.layer_norm_rms_epsilon"), gguf_file::Value::F32(1e-5)),
        (key("attention.key_length"), u32v(HD as u32)),
        (key("rope.dimension_count"), u32v(HD as u32)),
        (key("rope.freq_base"), gguf_file::Value::F32(10_000.0)),
    ];
    metadata.extend(tiny_tokenizer_metadata());

    let (qk, _) = joshua::raw_block::layout(dtype).expect("a raw block format");
    let mut seed = 0u32;
    let mut matrix = |name: &str, dims: &[usize]| {
        seed += 1;
        let n = dims.iter().product::<usize>();
        let bytes = joshua::raw_block::synthetic_bytes(dtype, n / qk, seed).unwrap();
        if decoded {
            let values =
                joshua::with_raw_block!(dtype, B => joshua::raw_block::decode_bytes::<B>(&bytes, n).unwrap()).unwrap();
            RawTensor::f32(name, values, dims)
        } else {
            RawTensor { name: name.into(), dtype, dims: dims.to_vec(), data: bytes }
        }
    };
    let mut tensors = vec![
        matrix("token_embd.weight", &[VOCAB, EMB]),
        matrix("output.weight", &[VOCAB, EMB]),
        matrix("blk.0.attn_q.weight", &[h * HD, EMB]),
        matrix("blk.0.attn_k.weight", &[kv * HD, EMB]),
        matrix("blk.0.attn_v.weight", &[kv * HD, EMB]),
        matrix("blk.0.attn_output.weight", &[EMB, h * HD]),
        matrix("blk.0.ffn_gate.weight", &[NFF, EMB]),
        matrix("blk.0.ffn_up.weight", &[NFF, EMB]),
        matrix("blk.0.ffn_down.weight", &[EMB, NFF]),
    ];
    let norm = |name: &str, n: usize, seed: u32| {
        RawTensor::f32(name, weights(n, seed).iter().map(|v| 1.0 + 5.0 * v).collect(), &[n])
    };
    tensors.push(norm("output_norm.weight", EMB, 11));
    tensors.push(norm("blk.0.attn_norm.weight", EMB, 12));
    tensors.push(norm("blk.0.ffn_norm.weight", EMB, 13));
    if arch == "qwen3" {
        tensors.push(norm("blk.0.attn_q_norm.weight", HD, 14));
        tensors.push(norm("blk.0.attn_k_norm.weight", HD, 15));
    }
    write_raw_gguf(path, &metadata, &tensors);
}

/// A tiny `nemotron_h` GGUF — the hybrid Mamba-2 / Transformer-MoE shape of
/// NVIDIA Nemotron 3.5, in miniature.
///
/// Five layers, one of each kind the loader has to dispatch on:
/// `mamba`, `moe`, `mamba`, `attention`, `moe`.  The dimensions are the
/// smallest that keep the real arithmetic meaningful: `d_state` 4, `d_conv` 4,
/// `n_group` 2, 4 SSM heads of width 4, 4 routed experts with top-2.
pub fn write_tiny_nemotron_h_gguf(path: &Path) {
    write_nemotron_h_gguf(path, NemotronTiny::default())
}

/// Exactly which Nemotron-H fixture to write.  The defaults are the shipped
/// tiny model; the knobs exist so tests can build the variants a real GGUF
/// may use (scalar per-layer metadata, distinct per-group norm weights).
#[derive(Clone, Copy, Debug)]
pub struct NemotronTiny {
    pub conv_taps: usize,
    pub conv_bias: bool,
    /// Write `attention.head_count_kv` / `feed_forward_length` as scalars
    /// instead of per-layer arrays.  Only meaningful together with `uniform`:
    /// scalars cannot express the hybrid layer pattern.
    pub scalar_metadata: bool,
    /// Write a uniform stack instead of the hybrid one, so the same model can
    /// be emitted with either metadata encoding and compared.
    pub uniform: bool,
    /// The single layer kind of a uniform stack: `"moe"` or `"attention"`.
    pub uniform_kind: &'static str,
    /// `ssm_norm` value per group column: group `g` is weighted by
    /// `group_norm_weight[g]`.  Distinct values prove the loader keeps every
    /// group's own column instead of collapsing to column 0.
    pub group_norm_weight: [f32; 2],
    /// Also write the NextN / MTP draft block at `blk.{n_layer}`.
    pub mtp_block: bool,
    /// Write `exp_probs_b.bias`, the router's per-expert selection bias.
    pub gate_bias: bool,
    /// Declare `rope.dimension_count` below `head_dim`, as the released model
    /// does (`partial_rotary_factor`).
    pub partial_rotary: bool,
}

impl Default for NemotronTiny {
    fn default() -> Self {
        Self {
            conv_taps: 4,
            conv_bias: true,
            scalar_metadata: false,
            uniform: false,
            uniform_kind: "moe",
            group_norm_weight: [1.0, 1.0],
            mtp_block: false,
            gate_bias: false,
            partial_rotary: false,
        }
    }
}

pub fn write_nemotron_h_gguf(path: &Path, opts: NemotronTiny) {
    const VOCAB: usize = 16;
    const EMB: usize = 16;
    const HEADS: usize = 2;
    const HEAD_DIM: usize = 8;
    const KV_HEADS: usize = 1;
    const FFN: usize = 8;
    const D_STATE: usize = 4;
    const N_GROUP: usize = 2;
    const SSM_HEAD: usize = 4;
    const D_INNER: usize = 16; // SSM_HEAD * head_dim(4)
    const N_EXPERT: usize = 4;
    const N_USED: usize = 2;
    const SHEXP: usize = 8;

    let arch = "nemotron_h";
    let key = |suffix: &str| format!("{arch}.{suffix}");
    // Per-layer `head_count_kv` / `feed_forward_length`: 0 marks the sub-block
    // a layer does *not* have (recurrent iff both are 0).
    // With scalar metadata a file declares one layer shape for all layers, so
    // the fixture must be uniform too: scalars cannot express the hybrid
    // pattern.  `moe` is the case that also exercises the expert path.
    // With scalar metadata a file declares one layer shape for all layers, so
    // either encoding is written for a *uniform* stack; the hybrid pattern is
    // array-only, since scalars cannot express it.  `uniform` lets a test write
    // the same model both ways and compare.
    let kinds: Vec<&str> = if opts.uniform {
        vec![opts.uniform_kind; 5]
    } else {
        vec!["mamba", "moe", "mamba", "attention", "moe"]
    };
    let kv: Vec<gguf_file::Value> = kinds
        .iter()
        .map(|k| {
            gguf_file::Value::U32(if *k == "attention" { KV_HEADS as u32 } else { 0 })
        })
        .collect();
    let nff: Vec<gguf_file::Value> = kinds
        .iter()
        .map(|k| gguf_file::Value::U32(if *k == "moe" { FFN as u32 } else { 0 }))
        .collect();

    let mut metadata: Vec<(String, gguf_file::Value)> = vec![
        (
            "general.architecture".to_string(),
            gguf_file::Value::String(arch.to_string()),
        ),
        (
            key("attention.head_count"),
            gguf_file::Value::U32(HEADS as u32),
        ),
        (
            key("attention.head_count_kv"),
            if opts.scalar_metadata {
                // The single value a uniform file declares; must agree with the
                // layer kind it actually writes.
                // A file with a NextN block must declare a usable KV head
                // count even when its trunk has no attention rows: the block
                // always has an attention sub-layer.
                gguf_file::Value::U32(
                    if opts.uniform_kind == "attention" || opts.mtp_block {
                        KV_HEADS as u32
                    } else {
                        0
                    },
                )
            } else {
                gguf_file::Value::Array(kv)
            },
        ),
        (
            key("attention.key_length"),
            gguf_file::Value::U32(HEAD_DIM as u32),
        ),
        (
            key("feed_forward_length"),
            if opts.scalar_metadata {
                gguf_file::Value::U32(if opts.uniform_kind == "moe" { FFN as u32 } else { 0 })
            } else {
                gguf_file::Value::Array(nff)
            },
        ),
        // `block_count` includes the appended NextN block; the trunk is
        // `block_count - nextn_predict_layers`.
        (
            key("block_count"),
            gguf_file::Value::U32((kinds.len() + usize::from(opts.mtp_block)) as u32),
        ),
        (
            key("nextn_predict_layers"),
            gguf_file::Value::U32(u32::from(opts.mtp_block)),
        ),
        (key("embedding_length"), gguf_file::Value::U32(EMB as u32)),
        (key("context_length"), gguf_file::Value::U32(512)),
        (
            key("attention.layer_norm_rms_epsilon"),
            gguf_file::Value::F32(1e-5),
        ),
        (key("rope.freq_base"), gguf_file::Value::F32(10_000.0)),
        (
            key("rope.dimension_count"),
            // The released checkpoint uses *partial* rotary (84 of 128 dims,
            // `partial_rotary_factor`), so the fixture can declare it too.
            gguf_file::Value::U32(if opts.partial_rotary {
                (HEAD_DIM / 2) as u32
            } else {
                HEAD_DIM as u32
            }),
        ),
        (
            key("ssm.conv_kernel"),
            gguf_file::Value::U32(opts.conv_taps as u32),
        ),
        (key("ssm.inner_size"), gguf_file::Value::U32(D_INNER as u32)),
        (key("ssm.state_size"), gguf_file::Value::U32(D_STATE as u32)),
        (
            key("ssm.time_step_rank"),
            gguf_file::Value::U32(SSM_HEAD as u32),
        ),
        (key("ssm.group_count"), gguf_file::Value::U32(N_GROUP as u32)),
        (key("expert_count"), gguf_file::Value::U32(N_EXPERT as u32)),
        (key("expert_used_count"), gguf_file::Value::U32(N_USED as u32)),
        (key("expert_weights_scale"), gguf_file::Value::F32(2.5)),
        (
            key("expert_weights_norm"),
            gguf_file::Value::Bool(true),
        ),
        (
            "tokenizer.ggml.eos_token_id".to_string(),
            gguf_file::Value::U32(3),
        ),
        (
            "tokenizer.ggml.bos_token_id".to_string(),
            gguf_file::Value::U32(3),
        ),
        (
            "tokenizer.ggml.unknown_token_id".to_string(),
            gguf_file::Value::U32(0),
        ),
        (
            "tokenizer.ggml.model".to_string(),
            gguf_file::Value::String("llama".to_string()),
        ),
        (
            "tokenizer.ggml.tokens".to_string(),
            gguf_file::Value::Array(
                [
                    "<unk>", "hello", "world", "</s>", "a", "b", "c", "d", "e", "f", "g", "h", "i",
                    "j", "k", "l",
                ]
                .iter()
                .map(|s| gguf_file::Value::String(s.to_string()))
                .collect(),
            ),
        ),
        (
            "tokenizer.ggml.token_type".to_string(),
            gguf_file::Value::Array(
                [2, 1, 1, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
                    .iter()
                    .map(|&t| gguf_file::Value::I32(t))
                    .collect(),
            ),
        ),
    ];
    metadata.extend(tiny_tokenizer_metadata());

    // Deterministic small values: they quantise almost exactly in F32 blocks
    // and keep the logits well separated across accumulation orders.
    let w = |n: usize, seed: usize| {
        (0..n)
            .map(|i| ((((seed + 1) * 37 + i * 13) % 17) as i32 - 8) as f32 * 0.0625)
            .collect::<Vec<f32>>()
    };
    let ones = |n: usize| vec![1.0f32; n];

    let conv_dim = D_INNER + 2 * N_GROUP * D_STATE;
    // `[z | xBC | dt]`: d_inner + conv_dim + n_head rows, as llama.cpp sizes it.
    let d_in_proj = D_INNER + conv_dim + SSM_HEAD;

    let mut tensors: Vec<(String, QTensor)> = vec![
        (
            "token_embd.weight".to_string(),
            qtensor(w(VOCAB * EMB, 1), &[VOCAB, EMB]),
        ),
        (
            "output_norm.weight".to_string(),
            qtensor(ones(EMB), &[EMB]),
        ),
        (
            "output.weight".to_string(),
            qtensor(w(VOCAB * EMB, 4), &[VOCAB, EMB]),
        ),
    ];

    for (i, kind) in kinds.iter().enumerate() {
        let seed = 20 + i * 13;
        tensors.push((
            format!("blk.{i}.attn_norm.weight"),
            qtensor(ones(EMB), &[EMB]),
        ));
        match *kind {
            "mamba" => {
                tensors.push((
                    format!("blk.{i}.ssm_in.weight"),
                    qtensor(w(d_in_proj * EMB, seed), &[d_in_proj, EMB]),
                ));
                tensors.push((
                    format!("blk.{i}.ssm_conv1d.weight"),
                    qtensor(
                        w(opts.conv_taps * conv_dim, seed + 1),
                        &[opts.conv_taps, conv_dim],
                    ),
                ));
                if opts.conv_bias {
                    tensors.push((
                        format!("blk.{i}.ssm_conv1d.bias"),
                        qtensor(w(conv_dim, seed + 2), &[conv_dim]),
                    ));
                }
                tensors.push((
                    format!("blk.{i}.ssm_dt.bias"),
                    qtensor(w(SSM_HEAD, seed + 3), &[SSM_HEAD]),
                ));
                // ssm_a is the raw log rate; small negatives keep the decay
                // finite and the recurrence non-degenerate.
                tensors.push((
                    format!("blk.{i}.ssm_a"),
                    qtensor(vec![-0.5f32; SSM_HEAD], &[1, SSM_HEAD]),
                ));
                tensors.push((
                    format!("blk.{i}.ssm_d"),
                    qtensor(w(SSM_HEAD, seed + 5), &[1, SSM_HEAD]),
                ));
                // ssm_norm is [d_inner/n_group, n_group], normalised over dim 0.
                // Column g holds group g's weights, so the fixture can give
                // each group a different value.
                let mut norm = Vec::with_capacity(D_INNER);
                for row in 0..(D_INNER / N_GROUP) {
                    let _ = row;
                    for g in 0..N_GROUP {
                        norm.push(opts.group_norm_weight[g]);
                    }
                }
                tensors.push((
                    format!("blk.{i}.ssm_norm.weight"),
                    qtensor(norm, &[D_INNER / N_GROUP, N_GROUP]),
                ));
                tensors.push((
                    format!("blk.{i}.ssm_out.weight"),
                    qtensor(w(EMB * D_INNER, seed + 6), &[EMB, D_INNER]),
                ));
            }
            "attention" => {
                for (name, dims, s) in [
                    ("attn_q", (HEADS * HEAD_DIM, EMB), seed),
                    ("attn_k", (KV_HEADS * HEAD_DIM, EMB), seed + 1),
                    ("attn_v", (KV_HEADS * HEAD_DIM, EMB), seed + 2),
                    ("attn_output", (EMB, HEADS * HEAD_DIM), seed + 3),
                ] {
                    tensors.push((
                        format!("blk.{i}.{name}.weight"),
                        qtensor(w(dims.0 * dims.1, s), &[dims.0, dims.1]),
                    ));
                }
            }
            "moe" => {
                tensors.push((
                    format!("blk.{i}.ffn_gate_inp.weight"),
                    qtensor(w(N_EXPERT * EMB, seed), &[N_EXPERT, EMB]),
                ));
                // The router's selection bias (`ffn_exp_probs_b`).
                if opts.gate_bias {
                    let mut b = vec![0.0f32; N_EXPERT];
                    // Strongly favour the last expert so routing visibly moves.
                    b[N_EXPERT - 1] = 12.0;
                    tensors.push((format!("blk.{i}.exp_probs_b.bias"), qtensor(b, &[N_EXPERT])));
                }
                // Ungated experts, *stacked* in one tensor per projection —
                // the loader slices each expert out of `[n_expert, out, in]`
                // (llama.cpp `ffn_up_exps` / `ffn_down_exps`).
                let mut up: Vec<f32> = Vec::with_capacity(N_EXPERT * FFN * EMB);
                let mut down: Vec<f32> = Vec::with_capacity(N_EXPERT * EMB * FFN);
                for e in 0..N_EXPERT {
                    up.extend(w(FFN * EMB, seed + 10 + e));
                    down.extend(w(EMB * FFN, seed + 20 + e));
                }
                tensors.push((
                    format!("blk.{i}.ffn_up_exps.weight"),
                    qtensor(up, &[N_EXPERT, FFN, EMB]),
                ));
                tensors.push((
                    format!("blk.{i}.ffn_down_exps.weight"),
                    qtensor(down, &[N_EXPERT, EMB, FFN]),
                ));
                tensors.push((
                    format!("blk.{i}.ffn_up_shexp.weight"),
                    qtensor(w(SHEXP * EMB, seed + 30), &[SHEXP, EMB]),
                ));
                tensors.push((
                    format!("blk.{i}.ffn_down_shexp.weight"),
                    qtensor(w(EMB * SHEXP, seed + 31), &[EMB, SHEXP]),
                ));
            }
            other => panic!("unknown tiny nemotron-h layer kind {other}"),
        }
    }

    if opts.mtp_block {
        // The NextN / MTP draft block at `blk.{n_layer}`: input fusion, then an
        // attention sub-layer and a MoE sub-layer in one trailing block.
        let i = kinds.len();
        let seed = 200usize;
        tensors.push((
            format!("blk.{i}.nextn.enorm.weight"),
            qtensor(ones(EMB), &[EMB]),
        ));
        tensors.push((
            format!("blk.{i}.nextn.hnorm.weight"),
            qtensor(ones(EMB), &[EMB]),
        ));
        tensors.push((
            format!("blk.{i}.nextn.eh_proj.weight"),
            qtensor(w(EMB * 2 * EMB, seed), &[EMB, 2 * EMB]),
        ));
        tensors.push((
            format!("blk.{i}.nextn.shared_head_norm.weight"),
            qtensor(ones(EMB), &[EMB]),
        ));
        tensors.push((
            format!("blk.{i}.attn_norm.weight"),
            qtensor(ones(EMB), &[EMB]),
        ));
        for (name, dims, s) in [
            ("attn_q", (HEADS * HEAD_DIM, EMB), seed + 1),
            ("attn_k", (KV_HEADS * HEAD_DIM, EMB), seed + 2),
            ("attn_v", (KV_HEADS * HEAD_DIM, EMB), seed + 3),
            ("attn_output", (EMB, HEADS * HEAD_DIM), seed + 4),
        ] {
            tensors.push((
                format!("blk.{i}.{name}.weight"),
                qtensor(w(dims.0 * dims.1, s), &[dims.0, dims.1]),
            ));
        }
        tensors.push((
            format!("blk.{i}.attn_post_norm.weight"),
            qtensor(ones(EMB), &[EMB]),
        ));
        tensors.push((
            format!("blk.{i}.ffn_gate_inp.weight"),
            qtensor(w(N_EXPERT * EMB, seed + 5), &[N_EXPERT, EMB]),
        ));
        // The MTP block's own router bias, so drafting exercises selection
        // bias too (the real `mtp.layers.1` layer carries one).
        if opts.gate_bias {
            let mut b = vec![0.0f32; N_EXPERT];
            b[0] = 12.0;
            tensors.push((
                format!("blk.{i}.exp_probs_b.bias"),
                qtensor(b, &[N_EXPERT]),
            ));
        }
        let mut up: Vec<f32> = Vec::with_capacity(N_EXPERT * FFN * EMB);
        let mut down: Vec<f32> = Vec::with_capacity(N_EXPERT * EMB * FFN);
        for e in 0..N_EXPERT {
            up.extend(w(FFN * EMB, seed + 10 + e));
            down.extend(w(EMB * FFN, seed + 20 + e));
        }
        tensors.push((
            format!("blk.{i}.ffn_up_exps.weight"),
            qtensor(up, &[N_EXPERT, FFN, EMB]),
        ));
        tensors.push((
            format!("blk.{i}.ffn_down_exps.weight"),
            qtensor(down, &[N_EXPERT, EMB, FFN]),
        ));
        tensors.push((
            format!("blk.{i}.ffn_up_shexp.weight"),
            qtensor(w(SHEXP * EMB, seed + 30), &[SHEXP, EMB]),
        ));
        tensors.push((
            format!("blk.{i}.ffn_down_shexp.weight"),
            qtensor(w(EMB * SHEXP, seed + 31), &[EMB, SHEXP]),
        ));
    }

    let metadata_refs: Vec<(&str, &gguf_file::Value)> =
        metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let tensor_refs: Vec<(&str, &QTensor)> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let mut file = File::create(path).unwrap();
    gguf_file::write(&mut file, &metadata_refs, &tensor_refs).unwrap();
}

/// Load a GGUF **by mapping it**, without reading it into a `Vec`.
///
/// [`load_model`] slurps the file, which is fine for the tiny fixtures and
/// impossible for a real checkpoint.  This negotiates the header through a
/// `File` and hands the mapping to the loader, so a multi-gigabyte model costs
/// page cache rather than anonymous memory.
pub fn load_model_mapped(path: &Path) -> joshua::model::QuantizedModel {
    let file = File::open(path).unwrap();
    let mmap = std::sync::Arc::new(unsafe { memmap2::Mmap::map(&file) }.unwrap());
    // The header parse borrows the mapping, so it is scoped: the cursor must be
    // gone before the `Arc<Mmap>` is handed to the loader.
    let content = {
        let mut cur = std::io::Cursor::new(&mmap[..]);
        joshua::gguf_ext::read_header(&mut cur)
            .unwrap()
            .to_candle_content()
            .unwrap()
    };
    let mut cur = std::io::Cursor::new(&mmap[..]);
    joshua::model::QuantizedModel::from_gguf_mmap(
        content,
        &mut cur,
        &Device::Cpu,
        Some(std::sync::Arc::clone(&mmap)),
        None,
        0,
    )
    .unwrap()
}

// ─── LoRA adapters ───────────────────────────────────────────────────────────

/// The tensor types `convert_lora_to_gguf.py --outtype` writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoraDtype {
    F32,
    F16,
    Bf16,
    Q8_0,
}

/// One tensor pair of a synthetic LoRA adapter: the base weight it targets
/// and the f32 values it holds, `a` `[r, n_in]` and `b` `[n_out, r]`.
#[derive(Clone, Debug)]
pub struct LoraSpec {
    pub base: String,
    pub r: usize,
    pub n_out: usize,
    pub n_in: usize,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

impl LoraSpec {
    /// Deterministic values from `seed`, the same magnitude as the tiny
    /// fixtures' weights, so the delta visibly moves their logits.
    pub fn new(base: &str, r: usize, n_out: usize, n_in: usize, seed: u32) -> Self {
        Self {
            base: base.into(),
            r,
            n_out,
            n_in,
            a: weights(r * n_in, seed),
            b: weights(n_out * r, seed.wrapping_mul(31).wrapping_add(7)),
        }
    }

    /// The values a file of type `dtype` holds for this pair, decoded back
    /// to f32.
    pub fn stored(&self, dtype: LoraDtype) -> Self {
        let round = |v: &[f32], dims: &[usize]| -> Vec<f32> {
            match dtype {
                LoraDtype::F32 => v.to_vec(),
                LoraDtype::F16 => v.iter().map(|&x| half::f16::from_f32(x).to_f32()).collect(),
                LoraDtype::Bf16 => v
                    .iter()
                    .map(|&x| half::bf16::from_f32(x).to_f32())
                    .collect(),
                LoraDtype::Q8_0 => {
                    let t = Tensor::from_vec(v.to_vec(), dims, &Device::Cpu).unwrap();
                    QTensor::quantize(&t, GgmlDType::Q8_0)
                        .unwrap()
                        .dequantize(&Device::Cpu)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1()
                        .unwrap()
                }
            }
        };
        Self {
            a: round(&self.a, &[self.r, self.n_in]),
            b: round(&self.b, &[self.n_out, self.r]),
            ..self.clone()
        }
    }
}

/// The metadata `convert_lora_to_gguf.py` writes for an `arch` base.
pub fn lora_metadata(arch: &str, alpha: f32) -> Vec<(String, gguf_file::Value)> {
    let s = |v: &str| gguf_file::Value::String(v.into());
    vec![
        ("general.type".into(), s("adapter")),
        ("general.architecture".into(), s(arch)),
        ("adapter.type".into(), s("lora")),
        ("adapter.lora.alpha".into(), gguf_file::Value::F32(alpha)),
    ]
}

/// The `<base>.lora_a` / `<base>.lora_b` tensors of `specs`.
pub fn lora_tensors(specs: &[LoraSpec], dtype: LoraDtype) -> Vec<RawTensor> {
    let tensor = |name: String, v: &[f32], dims: &[usize]| match dtype {
        LoraDtype::F32 => RawTensor::f32(&name, v.to_vec(), dims),
        LoraDtype::F16 => RawTensor::f16(&name, v.to_vec(), dims),
        LoraDtype::Bf16 => RawTensor::bf16(&name, v.to_vec(), dims),
        LoraDtype::Q8_0 => RawTensor::q8_0(&name, v.to_vec(), dims),
    };
    specs
        .iter()
        .flat_map(|s| {
            [
                tensor(format!("{}.lora_a", s.base), &s.a, &[s.r, s.n_in]),
                tensor(format!("{}.lora_b", s.base), &s.b, &[s.n_out, s.r]),
            ]
        })
        .collect()
}

/// Write a LoRA adapter GGUF laid out the way `convert_lora_to_gguf.py`
/// writes one.
pub fn write_lora_gguf(path: &Path, arch: &str, alpha: f32, specs: &[LoraSpec], dtype: LoraDtype) {
    write_raw_gguf(
        path,
        &lora_metadata(arch, alpha),
        &lora_tensors(specs, dtype),
    );
}

/// Rewrite the GGUF at `base` to `out` with every weight a spec targets
/// replaced by f32 `dequant(W) + Σ s·B·A`, accumulated in f64: the merged
/// model a LoRA run must match.  `deltas` pairs each spec with its effective
/// scale.
pub fn write_merged_gguf(base: &Path, out: &Path, deltas: &[(&LoraSpec, f32)]) {
    rewrite_gguf(base, out, |name, qt| {
        let mine: Vec<_> = deltas.iter().filter(|(s, _)| s.base == name).collect();
        if mine.is_empty() {
            return qt;
        }
        let w = qt.dequantize(&Device::Cpu).unwrap();
        let (n_out, n_in) = w.dims2().unwrap();
        let w: Vec<f32> = w.flatten_all().unwrap().to_vec1().unwrap();
        let mut merged: Vec<f64> = w.iter().map(|&v| v as f64).collect();
        for (s, scale) in mine {
            assert_eq!((s.n_out, s.n_in), (n_out, n_in), "{name}");
            for o in 0..n_out {
                for i in 0..n_in {
                    let ba: f64 = (0..s.r)
                        .map(|j| s.b[o * s.r + j] as f64 * s.a[j * n_in + i] as f64)
                        .sum();
                    merged[o * n_in + i] += *scale as f64 * ba;
                }
            }
        }
        qtensor(merged.iter().map(|&v| v as f32).collect(), &[n_out, n_in])
    });
}
