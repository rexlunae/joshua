//! Integration tests for iteration-level continuous batching (`b = 2, 4, 8`)
//! with ragged per-sequence positions, per-slot KV caches, prefix caching,
//! streaming, cancellation, LoRA isolation, incompatible-arch fallback, and
//! CUDA `fast_mmvq` + fused attention parity vs serial `b == 1`.

mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};

use candle_core::{Device, Tensor};
use common::assert_close;
use joshua::kv_compress::{with_kv_cache_type, KvCacheType};
use joshua::model::QuantizedModel;
use joshua::{ComputeBackend, Engine, EngineOptions, GenerationOptions, RawPrompt, StopType};

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ia.cmp(ib)))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

fn greedy_opts(max_tokens: u32) -> GenerationOptions {
    GenerationOptions {
        max_tokens,
        temperature: 0.0,
        ignore_eos: true,
        ..Default::default()
    }
}

fn load_model_on_device(
    path: &std::path::Path,
    device: &Device,
    kv_type: KvCacheType,
) -> QuantizedModel {
    with_kv_cache_type(kv_type, || {
        let mut f = std::fs::File::open(path).expect("open gguf");
        let gguf = candle_core::quantized::gguf_file::Content::read(&mut f).expect("read gguf");
        QuantizedModel::from_gguf(gguf, &mut f, device).expect("load model")
    })
}

/// Compare `b` concurrent ragged-position sequences decoded via
/// `QuantizedModel::forward_batch_decode` against `b` independent serial
/// `b == 1` sessions over `steps` greedy decode steps.
fn check_model_batch_parity(
    base: &QuantizedModel,
    device: &Device,
    b: usize,
    steps: usize,
    tol: f32,
    label: &str,
) {
    assert!(
        base.supports_batch_decode(),
        "{label}: expected supports_batch_decode() == true"
    );

    // Distinct ragged prompts (lengths 1, 3, 6, 10, 14, 19, 24, 30 for b = 8).
    let prompts: Vec<Vec<u32>> = (0..b)
        .map(|i| {
            let len = 1 + i * 2 + (i * i) / 3;
            (0..len).map(|j| ((i * 5 + j * 3 + 1) % 12 + 4) as u32).collect()
        })
        .collect();

    let mut serial_sessions: Vec<QuantizedModel> = (0..b)
        .map(|_| base.new_session().expect("new_session"))
        .collect();
    let mut batch_sessions: Vec<QuantizedModel> = (0..b)
        .map(|_| base.new_session().expect("new_session"))
        .collect();

    // Prefill each sequence identically on both serial and batched sessions.
    let mut serial_next = Vec::with_capacity(b);
    let mut batch_next = Vec::with_capacity(b);
    let mut offsets = Vec::with_capacity(b);
    for i in 0..b {
        let p = &prompts[i];
        let s_logits = common::logits_dev(&mut serial_sessions[i], p, 0, device).expect("serial prefill");
        let b_logits = common::logits_dev(&mut batch_sessions[i], p, 0, device).expect("batch prefill");
        assert_close(&s_logits, &b_logits, 1e-5, &format!("{label} b={b} prefill {i}"));
        serial_next.push(argmax(&s_logits));
        batch_next.push(argmax(&b_logits));
        offsets.push(p.len());
    }
    assert_eq!(serial_next, batch_next, "{label} b={b}: prefill argmax mismatch");

    // Step both in lockstep for `steps` iterations at ragged `offsets`.
    for step in 0..steps {
        let mut serial_step_logits = Vec::with_capacity(b);
        for i in 0..b {
            let l = common::logits_dev(&mut serial_sessions[i], &[serial_next[i]], offsets[i], device)
                .expect("serial step");
            serial_next[i] = argmax(&l);
            serial_step_logits.push(l);
        }

        let mut refs: Vec<&mut QuantizedModel> = batch_sessions.iter_mut().collect();
        let batch_tensor = QuantizedModel::forward_batch_decode(&mut refs, &batch_next, &offsets)
            .unwrap_or_else(|e| panic!("{label} b={b} step {step}: forward_batch_decode failed: {e}"));
        assert_eq!(batch_tensor.dims()[0], b);
        let batch_rows = batch_tensor.to_vec2::<f32>().expect("batch logits to_vec2");

        for i in 0..b {
            assert!(
                batch_rows[i].iter().all(|v| v.is_finite()),
                "{label} b={b} step {step} slot {i}: non-finite logits"
            );
            assert_close(
                &serial_step_logits[i],
                &batch_rows[i],
                tol,
                &format!("{label} b={b} step {step} slot {i} offset={}", offsets[i]),
            );
            batch_next[i] = argmax(&batch_rows[i]);
            assert_eq!(
                batch_next[i], serial_next[i],
                "{label} b={b} step {step} slot {i} offset={}: greedy token mismatch",
                offsets[i]
            );
            offsets[i] += 1;
        }
    }
}

#[test]
fn model_batch_decode_matches_serial_b2_b4_b8_ragged_cpu() {
    let cases: &[(&str, fn(&std::path::Path))] = &[
        ("qwen3", |p| common::write_tiny_qwen_gguf(p, "qwen3")),
        ("qwen3-q4k", |p| common::write_tiny_qwen3_q4k_layers(p, 2)),
        ("qwen3moe", common::write_tiny_qwen3moe_gguf),
        ("chatglm", |p| common::write_tiny_qwen_gguf(p, "chatglm")),
        ("glm4", |p| common::write_tiny_qwen_gguf(p, "glm4")),
    ];

    for &(name, write) in cases {
        let dir = common::model_dir(&format!("batch-model-cpu-{name}"));
        let path = dir.join("model.gguf");
        write(&path);
        let base = load_model_on_device(&path, &Device::Cpu, KvCacheType::F32);
        for &b in &[2usize, 4, 8] {
            check_model_batch_parity(&base, &Device::Cpu, b, 6, 1e-4, name);
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}

#[test]
fn incompatible_architectures_and_mtp_fall_back_to_serial() {
    for arch in ["qwen35", "qwen3next", "qwen4exp"] {
        let dir = common::model_dir(&format!("batch-incompat-{arch}"));
        let path = dir.join("model.gguf");
        common::write_tiny_qwen_gguf(&path, arch);
        let m = common::load_model(&path, false);
        assert!(
            !m.supports_batch_decode(),
            "{arch} (hybrid/recurrent) must not claim batch_decode support"
        );
        // Engine still serves concurrent requests cleanly via serial fallback.
        let engine = Arc::new(
            Engine::with_n_ctx(&dir, 64)
                .expect("load engine")
                .with_max_concurrency(4),
        );
        let opts = greedy_opts(5);
        let ref_a = engine
            .complete_prompt(&RawPrompt::tokens(vec![4, 5, 6]), &opts)
            .unwrap();
        let ref_b = engine
            .complete_prompt(&RawPrompt::tokens(vec![7, 8, 9, 10]), &opts)
            .unwrap();
        let e1 = Arc::clone(&engine);
        let e2 = Arc::clone(&engine);
        let h1 = std::thread::spawn(move || {
            e1.complete_prompt(&RawPrompt::tokens(vec![4, 5, 6]), &greedy_opts(5))
                .unwrap()
        });
        let h2 = std::thread::spawn(move || {
            e2.complete_prompt(&RawPrompt::tokens(vec![7, 8, 9, 10]), &greedy_opts(5))
                .unwrap()
        });
        assert_eq!(h1.join().unwrap().token_ids, ref_a.token_ids);
        assert_eq!(h2.join().unwrap().token_ids, ref_b.token_ids);
        assert_eq!(engine.batch_decode_stats().batched_steps, 0);
        std::fs::remove_dir_all(&dir).ok();
    }

    // MTP-enabled Qwen3 session reports incompatible for batched decode.
    let dir = common::model_dir("batch-incompat-mtp");
    let path = dir.join("model.gguf");
    common::write_tiny_qwen_mtp_gguf(&path, "qwen3");
    let mut m = joshua::quantized_qwen::with_mtp_block(|| common::load_model(&path, false));
    assert!(m.supports_batch_decode());
    assert!(m.set_mtp(true));
    assert!(!m.supports_batch_decode());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn engine_continuous_batching_exact_parity_b2_b4_b8_ragged_cpu() {
    let dir = common::model_dir("batch-engine-cpu-q4k");
    common::write_tiny_qwen3_q4k_layers(&dir.join("model.gguf"), 2);

    let serial_engine = Engine::with_options(
        &dir,
        EngineOptions {
            n_ctx: 128,
            backend: ComputeBackend::Cpu,
            ..Default::default()
        },
    )
    .expect("serial engine")
    .with_max_concurrency(1);

    let batch_engine = Arc::new(
        Engine::with_options(
            &dir,
            EngineOptions {
                n_ctx: 128,
                backend: ComputeBackend::Cpu,
                ..Default::default()
            },
        )
        .expect("batch engine")
        .with_max_concurrency(8),
    );

    for &b in &[2usize, 4, 8] {
        // Ragged prompt lengths AND ragged max_tokens so requests join/exit dynamically.
        let cases: Vec<(Vec<u32>, u32)> = (0..b)
            .map(|i| {
                let len = 2 + i * 3;
                let prompt: Vec<u32> = (0..len).map(|j| ((i * 3 + j + 4) % 12 + 4) as u32).collect();
                let max_toks = 6 + (i % 4) as u32 * 2;
                (prompt, max_toks)
            })
            .collect();

        let expected: Vec<Vec<u32>> = cases
            .iter()
            .map(|(p, max_toks)| {
                serial_engine
                    .complete_prompt(&RawPrompt::tokens(p.clone()), &greedy_opts(*max_toks))
                    .unwrap()
                    .token_ids
            })
            .collect();

        let barrier = Arc::new(Barrier::new(b));
        let handles: Vec<_> = cases
            .into_iter()
            .enumerate()
            .map(|(i, (prompt, max_toks))| {
                let engine = Arc::clone(&batch_engine);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    let comp = engine
                        .complete_prompt(&RawPrompt::tokens(prompt), &greedy_opts(max_toks))
                        .unwrap();
                    (i, comp.token_ids)
                })
            })
            .collect();

        for h in handles {
            let (i, got) = h.join().unwrap();
            assert_eq!(got, expected[i], "CPU engine b={b} slot {i} token mismatch");
        }
    }

    let stats = batch_engine.batch_decode_stats();
    assert!(
        stats.batched_steps > 0,
        "expected batched_steps > 0 under concurrent load, got {stats:?}"
    );
    assert!(
        stats.max_batch_observed >= 2,
        "expected max_batch_observed >= 2, got {stats:?}"
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn engine_continuous_batching_preserves_prefix_cache_reuse() {
    let dir = common::model_dir("batch-engine-prefix-cache");
    common::write_tiny_qwen3_q4k_layers(&dir.join("model.gguf"), 2);

    let serial_engine = Engine::with_options(
        &dir,
        EngineOptions {
            n_ctx: 128,
            backend: ComputeBackend::Cpu,
            ..Default::default()
        },
    )
    .unwrap()
    .with_max_concurrency(1);

    let batch_engine = Arc::new(
        Engine::with_options(
            &dir,
            EngineOptions {
                n_ctx: 128,
                backend: ComputeBackend::Cpu,
                ..Default::default()
            },
        )
        .unwrap()
        .with_max_concurrency(4),
    );

    let base_prompt = vec![4u32, 5, 6, 7, 8, 9];
    let barrier = Arc::new(Barrier::new(4));
    let handles: Vec<_> = (0..4usize)
        .map(|i| {
            let engine = Arc::clone(&batch_engine);
            let barrier = Arc::clone(&barrier);
            let mut prompt = base_prompt.clone();
            if i > 0 {
                prompt.push((4 + i) as u32);
            }
            std::thread::spawn(move || {
                barrier.wait();
                engine
                    .complete_prompt(&RawPrompt::tokens(prompt), &greedy_opts(6))
                    .unwrap()
            })
        })
        .collect();
    let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();

    // Follow-up turn extending conversation 0 (prompt + generated tokens + new suffix)
    // must reuse the KV cache populated during batched decode and match serial output.
    let mut followup = base_prompt;
    followup.extend_from_slice(&results[0].token_ids);
    followup.extend_from_slice(&[10, 11]);

    let expected_followup = serial_engine
        .complete_prompt(&RawPrompt::tokens(followup.clone()), &greedy_opts(6))
        .unwrap();
    let got_followup = batch_engine
        .complete_prompt(&RawPrompt::tokens(followup), &greedy_opts(6))
        .unwrap();

    assert_eq!(got_followup.token_ids, expected_followup.token_ids);
    assert!(
        got_followup.cached_tokens > 0,
        "expected prefix cache reuse after batched decode, got cached_tokens=0"
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn engine_continuous_batching_streaming_cancellation_and_error_isolation() {
    let dir = common::model_dir("batch-engine-stream-cancel-err");
    common::write_tiny_qwen3_q4k_layers(&dir.join("model.gguf"), 2);

    let serial = Engine::with_options(
        &dir,
        EngineOptions {
            n_ctx: 64,
            backend: ComputeBackend::Cpu,
            ..Default::default()
        },
    )
    .unwrap()
    .with_max_concurrency(1);

    let batch = Arc::new(
        Engine::with_options(
            &dir,
            EngineOptions {
                n_ctx: 64,
                backend: ComputeBackend::Cpu,
                ..Default::default()
            },
        )
        .unwrap()
        .with_max_concurrency(4),
    );

    let p_stream = vec![4u32, 5, 6, 7];
    let p_cancel = vec![5u32, 6, 7, 8, 9];
    let p_plain = vec![6u32, 7, 8, 9, 10, 11];

    let exp_stream = serial
        .complete_prompt(&RawPrompt::tokens(p_stream.clone()), &greedy_opts(8))
        .unwrap();
    let exp_plain = serial
        .complete_prompt(&RawPrompt::tokens(p_plain.clone()), &greedy_opts(8))
        .unwrap();

    let barrier = Arc::new(Barrier::new(4));

    // Thread 0: streaming callback collects chunks.
    let e0 = Arc::clone(&batch);
    let b0 = Arc::clone(&barrier);
    let h0 = std::thread::spawn(move || {
        b0.wait();
        let cancel = AtomicBool::new(false);
        let mut streamed = String::new();
        let comp = e0
            .complete_prompt_streaming(
                &RawPrompt::tokens(p_stream),
                &greedy_opts(8),
                &cancel,
                &mut |chunk| streamed.push_str(chunk),
            )
            .unwrap();
        (comp, streamed)
    });

    // Thread 1: cancels itself after 2 tokens via streaming callback.
    let e1 = Arc::clone(&batch);
    let b1 = Arc::clone(&barrier);
    let h1 = std::thread::spawn(move || {
        b1.wait();
        let cancel = AtomicBool::new(false);
        let mut chunks = 0usize;
        e1.complete_prompt_streaming(
            &RawPrompt::tokens(p_cancel),
            &greedy_opts(16),
            &cancel,
            &mut |_| {
                chunks += 1;
                if chunks >= 2 {
                    cancel.store(true, Ordering::Relaxed);
                }
            },
        )
        .unwrap()
    });

    // Thread 2: invalid empty prompt — must fail cleanly without affecting peers.
    let e2 = Arc::clone(&batch);
    let b2 = Arc::clone(&barrier);
    let h2 = std::thread::spawn(move || {
        b2.wait();
        e2.complete_prompt(&RawPrompt::tokens(vec![]), &greedy_opts(4))
    });

    // Thread 3: normal greedy request.
    let e3 = Arc::clone(&batch);
    let b3 = Arc::clone(&barrier);
    let h3 = std::thread::spawn(move || {
        b3.wait();
        e3.complete_prompt(&RawPrompt::tokens(p_plain), &greedy_opts(8))
            .unwrap()
    });

    let (comp0, streamed0) = h0.join().unwrap();
    let comp1 = h1.join().unwrap();
    let res2 = h2.join().unwrap();
    let comp3 = h3.join().unwrap();

    assert_eq!(comp0.token_ids, exp_stream.token_ids);
    assert_eq!(streamed0, comp0.text);
    assert_eq!(comp1.stop_type, StopType::Cancelled);
    assert!(comp1.token_ids.len() <= 3, "cancelled request should stop promptly");
    assert!(res2.is_err(), "empty prompt must fail");
    assert_eq!(comp3.token_ids, exp_plain.token_ids);

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn engine_continuous_batching_isolates_mismatched_lora() {
    use common::{write_lora_gguf, LoraDtype, LoraSpec};

    let dir = common::model_dir("batch-engine-lora");
    let model_path = dir.join("model.gguf");
    common::write_tiny_qwen_gguf(&model_path, "qwen3");

    // Build two distinct LoRA adapters targeting layer 0 attn_q (shape [16, 8]).
    let lora_a_path = dir.join("adapter_a.gguf");
    let lora_b_path = dir.join("adapter_b.gguf");
    write_lora_gguf(
        &lora_a_path,
        "qwen3",
        4.0,
        &[LoraSpec::new("blk.0.attn_q.weight", 2, 16, 8, 11)],
        LoraDtype::F32,
    );
    write_lora_gguf(
        &lora_b_path,
        "qwen3",
        4.0,
        &[LoraSpec::new("blk.0.attn_q.weight", 2, 16, 8, 73)],
        LoraDtype::F32,
    );

    let serial = Engine::with_n_ctx(&model_path, 64).unwrap().with_max_concurrency(1);
    let serial_a = serial.load_lora(&lora_a_path, Some("a"), 0.0).unwrap().id;
    let serial_b = serial.load_lora(&lora_b_path, Some("b"), 0.0).unwrap().id;

    let batch = Arc::new(
        Engine::with_n_ctx(&model_path, 64)
            .unwrap()
            .with_max_concurrency(6),
    );
    let batch_a = batch.load_lora(&lora_a_path, Some("a"), 0.0).unwrap().id;
    let batch_b = batch.load_lora(&lora_b_path, Some("b"), 0.0).unwrap().id;

    let opts_with = |adapter_id: Option<usize>| -> GenerationOptions {
        let mut o = greedy_opts(6);
        o.lora = Some(match adapter_id {
            Some(id) => vec![joshua::types::LoraScale { id, scale: 1.0 }],
            None => Vec::new(),
        });
        o
    };

    // Two base-model requests, two adapter-A requests (can batch together),
    // and two adapter-B requests (can batch together, isolated from A & base).
    let configs: &[(&[u32], Option<usize>, Option<usize>)] = &[
        (&[4, 5, 6], None, None),
        (&[4, 5, 6, 7], None, None),
        (&[4, 5, 6], Some(serial_a), Some(batch_a)),
        (&[5, 6, 7, 8], Some(serial_a), Some(batch_a)),
        (&[4, 5, 6, 7], Some(serial_b), Some(batch_b)),
        (&[6, 7, 8, 9, 10], Some(serial_b), Some(batch_b)),
    ];

    let expected: Vec<Vec<u32>> = configs
        .iter()
        .map(|&(p, sa, _)| {
            serial
                .complete_prompt(&RawPrompt::tokens(p.to_vec()), &opts_with(sa))
                .unwrap()
                .token_ids
        })
        .collect();

    let barrier = Arc::new(Barrier::new(configs.len()));
    let handles: Vec<_> = configs
        .iter()
        .enumerate()
        .map(|(i, &(p, _, ba))| {
            let engine = Arc::clone(&batch);
            let barrier = Arc::clone(&barrier);
            let prompt = p.to_vec();
            let opts = opts_with(ba);
            std::thread::spawn(move || {
                barrier.wait();
                let got = engine
                    .complete_prompt(&RawPrompt::tokens(prompt), &opts)
                    .unwrap()
                    .token_ids;
                (i, got)
            })
        })
        .collect();

    for h in handles {
        let (i, got) = h.join().unwrap();
        assert_eq!(got, expected[i], "LoRA isolation mismatch at slot {i}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_batch_decode_matches_serial_b2_b4_b8_ragged_f32_f16_q8() {
    let Ok(dev) = Device::new_cuda(0) else {
        return;
    };
    let cases: &[(&str, fn(&std::path::Path))] = &[
        ("qwen3-q4k", |p| common::write_tiny_qwen3_q4k_layers(p, 2)),
        ("qwen3-q6k", |p| common::write_tiny_qwen3_q6k_layers(p, 2)),
    ];
    for &(name, write) in cases {
        let dir = common::model_dir(&format!("batch-cuda-{name}"));
        let path = dir.join("model.gguf");
        write(&path);
        for &(kv_type, tol) in &[
            (KvCacheType::F32, 1e-3f32),
            (KvCacheType::F16, 2e-3f32),
            (KvCacheType::Q8, 2e-3f32),
        ] {
            let base = load_model_on_device(&path, &dev, kv_type);
            for &b in &[2usize, 4, 8] {
                check_model_batch_parity(
                    &base,
                    &dev,
                    b,
                    8,
                    tol,
                    &format!("cuda-{name}-{kv_type}"),
                );
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_batch_decode_qwen3moe_matches_serial_ragged() {
    let Ok(dev) = Device::new_cuda(0) else {
        return;
    };
    let dir = common::model_dir("batch-cuda-qwen3moe");
    let path = dir.join("model.gguf");
    common::write_tiny_qwen3moe_quantized_gguf(&path);
    let base = load_model_on_device(&path, &dev, KvCacheType::F16);
    for &b in &[2usize, 4] {
        check_model_batch_parity(&base, &dev, b, 6, 2e-3, "cuda-qwen3moe-f16");
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_engine_continuous_batching_b2_b4_b8_ragged_and_streaming() {
    if Device::new_cuda(0).is_err() {
        return;
    }
    let dir = common::model_dir("batch-engine-cuda-q4k");
    common::write_tiny_qwen3_q4k_layers(&dir.join("model.gguf"), 2);

    let serial = Engine::with_options(
        &dir,
        EngineOptions {
            n_ctx: 128,
            backend: ComputeBackend::Cuda,
            kv_cache_type: KvCacheType::F16,
            ..Default::default()
        },
    )
    .expect("cuda serial engine")
    .with_max_concurrency(1);

    let batch = Arc::new(
        Engine::with_options(
            &dir,
            EngineOptions {
                n_ctx: 128,
                backend: ComputeBackend::Cuda,
                kv_cache_type: KvCacheType::F16,
                ..Default::default()
            },
        )
        .expect("cuda batch engine")
        .with_max_concurrency(8),
    );

    for &b in &[2usize, 4, 8] {
        let cases: Vec<(Vec<u32>, GenerationOptions)> = (0..b)
            .map(|i| {
                let len = 2 + i * 3;
                let prompt: Vec<u32> = (0..len).map(|j| ((i * 5 + j + 4) % 12 + 4) as u32).collect();
                let mut opts = greedy_opts(8 + (i % 3) as u32 * 2);
                // Mix greedy (GPU argmax fast path) and seeded sampled (logits D2H path)
                // in the exact same batch.
                if i % 3 == 2 {
                    opts.temperature = 0.7;
                    opts.seed = Some(12345 + i as u64);
                }
                (prompt, opts)
            })
            .collect();

        let expected: Vec<Vec<u32>> = cases
            .iter()
            .map(|(p, opts)| {
                serial
                    .complete_prompt(&RawPrompt::tokens(p.clone()), opts)
                    .unwrap()
                    .token_ids
            })
            .collect();

        let barrier = Arc::new(Barrier::new(b));
        let handles: Vec<_> = cases
            .into_iter()
            .enumerate()
            .map(|(i, (prompt, opts))| {
                let engine = Arc::clone(&batch);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    let cancel = AtomicBool::new(false);
                    let mut streamed = String::new();
                    let comp = engine
                        .complete_prompt_streaming(
                            &RawPrompt::tokens(prompt),
                            &opts,
                            &cancel,
                            &mut |s| streamed.push_str(s),
                        )
                        .unwrap();
                    assert_eq!(streamed, comp.text);
                    (i, comp.token_ids)
                })
            })
            .collect();

        for h in handles {
            let (i, got) = h.join().unwrap();
            assert_eq!(got, expected[i], "CUDA engine b={b} slot {i} token mismatch");
        }
    }

    let stats = batch.batch_decode_stats();
    assert!(
        stats.batched_steps > 0,
        "expected CUDA batched_steps > 0, got {stats:?}"
    );
    assert!(
        stats.max_batch_observed >= 2,
        "expected CUDA max_batch_observed >= 2, got {stats:?}"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// Also exercise `Rope::apply_leading_pair_ragged` directly across both Neox
/// and Interleaved styles and partial rotary (`n_rot < head_dim`).
#[test]
fn rope_apply_leading_pair_ragged_matches_per_row_apply_leading() {
    use joshua::attention::{Rope, RopeStyle};

    for style in [RopeStyle::Neox, RopeStyle::Interleaved] {
        for &(hd, n_rot) in &[(16usize, 16usize), (16, 8)] {
            let rope = Rope::new(n_rot, 10_000.0, 64, style, &Device::Cpu).unwrap();
            let b = 4usize;
            let n_head = 4usize;
            let n_kv = 2usize;
            let offsets = [0usize, 5, 13, 37];
            let q_data: Vec<f32> = (0..b * n_head * hd)
                .map(|i| ((i as f32) * 0.13).sin())
                .collect();
            let k_data: Vec<f32> = (0..b * n_kv * hd)
                .map(|i| ((i as f32) * 0.17 + 0.5).cos())
                .collect();
            let q = Tensor::from_vec(q_data, (b, n_head, 1, hd), &Device::Cpu).unwrap();
            let k = Tensor::from_vec(k_data, (b, n_kv, 1, hd), &Device::Cpu).unwrap();

            let (rq, rk) = rope.apply_leading_pair_ragged(&q, &k, &offsets).unwrap();
            for (i, &off) in offsets.iter().enumerate() {
                let want_q = rope
                    .apply_leading(&q.narrow(0, i, 1).unwrap(), off)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let got_q = rq
                    .narrow(0, i, 1)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                assert_close(&want_q, &got_q, 1e-6, &format!("{style:?} hd={hd} n_rot={n_rot} q[{i}]"));

                let want_k = rope
                    .apply_leading(&k.narrow(0, i, 1).unwrap(), off)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let got_k = rk
                    .narrow(0, i, 1)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                assert_close(&want_k, &got_k, 1e-6, &format!("{style:?} hd={hd} n_rot={n_rot} k[{i}]"));
            }
        }
    }
}
