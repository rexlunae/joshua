#![cfg(all(feature = "sycl", target_os = "linux"))]

mod common;

use candle_core::{Device, Tensor};
use joshua::model::QuantizedModel;
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

const SLOT_BYTES: u64 = 2 * 128 * 66 + 1024 * 34;

fn sycl_or_skip() -> Option<Device> {
    match Device::new_sycl(0) {
        Ok(dev) => Some(dev),
        Err(e) => {
            eprintln!("SKIP: no SYCL device/bridge available: {e}");
            None
        }
    }
}

fn sycl_gpu_or_skip() -> Option<Device> {
    let dev = sycl_or_skip()?;
    if dev.is_sycl_cpu() {
        eprintln!("SKIP: SYCL device 0 is a CPU runtime, not a GPU");
        return None;
    }
    Some(dev)
}

fn load(
    model: &Path,
    device: &Device,
    expert_device: &Device,
    cache_bytes: Option<u64>,
) -> QuantizedModel {
    let bytes = std::fs::read(model).unwrap();
    let mut cursor = Cursor::new(&bytes[..]);
    let header = joshua::gguf_ext::read_header(&mut cursor).unwrap();
    let content = header.to_candle_content().unwrap();
    let mmap = unsafe { memmap2::Mmap::map(&std::fs::File::open(model).unwrap()) }.unwrap();
    let mut cursor = Cursor::new(&bytes[..]);
    QuantizedModel::from_gguf_mmap_placed(
        content,
        &mut cursor,
        device,
        expert_device,
        Some(Arc::new(mmap)),
        None,
        0,
        cache_bytes,
        joshua::EngramTier::Auto,
    )
    .unwrap()
}

fn logits(model: &mut QuantizedModel, tokens: &[u32], offset: usize, device: &Device) -> Vec<f32> {
    let input = Tensor::new(tokens, device)
        .unwrap()
        .reshape((1, tokens.len()))
        .unwrap();
    model
        .forward(&input, offset)
        .unwrap()
        .to_device(&Device::Cpu)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap()
}

fn assert_close(what: &str, dev: &[f32], cpu: &[f32]) {
    assert_eq!(dev.len(), cpu.len(), "{what}: logit count");
    assert!(
        dev.iter().all(|v| v.is_finite()),
        "{what}: device logits not finite: {dev:?}"
    );
    let lo = cpu.iter().cloned().fold(f32::INFINITY, f32::min);
    let hi = cpu.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let spread = (hi - lo).max(1e-3);
    let worst = dev
        .iter()
        .zip(cpu)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(
        worst <= 0.05 * spread,
        "{what}: device logits diverge from cpu by {worst} (spread {spread}):\n dev {dev:?}\n cpu {cpu:?}"
    );
}

#[test]
fn deepseek4_sycl_vram_expert_cache_matches_cpu() {
    let Some(sycl) = sycl_gpu_or_skip() else { return };
    let dir = common::model_dir("sycl-ds4-cache");
    let model = dir.join("model.gguf");
    common::write_tiny_deepseek4_gguf(&model);

    let mut plain = load(&model, &Device::Cpu, &Device::Cpu, None);
    let mut cached = load(&model, &Device::Cpu, &sycl, Some(3 * SLOT_BYTES));

    let report = cached
        .device_expert_cache()
        .expect("SYCL expert placement should build a device cache");
    assert_eq!(
        report.slots, 3,
        "exact per-expert byte accounting: {report:?}"
    );

    let tokens = [1u32, 4, 2, 7, 5];
    assert_close(
        "sycl ds4 prefill",
        &logits(&mut cached, &tokens, 0, &Device::Cpu),
        &logits(&mut plain, &tokens, 0, &Device::Cpu),
    );
    cached.wait_for_expert_uploads();
    let after_prefill = cached.device_expert_cache().unwrap();
    assert!(
        after_prefill.resident >= 1,
        "prefill should seed the SYCL cache: {after_prefill:?}"
    );

    for (i, t) in [3u32, 3, 3, 3, 8, 3, 3].iter().enumerate() {
        assert_close(
            &format!("sycl ds4 decode step {i}"),
            &logits(&mut cached, &[*t], tokens.len() + i, &Device::Cpu),
            &logits(&mut plain, &[*t], tokens.len() + i, &Device::Cpu),
        );
        cached.wait_for_expert_uploads();
    }

    let final_report = cached.device_expert_cache().unwrap();
    assert!(
        final_report.stats.hits > 0,
        "resident experts should be reused on SYCL: {final_report:?}"
    );
    assert!(
        final_report.stats.uploads >= 1,
        "the SYCL cache should upload experts: {final_report:?}"
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// The released V4 GGUFs keep their first layers' routed experts in MXFP4,
/// a format only the host decodes; its borrowed tensors report a placeholder
/// Q2_K dtype.  A cache large enough to hold every expert used to upload
/// those as Q2_K, and the device read them as garbage (NaN routing on the
/// next layer, or `<｜image｜>` spam on the real model).  They must stay on
/// the host while the other layers' experts still use the cache.
#[test]
fn deepseek4_sycl_vram_cache_keeps_mxfp4_experts_on_host() {
    let Some(sycl) = sycl_gpu_or_skip() else { return };
    let dir = common::model_dir("sycl-ds4-cache-mxfp4");
    let model = dir.join("model.gguf");
    common::write_tiny_deepseek4_gguf_opts(
        &model,
        // `q2k_down` widens the experts to 256 so an MXFP4 projection is
        // block-aligned for the placeholder Q2_K too: before the fix every
        // expert uploaded, and the hash layer's decoded as garbage.
        common::TinyDeepseek4Opts { mxfp4_hash_experts: true, q2k_down: true, ..Default::default() },
    );
    // IQ2_XXS gate/up and Q2_K down over a 256-wide expert.
    const Q2K_SLOT_BYTES: u64 = 2 * 256 * 66 + 256 * 84;

    let mut plain = load(&model, &Device::Cpu, &Device::Cpu, None);
    // Room for every expert of every layer.
    let mut cached = load(&model, &Device::Cpu, &sycl, Some(64 * Q2K_SLOT_BYTES));
    let report = cached.device_expert_cache().expect("a device cache");
    assert_eq!(report.slots, 64, "slots are sized by the experts the device takes: {report:?}");

    let tokens = [1u32, 4, 2, 7, 5];
    assert_close(
        "sycl ds4 mxfp4 prefill",
        &logits(&mut cached, &tokens, 0, &Device::Cpu),
        &logits(&mut plain, &tokens, 0, &Device::Cpu),
    );
    cached.wait_for_expert_uploads();
    for (i, t) in [3u32, 3, 8, 3, 6, 3].iter().enumerate() {
        assert_close(
            &format!("sycl ds4 mxfp4 decode step {i}"),
            &logits(&mut cached, &[*t], tokens.len() + i, &Device::Cpu),
            &logits(&mut plain, &[*t], tokens.len() + i, &Device::Cpu),
        );
        cached.wait_for_expert_uploads();
    }
    let report = cached.device_expert_cache().unwrap();
    assert!(report.stats.hits > 0, "the non-MXFP4 layer should hit the cache: {report:?}");
    assert!(
        report.resident <= 8,
        "only the one non-hash layer's 8 experts may be resident: {report:?}"
    );

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn deepseek4_sycl_engine_places_vram_cache_on_sycl_with_cpu_dense() {
    use joshua::{
        ComputeBackend, DensePlacement, Engine, EngineOptions, ExpertPlacement, GenerationOptions,
        VramExpertCache,
    };
    let Some(_) = sycl_gpu_or_skip() else { return };
    let dir = common::model_dir("sycl-ds4-engine-cache-placement");
    common::write_tiny_deepseek4_gguf(&dir.join("model.gguf"));
    let cpu = Engine::with_options(
        &dir,
        EngineOptions::with_n_ctx(64).backend(ComputeBackend::Cpu),
    )
    .unwrap();
    let gen = GenerationOptions {
        max_tokens: 4,
        temperature: 0.,
        ..Default::default()
    };
    let (expected, expected_usage, _, _) = cpu.complete_raw("hello a", &gen).unwrap();

    // 1. Default Auto/Auto/Auto: never silently builds the cache on CPU.
    let auto_all = Engine::with_options(
        &dir,
        EngineOptions::with_n_ctx(64)
            .backend(ComputeBackend::Sycl)
            .dense_placement(DensePlacement::Auto)
            .expert_placement(ExpertPlacement::Auto),
    )
    .unwrap();
    assert!(auto_all.device().is_sycl());
    assert!(auto_all.expert_device().is_sycl());
    assert!(auto_all.device_expert_cache().is_some_and(|b| b > 0));
    let (actual, usage, _, _) = auto_all.complete_raw("hello a", &gen).unwrap();
    assert_eq!(actual, expected, "auto/auto/auto greedy mismatch");
    assert_eq!(usage.completion_tokens, expected_usage.completion_tokens);

    // 2. Dense Cpu + Expert Auto + Cache Auto: dense stays on CPU, cache on SYCL.
    let cpu_dense_auto = Engine::with_options(
        &dir,
        EngineOptions::with_n_ctx(64)
            .backend(ComputeBackend::Sycl)
            .dense_placement(DensePlacement::Cpu)
            .expert_placement(ExpertPlacement::Auto)
            .vram_expert_cache(VramExpertCache::Auto),
    )
    .unwrap();
    assert!(cpu_dense_auto.dense_device().is_cpu());
    assert!(cpu_dense_auto.expert_device().is_sycl());
    assert!(cpu_dense_auto.device_expert_cache().is_some_and(|b| b > 0));
    let (actual, usage, _, _) = cpu_dense_auto.complete_raw("hello a", &gen).unwrap();
    assert_eq!(actual, expected, "cpu dense + auto cache greedy mismatch");
    assert_eq!(usage.completion_tokens, expected_usage.completion_tokens);

    // 3. Dense Cpu + Expert Host + Cache Auto: stays fully on CPU.
    let cpu_dense_host_auto = Engine::with_options(
        &dir,
        EngineOptions::with_n_ctx(64)
            .backend(ComputeBackend::Sycl)
            .dense_placement(DensePlacement::Cpu)
            .expert_placement(ExpertPlacement::Host)
            .vram_expert_cache(VramExpertCache::Auto),
    )
    .unwrap();
    assert!(cpu_dense_host_auto.dense_device().is_cpu());
    assert!(cpu_dense_host_auto.expert_device().is_cpu());
    assert_eq!(cpu_dense_host_auto.device_expert_cache(), None);

    // 4. Dense Cpu + Expert Host + explicit Bytes: cache still runs on SYCL.
    let cpu_dense_host_fixed = Engine::with_options(
        &dir,
        EngineOptions::with_n_ctx(64)
            .backend(ComputeBackend::Sycl)
            .dense_placement(DensePlacement::Cpu)
            .expert_placement(ExpertPlacement::Host)
            .vram_expert_cache(VramExpertCache::Bytes(3 * SLOT_BYTES)),
    )
    .unwrap();
    assert!(cpu_dense_host_fixed.dense_device().is_cpu());
    assert!(cpu_dense_host_fixed.expert_device().is_sycl());
    assert_eq!(
        cpu_dense_host_fixed.device_expert_cache(),
        Some(3 * SLOT_BYTES)
    );
    let (actual, usage, _, _) = cpu_dense_host_fixed.complete_raw("hello a", &gen).unwrap();
    assert_eq!(actual, expected, "cpu dense + fixed cache greedy mismatch");
    assert_eq!(usage.completion_tokens, expected_usage.completion_tokens);

    // 5. Dense Cpu + oversized explicit Bytes: rejected against remaining budget
    // (2 GiB − 1 GiB headroom − 512 MiB CPU-dense scratch = 0.50 GiB).
    let oversized = match Engine::with_options(
        &dir,
        EngineOptions::with_n_ctx(64)
            .backend(ComputeBackend::Sycl)
            .dense_placement(DensePlacement::Cpu)
            .expert_placement(ExpertPlacement::Host)
            .device_memory_budget(Some(2 << 30))
            .vram_expert_cache(VramExpertCache::Bytes(1 << 30)),
    ) {
        Err(err) => err.to_string(),
        Ok(_) => panic!("oversized explicit cache budget must be rejected"),
    };
    assert!(
        oversized.contains("only 0.50 GiB is available"),
        "expected remaining allowance error, got: {oversized}"
    );

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn deepseek4_sycl_cpu_device_skips_auto_vram_cache_and_keeps_explicit_on_cpu() {
    use joshua::{
        ComputeBackend, DensePlacement, Engine, EngineOptions, ExpertPlacement, GenerationOptions,
        VramExpertCache,
    };
    let Some(dev) = sycl_or_skip() else { return };
    if !dev.is_sycl_cpu() {
        eprintln!("SKIP: SYCL device 0 is a GPU, not a CPU runtime");
        return;
    }
    assert!(
        joshua::placement::device_memory_info(&dev).is_none(),
        "SYCL CPU runtimes report system RAM, not dedicated VRAM"
    );

    let dir = common::model_dir("sycl-cpu-ds4-cache-placement");
    common::write_tiny_deepseek4_gguf(&dir.join("model.gguf"));
    let cpu = Engine::with_options(
        &dir,
        EngineOptions::with_n_ctx(64).backend(ComputeBackend::Cpu),
    )
    .unwrap();
    let gen = GenerationOptions {
        max_tokens: 4,
        temperature: 0.,
        ..Default::default()
    };
    let (expected, expected_usage, _, _) = cpu.complete_raw("hello a", &gen).unwrap();

    // Auto cache must stay off on a SYCL CPU runtime even with an explicit budget.
    for budget in [None, Some(16 << 30)] {
        let engine = Engine::with_options(
            &dir,
            EngineOptions::with_n_ctx(64)
                .backend(ComputeBackend::Sycl)
                .dense_placement(DensePlacement::Cpu)
                .expert_placement(ExpertPlacement::Auto)
                .vram_expert_cache(VramExpertCache::Auto)
                .device_memory_budget(budget),
        )
        .unwrap();
        assert!(engine.device().is_sycl_cpu());
        assert!(engine.dense_device().is_cpu());
        assert!(engine.expert_device().is_cpu());
        assert_eq!(engine.device_expert_cache(), None);
    }

    // Explicit fixed budget still works as a CPU software pool without claiming
    // the SYCL CPU device as an accelerator expert target.
    let explicit = Engine::with_options(
        &dir,
        EngineOptions::with_n_ctx(64)
            .backend(ComputeBackend::Sycl)
            .dense_placement(DensePlacement::Cpu)
            .vram_expert_cache(VramExpertCache::Bytes(3 * SLOT_BYTES)),
    )
    .unwrap();
    assert!(explicit.device().is_sycl_cpu());
    assert!(explicit.dense_device().is_cpu());
    assert!(explicit.expert_device().is_cpu());
    assert_eq!(explicit.device_expert_cache(), Some(3 * SLOT_BYTES));
    let (actual, usage, _, _) = explicit.complete_raw("hello a", &gen).unwrap();
    assert_eq!(actual, expected);
    assert_eq!(usage.completion_tokens, expected_usage.completion_tokens);

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn qwen3moe_sycl_cpu_device_keeps_auto_experts_on_host_with_cpu_dense() {
    use joshua::{ComputeBackend, DensePlacement, Engine, EngineOptions, GenerationOptions};
    let Some(dev) = sycl_or_skip() else { return };
    if !dev.is_sycl_cpu() {
        eprintln!("SKIP: SYCL device 0 is a GPU, not a CPU runtime");
        return;
    }

    let dir = common::model_dir("sycl-cpu-qwen3moe-placement");
    common::write_tiny_qwen3moe_gguf(&dir.join("model.gguf"));
    let cpu = Engine::with_options(
        &dir,
        EngineOptions::with_n_ctx(64).backend(ComputeBackend::Cpu),
    )
    .unwrap();
    let sycl_cpu = Engine::with_options(
        &dir,
        EngineOptions::with_n_ctx(64)
            .backend(ComputeBackend::Sycl)
            .dense_placement(DensePlacement::Cpu),
    )
    .unwrap();
    assert!(sycl_cpu.device().is_sycl_cpu());
    assert!(sycl_cpu.dense_device().is_cpu());
    assert!(sycl_cpu.expert_device().is_cpu());

    let gen = GenerationOptions {
        max_tokens: 4,
        temperature: 0.,
        ..Default::default()
    };
    let (expected, expected_usage, _, _) = cpu.complete_raw("hello a", &gen).unwrap();
    let (actual, usage, _, _) = sycl_cpu.complete_raw("hello a", &gen).unwrap();
    assert_eq!(actual, expected);
    assert_eq!(usage.completion_tokens, expected_usage.completion_tokens);

    std::fs::remove_dir_all(&dir).ok();
}
