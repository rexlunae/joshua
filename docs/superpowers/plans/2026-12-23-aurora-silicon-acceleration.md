# Aurora Silicon (Apple Silicon Linux) Hardware Acceleration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver macOS-class ML acceleration and unified-memory efficiency for Joshua on Apple Silicon Macs running Aurora Silicon / Omarchy Linux across Vulkan 1.4 (`vendor/candle-core`), `aarch64` CPU SIMD/SME (`src/`), 16 KiB / 32 MiB huge pages, and an `omarchy-ane` (`libane`) NPU plugin (`crates/joshua-ane-npu`).

**Architecture:** Build six cleanly decoupled subsystems on top of Joshua's existing `vendor/candle-core/src/vulkan_backend`, `src/mmap_tensor.rs`, `src/attention.rs`, `src/simd.rs`, and `src/npu/mod.rs` boundaries without adding any C/C++ build dependencies. All Vulkan paths and the `libane` plugin are hardware-tested on Kleya's Vulkan 1.4 GPUs and a mock `libane.so`; `aarch64` SIMD/SME kernels are cross-compile-verified via `aarch64-unknown-linux-gnu`.

**Tech Stack:** Rust 1.89+, `ash` (dynamic Vulkan 1.4 loader), `naga` v27 (pure-Rust GLSL/WGSL → SPIR-V), pure-Rust SPIR-V 1.6 word emitter for `VK_KHR_cooperative_matrix`, `libloading`, `half`, `serde_json`, `aarch64` `std::arch` + pure-asm ARMv9 SME leaf.

**Spec:** `docs/superpowers/specs/2026-12-23-aurora-silicon-acceleration-design.md`

## Global Constraints

- Pure Rust default and `--features vulkan` builds: zero C/C++ compilers, zero `glslc`/`shaderc`, zero link-time vendor SDKs.
- Vulkan version & extension fallback: request up to `VK_API_VERSION_1_4` (floor `VK_API_VERSION_1_2`); all new extensions (`VK_EXT_external_memory_host`, `VK_KHR_shader_float16_int8`, `VK_KHR_16bit_storage`, `VK_KHR_cooperative_matrix`) are optional and probed before enabling; `llvmpipe` CI tests stay green.
- Numerical parity & default adapter policy (Decisions 1A & 2A):
  - Non-Apple Vulkan GPUs keep F32 fused prefill default (`≤ 1e-4` parity on `vulkan_quantized_parity`; Arc B50 `precise_math` `1e-5` untouched).
  - FP16 prefill & `VK_KHR_cooperative_matrix` auto-enable only on Apple AGX (`0x106B`), opt-in on Kleya via `JOSHUA_VULKAN_PREFILL_FP16=1` / `JOSHUA_VULKAN_COOP_MAT=1` (`≤ 1e-3` parity, automatic F32 fallback if `|x| > 65504.0`).
  - `Qgemv::AppleAgx` accumulates in `f32` (`≤ 1e-4` parity across all block formats including `IQ2_XXS`).
  - `NeonDotProd` / `NeonI8mm` auto-enable on capable `aarch64` CPUs (`≤ 1e-5` vs Q8_0-activation ref, `≤ 2e-3` vs F32 ref; `JOSHUA_SIMD=neon` restores exact F32); `Sme` accumulates exact F32.
- Memory & safety invariants: never call `MADV_DONTNEED` on anonymous mappings (`file_backed == false`); keep `Arc<HostImportChunk>` alive in `Exec::garbage` across in-flight batches; preserve lock order `quant_gemm_scratch -> exec -> mem` and per-thread `fault_slot`.
- Fixed-param B50 CubeCL `.wgsl` files, `k_qgemv_f64`, `k_q8_precise`, `k_qgemv_mali*`, and `VulkanStorage::matmul` (`F32`-only) keep their existing contracts.
- Never panic across `extern "C"` boundaries in `crates/joshua-ane-npu`; keep the original `/home/tserica/joshua` checkout untouched (all work in `/home/tserica/joshua-aurora-silicon`).

## Review Focus

1. **Unaligned or tail-straddling GGUF tensor on Vulkan zero-copy import** (offset not a multiple of `minStorageBufferOffsetAlignment`, or tensor ending inside a partial tail page of an unpadded mmap) — must bind with `w_byte_off` or cleanly decline and fall back to upload without OOB reads (pinned in Task 3).
2. **In-flight `HostImportChunk` drop & aliased sub-range hazards** (two tensors sharing one imported `vk::Buffer` at different offsets, or dropping a `QVulkanStorage` before `flush()`) — `Exec::garbage` must retain the chunk until fence wait, and barrier tracking must compare `(vk::Buffer, offset, range)` spans (pinned in Tasks 3 and 8).
3. **FP16 activation overflow (`|x| > 65504.0`) during FP16 / cooperative-matrix prefill** — must fall back to `k_qmm_fused_f32` instead of producing `NaN`/`Inf` logits (pinned in Tasks 5 and 6).
4. **Non-tile-multiple shapes & non-zero `past` causal offsets** (`m ∈ {17, 33, 65}`, `n = 13`, `seq_total = 513`, `past = 19, seq_len = 7`, `dk = 96`) on `AppleAgx`, `k_qmm_fused`, `k_coop_qmm_f16_f32`, and Vulkan SDPA — must match CPU reference with zero OOB writes (pinned in Tasks 4, 5, 6, and 7).
5. **Malformed `.anec.json`, older `libane.so` lacking optional symbols (`ane_chan_map`/`ane_device_info`), or non-contiguous `pos` in `joshua-ane-npu`** — must return clean negative error codes without UB/panics and fall back seamlessly to `__ane_send`/`__ane_read` (pinned in Task 10).

---

### Task 1: 16 KiB Base Pages & 32 MiB Huge-Page Support

**Files:**
- Modify: `src/engine/mmap.rs` (`PageSize`, `default_hugepage_bytes`, unit tests)
- Modify: `src/serve_cli.rs` (`HugePagesArg`, `From<HugePagesArg> for HugePages`, clap value names/help)
- Modify: `src/mapping.rs` (audit/generalize `PAGE_2MIB` fallback comment & 32 MiB compatibility)
- Test: `src/engine/mmap.rs` (unit tests), `src/engine/footprint.rs` (16 KiB merge test)

**Interfaces:**
- Consumes: `crate::engine::footprint::base_page_size()`
- Produces: `PageSize::ThirtyTwoMiB` with `params() == (Some(25), 32 * 1024 * 1024)`, `HugePagesArg::ThirtyTwoMb` parsing `"32mb" | "32m" | "32mib"`

- [ ] **Step 1: Write failing unit tests in `src/engine/mmap.rs` and `src/engine/footprint.rs`**

```rust
#[test]
fn page_size_thirty_two_mib_params_and_pool_selection() {
    assert_eq!(PageSize::ThirtyTwoMiB.params(), (Some(25), 32 * 1024 * 1024));
    let pool_32m = HugePool {
        page_bytes: 32 * 1024 * 1024,
        free_bytes: 128 * 1024 * 1024,
        surplus_bytes: 0,
    };
    let (chosen, degraded, len) =
        select_huge_page(&[pool_32m], 32 * 1024 * 1024, 33 * 1024 * 1024).unwrap();
    assert_eq!(chosen.page_bytes, 32 * 1024 * 1024);
    assert!(!degraded);
    assert_eq!(len, 64 * 1024 * 1024);
    // Requesting 2 MiB on a 16 KiB aarch64 host with only a 32 MiB pool degrades cleanly to 32 MiB.
    let (fallback, degraded2, len2) =
        select_huge_page(&[pool_32m], 2 * 1024 * 1024, 10 * 1024 * 1024).unwrap();
    assert_eq!(fallback.page_bytes, 32 * 1024 * 1024);
    assert!(degraded2);
    assert_eq!(len2, 32 * 1024 * 1024);
}
```
Also add a CLI parse test in `src/serve_cli.rs` verifying `--huge-pages 32mb` / `32m` / `32mib` maps to `HugePages::Explicit(PageSize::ThirtyTwoMiB)` and a `footprint.rs` test verifying `weight_ranges` with a 16 KiB page size merges cleanly at 16 KiB boundaries.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib -- page_size_thirty_two_mib`
Expected: FAIL (compile error: `PageSize::ThirtyTwoMiB` does not exist).

- [ ] **Step 3: Implement `PageSize::ThirtyTwoMiB`, CLI variant, and 16 KiB fallback**

- Add `PageSize::ThirtyTwoMiB` in `src/engine/mmap.rs` (`(Some(25), 32 * 1024 * 1024)`).
- Update `default_hugepage_bytes()` in `src/engine/mmap.rs`: keep `/proc/meminfo` `Hugepagesize:` authoritative; when unavailable on `aarch64` with `base_page_size() == 16384`, fall back to `32 * 1024 * 1024` instead of `2 * 1024 * 1024`.
- Add `HugePagesArg::ThirtyTwoMb` (`#[value(name = "32mb", aliases = ["32m", "32mib"])]`) in `src/serve_cli.rs` mapping to `HugePages::Explicit(PageSize::ThirtyTwoMiB)`.
- Audit `src/mapping.rs` so any 2 MiB fallback constant respects `default_hugepage_bytes()` when `base_page_size() == 16384` (no behavior change on 4 KiB x86_64 hosts).

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --lib -- mmap footprint serve_cli mapping`
Expected: PASS (0 failures).

- [ ] **Step 5: Commit**

```bash
git add src/engine/mmap.rs src/serve_cli.rs src/mapping.rs src/engine/footprint.rs
git commit -m "feat(mmap): support 32 MiB huge pages and 16 KiB page geometry for Apple Silicon Linux"
```

---

### Task 2: Vulkan 1.3/1.4 Capability Negotiation & Offset-Aware `Buf`

**Files:**
- Modify: `vendor/candle-core/src/vulkan_backend/mod.rs` (`Limits`, `CoopMatConfig`, `init_vulkan`, `VulkanDevice` accessors)
- Modify: `vendor/candle-core/src/vulkan_backend/kernels.rs` (`Buf`, `Exec::record` descriptor offset/range)

**Interfaces:**
- Consumes: `ash::vk` 1.2–1.4 structs & extension names
- Produces:
  - `pub struct CoopMatConfig { pub m_tile: u32, pub n_tile: u32, pub k_tile: u32 }`
  - `Limits` fields: `api_version: u32`, `subgroup_size: u32`, `subgroup_arithmetic: bool`, `shader_float16: bool`, `storage_buffer_16bit: bool`, `min_storage_offset_align: u64`, `host_memory_import_align: Option<u64>`, `coop_mat: Option<CoopMatConfig>`
  - `Buf { pub buffer: vk::Buffer, pub offset: u64, pub bytes: u64, pub byte_off: u32 }` with `Buf::whole(buffer, bytes)` helper
  - `VulkanDevice::supports_host_memory_import(&self) -> bool`, `min_imported_host_pointer_alignment(&self) -> Option<u64>`, `coop_mat(&self) -> Option<CoopMatConfig>`, `vendor_id(&self) -> u32`

- [ ] **Step 1: Write failing unit tests in `vendor/candle-core/src/vulkan_backend/mod.rs`**

```rust
#[test]
fn vulkan_limits_report_negotiated_capabilities() {
    let Some(dev) = device() else { return };
    let vd = dev.as_vulkan_device().unwrap();
    let lim = vd.limits();
    assert!(lim.api_version >= vk::API_VERSION_1_2);
    assert!(lim.min_storage_offset_align >= 1 && lim.min_storage_offset_align.is_power_of_two());
    assert!(lim.subgroup_size == 0 || lim.subgroup_size.is_power_of_two());
    if let Some(align) = lim.host_memory_import_align {
        assert!(align >= 1 && align.is_power_of_two());
    }
    if let Some(cm) = lim.coop_mat {
        assert!(cm.m_tile >= 8 && cm.n_tile >= 8 && cm.k_tile >= 8);
    }
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p candle-core --features vulkan --lib -- vulkan_limits_report_negotiated_capabilities`
Expected: FAIL (missing `Limits` fields).

- [ ] **Step 3: Implement Vulkan 1.3/1.4 negotiation, extension probing, and `Buf` offsets**

- In `init_vulkan` (`vendor/candle-core/src/vulkan_backend/mod.rs`):
  - Query `entry.try_enumerate_instance_version()` and clamp to `[VK_API_VERSION_1_2, VK_API_VERSION_1_4]`.
  - Query `PhysicalDeviceVulkan11Features`, `PhysicalDeviceVulkan12Features`, `PhysicalDeviceSubgroupProperties`, optional `VK_EXT_external_memory_host` (`PhysicalDeviceExternalMemoryHostPropertiesEXT`), and optional `VK_KHR_cooperative_matrix` (`PhysicalDeviceCooperativeMatrixFeaturesKHR` + `get_physical_device_cooperative_matrix_properties`, selecting `SUBGROUP` scope `F16 × F16 → F32` preferring `16×16×16`, then `8×8×16`, else first power-of-two `M,N,K ∈ {8,16,32}`).
  - Chain only the supported feature structs and extension names into `DeviceCreateInfo` so `llvmpipe` and Vulkan 1.2 drivers remain unaffected.
- In `kernels.rs`: extend `Buf` with `offset: u64` and `byte_off: u32`, update `Exec::record` to bind `vk::DescriptorBufferInfo { buffer: b.buffer, offset: b.offset, range: b.bytes.max(4) }`, and update existing `Buf` literals via `Buf::whole(buffer, bytes)`.

- [ ] **Step 4: Run Vulkan unit tests to verify parity and zero regressions**

Run: `cargo test -p candle-core --features vulkan --lib -- vulkan`
Expected: PASS on Kleya's Vulkan device.

- [ ] **Step 5: Commit**

```bash
git add vendor/candle-core/src/vulkan_backend/mod.rs vendor/candle-core/src/vulkan_backend/kernels.rs
git commit -m "feat(vulkan): negotiate Vulkan 1.3/1.4 features, subgroup/fp16/coop-mat/host-import caps, and Buf offsets"
```

---

### Task 3: Vulkan Zero-Copy `mmap` Weights (`VK_EXT_external_memory_host`)

**Files:**
- Modify: `vendor/candle-core/src/vulkan_backend/mod.rs` (`HostImportChunk`, `VulkanContext::host_imports`, `QVulkanStorage::from_host_mapping`, `zero_copy_enabled`, `Exec::garbage` chunk retention)
- Modify: `vendor/candle-core/src/vulkan_backend/kernels.rs` & `glsl.rs` (plumb `w_byte_off` into `k_qgemv`, `k_hgemv`, `k_qembed`, `k_hembed`, `k_dequant`, `k_dequant_half`; guard fixed-param CubeCL/Mali/F64 paths when `w.byte_off != 0`)
- Modify: `src/mmap_tensor.rs` (`qtensor_from_mmap_with_backing`, `vulkan_zero_copy_qtensor`, `file_backed`-gated `MADV_DONTNEED`)
- Modify: `src/tensor_source.rs`, `src/engine.rs`, `src/quantized_deepseek4.rs` (pass `file_backed = !anon_copy`)
- Modify: `src/engine/device.rs` (log `zero-copy weights on/off` for Vulkan)
- Test: `vendor/candle-core/src/vulkan_backend/mod.rs`, `tests/vulkan_model_tests.rs`, `src/mmap_tensor.rs`

**Interfaces:**
- Consumes: Task 2's `Limits::host_memory_import_align`, `Limits::min_storage_offset_align`, `Buf { buffer, offset, bytes, byte_off }`
- Produces:
  - `pub fn candle_core::vulkan_backend::zero_copy_enabled() -> bool` (`JOSHUA_VULKAN_ZERO_COPY`)
  - `pub unsafe fn QVulkanStorage::from_host_mapping(device: &VulkanDevice, dtype: GgmlDType, elem_count: usize, base_ptr: *const u8, map_len: usize, byte_offset: usize, keepalive: Arc<dyn std::any::Any + Send + Sync>) -> Result<Self>`
  - `pub fn qtensor_from_mmap_with_backing<R: Read + Seek>(..., file_backed: bool) -> Result<QTensor>`

- [ ] **Step 1: Write failing tests (including Review Focus #1 and #2)**

In `vendor/candle-core/src/vulkan_backend/mod.rs`:
- `vulkan_zero_copy_host_mapping_parity_and_subalignment`: mmap a page-aligned anonymous/temp file buffer containing quantized tensors at both aligned (`0`) and sub-aligned (`32`-byte, non-multiple of 256) offsets across `Q4_K`, `Q8_0`, `F16`, `IQ2_XXS`; verify `QVulkanStorage::from_host_mapping` matmul + embedding gather + `dequantize` match uploaded `QVulkanStorage::from_bytes` within `1e-5`.
- `vulkan_zero_copy_tail_exceeding_mmap_declines_cleanly`: verify a tensor whose page-rounded end exceeds `map_len` returns `Err` rather than importing out-of-bounds memory.
- `vulkan_zero_copy_drop_in_flight_keeps_chunk_alive`: enqueue a matmul on a zero-copy `QVulkanStorage`, drop the `QTensor` before `flush()`, then read back output and verify exact match with zero use-after-free.
In `src/mmap_tensor.rs`:
- `vulkan_upload_fallback_never_drops_anonymous_pages`: verify `file_backed == false` skips `MADV_DONTNEED`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p candle-core --features vulkan --lib -- vulkan_zero_copy`
Expected: FAIL (`from_host_mapping` not defined).

- [ ] **Step 3: Implement `HostImportChunk`, `from_host_mapping`, `w_byte_off`, and `mmap_tensor.rs` wiring**

- Implement `HostImportChunk` (owning `vk::Buffer`, `vk::DeviceMemory`, `Arc<dyn Any + Send + Sync>` keepalive) cached weakly in `VulkanContext::host_imports` keyed by `(base_ptr as usize, chunk_start, chunk_len)`. Chunk up to `min(4 GiB, max_storage_range)` aligned to `max(page_size, min_imported_host_pointer_alignment)`.
- Extend `Garbage` in `kernels.rs` to hold either a sub-allocated `(vk::Buffer, Alloc)` or an `Arc<HostImportChunk>` so `Drop` on a zero-copy `QVulkanStorage` defers destruction until batch fence completion.
- Plumb `w.byte_off` (in bytes) into `k_qgemv`, `k_hgemv`, `k_qembed`, `k_hembed`, `k_dequant`, and `k_dequant_half` in `glsl.rs` / `kernels.rs`. If `w.byte_off != 0`, bypass fixed-param CubeCL / Mali / F64 paths in `run_qgemv_with` and decline `GgmlDType::F32` in `from_host_mapping` (clean upload fallback).
- Wire `vulkan_zero_copy_qtensor` in `src/mmap_tensor.rs::qtensor_from_mmap_with_backing`, threading `file_backed = !anon_copy` from `src/engine.rs` / `src/tensor_source.rs` / `src/quantized_deepseek4.rs`; run interior-page `MADV_DONTNEED` after fallback upload **only** when `file_backed && vk.host_unified_memory()` and `JOSHUA_VULKAN_DROP_UPLOADED_PAGES != "0"`.
- Update `src/engine/device.rs::log_vulkan_device` to log `zero-copy weights on/off`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p candle-core --features vulkan --lib -- vulkan && cargo test --features vulkan --test vulkan_model_tests && cargo test --lib -- mmap_tensor`
Expected: PASS (0 failures, 0 fallbacks on tiny model tests).

- [ ] **Step 5: Commit**

```bash
git add vendor/candle-core/src/vulkan_backend/ src/mmap_tensor.rs src/tensor_source.rs src/engine.rs src/engine/device.rs src/quantized_deepseek4.rs
git commit -m "feat(vulkan): add zero-copy mmap weights via VK_EXT_external_memory_host"
```

---

### Task 4: Apple AGX (`0x106B`) Subgroup-Reduction Quantized GEMV

**Files:**
- Modify: `vendor/candle-core/src/vulkan_backend/wgsl.rs` (`k_qgemv_agx` WGSL shader using `enable subgroups;` + `subgroupAdd`)
- Modify: `vendor/candle-core/src/vulkan_backend/kernels.rs` (`Qgemv::AppleAgx`, `Qgemv::APPLE_VENDOR_ID = 0x106B`, `for_adapter`, `for_device`, `run_qgemv_with`)
- Modify: `vendor/candle-core/src/vulkan_backend/mod.rs` (unit tests for `AppleAgx` across all block formats + non-multiple shapes)
- Modify: `src/engine/device.rs` (log subgroup size and fp16 status)

**Interfaces:**
- Consumes: Task 2's `Limits::{subgroup_size, subgroup_arithmetic, shader_float16}` and Task 3's `Buf::byte_off`
- Produces: `Qgemv::AppleAgx`, env override `JOSHUA_VULKAN_QGEMV=apple-agx`, automatic selection for `vendor_id == 0x106B && subgroup_arithmetic`

- [ ] **Step 1: Write failing tests (including Review Focus #4)**

In `vendor/candle-core/src/vulkan_backend/mod.rs`:
- `vulkan_qgemv_apple_agx_wgsl_compiles_to_spirv`: verifies `wgsl_to_spirv(&wgsl::k_qgemv_agx())` succeeds cleanly through `naga`.
- `vulkan_qgemv_apple_agx_matches_cpu_all_formats_and_edges`: creates `VulkanDevice::new_with_qgemv(0, kernels::Qgemv::AppleAgx)` (skips if `!subgroup_arithmetic`), tests every block format (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`, `Q2K`, `Q3K`, `Q4K`, `Q5K`, `Q6K`, `Q8K`, `IQ2XXS`) at `m ∈ {1, 2, 3, 4, 5, 16}`, non-multiple `n ∈ {1, 13, 33, 64}`, and `k ∈ {256, 512}` (plus `k = 96` for 32-elem blocks) AND non-zero `w_byte_off`, asserting `≤ 1e-4` parity vs CPU F32.
- `qgemv_selects_apple_agx_for_vendor_0x106b`: unit test on `Qgemv::for_adapter(0x106B, 0, false, true) == Qgemv::AppleAgx`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p candle-core --features vulkan --lib -- apple_agx`
Expected: FAIL (`Qgemv::AppleAgx` not defined).

- [ ] **Step 3: Implement `k_qgemv_agx` WGSL shader and `Qgemv::AppleAgx` dispatch**

- In `wgsl.rs`: implement `pub fn k_qgemv_agx() -> String` with `enable subgroups;`, `@workgroup_size(128, 1, 1)`, dynamic `@builtin(subgroup_size)` + `@builtin(subgroup_invocation_id)` + `@builtin(subgroup_id)`, decoding each GGUF weight block (all formats including `IQ2_XXS`, honoring `w_byte_off`) once across up to `4` activation rows (`QGEMV_AGX_ROWS = 4`), accumulating in `f32`, reducing via `subgroupAdd(acc)` (with a 2-slot shared-memory combine only when `subgroup_size < 32`).
- In `kernels.rs`: add `Qgemv::APPLE_VENDOR_ID = 0x106B`, `Qgemv::AppleAgx`, parse `"apple-agx"` in `JOSHUA_VULKAN_QGEMV`, and dispatch `k_qgemv_agx` with grid `row_grid(n.div_ceil(cols_per_wg), m.div_ceil(4), lim.max_groups_x)`.
- Update `src/engine/device.rs::log_vulkan_device` to include `subgroup=<N>, fp16=on/off`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p candle-core --features vulkan --lib -- apple_agx && JOSHUA_VULKAN_QGEMV=apple-agx cargo test --features vulkan --test vulkan_model_tests`
Expected: PASS (0 failures, parity `≤ 1e-4`).

- [ ] **Step 5: Commit**

```bash
git add vendor/candle-core/src/vulkan_backend/wgsl.rs vendor/candle-core/src/vulkan_backend/kernels.rs vendor/candle-core/src/vulkan_backend/mod.rs src/engine/device.rs
git commit -m "feat(vulkan): add Apple AGX (0x106B) subgroup-reduction quantized GEMV"
```

---

### Task 5: Fused Tile-Dequantizing Quantized Prefill GEMM (`k_qmm_fused`)

**Files:**
- Modify: `vendor/candle-core/src/vulkan_backend/wgsl.rs` (or `glsl.rs`: `k_qmm_fused_f32` and `k_qmm_fused_f16` + activation range check)
- Modify: `vendor/candle-core/src/vulkan_backend/kernels.rs` (`prefill_fp16_enabled_on`, `run_qmm_fused`)
- Modify: `vendor/candle-core/src/vulkan_backend/mod.rs` (`QVulkanStorage::fwd` prefill path, unit tests)

**Interfaces:**
- Consumes: Task 2's `Limits::shader_float16`, Task 3's `Buf::byte_off`
- Produces: `kernels::run_qmm_fused(dev, dtype, x, w, out, m, n, k, xoff, use_f16) -> Result<()>`, `JOSHUA_VULKAN_PREFILL_FP16=0|1` override

- [ ] **Step 1: Write failing tests (including Review Focus #3 and #4)**

In `vendor/candle-core/src/vulkan_backend/mod.rs`:
- `vulkan_qmm_fused_f32_parity_and_zero_scratch_growth`: test `Q4_0`, `Q8_0`, `Q2_K`, `Q4_K`, `Q6_K`, `IQ2_XXS` at `m ∈ {17, 33, 40, 65}`, `n ∈ {13, 64, 128}`, `k ∈ {256, 512}`, asserting `≤ 1e-4` parity vs CPU F32 AND asserting `dev.inner.quant_gemm_scratch` stays `None` (zero global F32 weight scratch allocated!).
- `vulkan_qmm_fused_f16_parity_and_overflow_fallback`: test `k_qmm_fused_f16` (skipped if `!shader_float16`) at `m ∈ {17, 64}`, asserting `≤ 1e-3` parity on normal inputs, AND pass an activation containing `70000.0` (`> 65504.0`) verifying automatic fallback to `f32` with finite, accurate output (`≤ 1e-4`).

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p candle-core --features vulkan --lib -- vulkan_qmm_fused`
Expected: FAIL (`run_qmm_fused` not defined).

- [ ] **Step 3: Implement `k_qmm_fused_f32`, `k_qmm_fused_f16`, and overflow fallback**

- Implement `k_qmm_fused_f32` (`BM=64, BN=64, BK=32`, shared `f32` A/B tiles, dequantizing GGUF blocks in-tile with `w_byte_off`, `f32` accumulation) and `k_qmm_fused_f16` (`enable f16;` shared `f16` A/B tiles, `f32` accumulation).
- Add lightweight max-abs check (or fused atomic overflow flag) when `use_f16` is requested: if any input activation exceeds `65504.0`, re-dispatch `k_qmm_fused_f32`.
- Wire into `QVulkanStorage::fwd` for `m > QGEMV_MAX_ROWS` on all block-quantized formats when `!wide_dot`:
  - `use_f16` defaults to `dev.vendor_id() == Qgemv::APPLE_VENDOR_ID && lim.shader_float16 && !dev.precise_math()` (overridable via `JOSHUA_VULKAN_PREFILL_FP16=0|1`).
  - Keep existing `dequantize_into_scratch` fallback only for `F16`/`BF16` or unsupported edge cases (or route `F16`/`BF16` into `k_qmm_fused` too).

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p candle-core --features vulkan --lib -- vulkan && JOSHUA_VULKAN_PREFILL_FP16=1 cargo test -p candle-core --features vulkan --lib -- vulkan_qmm_fused`
Expected: PASS (existing `vulkan_quantized_parity` stays `≤ 1e-4` on default path; FP16 + overflow fallback pass).

- [ ] **Step 5: Commit**

```bash
git add vendor/candle-core/src/vulkan_backend/
git commit -m "feat(vulkan): add fused tile-dequantizing quantized prefill GEMM with FP16 overflow guard"
```

---

### Task 6: Pure-Rust SPIR-V `VK_KHR_cooperative_matrix` Prefill GEMM (`coop_mat.rs`)

**Files:**
- Create: `vendor/candle-core/src/vulkan_backend/coop_mat.rs` (self-contained pure-Rust SPIR-V 1.6 emitter for `k_coop_gemm_f16_f32` and `k_coop_qmm_f16_f32`)
- Modify: `vendor/candle-core/src/vulkan_backend/mod.rs` (declare `pub mod coop_mat;`, wire into `QVulkanStorage::fwd` for `m > QGEMV_MAX_ROWS`)
- Modify: `vendor/candle-core/src/vulkan_backend/kernels.rs` (`coop_mat_enabled_on`, `run_coop_gemm_f16`, `run_coop_qmm_f16`)

**Interfaces:**
- Consumes: Task 2's `Limits::coop_mat: Option<CoopMatConfig>`, Task 5's FP16 overflow check & `k_qmm_fused_f32` fallback
- Produces:
  - `coop_mat::build_coop_gemm_f16_f32(cfg: CoopMatConfig, subgroup_size: u32) -> Vec<u32>`
  - `coop_mat::build_coop_qmm_f16_f32(cfg: CoopMatConfig, subgroup_size: u32, dtype: GgmlDType) -> Option<Vec<u32>>` (for `Q4K`, `Q6K`, `Q8_0`, `Q2K`, `BF16`)
  - Env override `JOSHUA_VULKAN_COOP_MAT=0|1` (default auto on `0x106B` only)

- [ ] **Step 1: Write failing tests (including Review Focus #3 and #4)**

In `vendor/candle-core/src/vulkan_backend/coop_mat.rs` / `mod.rs`:
- `spirv_coop_mat_header_and_capabilities_valid`: unit test verifying emitted SPIR-V magic `0x07230203`, version `1.6`, `SPV_KHR_cooperative_matrix` extension string, and `CooperativeMatrixKHR` capability word (runs even without a coop-mat GPU!).
- `vulkan_coop_mat_f16_gemm_and_qmm_parity`: skips if `vd.coop_mat().is_none()`; runs `k_coop_gemm_f16_f32` (`F16`) and `k_coop_qmm_f16_f32` (`Q4K`, `Q6K`, `Q8_0`, `Q2K`, `BF16`) at `m ∈ {17, 32, 64, 129}`, `n ∈ {13, 64, 128}`, `k ∈ {256, 512}` (plus non-zero `w_byte_off`) comparing against CPU F32 (`≤ 1e-3`).
- `vulkan_coop_mat_overflow_falls_back_to_f32`: verifies `|x| > 65504.0` triggers fallback to `k_qmm_fused_f32` with finite output (`≤ 1e-4`).

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p candle-core --features vulkan --lib -- coop_mat`
Expected: FAIL (`coop_mat` module does not exist).

- [ ] **Step 3: Implement pure-Rust SPIR-V emitter in `coop_mat.rs` and wire into `QVulkanStorage::fwd`**

- Build a clean minimal SPIR-V 1.6 instruction builder in `coop_mat.rs` (types, constants, storage buffer bindings, shared `f16` workgroup tiles, `OpTypeCooperativeMatrixKHR`, `OpCooperativeMatrixLoadKHR`, `OpCooperativeMatrixMulAddKHR`, `OpCooperativeMatrixStoreKHR`, bounds-checked edge loads/stores into shared memory so non-multiple `m`/`n`/`k` never fault).
- Wire into `QVulkanStorage::fwd` (`m > QGEMV_MAX_ROWS`, `!wide_dot`, `coop_mat_enabled_on(dev)`):
  - `GgmlDType::F16` → `run_coop_gemm_f16`
  - `Q4K | Q6K | Q8_0 | Q2K | BF16` → `run_coop_qmm_f16`
  - Overflow guard falls back to `k_qmm_fused_f32`.
- Keep `VulkanStorage::matmul` (`F32`-only) untouched.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p candle-core --features vulkan --lib -- coop_mat && JOSHUA_VULKAN_COOP_MAT=1 cargo test --features vulkan --test vulkan_model_tests`
Expected: PASS on Kleya's cooperative-matrix GPU (and default `vulkan_quantized_parity` unaffected).

- [ ] **Step 5: Commit**

```bash
git add vendor/candle-core/src/vulkan_backend/coop_mat.rs vendor/candle-core/src/vulkan_backend/mod.rs vendor/candle-core/src/vulkan_backend/kernels.rs
git commit -m "feat(vulkan): add pure-Rust SPIR-V VK_KHR_cooperative_matrix prefill GEMM/QMM"
```

---

### Task 7: Fused Vulkan FlashAttention / SDPA & Explicit Causal Mask Signaling

**Files:**
- Create: `vendor/candle-core/src/vulkan_backend/sdpa.rs` (WGSL/SPIR-V decode split-K FlashDecoding + combine kernel + causal tiled prefill FlashAttention-2)
- Modify: `vendor/candle-core/src/vulkan_backend/mod.rs` & `kernels.rs` (expose `VulkanDevice::sdpa_decode`, `VulkanDevice::sdpa_prefill`, `VulkanSplitScratch`)
- Modify: `src/attention.rs` (`AttentionMask<'a>`, `cached_attention_with_mask`, `SeqKvCache::vulkan_split_scratch`, `cached_attention_vulkan_decode`, `cached_attention_vulkan_prefill`)
- Modify: `src/quantized_qwen.rs`, `src/quantized_deepseek2.rs`, `src/quantized_nemotron.rs` (pass `AttentionMask::Causal` when using standard causal mask)

**Interfaces:**
- Consumes: Task 2's `Limits::subgroup_arithmetic`
- Produces:
  - `pub enum AttentionMask<'a> { None, Causal, Explicit(&'a Tensor) }`
  - `pub fn cached_attention_with_mask(kv_cache: &mut KvCache, ty: KvCacheType, q: &Tensor, k_new: Tensor, v_new: Tensor, mask: AttentionMask<'_>, softmax_scale: f64) -> Result<Tensor>`
  - Env override `JOSHUA_VULKAN_SDPA=0|1` (default `1`)

- [ ] **Step 1: Write failing tests (including Review Focus #4)**

In `src/attention.rs` (`#[cfg(all(test, feature = "vulkan"))]`) and `vendor/candle-core/src/vulkan_backend/sdpa.rs`:
- `vulkan_sdpa_decode_matches_gemm_short_and_split_k`: tests `seq_total ∈ {1, 31, 512, 513, 1024, 2048}`, GQA ratios `1×`, `4×`, `8×`, `dk ∈ {64, 96, 128, 256}` (and `dv != dk` e.g. `dk=192, dv=128`), comparing fused Vulkan decode against `cached_attention_gemm` (`≤ 1e-4`).
- `vulkan_sdpa_prefill_causal_with_nonzero_past_matches_gemm`: tests `seq_len ∈ {2, 7, 33, 64}` with `past ∈ {0, 19, 128}` and `AttentionMask::Causal` against `cached_attention_gemm` with `moe::causal_mask` (`≤ 1e-4`).
- `vulkan_sdpa_fallback_on_explicit_mask_or_wide_head`: verifies `AttentionMask::Explicit` and `dk = 320` fall back cleanly to `cached_attention_gemm`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --features vulkan --lib -- vulkan_sdpa`
Expected: FAIL (`AttentionMask` / `vulkan_sdpa` not defined).

- [ ] **Step 3: Implement `sdpa.rs`, `AttentionMask`, and native loader call-site wiring**

- Implement WGSL kernels in `vendor/candle-core/src/vulkan_backend/sdpa.rs`:
  - `k_sdpa_decode_f32` (1 workgroup per head for `seq_total <= 512`, subgroup-reduced `Q·K^T` + online softmax)
  - `k_sdpa_decode_split_f32` + `k_sdpa_decode_combine_f32` (`seq_total > 512`, reusing `VulkanSplitScratch` stored on `SeqKvCache`)
  - `k_sdpa_prefill_f32` (FlashAttention-2 `Br=32, Bc=32` tiled online softmax with optional causal flag `k_pos <= past + q_row`)
- Wire into `src/attention.rs::cached_attention_with_mask` (`KvCacheType::F32`, `dk <= 256`, `dv <= 256`, `!activation_trace::enabled()`, `JOSHUA_VULKAN_SDPA != "0"`), keeping `cached_attention` / `cached_attention_typed` backward-compatible.
- Update standard causal call sites in `src/quantized_qwen.rs`, `src/quantized_deepseek2.rs`, and `src/quantized_nemotron.rs` to pass `AttentionMask::Causal` when the caller built a standard causal mask.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --features vulkan --lib -- attention && cargo test --features vulkan --test vulkan_model_tests`
Expected: PASS (0 failures, `≤ 1e-4` parity).

- [ ] **Step 5: Commit**

```bash
git add vendor/candle-core/src/vulkan_backend/sdpa.rs vendor/candle-core/src/vulkan_backend/mod.rs vendor/candle-core/src/vulkan_backend/kernels.rs src/attention.rs src/quantized_qwen.rs src/quantized_deepseek2.rs src/quantized_nemotron.rs
git commit -m "feat(vulkan): add fused FlashAttention/SDPA decode and causal prefill kernels"
```

---

### Task 8: Hazard-Tracked Compute Pipeline Barriers in `Exec`

**Files:**
- Modify: `vendor/candle-core/src/vulkan_backend/kernels.rs` (`BufAccess`, sub-range hazard sets on `Exec`, `barrier_count()`, `JOSHUA_VULKAN_STRICT_BARRIERS`)
- Modify: `vendor/candle-core/src/vulkan_backend/mod.rs` (unit tests for RAW/WAW/WAR hazard safety & barrier reduction)

**Interfaces:**
- Consumes: Task 2/3's `Buf { buffer, offset, bytes, .. }`
- Produces: `kernels::barrier_count() -> usize`, `JOSHUA_VULKAN_STRICT_BARRIERS=1` opt-in strict mode

- [ ] **Step 1: Write failing tests (including Review Focus #2)**

In `vendor/candle-core/src/vulkan_backend/mod.rs`:
- `vulkan_hazard_tracker_skips_barriers_for_independent_dispatches`: launch 3 independent matmuls reading the same input buffer `x` into 3 disjoint output buffers `q`, `k`, `v`; assert `barrier_count()` increases by `< 3` (at most 1 before the batch, 0 between Q/K/V) and all 3 outputs match CPU reference.
- `vulkan_hazard_tracker_emits_barrier_on_raw_waw_war_and_aliased_subranges`: unit test on the pure hazard-overlap helper verifying RAW, WAW, WAR, and overlapping vs disjoint `(vk::Buffer, offset, range)` spans on a shared zero-copy buffer.
- `vulkan_model_parity_relaxed_vs_strict_barriers`: assert tiny model logits are identical whether barriers are hazard-tracked or strict.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p candle-core --features vulkan --lib -- vulkan_hazard_tracker`
Expected: FAIL (`barrier_count` not defined).

- [ ] **Step 3: Implement sub-range hazard tracking in `Exec::record`**

- Add `pending_reads: Vec<(vk::Buffer, u64, u64)>` and `pending_writes: Vec<(vk::Buffer, u64, u64)>` to `Exec` (cleared on `flush()` and after emitting a barrier).
- Add a clean per-launch write-mask (default: last tensor buffer is `Write`, plus fault buffer when bound; multi-output kernels pass explicit `write_mask: u32`).
- Before recording each dispatch (unless `JOSHUA_VULKAN_STRICT_BARRIERS=1`): check for any overlapping range in `Read ∩ pending_writes` (RAW) or `Write ∩ (pending_writes ∪ pending_reads)` (WAW/WAR). Only emit `vkCmdPipelineBarrier` and clear both sets when a hazard exists (and always emit a post-batch memory barrier before host readback in `flush()`).

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p candle-core --features vulkan --lib -- vulkan && cargo test --features vulkan --test vulkan_model_tests`
Expected: PASS (0 failures, barrier count measurably lower on independent Q/K/V launches).

- [ ] **Step 5: Commit**

```bash
git add vendor/candle-core/src/vulkan_backend/kernels.rs vendor/candle-core/src/vulkan_backend/mod.rs
git commit -m "perf(vulkan): track per-buffer sub-range hazards to omit redundant compute barriers"
```

---

### Task 9: `aarch64` CPU SIMD Upgrade (`dotprod`, `i8mm`, and ARMv9 `SME`)

**Files:**
- Create: `src/simd_sme.rs` (pure-asm ARMv9 `SME` `fmopa` leaf with `TPIDR2_EL0 == 0` guard + dynamic `cntw` SVL tile store)
- Modify: `src/lib.rs` (declare `#[cfg(target_arch = "aarch64")] pub(crate) mod simd_sme;`)
- Modify: `src/simd.rs` (`SimdLevel::{NeonDotProd, NeonI8mm, Sme}`, `neon_dotprod_available`, `neon_i8mm_available`, `sme_available`, `JOSHUA_SIMD` parsing)
- Modify: `src/kquant_dot.rs` (`quantize_row_q8_0_neon`, `NeonDotProd` `vdotq_s32` kernels for `Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`/`Q2_K`, `NeonI8mm` `vmmlaq_s32` 2×2 microkernel, `Sme` prefill dispatch)
- Modify: `src/iq2xxs.rs` (`NeonDotProd` `vdotq_s32` row kernel)
- Modify: `src/distributed/discovery.rs` (accept & advertise `"neon-dotprod"`, `"neon-i8mm"`, `"sme"`)
- Modify: `src/quant_matmul.rs` (update `lanes` / reference tolerance match arm for `NeonDotProd`/`NeonI8mm`/`Sme`)

**Interfaces:**
- Consumes: `crate::simd::SimdLevel`
- Produces: `SimdLevel::{NeonDotProd, NeonI8mm, Sme}`, `JOSHUA_SIMD=sme|i8mm|dotprod|neon|scalar`, auto-detection `Sme > NeonI8mm > NeonDotProd > Neon` on `aarch64`

- [ ] **Step 1: Write failing unit tests in `src/simd.rs`, `src/distributed/discovery.rs`, and `src/kquant_dot.rs`**

- `src/simd.rs`: test `SimdLevel::parse` for `"dotprod"`, `"neon-dotprod"`, `"i8mm"`, `"neon-i8mm"`, `"sme"`, and ordering `Scalar < Neon < NeonDotProd < NeonI8mm < Sme`.
- `src/distributed/discovery.rs`: test capability validation accepts `"neon-dotprod"`, `"neon-i8mm"`, `"sme"`.
- `src/kquant_dot.rs` (`#[cfg(all(test, target_arch = "aarch64"))]`): parity tests comparing `NeonDotProd`, `NeonI8mm`, and `Sme` against Q8_0-activation reference (`≤ 1e-5`) and F32 reference (`≤ 2e-3` for int8 tiers, `≤ 1e-4` for `Sme` F32).

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib -- simd discovery`
Expected: FAIL (`SimdLevel::NeonDotProd` not defined).

- [ ] **Step 3: Implement `SimdLevel` tiers, `dotprod`/`i8mm` kernels, and pure-asm `SME` leaf**

- Update `src/simd.rs`, `src/distributed/discovery.rs`, and `src/quant_matmul.rs`.
- Implement `quantize_row_q8_0_neon` + `#[target_feature(enable = "dotprod,fp16")]` `vdotq_s32` kernels (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q2_K`, `IQ2_XXS`) and `#[target_feature(enable = "i8mm,dotprod,fp16")]` `vmmlaq_s32` 2×2 microkernel (`m >= 2`).
- Implement `src/simd_sme.rs` with a self-contained `core::arch::asm!` leaf (`#[inline(never)]`) that checks `mrs xtmp, tpidr2_el0` (returning `false` immediately if non-zero so caller falls back to `try_tiled_neon`), runs `smstart` + `zero {za}` + dynamic `cntw` `fmopa` loop + `st1w` + `smstop`, with all Rust/dequantization strictly outside streaming mode.
- Ensure `rustup target add aarch64-unknown-linux-gnu` is present (or check availability) so the `aarch64` cfg code is compile-checked on Kleya.

- [ ] **Step 4: Run host tests and `aarch64` cross-compile check**

Run: `cargo test --lib -- simd kquant_dot quant_matmul iq2xxs discovery && cargo check --target aarch64-unknown-linux-gnu --tests`
Expected: PASS on x86_64 host tests and 0 errors/warnings on `aarch64-unknown-linux-gnu` target check.

- [ ] **Step 5: Commit**

```bash
git add src/lib.rs src/simd.rs src/simd_sme.rs src/kquant_dot.rs src/iq2xxs.rs src/quant_matmul.rs src/distributed/discovery.rs
git commit -m "feat(simd): add aarch64 dotprod, i8mm, and ARMv9 SME quantized matmul kernels"
```

---

### Task 10: `crates/joshua-ane-npu` — Pure-Rust `omarchy-ane` (`libane`) NPU Plugin

**Files:**
- Modify: `Cargo.toml` (add `"crates/joshua-ane-npu"` to workspace `members`)
- Create: `crates/joshua-ane-npu/Cargo.toml` (`crate-type = ["cdylib", "rlib"]`, deps: `libloading`, `serde`, `serde_json`, `half`, `libc`)
- Create: `crates/joshua-ane-npu/README.md`
- Create: `crates/joshua-ane-npu/src/libane.rs` (exact `libane/ane.h` FFI structs & dynamic loader + per-`dev_id` mutex)
- Create: `crates/joshua-ane-npu/src/manifest.rs` (`.anec.json` parser, path resolution, validation)
- Create: `crates/joshua-ane-npu/src/lib.rs` (`joshua_npu_init`, `joshua_npu_forward`, `joshua_npu_reset`, `joshua_npu_free`, `catch_unwind` FFI guards)
- Create: `crates/joshua-ane-npu/tests/mock_libane.rs` + `crates/joshua-ane-npu/tests/integration.rs` (pure-Rust mock `libane.so` fixture + `InProcessBackend` & `ShimBackend` tests)

**Interfaces:**
- Consumes: Joshua's `joshua_npu_*` C ABI (`src/npu/mod.rs`) and `joshuaswarren/omarchy-ane` `libane/ane.h` ABI
- Produces: `libjoshua_ane_npu.so` exporting `joshua_npu_init`, `joshua_npu_forward`, `joshua_npu_reset`, `joshua_npu_free`

- [ ] **Step 1: Write failing unit & integration tests (including Review Focus #5)**

In `crates/joshua-ane-npu/tests/integration.rs`:
- `ane_plugin_in_process_and_shim_end_to_end`: compiles a tiny pure-Rust mock `libane.so` (both full-featured with `ane_chan_map` and legacy variant without optional `ane_chan_map`/`ane_device_info`), writes a `.anec.json` manifest with `logits_dtype: "f16"` and `kv_state_pairs`, loads `libjoshua_ane_npu.so` through both `InProcessBackend` and `ShimBackend`, verifies multi-token prefill, sequential decode with KV-state propagation, `f16 -> f32` logits, and `reset` zeroing KV state.
- `ane_plugin_rejects_bad_manifest_missing_lib_and_bad_pos`: verifies missing `libane.so`, mismatched `kv_state_pairs` sizes, undersized output channel, and non-contiguous `pos` all return clean negative errors without panicking.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p joshua-ane-npu`
Expected: FAIL (package does not exist yet).

- [ ] **Step 3: Implement `crates/joshua-ane-npu`**

- `libane.rs`: exact `#[repr(C)] pub struct AneDevInfo { abi_major: c_int, chip_family: u32, fd: c_int }`; dynamic load via `JOSHUA_ANE_LIB` → `libane.so` → `/usr/lib/libane.so` → `/usr/local/lib/libane.so`; required symbols (`__ane_init`, `__ane_free`, `__ane_src_size`, `__ane_dst_size`, `__ane_send`, `__ane_read`, `ane_exec`) and optional symbols (`ane_device_info`, `__ane_init_shift`, `ane_chan_map` with `dir = 0` src / `dir = 1` dst); per-`dev_id` mutex around `ane_exec`.
- `manifest.rs`: `.anec.json` discovery (`path` if `.anec.json` else `<path>.anec.json`), relative `anec_path` resolved from manifest parent dir, strict validation of channel sizes and `kv_state_pairs` size equality.
- `lib.rs`: implement `joshua_npu_init`, `joshua_npu_forward`, `joshua_npu_reset`, `joshua_npu_free` wrapped in `std::panic::catch_unwind` so no Rust panic can unwind across C FFI. Use `ane_chan_map` when present, falling back cleanly to preallocated full-channel staging buffers + `__ane_send`/`__ane_read`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p joshua-ane-npu && cargo test --test npu_tests`
Expected: PASS (0 failures).

- [ ] **Step 5: Commit**

```bash
git add Cargo.toml crates/joshua-ane-npu/
git commit -m "feat(npu): add pure-Rust joshua-ane-npu plugin for omarchy-ane libane"
```

---

## Final Whole-Branch Verification

After all 10 tasks complete:
1. `cargo build` (default pure-Rust build — zero C/C++ deps)
2. `cargo test --lib` (full pure-Rust library suite)
3. `cargo test -p candle-core --features vulkan --lib -- vulkan`
4. `cargo test --features vulkan --test vulkan_model_tests`
5. `JOSHUA_VULKAN_QGEMV=apple-agx cargo test --features vulkan --test vulkan_model_tests`
6. `JOSHUA_VULKAN_COOP_MAT=1 cargo test -p candle-core --features vulkan --lib -- coop_mat`
7. `cargo test -p joshua-ane-npu && cargo test --test npu_tests`
8. `cargo check --target aarch64-unknown-linux-gnu --tests`
