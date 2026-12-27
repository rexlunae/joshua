# Aurora Silicon (Apple Silicon Linux) Hardware Acceleration Design (Approach C)

**Date:** 2026-12-23
**Status:** Implemented & Merged in PR #354 (historical spec — post-merge hardware qualification tracked in [docs/PLAN.md](../../PLAN.md); note `src/attention.rs` was modularized into `src/attention/` in PR #372)
**Target Hardware:**
- **Primary deployment target:** Apple Silicon Macs (M1–M6, e.g., MacBook Pro M5 Pro) running **Aurora Silicon / Omarchy Linux** (`aarch64`, 16 KiB kernel pages, Mesa **Borealis** Vulkan 1.4 driver for Apple AGX vendor `0x106B`, ARMv8.2+ `dotprod`/`i8mm` and M4–M6 ARMv9 `SME`, and `omarchy-ane` / `libane` DRM accelerator).
- **Development & CI verification host:** **Kleya** — Linux x86_64, AMD Ryzen 9 9950X, AMD RADV unified iGPU (Vulkan 1.4), Intel Arc Pro B50 (Vulkan 1.4, `0x8086`/`0xE212`), RTX 5060 Ti (Vulkan 1.4 / CUDA), and `llvmpipe` (Vulkan 1.3). All four target Vulkan extensions (`VK_EXT_external_memory_host`, `VK_KHR_shader_float16_int8`, `VK_KHR_shader_integer_dot_product`, `VK_KHR_cooperative_matrix`) are exposed on Kleya's Vulkan 1.4 drivers for functional and numerical parity testing.

---

## 1. Intent and Why

Joshua's macOS performance on Apple Silicon relies on Metal (`vendor/candle-metal-kernels` + `src/zero_copy_metal.rs`) for zero-copy unified-memory weights, Apple-tuned quantized GEMV/GEMM (`simdgroup_matrix`), and fused SDPA. Under **Aurora Silicon (Linux)**, Apple's proprietary Metal framework does not exist, and reimplementing Metal + `MPS`/`MPSGraph` + `MetalFX` is a multi-year effort with poor return on investment.

Instead, ML performance on Apple Silicon Linux is governed by hardware access—not Metal's API syntax:
- **Bandwidth-bound decode** is governed by unified-memory zero-copy mapping, 32-wide subgroup reductions, and quantized memory traffic.
- **Compute-bound prefill and long context** are governed by fused quantized GEMMs, hardware matrix tiles (`VK_KHR_cooperative_matrix`), fused FlashAttention/SDPA, and eliminating redundant per-dispatch pipeline barriers.
- **Host-side MoE routed experts** (which Joshua keeps on the CPU by default) are governed by `aarch64` SIMD (`dotprod`, `i8mm`, `fp16`, and M4–M6 ARMv9 `SME`) and 16 KiB / 32 MiB huge-page awareness.
- **Apple Neural Engine (ANE)** offloading fits directly behind Joshua's existing `joshua_npu_*` plugin ABI (`src/npu/mod.rs`) via `omarchy-ane`'s `libane`.

Today, six concrete gaps keep Joshua far below Apple Silicon's hardware ceiling on Aurora Silicon:
1. **Vulkan copies all weights instead of aliasing `mmap`:** `src/mmap_tensor.rs` aliases `mmap` zero-copy on OpenCL (`CL_MEM_USE_HOST_PTR`) and macOS Metal (`src/zero_copy_metal.rs`), but `QVulkanStorage` uploads a second copy of every weight block into sub-allocated `VkDeviceMemory`—doubling RAM usage on unified-memory Macs. Additionally, `src/engine/mmap.rs` lacks an explicit `32mb` huge-page selector for 16 KiB `aarch64` Linux kernels.
2. **Apple AGX (`0x106B`) falls back to `Qgemv::Generic`:** `Qgemv::for_adapter` only specializes for Intel Arc B50 (`0x8086`/`0xE212`) and Arm Mali (`0x13B5`). On Apple AGX it runs a 256-thread workgroup with an 8-barrier shared-memory reduction tree and F32-only math, ignoring AGX's 32-wide simdgroups (`subgroupAdd`) and 2× FP16 throughput.
3. **Vulkan prefill materializes full F32 weight matrices:** For `m > 16`, `vendor/candle-core/src/vulkan_backend/mod.rs` dequantizes the entire weight matrix to an F32 scratch buffer and runs a generic F32 tiled GEMM, rather than fused tile-dequantizing GEMM or `VK_KHR_cooperative_matrix`.
4. **Vulkan attention is unfused and barrier-heavy:** Unlike `cached_attention_cuda_decode` or Metal's `scaled_dot_product_attention.metal`, Vulkan runs `Q·K^T` → `softmax` → `scores·V` as separate dispatches (materializing $O(T^2)$ scores) and inserts a global compute→compute barrier after every dispatch in `kernels::Exec`.
5. **CPU `aarch64` SIMD stops at base F32 NEON:** `src/simd.rs` has only `SimdLevel::Neon` (4-lane `fmla`), leaving `dotprod`, `i8mm`, `fp16`, and M4–M6 ARMv9 `SME` unused for CPU MoE experts and CPU fallback.
6. **No ANE plugin:** Joshua has a process-isolated NPU plugin boundary (`src/npu/mod.rs`), but no `cdylib` plugin targeting `omarchy-ane`'s `libane`.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Vulkan zero-copy weights & 16 KiB/32 MiB huge pages:** Alias `mmap`-backed GGUF tensors directly into Vulkan via `VK_EXT_external_memory_host` on unified-memory GPUs (with automatic fallback to upload + file-backed-only `MADV_DONTNEED` page release when unsupported, and `JOSHUA_VULKAN_ZERO_COPY=0` opt-out), and support explicit `32mb` huge pages alongside `2mb`/`1gb` for 16 KiB `aarch64` Linux.
- **Apple AGX (`0x106B`) decode GEMV:** Add `Qgemv::AppleAgx` using 32-wide subgroup reductions (`subgroupAdd`) and multi-row weight reuse (up to 4 activation rows) across all block-quantized GGUF formats handled by `QVulkanStorage` (including `IQ2_XXS`), selectable automatically on vendor `0x106B` or via `JOSHUA_VULKAN_QGEMV=apple-agx`.
- **Vulkan 1.3/1.4 fused quantized prefill & cooperative matrix:** Upgrade Vulkan instance/device negotiation cleanly to Vulkan 1.3/1.4 (with 1.2 fallback), replace full-matrix F32 scratch dequantization with fused tile-dequantizing quantized GEMM (F32 staging by default on non-Apple GPUs; FP16 + pure-Rust SPIR-V `VK_KHR_cooperative_matrix` auto-enabled on Apple AGX `0x106B` and opt-in via env vars on Kleya).
- **Fused Vulkan SDPA / FlashAttention & hazard-tracked barriers:** Implement fused single-token split-K decode and multi-token causal tiled prefill attention (`KvCacheType::F32`) in `vulkan_backend` wired into `src/attention.rs` with explicit causal-mask signaling, plus per-buffer RAW/WAW/WAR hazard tracking in `kernels::Exec` to omit unnecessary global compute barriers (`JOSHUA_VULKAN_STRICT_BARRIERS=1` override).
- **Modern `aarch64` CPU SIMD (`src/simd.rs`, `src/kquant_dot.rs`, `src/iq2xxs.rs`):** Add runtime-detected `NeonDotProd` (`dotprod` + `fp16`), `NeonI8mm` (`i8mm`), and `Sme` (ARMv9 `sme` F32 tiled GEMM) tiers—auto-enabled by default on capable `aarch64` CPUs (with `JOSHUA_SIMD=neon` to force exact F32 activations when bisecting).
- **Pure-Rust `crates/joshua-ane-npu` driver & plugin:** Implement a 100% pure-Rust `cdylib`/`rlib` speaking directly to Linux's `/dev/accel/accel*` DRM ioctl/`mmap` UAPI across **all four Apple Silicon ANE ABIs** (ABI 1 M1/H13, ABI 2 M2/H14, ABI 3 M3–M5/H15–H17, ABI 0 M6/H18) with **zero `libloading` and zero C `libane.so` dependency**, exporting `joshua_npu_init`, `joshua_npu_forward`, `joshua_npu_reset`, and `joshua_npu_free` driven by a `.anec.json` sidecar manifest, and verified on Kleya via a pure-Rust `AneTransport` mock DRM backend.

### Non-Goals
- Reimplementing Apple's Metal API (`MTLDevice`, MSL compiler, AIR `.metallib`, `MPS`/`MPSGraph`, or `MetalFX`).
- Compiling GGUF models directly into `.anec` MIL/HWX binaries inside Joshua (`mil-hwx-compiler` handles offline compilation; `joshua-ane-npu` loads precompiled `.anec` artifacts described by a manifest).
- Wiring `NpuBackend` into `src/speculative.rs` as a speculative draft backend *(builder call: `src/npu/mod.rs` currently backs full-model `NpuSession`; speculative-draft NPU wiring is deferred to a dedicated follow-up)*.
- Enabling `KvCacheType::F16` end-to-end on Vulkan (`SeqKvCache` / `VulkanStorage::matmul` F16 caches) *(builder call: Subsystem 4 targets `KvCacheType::F32` matching `cached_attention_cuda_decode` and `SeqKvCache::new_typed`'s current non-CPU contract; F16 KV cache on Vulkan is deferred to a follow-up)*.
- Rewriting Joshua's non-Vulkan backends (CUDA, SYCL, OpenCL, macOS Metal) or changing existing Arc B50 validated precision math behavior (`VALIDATED_B50_PRECISE_MATH` / `precise_math`).
- Benchmark tuning of tile constants against physical Apple M5 Pro hardware during the Kleya-only build phase.

### Anti-Goals
- **Never break the pure-Rust default build:** `cargo build` and `cargo build --features vulkan` must continue requiring zero C/C++ compilers, zero `glslc`/`shaderc` C++ bindings, and zero link-time vendor SDKs.
- **Never regress default Kleya / CI numerical parity:** Non-Apple Vulkan GPUs keep F32 fused prefill as default (preserving the existing `1e-4` assertion in `vulkan_quantized_parity` and `1e-5` on `precise_math` B50). Explicit FP16 / cooperative-matrix paths target `≤ 1e-3` (with automatic F32 fallback if input activations exceed FP16 finite range `|x| > 65504`). Integer-dot `aarch64` paths (`NeonDotProd` / `NeonI8mm`) target `≤ 2e-3` against F32 (matching `llama.cpp` and `MaliInt8`) and `≤ 1e-5` against a Q8_0-activation reference.
- **Never run `MADV_DONTNEED` on anonymous mappings (`HugePages::Explicit` / `MAP_HUGETLB`):** Doing so discards model weights irreversibly (`src/engine.rs:2873`).
- **Never leak Vulkan allocations or silently double unified memory:** Zero-copy host-pointer buffers must keep `Arc<Mmap>` alive across in-flight command buffers (`Exec::garbage`), and fused prefill must not retain per-weight scratch buffers.

---

## 3. Constraints

- **Pure Rust & Dynamic Loading:** Vulkan uses `ash` (`loaded` feature) + `naga` (already vendored) + a self-contained pure-Rust SPIR-V word emitter for `VK_KHR_cooperative_matrix`. `crates/joshua-ane-npu` uses `libloading` (`dlopen`) against `libane.so` at runtime—no C compiler or `libane.a` required at build time.
- **Vulkan Version & Extension Fallback:** `init_vulkan` queries `try_enumerate_instance_version` and requests up to Vulkan 1.4 while continuing to work cleanly on Vulkan 1.2/1.3 drivers (including CI's `llvmpipe`). Every new extension (`VK_EXT_external_memory_host`, `VK_KHR_shader_float16_int8`, `VK_KHR_16bit_storage`, `VK_KHR_cooperative_matrix`) is optional and probed before enabling.
- **Apple Silicon Page Geometry:** Base page size is 16 KiB (`sysconf(_SC_PAGESIZE) == 16384`); PMD huge page size is 32 MiB (`MAP_HUGE_SHIFT = 25`). Host-pointer imports align base pointers and lengths to `max(base_page_size, minImportedHostPointerAlignment)` (both are powers of two, so `max == lcm`).
- **Thread Safety & Fault Reporting:** Preserves Joshua's existing per-thread fault slot (`fault_slot`), lock ordering (`quant_gemm_scratch -> exec -> mem`), and per-handle `precise_math` isolation.
- **Shared Code & CLI Discipline (`AGENTS.md`):** Reuse `src/mmap_tensor.rs`, `src/attention.rs`, `src/engine/mmap.rs`, `src/simd.rs`, and `src/npu/mod.rs` rather than creating parallel abstractions.
- **Verification Split:** All Vulkan tracks (1–4) and the ANE plugin (6) pass automated tests on Kleya (real Vulkan 1.4 drivers + `llvmpipe` + mock `libane` `.so`). Track 5 (`aarch64` SIMD) must compile cleanly for `aarch64-unknown-linux-gnu` (`cargo check --target aarch64-unknown-linux-gnu` after installing the rustup target) and include `aarch64` unit tests structured to run natively on Aurora Silicon.

---

## 4. Approaches Considered

1. **Approach A — Full Vulkan + `aarch64` SIMD + 16 KiB/32 MiB Hugepages (defer ANE)**
   - *Pros:* Every implemented component is either hardware-tested on Kleya or standard ARM ISA cross-checked; zero risk of `libane` ABI mismatch.
   - *Cons:* Leaves Joshua's existing `src/npu` plugin architecture unused on Aurora Silicon until a second spec.
2. **Approach B — Vulkan-Only First**
   - *Pros:* Smallest surface area; fastest to land.
   - *Cons:* Leaves MoE CPU experts stuck on 4-lane F32 NEON and defers ANE entirely.
3. **Approach C — Approach A + `crates/joshua-ane-npu` against `omarchy-ane`'s `libane/ane.h` — SELECTED**
   - *Pros:* Delivers the complete Aurora Silicon acceleration stack across GPU (Vulkan 1.4), CPU (`aarch64` SIMD/SME), memory (zero-copy mmap + 16 KiB/32 MiB huge pages), and ANE (`libane` plugin). Pinning `joshuaswarren/omarchy-ane`'s live `libane/ane.h` ABI removes ABI guesswork, and dynamic `dlopen` + a mock `libane` `.so` keeps the crate pure Rust and fully testable on Kleya.
   - *Cons:* Largest scope (six subsystems), requiring clean subsystem boundaries and phased/parallel execution.

The user explicitly selected **Approach C**, plus **1A** (FP16 / `VK_KHR_cooperative_matrix` prefill auto-enabled on Apple AGX `0x106B` only, F32 default elsewhere with env opt-in) and **2A** (`NeonDotProd` / `NeonI8mm` auto-enabled by default on capable `aarch64` CPUs, `JOSHUA_SIMD=neon` to force exact F32 activations).

---

## 5. Detailed Design

The work decomposes into **six largely independent subsystems** with narrow, explicit interfaces between them.

---

### 5.1 Subsystem 1: Vulkan Zero-Copy `mmap` Weights & 16 KiB / 32 MiB Huge Pages

#### A. Host-Memory Import in `vendor/candle-core/src/vulkan_backend`
- **Capability probe (`init_vulkan`):**
  - Check device extension `VK_EXT_external_memory_host` (`ash::ext::external_memory_host::NAME`).
  - When present and `host_unified == true`, query `VkPhysicalDeviceExternalMemoryHostPropertiesEXT::minImportedHostPointerAlignment` (must be a non-zero power of two) and enable the extension on device creation.
  - Expose `VulkanDevice::supports_host_memory_import(&self) -> bool` and `min_imported_host_pointer_alignment(&self) -> u64`.
  - Add `pub fn zero_copy_enabled() -> bool` gated by `JOSHUA_VULKAN_ZERO_COPY` (default `true`; `"0" | "false" | "off"` disables it), matching `opencl_backend::zero_copy_enabled()`.
- **Chunked `mmap` host-import cache (`VulkanContext::host_imports`):**
  - Because `VkDeviceMemory` allocations are capped (often 4096) and `maxStorageBufferRange` is typically 4 GiB, maintain a weak-valued cache keyed by `(mmap_base_ptr as usize, chunk_start_offset, chunk_len)` holding `Arc<HostImportChunk>` (owning `vk::Buffer`, `vk::DeviceMemory`, and `Arc<dyn Any + Send + Sync>` keepalive for the `Mmap`).
  - Chunk size defaults to `min(4 GiB, max_storage_range)` rounded down to `align = max(base_page_size, min_imported_host_pointer_alignment)`. When a tensor spans a fixed chunk boundary, import a single tensor-aligned chunk covering `[align_down(tensor_start, align), align_up(tensor_end, align)]` (bounded by `mmap_len`; if the rounded tail exceeds `mmap_len`, return `Err` so the caller falls back cleanly to upload).
  - For each imported chunk:
    1. Create `vk::Buffer` with `TENSOR_USAGE` chained with `VkExternalMemoryBufferCreateInfo { handle_types: HOST_ALLOCATION_BIT_EXT }`.
    2. Query `get_memory_host_pointer_properties_ext(HOST_ALLOCATION_BIT_EXT, chunk_ptr)` intersected with `get_buffer_memory_requirements(buf).memory_type_bits`, preferring a `DEVICE_LOCAL | HOST_VISIBLE` type if present, else any compatible memory type.
    3. Allocate `vk::DeviceMemory` chained with `VkImportMemoryHostPointerInfoEXT { handle_type: HOST_ALLOCATION_BIT_EXT, p_host_pointer: chunk_ptr }` and bind to `buf`.
- **Offset-aware `QVulkanStorage` & `w_byte_off` boundary *(builder call)*:**
  - Extend `kernels::Buf` to carry `offset: u64` + `range: u64` (`vk::DescriptorBufferInfo { buffer, offset, range }`) aligned down to `minStorageBufferOffsetAlignment`, with any residual sub-alignment delta `w_byte_off: u32` (always `0` for uploaded buffers; `< minStorageBufferOffsetAlignment`, multiple of 4 or handled per-byte for GGUF blocks).
  - Plumb `w_byte_off` into `Qgemv::AppleAgx`, `k_qmm_fused`, `k_coop_qmm_f16_f32`, and the standard GLSL/WGSL `QVulkanStorage` kernels (`k_qgemv`, `k_hgemv`, `k_qembed`, `k_hembed`, `k_dequant`, `k_dequant_half`).
  - **Fixed-param kernels left untouched:** Validated B50 CubeCL `.wgsl` files (`q2k_cubecl.wgsl` etc.), `k_qgemv_f64`, `k_q8_precise`, `k_qgemv_mali*`, and `F32` `k_matmul` do **not** have their param layouts altered; when `w_byte_off != 0` and a kernel does not support `w_byte_off`, dispatch automatically routes to the offset-aware `k_qgemv` / `k_qmm_fused` (or `from_host_mapping` declines `GgmlDType::F32` tensors whose `byte_offset % minStorageBufferOffsetAlignment != 0`, falling back cleanly to upload).
  - Hold an `Option<Arc<HostImportChunk>>` guard on `QVulkanStorage` and defer chunk destruction via `Exec::garbage` while any batch referencing it is in flight.
  - **Public constructor:**
    ```rust
    pub unsafe fn QVulkanStorage::from_host_mapping(
        device: &VulkanDevice,
        dtype: GgmlDType,
        elem_count: usize,
        base_ptr: *const u8,
        map_len: usize,
        byte_offset: usize,
        keepalive: Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<Self>
    ```
- **Fallback upload & `MADV_DONTNEED` safety (`src/mmap_tensor.rs`, `src/tensor_source.rs`):**
  - Thread `file_backed: bool` (i.e., `!anon_copy` from `src/engine.rs:2247`) into `qtensor_from_mmap_with_backing` (keeping `qtensor_from_mmap` as a safe default with `file_backed = false` so direct callers can never accidentally drop anonymous pages).
  - `vulkan_zero_copy_qtensor` may import both file-backed and page-aligned anonymous mappings (because zero-copy never discards host pages).
  - If `vulkan_zero_copy_qtensor` declines and falls back to upload on a unified-memory Linux Vulkan device (`host_unified_memory() == true`), advise `MADV_DONTNEED` on strictly interior full-page weight ranges **only when `file_backed == true`** (opt-out via `JOSHUA_VULKAN_DROP_UPLOADED_PAGES=0`). Never run `MADV_DONTNEED` on anonymous `MAP_HUGETLB` mappings (`file_backed == false`). Direct `content.tensor` loaders outside `TensorSource` (e.g., `src/embedding.rs`) remain unchanged.
- **Startup logging:** Update `src/engine/device.rs` startup log line for Vulkan to print `zero-copy weights on/off`.

#### B. 16 KiB Base Pages & 32 MiB Huge Pages (`src/engine/mmap.rs`, `src/mapping.rs`, `src/serve_cli.rs`)
- Add `PageSize::ThirtyTwoMiB` (`params() -> (Some(25), 32 * 1024 * 1024)`) to `src/engine/mmap.rs`.
- Accept `"32mb" | "32m" | "32mib"` in CLI/env huge-page size parsing (`src/serve_cli.rs` / shared load flags) alongside `"2mb"` and `"1gb"`.
- In `default_hugepage_bytes()`, keep `/proc/meminfo`'s `Hugepagesize:` authoritative (32 MiB on 16 KiB `aarch64` Linux); if `/proc/meminfo` is absent on `aarch64` with `base_page_size() == 16384`, default fallback to `32 * 1024 * 1024`.
- Audit `src/mapping.rs` and `src/engine/mmap.rs` for hardcoded 2 MiB assumptions, and add unit tests covering `PageSize::ThirtyTwoMiB`, `select_huge_page` on a 32 MiB-only sysfs pool, and 16 KiB page alignment in `footprint.rs`.

---

### 5.2 Subsystem 2: Vulkan 1.3/1.4 Negotiation, FP16 Compute & Apple AGX (`0x106B`) Quantized GEMV

#### A. Vulkan 1.3/1.4 Instance & Feature Probing (`vendor/candle-core/src/vulkan_backend/mod.rs`)
- Query `entry.try_enumerate_instance_version()` and request `min(loader_ver, vk::API_VERSION_1_4)` (floor `VK_API_VERSION_1_2`).
- Probe and opportunistically enable:
  - `shader_float16` & `shader_int8` via `PhysicalDeviceVulkan12Features` (or `VK_KHR_shader_float16_int8`).
  - `storage_buffer16_bit_access` via `PhysicalDeviceVulkan11Features` (or `VK_KHR_16bit_storage`).
  - Subgroup properties via `PhysicalDeviceSubgroupProperties`: record `subgroup_size: u32` and `subgroup_arithmetic: bool` (`supported_stages.contains(COMPUTE) && supported_operations.contains(ARITHMETIC | SHUFFLE)`).
- Extend `Limits` with `api_version`, `subgroup_size`, `subgroup_arithmetic`, `shader_float16`, `storage_buffer_16bit`, `coop_mat: Option<CoopMatConfig>`, and `host_memory_import_align: Option<u64>`.

#### B. Apple AGX Quantized GEMV (`Qgemv::AppleAgx`)
- Add `Qgemv::APPLE_VENDOR_ID: u32 = 0x106B` and `Qgemv::AppleAgx` variant.
- Selection in `Qgemv::for_adapter`:
  - `JOSHUA_VULKAN_QGEMV=apple-agx` forces `Qgemv::AppleAgx` on any device with `subgroup_arithmetic == true` (allowing full parity testing on Kleya's RADV / B50 / RTX 5060 Ti).
  - Automatic selection: `vendor_id == 0x106B && subgroup_arithmetic` → `Qgemv::AppleAgx` (else fallback to `Mali` / `Generic`).
- **Kernel architecture & dtype routing *(builder call settled)*:**
  - Implemented in WGSL (`vendor/candle-core/src/vulkan_backend/wgsl.rs`) with `enable subgroups;`, compiled via `naga` WGSL → SPIR-V.
  - Workgroup shape: **128 invocations** (4 subgroups of 32 lanes on Apple AGX; uses `@builtin(subgroup_size)` dynamically so 64-wide RADV wavefronts and 16/32-wide Intel subgroups produce identical results on Kleya).
  - **Multi-row weight reuse:** Each subgroup computes 1 output column across up to `4` activation rows (`QGEMV_AGX_ROWS = 4`), decoding each weight block once into registers and accumulating all dot products in **`f32`** (preserving `≤ 1e-4` parity against CPU F32!).
  - **Zero shared-memory reduction tree:** Reduces partial sums with a single `subgroupAdd(acc)` instead of the 8-barrier 256-lane shared-memory tree of `Qgemv::Generic`. When `@builtin(subgroup_size) < 32`, performs a single 2-element workgroup combine step.
  - **Dtype routing in `QVulkanStorage::fwd`:** Routes all block-quantized dtypes (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`, `Q2K`, `Q3K`, `Q4K`, `Q5K`, `Q6K`, `Q8K`, `IQ2XXS`) through `Qgemv::AppleAgx` (respecting `w_byte_off`). Keeps `GgmlDType::F32` on `run_matmul` and `GgmlDType::F16`/`BF16` on `run_hgemv` (which also accepts `w_byte_off`).
  - Startup log reports `quantized GEMV AppleAgx (subgroup=<N>, fp16=on/off)`.

---

### 5.3 Subsystem 3: Fused Quantized Prefill GEMM & Pure-Rust `VK_KHR_cooperative_matrix`

#### A. Fused Tile-Dequantizing QMM (`k_qmm_fused`)
- Replaces the unconditional `dequantize_into_scratch` + `k_gemm` path for `m > 16` in `QVulkanStorage::fwd` (leaving `dev.precise_math()` / B50 qualified compact-prefill paths untouched).
- **Two staging modes (User Decision 1A):**
  - **F32-staged `k_qmm_fused_f32` (default on all non-Apple Vulkan GPUs):** Cooperatively loads an `[BM, BK]` `f32` activation tile and dequantizes a `[BN, BK]` GGUF weight slice directly into workgroup shared `f32` memory (`BM=64, BN=64, BK=32`), accumulating in `f32`. Zero global F32 weight scratch allocation, and **preserves `≤ 1e-4` parity** on Kleya's existing `vulkan_quantized_parity` suite!
  - **FP16-staged `k_qmm_fused_f16` (auto-enabled on Apple AGX `0x106B` when `shader_float16 && !precise_math`, or opt-in on any GPU via `JOSHUA_VULKAN_PREFILL_FP16=1`):** Stages dequantized weights and activations in shared `f16` (doubling shared-memory capacity and ALU rate on AGX) while accumulating in `f32`.
  - **FP16 overflow safety:** When `f16` prefill or cooperative-matrix prefill is selected, activations are guarded against finite FP16 overflow (`|x| > 65504.0`): if a lightweight fused max-abs check (or per-tile overflow flag written to a single device `u32`) detects out-of-range activations, the dispatch cleanly falls back to `k_qmm_fused_f32` so no NaN/Inf can corrupt logits.
- Supports all block-quantized formats (`Q4_0`..`Q8_1`, `Q2K`..`Q8K`, `IQ2XXS`) and `w_byte_off`.

#### B. Pure-Rust `VK_KHR_cooperative_matrix` GEMM (`vendor/candle-core/src/vulkan_backend/coop_mat.rs`)
- **Capability discovery (`init_vulkan`):**
  - Probe `VK_KHR_cooperative_matrix` (`ash::khr::cooperative_matrix::NAME`) and `PhysicalDeviceCooperativeMatrixFeaturesKHR::cooperative_matrix == TRUE`.
  - Query `get_physical_device_cooperative_matrix_properties` for a `SUBGROUP` scope entry supporting `A = FLOAT16, B = FLOAT16, C = FLOAT32, Result = FLOAT32` (preferring `16×16×16`, then `8×8×16`, or any power-of-two `M×N×K` with `M, N, K ∈ {8, 16, 32}`).
  - Store chosen `(m_tile, n_tile, k_tile)` in `Limits::coop_mat: Option<CoopMatConfig>`.
- **Default enablement (User Decision 1A):**
  - Auto-enabled **only on Apple AGX (`vendor_id == 0x106B`)** when `coop_mat.is_some() && shader_float16 && storage_buffer_16bit && !precise_math`.
  - On non-Apple GPUs (Kleya's RTX 5060 Ti, RADV, Arc B50), off by default so existing adapter policies and `1e-4` F32 parity tests stay untouched; **`JOSHUA_VULKAN_COOP_MAT=1`** opts in explicitly for Kleya hardware verification and benchmarks (`JOSHUA_VULKAN_COOP_MAT=0` disables everywhere).
- **Pure-Rust SPIR-V emitter (`coop_mat.rs`) & wiring target *(builder call settled)*:**
  - Self-contained pure-Rust SPIR-V 1.6 module builder (zero new C/C++ deps) emitting `SPV_KHR_cooperative_matrix` (`OpTypeCooperativeMatrixKHR`, `OpCooperativeMatrixLoadKHR`, `OpCooperativeMatrixMulAddKHR`, `OpCooperativeMatrixStoreKHR`) with `VulkanMemoryModel`, `Float16`, and `StorageBuffer16BitAccess`.
  - All cooperative-matrix wiring stays inside **`QVulkanStorage::fwd`** (`VulkanStorage::matmul`'s `F32`-only contract is untouched):
    - `k_coop_gemm_f16_f32`: Wired for `GgmlDType::F16` weights (`m > 16`, staging F32 activations to shared F16 and loading F16 weights directly into cooperative matrix tiles, accumulating F32) plus standalone parity/benchmark tests.
    - `k_coop_qmm_f16_f32`: Wired for `Q4_K`, `Q6_K`, `Q8_0`, `Q2_K`, `BF16` weights (`m > 16`, dequantizing each `[BN, BK]` block tile into workgroup shared `f16` memory and executing `OpCooperativeMatrixMulAddKHR` into `f32` accumulators; other formats use `k_qmm_fused`). Respects `w_byte_off` and FP16 overflow fallback.

---

### 5.4 Subsystem 4: Fused Vulkan FlashAttention / SDPA & Hazard-Tracked Barriers

#### A. Fused Vulkan Attention (`vendor/candle-core/src/vulkan_backend/sdpa.rs`, wired in `src/attention.rs`)
- **Explicit causal-mask signaling *(builder call settled)*:**
  - Add an `AttentionMask<'a>` enum (`None`, `Causal`, `Explicit(&'a Tensor)`) and `cached_attention_with_mask(...)` in `src/attention.rs` (keeping `cached_attention` / `cached_attention_typed` backward-compatible by delegating `None => AttentionMask::None`, `Some(m) => AttentionMask::Explicit(m)`).
  - Update Joshua's native model loaders (`quantized_qwen`, `quantized_deepseek2`, `quantized_deepseek4`, `quantized_nemotron`, etc.) where they pass standard `moe::causal_mask` to pass `AttentionMask::Causal` instead—eliminating any need to inspect opaque GPU mask tensors or force a host readback.
- **KV cache scope *(builder call settled)*:** Targets `KvCacheType::F32` (matching `cached_attention_cuda_decode` and `SeqKvCache::new_typed`'s current non-CPU contract; `KvCacheType::F16` on Vulkan is deferred).
- **Path 1 — Single-token GQA decode (`b == 1, seq_len == 1, mask is None or Causal, dk <= 256, dv <= 256`):**
  - Short context (`seq_total <= 512`): 1 workgroup per query head (`n_head` groups), subgroup-reduced `Q·K^T` with online softmax `(m, l, acc)` in registers/shared memory—1 launch, zero score buffer.
  - Long context (`seq_total > 512`): Split-K FlashDecoding (`n_splits` partitions along `seq_total`, bounded `VulkanSplitScratch` held on `SeqKvCache` just like `CudaSplitScratch`), followed by a 1-dispatch log-sum-exp combine kernel.
  - Reads `cache.k` / `cache.v` in-place (`[b, n_kv, cap, d]`) with `kv_h = q_h / (n_head / n_kv)`.
- **Path 2 — Multi-token causal prefill (`seq_len > 1, mask is None or Causal, dk <= 256, dv <= 256`):**
  - Tiled FlashAttention-2 compute shader (`Br = 32` query rows × `Bc = 32` KV rows per workgroup, streaming KV tiles through shared memory with online softmax rescaling and built-in `k_pos <= past + q_row` causal mask when `Causal`).
  - Falls back cleanly to `cached_attention_gemm` for `dk/dv > 256`, `AttentionMask::Explicit`, non-F32 KV cache, `activation_trace::enabled()`, or `JOSHUA_VULKAN_SDPA=0`.

#### B. Hazard-Tracked Compute Barriers (`vendor/candle-core/src/vulkan_backend/kernels.rs`)
- Track `pending_writes` and `pending_reads` (per `vk::Buffer` handle, since each tensor owns its own `vk::Buffer`, or `(vk::Buffer, offset, range)` for aliased zero-copy host chunks!) inside `Exec`.
- Each launch helper declares bound buffers as `Read` or `Write` (inputs `Read`, output + fault buffer `Write`).
- Before dispatch $k$: emit `vkCmdPipelineBarrier(COMPUTE → COMPUTE)` and clear both sets **only if** a `Read` overlaps `pending_writes` (RAW) or a `Write` overlaps `pending_writes`/`pending_reads` (WAW/WAR). Independent dispatches (Q/K/V projections, Gate/Up, parallel heads) omit the barrier and execute concurrently.
- Always barrier before `flush()` / host readback. `JOSHUA_VULKAN_STRICT_BARRIERS=1` restores unconditional per-dispatch barriers for bisecting.

---

### 5.5 Subsystem 5: `aarch64` CPU SIMD Upgrade (`src/simd.rs`, `src/kquant_dot.rs`, `src/iq2xxs.rs`)

- **Extend `SimdLevel` (`src/simd.rs`):**
  ```rust
  pub enum SimdLevel {
      Scalar,
      Neon,        // aarch64 baseline: 4-lane f32 fmla (exact f32 activations)
      NeonDotProd, // aarch64: dotprod (sdot) + fp16 (Q8_0-quantized activations)
      NeonI8mm,    // aarch64: i8mm (smmla) + dotprod + fp16 (Q8_0-quantized activations)
      Sme,         // aarch64 ARMv9 (Apple M4–M6): SME f32 fmopa tile prefill + NeonI8mm/DotProd decode
      Avx2,        // x86_64
      Avx512,      // x86_64
  }
  ```
  - **Default enablement (User Decision 2A):** `SimdLevel::detect()` auto-selects the highest supported tier on `aarch64` (`Sme` > `NeonI8mm` > `NeonDotProd` > `Neon`). Setting `JOSHUA_SIMD=neon` forces exact F32-activation NEON when bisecting parity.
  - Runtime probes on `aarch64`:
    - `neon_dotprod_available()`: `is_aarch64_feature_detected!("dotprod") && is_aarch64_feature_detected!("fp16")`.
    - `neon_i8mm_available()`: `neon_dotprod_available() && is_aarch64_feature_detected!("i8mm")`.
    - `sme_available()`: Linux `libc::getauxval(libc::AT_HWCAP2)` checking `HWCAP2_SME` (`1 << 23`), returning `false` on non-Linux or when unavailable.
  - Update `src/distributed/discovery.rs` to accept and report `"neon-dotprod"`, `"neon-i8mm"`, and `"sme"` alongside `"neon"`.
- **`NeonDotProd` & `NeonI8mm` decode/batched kernels (`src/kquant_dot.rs`, `src/iq2xxs.rs`):**
  - Quantize each activation row once per matmul via `quantize_row_q8_0_neon` (`d = max|x|/127`, round half away from zero, matching `llama.cpp` and `k_qgemv_mali_i8`), amortized across all `N` output rows.
  - **`NeonDotProd` (`#[target_feature(enable = "dotprod,fp16")]`):** Fused `vdotq_s32` row kernels for `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q2_K`, and `IQ2_XXS` (reusing decoded weights across up to 4 activation rows).
  - **`NeonI8mm` (`#[target_feature(enable = "i8mm,dotprod,fp16")]`):** 2-row × 2-col `vmmlaq_s32` (`smmla`) micro-kernel for `m >= 2` on `Q8_0`, `Q4_K`, `Q6_K`, `Q2_K`, delegating `m == 1` to `NeonDotProd`.
  - Parity tests on `aarch64` verify `≤ 1e-5` against a Q8_0-quantized-activation scalar reference and `≤ 2e-3` against F32 reference; `src/quant_matmul.rs` tests that explicitly check exact F32 lane-order accumulation run with `Neon` or check the active `SimdLevel`.
- **ARMv9 `SME` prefill GEMM microkernel (`src/simd_sme.rs`, wired from `src/kquant_dot.rs`) *(builder call settled)*:**
  - Covers `Q4_K`, `Q5_K`, `Q6_K`, `Q2_K`, `Q8_0` for `m >= 16` prefill (exact F32 accumulation via `fmopa za0.s, p0/m, p1/m, z0.s, z1.s`), delegating `m < 16` decode to `NeonI8mm` / `NeonDotProd`.
  - **Strict AAPCS64 streaming-mode isolation:** Dequantization of weight panels into L1-resident F32 tiles happens in ordinary non-streaming Rust/NEON code (`PSTATE.SM == 0`). Only the leaf tile outer-product function is entered via a self-contained `core::arch::asm!` / `global_asm!` routine that:
    1. Checks `mrs xtmp, tpidr2_el0`; if non-zero (indicating a caller owns live lazy-saved ZA state), returns without entering streaming mode so the caller falls back cleanly to `try_tiled_neon`.
    2. Executes `smstart` (enabling both SM and ZA) + `zero {za}` inside the assembly leaf, queries `cntw` dynamically (never hardcoding 512-bit SVL), runs the `fmopa` K-loop and `st1w` tile store, and exits with `smstop` before returning to Rust—guaranteeing LLVM never emits trapping NEON instructions in streaming mode.
- **Cross-compilation check on Kleya:** Add `aarch64-unknown-linux-gnu` via `rustup target add aarch64-unknown-linux-gnu` (if absent) and verify `cargo check --target aarch64-unknown-linux-gnu --tests` compiles cleanly with zero warnings.

---

### 5.6 Subsystem 6: `crates/joshua-ane-npu` — Pure-Rust Linux DRM ANE Driver (All 4 ABIs)

- **Crate layout & dependencies:**
  - `crates/joshua-ane-npu` (`crate-type = ["cdylib", "rlib"]`), workspace member, **100% pure Rust** (`libc`, `serde`, `serde_json`, `half`, `sha2`) — **no `libloading`, no `libane.so`, no C code**.
- **Direct Linux DRM UAPI & Transport Trait (`src/uapi.rs`, `src/drm.rs`):**
  - Exact `#[repr(C)]` kernel UAPI structs and `_IO`/`_IOW`/`_IOWR` ioctl encodings from `omarchy-ane` (`ane/src/uapi/drm/ane_accel.h` and `ane/h18/ane_h18_res_uapi.h`), with compile-time/unit-test size & field-offset assertions.
  - Node discovery walks `/dev/accel/accel0..63`, opens with `O_RDWR | O_CLOEXEC`, checks `DRM_IOCTL_VERSION` driver name (`"ane"` or `"ane_*"`), records `(abi_major, abi_minor)` and optional `ANE_V3_GET_CAPS` `chip_family`, and accounts for `-EBUSY` ANE nodes via `/sys/class/accel/accelN/device/uevent` so `dev_id` stays stable.
  - Abstract all syscalls (`ioctl`, `mmap`, `munmap`, `close`) behind an internal `AneTransport` trait (`LinuxDrmTransport` in production, `MockDrmTransport` in tests) so all four ABI parsers, section builders, BO lifecycles, and ioctl sequences are verified end-to-end on Kleya without ANE hardware.
  - Serialize submissions per `dev_id` behind a process-wide `Mutex<HashMap<i32, Arc<Mutex<()>>>>`.
- **All Four Apple Silicon ANE ABIs:**
  1. **ABI 3 — M3 / M4 / M5 (H15 / H16 / H17) (`src/abi3.rs`):**
     - Safe-Rust Mach-O HWX container parser (`0xbeefface`, `cputype = 0x80`, subtypes `6`/`7`/`9`, `0x19` segments `__FVMLIB`, `__TEXT/__text`, `__KERN_0`, `__DATA`, descriptor), H15 (8-word) / H16–H17 (9-word) task-stream & register-range validator, and 4 host-section builders (`generic`, `operation`, `procedure`, `text_properties`).
     - Submits `DRM_IOCTL_ANE_H16_LOAD`; maps zero-copy surfaces at `DRM_ANE_H16_MMAP_OFFSET(i)` with `DRM_ANE_H16_EXEC_IN_PLACE` on `abi_minor >= 1`, falling back cleanly to copy-mode `DRM_IOCTL_ANE_H16_EXEC` on `abi_minor == 0` or `mmap` failure.
  2. **ABI 1 — M1 (H13) (`src/abi1.rs`):**
     - Safe-Rust `.anec` header parser (`size`, `td_size`, `td_count`, `tsk_size`, `krn_size`, `src_count`, `dst_count`, `tiles[32]`, `nchw[32][6]`) and H13 task-stream role-to-channel binder (10/11-word task headers, register records `0x13800`/`0x13804`/`0x17800`, channels `>= 4` sorted ascending).
     - Allocates and maps DRM GEM BOs via `DRM_IOCTL_ANE_BO_INIT` + `mmap`, initializes `btsp` + command channel (`set_nid`), executes via `DRM_IOCTL_ANE_SUBMIT` (with `DRM_IOCTL_ANE_BO_FREE` + `munmap` on drop).
  3. **ABI 2 — M2 (H14 / T6021) (`src/abi2.rs`):**
     - Safe-Rust H14 `.anec` parser, task splitter (`split_h14_tasks`), BAR-ref tag derivation (extents + legacy + `0x40` scratch merge), 6-section firmware builder (`GENERIC`, `KERNEL`, `DESCRIPTOR`, `OPERATION`, `PROCEDURE`, `TDPROP`), and pure-Rust `sha2::Sha256` program digest for `DRM_IOCTL_ANE_PROG_LOOKUP`.
     - Allocates BOs with +16 KiB DART guard page (`ane_m2_bo_size`), executes `DRM_IOCTL_ANE_PROG_LOAD` → `DRM_IOCTL_ANE_PROC_CREATE` → `DRM_IOCTL_ANE_EXEC`, and releases programs on drop via `DRM_IOCTL_ANE_PROG_RELEASE` with process-wide `(fd, prog_id)` refcounting.
  4. **ABI 0 — M6 (H18 / T8152 Resident-Call) (`src/abi0.rs`):**
     - Safe-Rust ANEP pack parser (`dir == 0` inputs, `dir == 1` outputs, embedded-input detection & un-embedding), retaining via `DRM_IOCTL_ANE_H18_ACCEL_RETAIN` (ioctl `0x02` for non-embedded `/lib/firmware` packs) or `DRM_IOCTL_ANE_H18_ACCEL_RETAIN_MEM` (ioctl `0x05`), staging persistent input/output buffers, executing via `DRM_IOCTL_ANE_H18_ACCEL_CALL_MULTI_IO` (ioctl `0x01`), and releasing via `DRM_IOCTL_ANE_H18_ACCEL_FREE` (ioctl `0x04`) on drop.
- **Sidecar manifest (`.anec.json`) & `joshua_npu_*` C ABI (`src/manifest.rs`, `src/lib.rs`):**
  - Preserves the exact `.anec.json` manifest schema (`version`, `anec_path`, `dev_id`, `tile_shift`, `vocab_size`, `max_ctx`, `token_input_idx`/`token_dtype`, `pos_input_idx`/`pos_dtype`, `logits_output_idx`/`logits_dtype`, `kv_state_pairs`) and Joshua's four `catch_unwind`-guarded `joshua_npu_*` exports.
  - Automatic ABI dispatch based on `DRM_IOCTL_VERSION` major (`0` → `Abi0`, `1` → `Abi1`, `2` → `Abi2`, `3` → `Abi3`); returns a clean error on missing `/dev/accel/accel*` or unknown ABI major.
- **Kleya testing (without ANE hardware):**
  - Pure-Rust synthetic HWX (H15/H16/H17), `.anec` (H13/H14), and ANEP (H18) container builders + `MockDrmTransport` verifying byte-exact section layouts, ioctl sequences, mmap vs copy-mode execution, `PROG_LOOKUP` dedup, KV-state propagation, reset, and error paths across all 4 ABIs, plus end-to-end `InProcessBackend` & `ShimBackend` tests.

---

## 6. Verification Plan

### On Kleya (Automated Gate for Every Track)
1. **Subsystem 1 (Vulkan zero-copy + 32 MiB huge pages):**
   - `cargo test -p candle-core --features vulkan --lib -- vulkan` (host-memory import parity, chunk boundary, `w_byte_off`, and drop-during-batch tests on RADV / B50).
   - `cargo test --features vulkan --test vulkan_model_tests` + `cargo test --lib -- mmap` (32 MiB hugepage pool selection & `file_backed == false` no-`MADV_DONTNEED` tests).
2. **Subsystem 2 (Vulkan 1.3/1.4 + `Qgemv::AppleAgx`):**
   - `JOSHUA_VULKAN_QGEMV=apple-agx cargo test -p candle-core --features vulkan --lib -- vulkan_qgemv_kernels_match_cpu` (parity `≤ 1e-4` across every block format including `IQ2_XXS`) + `vulkan_model_tests`.
3. **Subsystem 3 (Fused QMM + `VK_KHR_cooperative_matrix`):**
   - Default F32 fused QMM passes existing `vulkan_quantized_parity` (`≤ 1e-4` at `m = 40`) with zero global F32 weight scratch growth.
   - `JOSHUA_VULKAN_PREFILL_FP16=1` and `JOSHUA_VULKAN_COOP_MAT=1` pass parity (`≤ 1e-3` against F32, plus FP16 `|x| > 65504` overflow fallback test) across `Q4_K`, `Q6_K`, `Q8_0`, `Q2_K`, `F16`, `BF16` at `m ∈ {17, 32, 64, 128, 257}` on Kleya's cooperative-matrix Vulkan 1.4 GPUs.
4. **Subsystem 4 (Vulkan FlashAttention / SDPA + hazard-tracked barriers):**
   - Decode (`seq_total ∈ {1, 31, 512, 1024, 2048}`, GQA 1×/4×/8×, `dk ∈ {64, 128, 256}`) and causal prefill (`seq_len ∈ {2, 33, 128}`, non-zero `past`) match `cached_attention_gemm` within `≤ 1e-4`.
   - Barrier-tracking tests verify identical logits with `JOSHUA_VULKAN_STRICT_BARRIERS=0` vs `1` and measurably fewer emitted barriers on parallel projections.
5. **Subsystem 5 (`aarch64` CPU SIMD):**
   - `cargo check --target aarch64-unknown-linux-gnu --tests` compiles cleanly with zero warnings; x86_64 `SimdLevel` parsing & discovery tests pass on Kleya.
6. **Subsystem 6 (`crates/joshua-ane-npu`):**
   - `cargo test -p joshua-ane-npu` and `cargo test --test npu_tests` with mock `libane.so` via both `InProcessBackend` and `ShimBackend`.
7. **Regression gate:**
   - Default pure-Rust build (`cargo build`, `cargo test --lib`), `--features vulkan`, and Arc B50 `precise_math` parity tests remain green with zero C/C++ build dependencies added.

### On Apple Silicon / Aurora Silicon (Post-Merge Hardware Qualification)
- Run `examples/bench_backends --device vulkan` comparing `generic` vs `apple-agx`, `JOSHUA_VULKAN_ZERO_COPY=1` vs `0` RSS, `JOSHUA_VULKAN_COOP_MAT=1` vs `0` prefill tok/s, and `JOSHUA_VULKAN_SDPA=1` vs `0` long-context latency on Borealis Vulkan.
- Run `cargo test --lib -- simd` and `examples/bench_cpu_gemv` on M4/M5 to verify `NeonDotProd`, `NeonI8mm`, and `Sme` runtime parity and throughput.
- Point `joshua-ane-npu` at the system `libane.so` with an `.anec.json` manifest to validate live ANE execution.

---

## 7. What's Left to the Builder

- Exact WGSL / GLSL helper factoring and register-tiling constants (`BM`, `BN`, `BK`, unroll factors) inside `k_qgemv_agx`, `k_qmm_fused`, and `sdpa.rs`, provided they pass all parity, edge-dimension, and memory bounds tests.
- Exact SPIR-V instruction builder API inside `vendor/candle-core/src/vulkan_backend/coop_mat.rs`, provided it stays pure Rust, zero external C deps, and passes Vulkan validation & parity on Kleya's `VK_KHR_cooperative_matrix` hardware.
- Sub-range vs buffer-handle granularity in `Exec`'s hazard tracker (sub-range `(vk::Buffer, offset, range)` is required whenever two tensors share a single zero-copy `HostImportChunk` `vk::Buffer`; buffer-handle granularity suffices for dedicated/uploaded buffers).
- Exact packaging of the mock `libane.so` test fixture inside `crates/joshua-ane-npu` (e.g., workspace test crate or `rustc --crate-type cdylib` built in test harness).
