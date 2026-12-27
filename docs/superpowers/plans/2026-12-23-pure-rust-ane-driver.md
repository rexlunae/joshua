# Pure-Rust Linux DRM ANE Driver (`crates/joshua-ane-npu`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace `crates/joshua-ane-npu`'s `libloading` / C `libane.so` wrapper with a 100% pure, safe Rust Linux DRM ANE driver supporting all four Apple Silicon ANE kernel ABIs (ABI 0 M6/H18, ABI 1 M1/H13, ABI 2 M2/H14, ABI 3 M3–M5/H15–H17), and fix the residual `find_vulkan_device` break condition on PR #354.

**Architecture:** Isolate all Linux syscalls (`open`, `ioctl`, `mmap`, `munmap`, `close`) behind a clean `AneTransport` trait (`LinuxDrmTransport` in production, `MockDrmTransport` in tests) paired with exact `#[repr(C)]` DRM UAPI types (`uapi.rs`). Implement each chip-generation ABI as its own pure-Rust module (`abi3.rs`, `abi1.rs`, `abi2.rs`, `abi0.rs`) matching upstream `joshuaswarren/omarchy-ane` binary formats and ioctl sequences, unified under `AneProgram` and Joshua's `joshua_npu_*` C ABI (`lib.rs`, `manifest.rs`).

**Tech Stack:** Rust 1.89+, `libc`, `serde`, `serde_json`, `half`, `sha2` (zero `libloading`, zero C/C++ deps).

**Spec:** `docs/superpowers/specs/2026-12-23-aurora-silicon-acceleration-design.md` (§5.6)

> **Verification note (2026-12-27):** The pure-Rust driver was already merged to `main` in PR #354 (commits `7deb1e4`–`508e4ff`); the dirty main-tree copies of the ANE Rust files differ only by `cargo fmt`. Steps re-verified on `feat/pure-rust-ane-driver` are checked below; Step 2 ("verify RED") is a historical TDD checkpoint and remains unchecked because the implementation is already merged. Verified on this branch: `cargo test -p joshua-ane-npu` (53 unit + 2 integration), `cargo test --test npu_tests` (14), `cargo build`, `cargo check --all-targets`, `cargo check --target aarch64-unknown-linux-gnu -p joshua-ane-npu`, `cargo fmt --check` for `joshua-ane-npu` and `joshua-llamacpp-npu`, and `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json cargo test -p candle-core --features vulkan --lib -- sdpa find_vulkan` (5 passed).

## Global Constraints

- 100% pure Rust in `crates/joshua-ane-npu`: remove `libloading` completely; zero C/C++ compilers or runtime C `libane.so` dependency.
- Exact Linux DRM ioctl encodings (`_IO`/`_IOW`/`_IOWR` with `DRM_IOCTL_BASE = b'd'`, `DRM_COMMAND_BASE = 0x40`) and `#[repr(C)]` struct sizes matching `omarchy-ane`'s `ane/src/uapi/drm/ane_accel.h` and `ane/h18/ane_h18_res_uapi.h`.
- Safe Rust slice parsing for all binary containers (HWX, `.anec`, ANEP): zero unchecked pointer arithmetic, zero panics on malformed/truncated/overflowing files (return clean `Err(String)`).
- Wrap all four `extern "C"` entrypoints (`joshua_npu_init`, `joshua_npu_forward`, `joshua_npu_reset`, `joshua_npu_free`) in `std::panic::catch_unwind`; serialize `exec` per `dev_id`.
- Must compile cleanly on both `x86_64-unknown-linux-gnu` and `aarch64-unknown-linux-gnu`, and pass all unit + integration tests on Kleya without ANE hardware.

## Review Focus

1. **Wrong Linux `_IOC` direction/size bits or struct padding mismatch on `x86_64` vs `aarch64`** — assert exact `size_of` and `offset_of` of every `#[repr(C)]` UAPI struct and exact ioctl request codes in `uapi.rs` tests (pinned in Task 1).
2. **Malformed/truncated/overflowing HWX, `.anec`, or ANEP binary inputs** — every container parser must reject bad magic, overlapping/out-of-bounds offsets, invalid register ranges, or zero-size surfaces cleanly without panicking (pinned in Tasks 2–5).
3. **Partial resource cleanup on init failure & drop** — failing mid-load (e.g., BO 3 of 5 fails, `mmap` fails halfway through ABI 3 surfaces, `PROC_CREATE` fails after `PROG_LOAD`) must unmap/free all already-allocated BOs/handles without leaking kernel resources (pinned in Tasks 2–5).
4. **ABI 2 `(fd, prog_id)` refcounting & DART +16 KiB guard-page BO sizing** — dropping one session sharing a `PROG_LOOKUP`-reused `prog_id` must not release the program while another session holds it, and every BO allocation must include the 16 KiB guard page while exposing only logical channel size to callers (pinned in Task 4).
5. **Missing `/dev/accel/accel*` or unsupported ABI major on non-ANE hosts (like Kleya)** — `joshua_npu_init` must return a clean negative error code without panicking, and `find_vulkan_device` must break immediately on missing `libvulkan.so` / `create_instance` / `enumerate_physical_devices` errors (pinned in Tasks 1 and 6).

---

### Task 1: Linux DRM UAPI, `AneTransport` Trait, Node Discovery & `find_vulkan_device` Fix

**Files:**
- Create: `crates/joshua-ane-npu/src/uapi.rs` (all `#[repr(C)]` structs & ioctl constants for ABI 0, 1, 2, 3 + `DRM_IOCTL_VERSION`)
- Create: `crates/joshua-ane-npu/src/drm.rs` (`AneTransport`, `MappedRegion`, `LinuxDrmTransport`, `/dev/accel/accel0..63` discovery, `DeviceInfo`)
- Modify: `crates/joshua-ane-npu/Cargo.toml` (add `sha2 = "0.10"`, keep `libloading` until Task 6 swaps `lib.rs` so crate compiles at every commit)
- Modify: `crates/joshua-ane-npu/src/lib.rs` (declare `pub mod uapi; pub mod drm;`)
- Modify: `vendor/candle-core/src/vulkan_backend/mod.rs` (`find_vulkan_device` breaks cleanly on loader/instance/enumeration failure) and `sdpa.rs` (use multi-GPU probe helper)

**Interfaces:**
- Produces:
  - `uapi::*` (`DrmVersion`, `AneV3GetCaps`, `DrmAneBoInit`, `DrmAneBoFree`, `DrmAneSubmit`, `DrmAneSubmitSync`, `DrmAneSection`, `DrmAneGenericBind`, `DrmAneProgLoad`, `DrmAneProcCreate`, `DrmAneExecIo`, `DrmAneExec`, `DrmAneProgLookup`, `DrmAneProgRelease`, `DrmAneH16Section`, `DrmAneH16Load`, `DrmAneH16Buffer`, `DrmAneH16Exec`, `AneH18ResBufDesc`, `AneH18ResCallMultiIo`, `AneH18ResRetainReq`, `AneH18ResRetainMemReq`, `AneH18ResOneReq`, plus exact ioctl constants)
  - `drm::{AneTransport, DeviceInfo, MappedRegion, LinuxDrmTransport, open_ane_device}`

- [x] **Step 1: Write failing unit tests (Review Focus #1 & #5)**
  - In `uapi.rs`: assert exact `std::mem::size_of` for every UAPI struct and exact `_IOW`/`_IOWR` ioctl code encoding (`DRM_IOCTL_ANE_BO_INIT`, `DRM_IOCTL_ANE_SUBMIT`, `DRM_IOCTL_ANE_PROG_LOAD`, `DRM_IOCTL_ANE_H16_LOAD`, `DRM_IOCTL_ANE_H16_EXEC`, `DRM_IOCTL_ANE_H18_ACCEL_CALL_MULTI_IO`, `DRM_IOCTL_ANE_H18_ACCEL_RETAIN_MEM`, etc.).
  - In `drm.rs`: test `is_ane_driver_name("ane")`, `is_ane_driver_name("ane_t6021")`, `is_ane_driver_name("ane_h18")`, `!is_ane_driver_name("amdgpu")`.
  - In `vendor/candle-core/src/vulkan_backend/mod.rs`: unit test `is_fatal_vulkan_enum_error` covering `"failed to load libvulkan.so"`, `"create_instance failed"`, `"enumerate_physical_devices failed"`, `"out of range"`, `"no physical device"`.

- [ ] **Step 2: Run tests to verify RED**
  Run: `cargo test -p joshua-ane-npu --lib -- uapi drm`

- [x] **Step 3: Implement `uapi.rs`, `drm.rs`, and `find_vulkan_device` fix**
  - Encode `_IOC(dir, ty, nr, size)` cleanly for Linux (`_IOC_NONE=0, _IOC_WRITE=1, _IOC_READ=2`, shifts `0/8/16/30`, matching Linux `asm-generic/ioctl.h` on both x86_64 and aarch64).
  - Implement `AneTransport` with safe Rust typed methods for every ABI 0/1/2/3 ioctl + `mmap_region(offset, len, writable) -> Result<MappedRegion, String>`, where `MappedRegion` is an enum (`Mmap { ptr, len }` that `munmap`s on `Drop` | `Owned(Vec<u8>)` for copy-mode & mock tests) with safe `as_slice()` / `as_mut_slice()`.
  - Fix `find_vulkan_device` in `vendor/candle-core/src/vulkan_backend/mod.rs` to break on loader/instance/enumeration failure and update `sdpa.rs` tests to probe across available `gpu_id`s.

- [x] **Step 4: Run tests to verify GREEN**
  Run: `cargo test -p joshua-ane-npu --lib -- uapi drm && cargo check --target aarch64-unknown-linux-gnu -p joshua-ane-npu && VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json cargo test -p candle-core --features vulkan --lib -- sdpa find_vulkan`

- [x] **Step 5: Commit**
  `git commit -m "feat(ane): add pure-Rust Linux DRM UAPI, AneTransport trait, and fix find_vulkan_device"`

---

### Task 2: Pure-Rust ABI 3 — M3 / M4 / M5 (H15 / H16 / H17) (`src/abi3.rs`)

**Files:**
- Create: `crates/joshua-ane-npu/src/abi3.rs`
- Modify: `crates/joshua-ane-npu/src/lib.rs` (declare `pub mod abi3;`)

**Interfaces:**
- Consumes: Task 1's `uapi::*`, `drm::{AneTransport, MappedRegion}`
- Produces:
  - `abi3::Abi3Sections` + `abi3::build_sections(hwx: &[u8]) -> Result<Abi3Sections, String>`
  - `abi3::Abi3Program` with `open(transport, hwx_bytes, abi_minor)`, `src_size(idx)`, `dst_size(idx)`, `src_mut(idx)`, `dst_slice(idx)`, `exec()`

- [x] **Step 1: Write failing unit tests (Review Focus #2 & #3)**
  - Build a synthetic valid H17 (M5) and H15 (M3) HWX binary in tests (`0xbeefface`, `cputype 0x80`, `__FVMLIB` input/output segments, `__TEXT/__text`, `__KERN_0`, valid task stream with DMA slot refs) and assert `build_sections` produces exact 4 sections (`generic`, `operation`, `procedure`, `text_properties`) with expected headers, entry counts, and surface maps.
  - Test malformed/truncated HWX rejection (bad magic, unsupported subtype, out-of-bounds section, invalid register address, empty task stream) returns `Err` without panicking.
  - Test `Abi3Program::open` + `exec` against a `MockDrmTransport` for both `abi_minor >= 1` (`mmap` in-place + `DRM_ANE_H16_EXEC_IN_PLACE`) and `abi_minor == 0` (copy-mode fallback), plus partial `mmap` failure cleanly falling back to copy-mode without leaking mappings.

- [ ] **Step 2: Run tests to verify RED**
  Run: `cargo test -p joshua-ane-npu --lib -- abi3`

- [x] **Step 3: Implement `crates/joshua-ane-npu/src/abi3.rs`**
  - Faithfully port `joshuaswarren/omarchy-ane`'s `libane/ane_v3.c` in safe idiomatic Rust (exact HWX parser, H15/H16/H17 `walk_task_stream` & `register_valid`, 4-section builder, `DRM_IOCTL_ANE_H16_LOAD`, zero-copy `mmap` at `DRM_ANE_H16_MMAP_OFFSET(i)` + `EXEC_IN_PLACE`, copy-mode fallback).

- [x] **Step 4: Run tests to verify GREEN**
  Run: `cargo test -p joshua-ane-npu --lib -- abi3 && cargo check --target aarch64-unknown-linux-gnu -p joshua-ane-npu`

- [x] **Step 5: Commit**
  `git commit -m "feat(ane): implement pure-Rust ABI 3 (M3/M4/M5 H15-H17) HWX parser and DRM driver"`

---

### Task 3: Pure-Rust ABI 1 — M1 (H13) (`src/abi1.rs`)

**Files:**
- Create: `crates/joshua-ane-npu/src/abi1.rs`
- Modify: `crates/joshua-ane-npu/src/lib.rs` (declare `pub mod abi1;`)

**Interfaces:**
- Consumes: Task 1's `uapi::*`, `drm::{AneTransport, MappedRegion}`
- Produces:
  - `abi1::AnecHeader`, `abi1::AneBind`, `abi1::parse_anec_header`, `abi1::bind_channels`
  - `abi1::Abi1Program` with `open(transport, anec_bytes, tile_shift)`, `src_size(idx)`, `dst_size(idx)`, `src_mut(idx)`, `dst_slice(idx)`, `exec()`

- [x] **Step 1: Write failing unit tests (Review Focus #2 & #3)**
  - Build a synthetic valid H13 `.anec` container with 10-word task descriptors referencing DMA selectors (`0x13800`, `0x13804`, `0x17800`) on channels `>= 4` (e.g., dst=4, src=5,6) and assert `bind_channels` assigns src/dst in ascending channel order.
  - Test malformed `.anec` (truncated header, invalid `tile_shift`, OOB register record) returns `Err` without panicking.
  - Test `Abi1Program::open`, `exec`, `Drop` (verifying `DRM_IOCTL_ANE_BO_FREE` on every allocated BO including partial-init failure cleanup!).

- [ ] **Step 2: Run tests to verify RED**
  Run: `cargo test -p joshua-ane-npu --lib -- abi1`

- [x] **Step 3: Implement `crates/joshua-ane-npu/src/abi1.rs`**
  - Faithfully port `ane_bind.h` + `ane.c` ABI-1 path in safe Rust: `.anec` header parser, H13 task-stream DMA walk (`ane_bind_walk`), GEM BO allocation + `mmap` for tile channels + `btsp`, `set_nid` command setup, `DRM_IOCTL_ANE_SUBMIT`, and RAII `BoHandle` freeing BOs cleanly on drop or error.

- [x] **Step 4: Run tests to verify GREEN**
  Run: `cargo test -p joshua-ane-npu --lib -- abi1 && cargo check --target aarch64-unknown-linux-gnu -p joshua-ane-npu`

- [x] **Step 5: Commit**
  `git commit -m "feat(ane): implement pure-Rust ABI 1 (M1 H13) .anec parser and DRM driver"`

---

### Task 4: Pure-Rust ABI 2 — M2 (H14 / T6021) (`src/abi2.rs`)

**Files:**
- Create: `crates/joshua-ane-npu/src/abi2.rs`
- Modify: `crates/joshua-ane-npu/src/lib.rs` (declare `pub mod abi2;`)

**Interfaces:**
- Consumes: Task 1's `uapi::*`, `drm::{AneTransport, MappedRegion}`, `sha2::Sha256`, Task 3's `abi1::AnecHeader`
- Produces:
  - `abi2::M2Model`, `abi2::M2Sections`, `abi2::build_program(anec: &[u8]) -> Result<(M2Model, M2Sections), String>`, `abi2::program_digest(secs: &M2Sections) -> [u8; 32]`
  - `abi2::Abi2Program` with `open(transport, anec_bytes)`, `src_size(idx)`, `dst_size(idx)`, `src_mut(idx)`, `dst_slice(idx)`, `exec()`

- [x] **Step 1: Write failing unit tests (Review Focus #2, #3 & #4)**
  - Test synthetic H14 `.anec` section building (`GENERIC`, `KERNEL`, `DESCRIPTOR`, `OPERATION`, `PROCEDURE`, `TDPROP`), BAR-ref tag derivation, scratch merge (`0x40`), and SHA-256 `program_digest`.
  - Test +16 KiB DART guard-page BO sizing (BO allocated as `logical_size + 16384`, while `src_size`/`dst_size` report logical size).
  - Test `DRM_IOCTL_ANE_PROG_LOOKUP` hit vs miss, process-wide `(fd, prog_id)` refcounting (dropping first of two sessions sharing `prog_id` does NOT call `PROG_RELEASE`; dropping the second DOES), and cleanup on mid-open error (`PROC_CREATE` failure releases loaded `prog_id` and BOs).

- [ ] **Step 2: Run tests to verify RED**
  Run: `cargo test -p joshua-ane-npu --lib -- abi2`

- [x] **Step 3: Implement `crates/joshua-ane-npu/src/abi2.rs`**
  - Faithfully port `joshuaswarren/omarchy-ane`'s `libane/ane_m2.c` in safe Rust (reading full upstream `ane_m2.c` via `gh api` so every byte offset, magic word, BAR-ref rule, and section layout matches verbatim), using `sha2::Sha256` instead of `ane_sha256.c`.

- [x] **Step 4: Run tests to verify GREEN**
  Run: `cargo test -p joshua-ane-npu --lib -- abi2 && cargo check --target aarch64-unknown-linux-gnu -p joshua-ane-npu`

- [x] **Step 5: Commit**
  `git commit -m "feat(ane): implement pure-Rust ABI 2 (M2 H14) 6-section builder and DRM driver"`

---

### Task 5: Pure-Rust ABI 0 — M6 (H18 Resident-Call) (`src/abi0.rs`)

**Files:**
- Create: `crates/joshua-ane-npu/src/abi0.rs`
- Modify: `crates/joshua-ane-npu/src/lib.rs` (declare `pub mod abi0;`)

**Interfaces:**
- Consumes: Task 1's `uapi::*`, `drm::AneTransport`
- Produces:
  - `abi0::AnepPack`, `abi0::parse_anep(bytes: &[u8]) -> Result<AnepPack, String>`
  - `abi0::Abi0Program` with `open(transport, anep_bytes, path)`, `src_size(idx)`, `dst_size(idx)`, `src_mut(idx)`, `dst_slice(idx)`, `exec()`

- [x] **Step 1: Write failing unit tests (Review Focus #2 & #3)**
  - Build a synthetic ANEP pack (both plain and embedded-input variants) and verify `parse_anep` extracts `dir == 0` src surfaces and `dir == 1` dst surfaces, and un-embeds embedded inputs before `RETAIN_MEM`.
  - Test `Abi0Program::open`, persistent staging across multiple `exec` calls (`CALL_MULTI_IO`), `Drop` calling `DRM_IOCTL_ANE_H18_ACCEL_FREE`, and malformed ANEP rejection.

- [ ] **Step 2: Run tests to verify RED**
  Run: `cargo test -p joshua-ane-npu --lib -- abi0`

- [x] **Step 3: Implement `crates/joshua-ane-npu/src/abi0.rs`**
  - Faithfully port `joshuaswarren/omarchy-ane`'s `libane/ane_h18res.c` in safe Rust (reading upstream `ane_h18res.c` via `gh api` so ANEP header parsing, un-embedding, `RETAIN` vs `RETAIN_MEM`, `CALL_MULTI_IO`, and `FREE` match verbatim).

- [x] **Step 4: Run tests to verify GREEN**
  Run: `cargo test -p joshua-ane-npu --lib -- abi0 && cargo check --target aarch64-unknown-linux-gnu -p joshua-ane-npu`

- [x] **Step 5: Commit**
  `git commit -m "feat(ane): implement pure-Rust ABI 0 (M6 H18) ANEP resident-call DRM driver"`

---

### Task 6: Unify `AneProgram`, Drop `libloading` & `libane.rs`, and Run End-to-End Tests

**Files:**
- Delete: `crates/joshua-ane-npu/src/libane.rs` and `crates/joshua-ane-npu/tests/mock_libane.rs`
- Modify: `crates/joshua-ane-npu/Cargo.toml` (remove `libloading` dependency and `mock_libane_legacy` lint cfg; update description)
- Modify: `crates/joshua-ane-npu/src/lib.rs` (unify `AneProgram::{Abi0, Abi1, Abi2, Abi3}`, wire `joshua_npu_*` directly through pure-Rust DRM discovery + `AneProgram`, keep `catch_unwind` & per-`dev_id` mutex, zero `libloading`)
- Modify: `crates/joshua-ane-npu/README.md` (document pure-Rust DRM implementation covering ABI 0/1/2/3 with zero `libane.so` dependency)
- Modify: `crates/joshua-ane-npu/tests/integration.rs` (test all 4 ABIs end-to-end through `AneSession` + `MockDrmTransport`, plus `InProcessBackend` & `ShimBackend` missing-device / bad-manifest / clean-fallback tests on Kleya)

**Interfaces:**
- Consumes: Tasks 1–5 (`uapi`, `drm`, `abi0`, `abi1`, `abi2`, `abi3`, `manifest`)
- Produces: Pure-Rust `libjoshua_ane_npu.so` with zero `libloading` and zero C dependencies

- [x] **Step 1: Write failing integration tests (Review Focus #5)**
  - Test `AneSession::open_with_transport` across all 4 ABIs (`Abi0`, `Abi1`, `Abi2`, `Abi3` both mmap & copy mode) with `f16` logits, `pos_input_idx`, multi-token prefill, `kv_state_pairs` propagation, and `reset`.
  - Test `InProcessBackend` and `ShimBackend` loading `libjoshua_ane_npu.so` on Kleya (where `/dev/accel/accel*` has no ANE): clean `Err` on init, zero panics, plus bad manifest rejection.

- [ ] **Step 2: Run tests to verify RED**
  Run: `cargo test -p joshua-ane-npu`

- [x] **Step 3: Wire `AneProgram`, remove `libane.rs` / `libloading` / `mock_libane.rs`, update README**

- [x] **Step 4: Run full verification suite**
  Run:
  - `cargo test -p joshua-ane-npu`
  - `cargo test --test npu_tests`
  - `cargo build` (default pure Rust)
  - `cargo check --target aarch64-unknown-linux-gnu -p joshua-ane-npu`
  - `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json cargo test -p candle-core --features vulkan --lib -- sdpa find_vulkan`

- [x] **Step 5: Commit**
  `git commit -m "feat(ane): replace libane.so dlopen with pure-Rust ABI 0/1/2/3 DRM driver"`
