# joshua-ane-npu

100% pure-Rust Linux DRM ANE driver plugin bridging Joshua's `joshua_npu_*`
plugin C ABI directly to `/dev/accel/accel0..63` Apple Silicon ANE kernel nodes.

No `libloading`, no `libane.so`, and no C/C++ compiler or runtime library are
required: the crate builds as a pure-Rust `cdylib` (`libjoshua_ane_npu.so`) and
`rlib` using only `libc`, `serde`, `serde_json`, `half`, and `sha2`.

## Supported Kernel ABIs

`AneProgram` dispatches automatically on the opened device's
`DRM_IOCTL_VERSION` major version:

- **ABI 0 (`abi0`) — M6 / H18**: ANEP resident-call container parser, un-embed
  handling for embedded inputs, `/lib/firmware` `RETAIN` with `RETAIN_MEM`
  fallback, persistent staging buffers, and `CALL_MULTI_IO` / `FREE`.
- **ABI 1 (`abi1`) — M1 / H13**: `.anec` header parser, linked task-stream DMA
  channel binder, GEM BO allocation + `mmap`, bootstrap `ANE_FIFO_NID` setup,
  and `DRM_IOCTL_ANE_SUBMIT`.
- **ABI 2 (`abi2`) — M2 / H14 / T6021**: `.anec` 6-section builder, SHA-256
  `PROG_LOOKUP` deduplication, process-wide `(fd, prog_id)` refcounting,
  +16 KiB DART guard-page BO sizing, `PROC_CREATE`, and `DRM_IOCTL_ANE_EXEC`.
- **ABI 3 (`abi3`) — M3–M5 / H15–H17**: HWX container parser, 4-section
  builder, `DRM_IOCTL_ANE_H16_LOAD`, zero-copy `mmap` + `EXEC_IN_PLACE` on ABI
  minor `>= 1` with automatic copy-mode fallback otherwise.

All Linux syscalls (`open`, `ioctl`, `mmap`, `munmap`, `close`) are isolated
behind `drm::AneTransport` (`LinuxDrmTransport` in production, mock transports
in tests). All four `joshua_npu_*` C ABI entry points wrap their bodies in
`std::panic::catch_unwind`, and execution is serialized per `dev_id`.

## Device Discovery

`drm::open_ane_device(dev_id)` scans `/dev/accel/accel0..63` for nodes whose
`DRM_IOCTL_VERSION` name is `ane` or `ane_*` and whose major ABI is `0..=3`
(`dev_id` in `0..2`). Nodes returning `EBUSY` still count toward `dev_id` when
`/sys/class/accel/accelN/device/uevent` binds them to an ANE driver. On hosts
without an ANE accel node, `joshua_npu_init` returns a clean negative error
code (`-3`) without panicking.

## Sidecar Manifest (`.anec.json`)

When Joshua initializes a session with `model_path`, the plugin reads
`model_path` directly if it ends with `.anec.json`, otherwise
`<model_path>.anec.json`. Relative `anec_path` values are resolved relative to
the manifest's parent directory.

```json
{
  "version": 1,
  "anec_path": "model.hwx",
  "dev_id": 0,
  "tile_shift": null,
  "vocab_size": 32000,
  "max_ctx": 4096,
  "token_input_idx": 0,
  "token_dtype": "u32",
  "pos_input_idx": 1,
  "pos_dtype": "u32",
  "logits_output_idx": 0,
  "logits_dtype": "f16",
  "kv_state_pairs": [
    { "src_idx": 2, "dst_idx": 0 }
  ]
}
```
