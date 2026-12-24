# joshua-ane-npu

Pure-Rust NPU plugin bridging Joshua's `joshua_npu_*` plugin C ABI to
[`omarchy-ane`](https://github.com/joshuaswarren/omarchy-ane)'s `libane.so`
runtime.

No C/C++ compiler or `libane.a` is required at build time: the plugin builds as
a pure-Rust `cdylib` (`libjoshua_ane_npu.so`) and dynamically loads `libane.so`
via `libloading` at session initialization time.

## Library Search Order

1. `JOSHUA_ANE_LIB` environment variable (if set and non-empty; fails without
   falling through if that explicit path cannot be loaded)
2. `libane.so`
3. `/usr/lib/libane.so`
4. `/usr/local/lib/libane.so`

Optional symbols (`ane_device_info`, `__ane_init_shift`, `ane_chan_map`) are
probed at load time; when absent (or when `ane_chan_map` returns a negative
errno), the plugin falls back cleanly to preallocated full-channel host staging
buffers with `__ane_send` / `__ane_read`.

## Sidecar Manifest (`.anec.json`)

When Joshua initializes a session with `model_path`, the plugin reads
`model_path` directly if it ends with `.anec.json`, otherwise
`<model_path>.anec.json`. Relative `anec_path` values are resolved relative to
the manifest's parent directory.

```json
{
  "version": 1,
  "anec_path": "model.anec",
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
    { "src_idx": 2, "dst_idx": 1 }
  ]
}
```
