//! Opt-in compressed storage for the attention KV cache (`--kv-cache-type`).
//!
//! [`crate::attention::SeqKvCache`] keeps every cached key and value row in
//! f32 by default.  On hosts short of RAM (or memory bandwidth) the cache can
//! instead hold:
//!
//! * [`KvCacheType::F16`]: IEEE half floats, half the bytes.  Values beyond
//!   the f16 range are clamped to ±65504.
//! * [`KvCacheType::Q8`]: signed int8 codes with one f32 scale per block of
//!   [`Q8_BLOCK`] values of a row (llama.cpp's `q8_0` layout, but with f32
//!   scales), about 3.6x smaller than f32.  Per-block scales keep a key
//!   channel with large outliers from flattening the rest of its row.
//!
//! Both change the attention inputs slightly, so model output can change;
//! the default stays [`KvCacheType::F32`], which leaves every path
//! bit-identical.
//!
//! CPU and CUDA caches support both [`KvCacheType::F16`] and
//! [`KvCacheType::Q8`].  The CPU single-token decode kernel reads the
//! compressed rows directly, one row at a time, so decode attention streams
//! 2x/3.6x fewer cache bytes; prefill chunks and other multi-row steps expand
//! the cached rows to a transient f32 copy (one layer at a time).  CUDA caches
//! support both [`KvCacheType::F16`] and [`KvCacheType::Q8`] natively in the
//! fused decode kernels, bulk prefill append, FlashAttention-2 causal prefill,
//! non-causal GEMM fallback, and CUDA graphs (with F16 also keeping narrowed
//! F16 views in GEMM prefill and Q8 dequantizing on device via
//! `kv_dequant_q8_f32`).  Metal caches also support both [`KvCacheType::F16`]
//! and [`KvCacheType::Q8`] natively in fused decode/prefill SDPA, fused
//! QK-norm/RoPE/KV-append, and on-device Q8 dequantization fallback.  Vulkan
//! caches support both [`KvCacheType::F16`] and [`KvCacheType::Q8`] natively
//! via portable WGSL decode/prefill/append/dequant kernels (plus fused
//! QK-norm/RoPE/KV-append for F32/F16).  Other accelerator backends stay f32.
//!
//! The type is chosen per loaded model: the engine wraps the load in
//! [`with_kv_cache_type`] and each attention layer records
//! [`kv_cache_type_for_load`] when it is built, so models loaded side by
//! side keep their own setting.

use std::cell::Cell;
use std::fmt;
use std::str::FromStr;

use half::{f16, slice::HalfFloatSliceExt};

/// Values per Q8 scale block (a row whose length is not a multiple of this
/// uses one scale for the whole row).
pub const Q8_BLOCK: usize = 32;

/// Storage format for the cached keys and values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvCacheType {
    /// Full precision (the default; outputs unchanged).
    #[default]
    F32,
    /// Half precision.
    F16,
    /// Int8 with one f32 scale per [`Q8_BLOCK`] values.
    Q8,
}

impl KvCacheType {
    /// Whether rows are stored in a format other than f32.
    pub fn is_compressed(self) -> bool {
        self != Self::F32
    }

    /// Bytes per cached row of `d` values (codes plus scales).
    pub fn row_bytes(self, d: usize) -> usize {
        match self {
            Self::F32 => d * 4,
            Self::F16 => d * 2,
            Self::Q8 => d + q8_blocks(d) * 4,
        }
    }
}

impl fmt::Display for KvCacheType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Q8 => "q8",
        })
    }
}

impl FromStr for KvCacheType {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" | "fp32" => Ok(Self::F32),
            "f16" | "fp16" | "half" => Ok(Self::F16),
            "q8" | "q8_0" | "int8" | "i8" => Ok(Self::Q8),
            other => Err(format!(
                "unknown KV cache type {other:?} (expected f32, f16 or q8)"
            )),
        }
    }
}

thread_local! {
    static LOAD_KV_CACHE_TYPE: Cell<KvCacheType> = const { Cell::new(KvCacheType::F32) };
}

/// The KV cache type the model being loaded on this thread should use
/// ([`KvCacheType::F32`] outside [`with_kv_cache_type`]).
pub fn kv_cache_type_for_load() -> KvCacheType {
    LOAD_KV_CACHE_TYPE.get()
}

/// Whether `dev` natively stores KV cache rows in `ty`.
///
/// [`KvCacheType::F32`] is supported on every device. Compressed types
/// ([`KvCacheType::F16`] and [`KvCacheType::Q8`]) are supported on CPU and on
/// CUDA, Metal, and Vulkan when their respective crate features are enabled.
pub fn device_supports_kv_cache_type(dev: &candle_core::Device, ty: KvCacheType) -> bool {
    match ty {
        KvCacheType::F32 => true,
        KvCacheType::F16 | KvCacheType::Q8 => {
            dev.is_cpu()
                || (cfg!(feature = "cuda") && dev.is_cuda())
                || (cfg!(feature = "metal") && dev.is_metal())
                || (cfg!(feature = "vulkan") && dev.is_vulkan())
        }
    }
}

/// Run `f` (a model load) with its attention layers set to `ty`.
pub fn with_kv_cache_type<T>(ty: KvCacheType, f: impl FnOnce() -> T) -> T {
    struct Restore(KvCacheType);
    impl Drop for Restore {
        fn drop(&mut self) {
            LOAD_KV_CACHE_TYPE.set(self.0);
        }
    }
    let _restore = Restore(LOAD_KV_CACHE_TYPE.replace(ty));
    f()
}

/// Scale blocks per row of `d` values.
pub fn q8_blocks(d: usize) -> usize {
    if d.is_multiple_of(Q8_BLOCK) {
        (d / Q8_BLOCK).max(1)
    } else {
        1
    }
}

/// Encode one row of f32 values as f16 (clamped to the f16 range).
pub(crate) fn encode_f16(src: &[f32], dst: &mut [f16]) {
    for (d, &x) in dst.iter_mut().zip(src) {
        *d = f16::from_f32(x.clamp(-65504.0, 65504.0));
    }
}

/// Encode one row of f32 values as int8 codes (stored as their `u8` bit
/// patterns) plus one scale per block.  A block of zeros gets scale 0.
pub(crate) fn encode_q8(src: &[f32], codes: &mut [u8], scales: &mut [f32]) {
    let block = src.len() / scales.len();
    for ((s, c), scale) in src
        .chunks(block)
        .zip(codes.chunks_mut(block))
        .zip(scales.iter_mut())
    {
        let amax = s.iter().fold(0f32, |m, &x| m.max(x.abs()));
        let d = amax / 127.0;
        *scale = d;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        for (c, &x) in c.iter_mut().zip(s) {
            *c = ((x * inv).round().clamp(-127.0, 127.0) as i8) as u8;
        }
    }
}

/// Borrowed cached rows of one buffer (`[b, n_kv, cap, d]`, contiguous), in
/// whatever format the cache stores them.
pub(crate) enum KvRows<'a> {
    F32(&'a [f32]),
    F16(&'a [f16]),
    /// Codes (`[.., cap, d]`) and scales (`[.., cap, nb]`).
    Q8 {
        codes: &'a [u8],
        scales: &'a [f32],
        nb: usize,
    },
}

impl<'a> KvRows<'a> {
    /// Values stored (codes for Q8), or 0 when Q8 scales are too short
    /// for rows of width `d`.
    pub(crate) fn len(&self, d: usize) -> usize {
        match self {
            Self::F32(x) => x.len(),
            Self::F16(x) => x.len(),
            Self::Q8 { codes, scales, nb } => {
                if d == 0 || scales.len() < codes.len() / d * nb {
                    0
                } else {
                    codes.len()
                }
            }
        }
    }

    /// Row `r` (counted over the flattened `b * n_kv * cap` rows) as f32:
    /// borrowed in place for f32 storage, otherwise decoded into `buf`
    /// (at least `d` long).
    #[inline]
    pub(crate) fn row<'b>(&'b self, r: usize, d: usize, buf: &'b mut [f32]) -> &'b [f32] {
        match self {
            Self::F32(data) => &data[r * d..(r + 1) * d],
            Self::F16(data) => {
                // `half` picks F16C / NEON fp16 conversion at runtime.
                let out = &mut buf[..d];
                data[r * d..(r + 1) * d].convert_to_f32_slice(out);
                out
            }
            Self::Q8 { codes, scales, nb } => {
                let out = &mut buf[..d];
                let block = d / nb;
                let codes = &codes[r * d..(r + 1) * d];
                let scales = &scales[r * nb..(r + 1) * nb];
                for ((o, c), &s) in out
                    .chunks_exact_mut(block)
                    .zip(codes.chunks_exact(block))
                    .zip(scales)
                {
                    for (o, &c) in o.iter_mut().zip(c) {
                        *o = (c as i8) as f32 * s;
                    }
                }
                out
            }
        }
    }

    /// The first `seq` rows of every one of `heads` head runs pitched at
    /// `cap` rows, expanded to f32 in `[heads, seq, d]` order.
    pub(crate) fn expand(&self, heads: usize, cap: usize, seq: usize, d: usize) -> Vec<f32> {
        let mut out = vec![0f32; heads * seq * d];
        let mut buf = vec![0f32; d];
        for h in 0..heads {
            for t in 0..seq {
                let row = self.row(h * cap + t, d, &mut buf);
                let at = (h * seq + t) * d;
                out[at..at + d].copy_from_slice(row);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.07 + if i % 17 == 0 { 9.0 } else { 0.0 })
            .collect()
    }

    #[test]
    fn parses_names() {
        assert_eq!("f32".parse::<KvCacheType>().unwrap(), KvCacheType::F32);
        assert_eq!("FP16".parse::<KvCacheType>().unwrap(), KvCacheType::F16);
        assert_eq!("q8_0".parse::<KvCacheType>().unwrap(), KvCacheType::Q8);
        assert!("q4".parse::<KvCacheType>().is_err());
        for t in [KvCacheType::F32, KvCacheType::F16, KvCacheType::Q8] {
            assert_eq!(t.to_string().parse::<KvCacheType>().unwrap(), t);
        }
    }

    #[test]
    fn q8_round_trip_error_is_within_half_a_step_per_block() {
        let d = 128;
        let src = sample(d);
        let nb = q8_blocks(d);
        assert_eq!(nb, 4);
        let mut codes = vec![0u8; d];
        let mut scales = vec![0f32; nb];
        encode_q8(&src, &mut codes, &mut scales);
        let rows = KvRows::Q8 {
            codes: &codes,
            scales: &scales,
            nb,
        };
        let mut buf = vec![0f32; d];
        let back = rows.row(0, d, &mut buf);
        for (i, (&a, &b)) in src.iter().zip(back).enumerate() {
            let step = scales[i / Q8_BLOCK];
            assert!(
                (a - b).abs() <= step * 0.5 + 1e-6,
                "value {i}: {a} vs {b} (step {step})"
            );
        }
    }

    #[test]
    fn q8_zero_block_and_odd_width() {
        let d = 12;
        assert_eq!(q8_blocks(d), 1);
        let mut codes = vec![1u8; d];
        let mut scales = vec![1f32; 1];
        encode_q8(&[0.0; 12], &mut codes, &mut scales);
        assert_eq!(scales[0], 0.0);
        assert!(codes.iter().all(|&c| c == 0));
    }

    #[test]
    fn f16_round_trip_and_clamp() {
        let src = [1.5f32, -0.333, 1e6, -1e6];
        let mut dst = [f16::ZERO; 4];
        encode_f16(&src, &mut dst);
        let rows = KvRows::F16(&dst);
        let mut buf = [0f32; 4];
        let back = rows.row(0, 4, &mut buf);
        assert_eq!(back[0], 1.5);
        assert!((back[1] + 0.333).abs() < 1e-3);
        assert_eq!(back[2], 65504.0);
        assert_eq!(back[3], -65504.0);
    }

    #[test]
    fn expand_reads_the_first_rows_of_each_head() {
        let (heads, cap, seq, d) = (2, 4, 3, 2);
        let data: Vec<f32> = (0..heads * cap * d).map(|i| i as f32).collect();
        let out = KvRows::F32(&data).expand(heads, cap, seq, d);
        assert_eq!(
            out,
            vec![0., 1., 2., 3., 4., 5., 8., 9., 10., 11., 12., 13.]
        );
    }

    #[test]
    fn load_scope_restores_the_previous_type() {
        assert_eq!(kv_cache_type_for_load(), KvCacheType::F32);
        with_kv_cache_type(KvCacheType::Q8, || {
            assert_eq!(kv_cache_type_for_load(), KvCacheType::Q8);
            with_kv_cache_type(KvCacheType::F16, || {
                assert_eq!(kv_cache_type_for_load(), KvCacheType::F16)
            });
            assert_eq!(kv_cache_type_for_load(), KvCacheType::Q8);
        });
        assert_eq!(kv_cache_type_for_load(), KvCacheType::F32);
    }

    #[test]
    fn device_supports_kv_cache_type_cpu_and_feature_matrix() {
        use candle_core::Device;

        let cpu = Device::Cpu;
        assert!(device_supports_kv_cache_type(&cpu, KvCacheType::F32));
        assert!(device_supports_kv_cache_type(&cpu, KvCacheType::F16));
        assert!(device_supports_kv_cache_type(&cpu, KvCacheType::Q8));

        let probes: [(Result<Device, _>, bool); 5] = [
            (Device::new_cuda(0), cfg!(feature = "cuda")),
            (Device::new_metal(0), cfg!(feature = "metal")),
            (Device::new_vulkan(0), cfg!(feature = "vulkan")),
            (Device::new_opencl(0), false),
            (Device::new_sycl(0), false),
        ];
        for (dev_res, compressed_supported) in probes {
            if let Ok(dev) = dev_res {
                assert!(device_supports_kv_cache_type(&dev, KvCacheType::F32));
                assert_eq!(
                    device_supports_kv_cache_type(&dev, KvCacheType::F16),
                    compressed_supported
                );
                assert_eq!(
                    device_supports_kv_cache_type(&dev, KvCacheType::Q8),
                    compressed_supported
                );
            }
        }
    }
}
