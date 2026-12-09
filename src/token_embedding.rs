//! The token-embedding table, kept quantized.
//!
//! Every joshua-native loader used to dequantize `token_embd.weight` to f32
//! at load and gather rows with `index_select`.  That table is the single
//! largest *anonymous* allocation a session makes: `vocab × hidden × 4`
//! bytes — 1.2 GiB for Qwen3-30B-A3B, 3.7 GiB for DeepSeek-V3, 4.7 GiB for
//! Kimi-K2 — per model instance, on whichever device the model runs, and
//! never shared through the page cache.  On a GPU it is the difference
//! between a dense set that fits and one that does not; on the CPU it is
//! RAM the routed experts could have used.
//!
//! [`TokenEmbedding::Quantized`] keeps the table in its on-disk quantization
//! (borrowed in place from the mapping on the CPU, uploaded compressed on an
//! accelerator) and gathers rows through candle's quantized embedding kernel
//! — the dequantized rows exist only for the tokens of the current step.
//! The numbers are identical to the dequantize-then-gather path: the same
//! blocks go through the same `to_float`, just per row instead of whole.
//!
//! [`TokenEmbedding::Dense`] is the old f32 table, kept for backends whose
//! quantized storage has no gather kernel (OpenCL holds weights as dense
//! f32 already, so nothing is saved there), for float dtypes on
//! accelerators (an f32 table is no larger dense, and the GPU quantized
//! embedding kernels are only exercised for block-quantized types), and
//! for Q8_1/Q8_K tables on CUDA/Metal, whose get-rows kernels reject
//! those dtypes.

use std::sync::Arc;

use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{DType, Device, Result, Tensor};

/// A `[vocab, hidden]` token-embedding table.
pub enum TokenEmbedding {
    /// Quantized table on the model's compute device, gathered per row
    /// through `QTensor::embedding`.
    Quantized(Arc<QTensor>),
    /// Quantized table kept on the CPU (e.g., an mmap-borrowed raw dtype like
    /// `IQ4_NL` whose blocks have no GPU gather kernel): rows are gathered on
    /// the host and only the gathered `[..., hidden]` slice crosses to
    /// `target`, avoiding a multi-GB F32 table in VRAM.
    HostQuantized {
        table: Arc<QTensor>,
        target: Device,
    },
    /// Dequantized f32 table, gathered with `index_select`.
    Dense(Tensor),
}

impl TokenEmbedding {
    /// Choose the representation for `table` on `device`.
    ///
    /// Quantized wherever candle's quantized embedding gather serves the
    /// storage: always on the CPU (both the borrowed-mmap and heap storages
    /// implement it for every dtype), on OpenCL, Vulkan and SYCL (their block
    /// storages gather rows with an on-device dequantizing kernel for every
    /// GGUF dtype), and for block-quantized dtypes on CUDA/Metal other than
    /// Q8_1 and Q8_K, whose get-rows kernels those backends lack.  Dense
    /// for float dtypes on CUDA/Metal and for Q8_1/Q8_K tables there.
    pub fn load(table: QTensor, device: &Device) -> Result<Self> {
        Self::from_arc(Arc::new(table), device)
    }

    /// Keep a CPU-resident quantized `table` (e.g., mmap-borrowed `IQ4_NL`) on
    /// the host and transfer only the gathered rows to `target`.
    pub fn load_host(table: QTensor, target: &Device) -> Result<Self> {
        let table = Arc::new(table);
        if target.is_cpu() {
            Ok(Self::Quantized(table))
        } else {
            Ok(Self::HostQuantized {
                table,
                target: target.clone(),
            })
        }
    }

    /// [`load`] for a table already shared as an `Arc` — a loader that also
    /// keeps the same tensor behind a quantized matmul (tied embeddings)
    /// clones the `Arc` instead of owning a second copy.
    pub fn from_arc(table: Arc<QTensor>, device: &Device) -> Result<Self> {
        let float_dtype = matches!(
            table.dtype(),
            GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16
        );
        // SYCL has an on-device dequantizing row-gather kernel for every GGUF
        // dtype (like OpenCL/Vulkan), so embeddings stay block-quantized there.
        // CUDA and Metal gather rows with per-dtype get-rows kernels that
        // cover every GGUF dtype except Q8_1 and Q8_K — those two (like the
        // float dtypes, which are no smaller dense) fall back to a dense
        // table, dequantized on the device as the old loader did.
        let keep_quantized = device.is_cpu()
            || device.is_opencl()
            || device.is_vulkan()
            || device.is_sycl()
            || (!float_dtype
                && !(matches!(table.dtype(), GgmlDType::Q8_1 | GgmlDType::Q8K)
                    && (device.is_cuda() || device.is_metal())));
        if keep_quantized {
            Ok(Self::Quantized(table))
        } else {
            Ok(Self::Dense(table.dequantize(device)?.to_dtype(DType::F32)?))
        }
    }

    /// The device token-ID tensors should live on before calling [`Self::forward`].
    ///
    /// For [`Self::HostQuantized`] this is `Device::Cpu`, so host-origin token
    /// slices are gathered directly on the host without uploading IDs to an
    /// accelerator only to read them back.
    pub fn lookup_device(&self) -> Device {
        match self {
            Self::HostQuantized { .. } => Device::Cpu,
            Self::Quantized(q) => q.device(),
            Self::Dense(t) => t.device().clone(),
        }
    }

    /// The device the table's gathered outputs live on.
    pub fn device(&self) -> Device {
        match self {
            Self::Quantized(q) => q.device(),
            Self::HostQuantized { target, .. } => target.clone(),
            Self::Dense(t) => t.device().clone(),
        }
    }

    /// Hidden size (the row width).
    pub fn hidden(&self) -> Result<usize> {
        match self {
            Self::Quantized(q) | Self::HostQuantized { table: q, .. } => Ok(q.shape().dims2()?.1),
            Self::Dense(t) => t.dim(1),
        }
    }

    /// Gather the rows for `ids` (any shape of `u32`), returning
    /// `ids.shape() + [hidden]` in f32.
    pub fn forward(&self, ids: &Tensor) -> Result<Tensor> {
        match self {
            Self::Quantized(q) => q.embedding(ids)?.to_dtype(DType::F32),
            Self::HostQuantized { table, target } => {
                let ids_cpu = if ids.device().is_cpu() {
                    ids.clone()
                } else {
                    ids.to_device(&Device::Cpu)?
                };
                let rows = table.embedding(&ids_cpu)?.to_dtype(DType::F32)?;
                if target.is_cpu() {
                    Ok(rows)
                } else {
                    rows.to_device(target)
                }
            }
            Self::Dense(t) => {
                let mut dims = ids.dims().to_vec();
                dims.push(t.dim(1)?);
                t.index_select(&ids.flatten_all()?, 0)?.reshape(dims)
            }
        }
    }

    /// Whether the table is held quantized (diagnostics).
    pub fn is_quantized(&self) -> bool {
        matches!(self, Self::Quantized(_) | Self::HostQuantized { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The quantized gather must reproduce the dequantize-then-index_select
    /// rows exactly, on both heap and borrowed-mmap storage, for a
    /// block-quantized dtype.
    #[test]
    fn quantized_gather_matches_dense_gather() -> Result<()> {
        let (vocab, hidden) = (10usize, 64usize);
        let data: Vec<f32> = (0..vocab * hidden)
            .map(|i| ((i * 7) % 31) as f32 / 3.0 - 5.0)
            .collect();
        let t = Tensor::from_vec(data, (vocab, hidden), &Device::Cpu)?;
        let q = QTensor::quantize(&t, GgmlDType::Q8_0)?;
        let dense = TokenEmbedding::Dense(q.dequantize(&Device::Cpu)?);
        let quant = TokenEmbedding::load(q, &Device::Cpu)?;
        assert!(quant.is_quantized(), "the CPU keeps the table quantized");
        assert_eq!(quant.hidden()?, hidden);

        let ids = Tensor::new(&[[3u32, 9, 0, 3]], &Device::Cpu)?;
        let a: Vec<f32> = quant.forward(&ids)?.flatten_all()?.to_vec1()?;
        let b: Vec<f32> = dense.forward(&ids)?.flatten_all()?.to_vec1()?;
        assert_eq!(quant.forward(&ids)?.dims(), &[1, 4, hidden]);
        assert_eq!(
            a, b,
            "quantized gather must be bit-identical to the dense path"
        );
        Ok(())
    }

    /// `from_arc` applies the same representation rules as [`load`], for a
    /// table a loader already shares behind an `Arc` (tied embeddings).
    #[test]
    fn from_arc_matches_load_on_cpu() -> Result<()> {
        let t = Tensor::arange(0f32, 128f32, &Device::Cpu)?.reshape((4, 32))?;
        let shared = Arc::new(QTensor::quantize(&t, GgmlDType::Q8_0)?);
        let a = TokenEmbedding::from_arc(Arc::clone(&shared), &Device::Cpu)?;
        let b = TokenEmbedding::load(QTensor::quantize(&t, GgmlDType::Q8_0)?, &Device::Cpu)?;
        assert!(a.is_quantized() && b.is_quantized());
        let ids = Tensor::new(&[2u32, 3], &Device::Cpu)?;
        let x: Vec<f32> = a.forward(&ids)?.flatten_all()?.to_vec1()?;
        let y: Vec<f32> = b.forward(&ids)?.flatten_all()?.to_vec1()?;
        assert_eq!(x, y);
        assert!(matches!(a.device(), Device::Cpu));
        Ok(())
    }

    /// Q8_K tables gather on the CPU (its storage implements every GGUF
    /// dtype); on CUDA/Metal they fall back to dense, since those get-rows
    /// kernels reject Q8_1 and Q8_K.
    #[test]
    fn q8k_tables_stay_quantized_on_cpu() -> Result<()> {
        let t = Tensor::arange(0f32, 1024f32, &Device::Cpu)?.reshape((4, 256))?;
        let q = QTensor::quantize(&t, GgmlDType::Q8K)?;
        let dense = TokenEmbedding::Dense(q.dequantize(&Device::Cpu)?);
        let e = TokenEmbedding::load(q, &Device::Cpu)?;
        assert!(e.is_quantized());
        let ids = Tensor::new(&[0u32, 3], &Device::Cpu)?;
        let a: Vec<f32> = e.forward(&ids)?.flatten_all()?.to_vec1()?;
        let b: Vec<f32> = dense.forward(&ids)?.flatten_all()?.to_vec1()?;
        assert_eq!(a, b, "quantized gather must be bit-identical to the dense path");
        Ok(())
    }

    /// Float tables stay quantized on the CPU (the generic gather covers
    /// f32/f16) — nothing is dequantized ahead of use.
    #[test]
    fn float_tables_stay_quantized_on_cpu() -> Result<()> {
        let t = Tensor::arange(0f32, 32f32, &Device::Cpu)?.reshape((4, 8))?;
        let e = TokenEmbedding::load(QTensor::quantize(&t, GgmlDType::F32)?, &Device::Cpu)?;
        assert!(e.is_quantized());
        let row: Vec<f32> = e
            .forward(&Tensor::new(&[2u32], &Device::Cpu)?)?
            .flatten_all()?
            .to_vec1()?;
        assert_eq!(row, (16..24).map(|v| v as f32).collect::<Vec<_>>());
        Ok(())
    }
}
