//! Where a native loader's tensors come from, shared by the Qwen-family and
//! DeepSeek-2 loaders.
//!
//! A tensor is served, in order of preference, from:
//!
//! 1. the raw GGUF header, when its dtype is a format candle cannot carry
//!    (Bonsai's Q1_0 / Q2_0, MXFP4, …; see [`GgufHeader::load_raw_only`]);
//! 2. the memory mapping, borrowed in place (see [`crate::mmap_tensor`]) —
//!    what keeps a model far larger than RAM loadable;
//! 3. candle's copying reader.

use std::io::{Cursor, Read, Seek};
use std::sync::Arc;

use candle_core::quantized::{gguf_file, QMatMul, QTensor};
use candle_core::{DType, Device, Result, Tensor};
use candle_transformers::quantized_nn::RmsNorm;

use crate::gguf_ext::{GgufHeader, RawTensorInfo};
use crate::raw_block::RawBlock;

/// One additional mmap-backed GGUF shard (a split part `2..=N` or an explicit
/// `--ple` sidecar).
pub struct ExtraShard {
    pub ct: gguf_file::Content,
    pub raw: Option<GgufHeader>,
    pub mmap: Arc<memmap2::Mmap>,
    /// File descriptor backing `mmap`, when file-backed (used to evict the
    /// right shard's page-cache pages on host-page release).
    pub file: Option<Arc<std::fs::File>>,
    /// When `true` (`--ple` sidecar), this shard's tensors override same-named
    /// tensors from earlier shards.
    pub overrides: bool,
}

impl ExtraShard {
    /// Parse headers from an already-mapped GGUF shard.
    pub fn from_mmap(mmap: Arc<memmap2::Mmap>, overrides: bool) -> Result<Self> {
        let raw = crate::gguf_ext::read_header(&mut Cursor::new(&mmap[..]))
            .map_err(|e| candle_core::Error::Msg(format!("extra shard header read failed: {e}")))?;
        let ct = raw
            .to_candle_content()
            .map_err(|e| candle_core::Error::Msg(format!("extra shard content build failed: {e}")))?;
        let raw = raw.has_unsupported_tensors().then_some(raw);
        Ok(Self {
            ct,
            raw,
            mmap,
            file: None,
            overrides,
        })
    }

    /// Attach the file descriptor backing `self.mmap`.
    pub fn with_file(mut self, file: Option<Arc<std::fs::File>>) -> Self {
        self.file = file;
        self
    }

    pub fn has(&self, name: &str) -> bool {
        self.ct.tensor_infos.contains_key(name) || self.raw_dtype(name).is_some()
    }

    pub fn raw_dtype(&self, name: &str) -> Option<u32> {
        let info = self.raw.as_ref()?.tensors.get(name)?;
        (!crate::gguf_ext::is_candle_supported(info.dtype)).then_some(info.dtype)
    }

    pub fn raw_info(&self, name: &str) -> Option<&RawTensorInfo> {
        let info = self.raw.as_ref()?.tensors.get(name)?;
        (!crate::gguf_ext::is_candle_supported(info.dtype)).then_some(info)
    }

    fn qtensor_on(&self, name: &str, device: &Device) -> Result<QTensor> {
        let mut cursor = Cursor::new(&self.mmap[..]);
        if let Some(raw) = &self.raw {
            if let Some(qt) = raw.load_raw_only(name, Some(&self.mmap), &mut cursor, device)? {
                return Ok(qt);
            }
        }
        crate::mmap_tensor::qtensor_from_mmap_with_backing(
            &self.ct,
            &self.mmap,
            &mut cursor,
            name,
            device,
            self.file.is_some(),
        )
    }

    fn prefetch_handle_for(
        &self,
        name: &str,
    ) -> Option<Arc<dyn crate::mmap_tensor::MmapPrefetch>> {
        prefetch_from_parts(self.raw.as_ref(), &self.ct, &self.mmap, name)
    }
}

fn prefetch_from_parts(
    raw: Option<&GgufHeader>,
    ct: &gguf_file::Content,
    mmap: &Arc<memmap2::Mmap>,
    name: &str,
) -> Option<Arc<dyn crate::mmap_tensor::MmapPrefetch>> {
    if let Some(raw) = raw {
        if let Some(info) = raw
            .tensors
            .get(name)
            .filter(|i| !crate::gguf_ext::is_candle_supported(i.dtype))
        {
            let byte_offset = raw.tensor_data_offset.saturating_add(info.offset) as usize;
            let elems = info.elem_count();
            return crate::with_raw_block!(info.dtype, B => {
                elems
                    .is_multiple_of(B::QK)
                    .then(|| elems / B::QK)
                    .and_then(|n| crate::mmap_tensor::prefetch_handle_raw::<B>(mmap, byte_offset, n))
            })
            .flatten();
        }
    }
    let info = ct.tensor_infos.get(name)?;
    let byte_offset = ct.tensor_data_offset.saturating_add(info.offset) as usize;
    let bs = info.ggml_dtype.block_size();
    let elems = info.shape.elem_count();
    if bs == 0 || !elems.is_multiple_of(bs) {
        return None;
    }
    crate::mmap_tensor::prefetch_handle(mmap, info.ggml_dtype, byte_offset, elems / bs)
}

pub struct TensorSource<R: Read + Seek> {
    pub ct: gguf_file::Content,
    /// The header with raw dtype ids, when the file holds tensors `ct`
    /// cannot carry.
    pub raw: Option<GgufHeader>,
    pub reader: R,
    /// Device the dense weights are built on.
    pub device: Device,
    pub mmap: Option<Arc<memmap2::Mmap>>,
    /// Whether `mmap` is backed by a file (`!anon_copy`); gates `MADV_DONTNEED`
    /// after fallback uploads so anonymous huge-page copies are never discarded.
    pub file_backed: bool,
    /// `general.architecture`, for error context.
    pub arch: &'static str,
    /// Additional mmap-backed GGUF shards (split parts 2..N and optional
    /// `--ple` override).  Empty for single-file loads.
    pub extra: Vec<ExtraShard>,
}

impl<R: Read + Seek> TensorSource<R> {
    /// Index of the active `--ple` override shard (if any) supplying
    /// `per_layer_token_embd.weight`.
    fn ple_override_shard(&self) -> Option<usize> {
        self.extra
            .iter()
            .enumerate()
            .rev()
            .find(|(_, shard)| shard.overrides && shard.has("per_layer_token_embd.weight"))
            .map(|(i, _)| i)
    }

    /// Index in `self.extra` that owns `name`, or `None` when the primary
    /// shard owns it (or it is absent).  Override shards (`--ple`) are
    /// restricted strictly to PLE tensors (`per_layer_token_embd.{weight,scale}`),
    /// and when an override provides the PLE table its scale comes only from
    /// that override (never inheriting a stale scale from the base model).
    pub fn extra_shard_index(&self, name: &str) -> Option<usize> {
        if crate::gguf_ext::is_ple_tensor(name) {
            if let Some(i) = self.ple_override_shard() {
                return self.extra[i].has(name).then_some(i);
            }
        }
        if self.ct.tensor_infos.contains_key(name)
            || self
                .raw
                .as_ref()
                .and_then(|r| r.tensors.get(name))
                .is_some_and(|i| !crate::gguf_ext::is_candle_supported(i.dtype))
        {
            return None;
        }
        for (i, shard) in self.extra.iter().enumerate() {
            if !shard.overrides && shard.has(name) {
                return Some(i);
            }
        }
        None
    }

    pub fn qtensor(&mut self, name: &str) -> Result<QTensor> {
        let dev = self.device.clone();
        self.qtensor_on(name, &dev)
    }

    /// Load `name` onto `Device::Cpu` (borrowing directly from the mapping when
    /// available, for both candle dtypes and raw-block dtypes such as `IQ4_NL`).
    /// Used for huge host-resident lookup tables (`per_layer_token_embd`,
    /// raw-dtype `token_embd`) that must never be uploaded to GPU VRAM.
    pub fn qtensor_on_cpu(&mut self, name: &str) -> Result<QTensor> {
        self.qtensor_on(name, &Device::Cpu)
    }

    /// Like [`Self::qtensor_on_cpu`], plus a byte-range [`MmapPrefetch`] handle
    /// over the mapped tensor when it is mmap-backed.
    pub fn qtensor_on_cpu_with_prefetch(
        &mut self,
        name: &str,
    ) -> Result<(QTensor, Option<Arc<dyn crate::mmap_tensor::MmapPrefetch>>)> {
        let qt = self.qtensor_on_cpu(name)?;
        let prefetch = self.prefetch_handle_for(name);
        Ok((qt, prefetch))
    }

    fn qtensor_on(&mut self, name: &str, device: &Device) -> Result<QTensor> {
        if let Some(idx) = self.extra_shard_index(name) {
            return self.extra[idx].qtensor_on(name, device);
        }
        if let Some(raw) = &self.raw {
            if let Some(qt) =
                raw.load_raw_only(name, self.mmap.as_ref(), &mut self.reader, device)?
            {
                return Ok(qt);
            }
        }
        if let Some(mmap) = &self.mmap {
            return crate::mmap_tensor::qtensor_from_mmap_with_backing(
                &self.ct,
                mmap,
                &mut self.reader,
                name,
                device,
                self.file_backed,
            );
        }
        self.ct.tensor(&mut self.reader, name, device)
    }

    fn prefetch_handle_for(
        &self,
        name: &str,
    ) -> Option<Arc<dyn crate::mmap_tensor::MmapPrefetch>> {
        if let Some(idx) = self.extra_shard_index(name) {
            return self.extra[idx].prefetch_handle_for(name);
        }
        let mmap = self.mmap.as_ref()?;
        prefetch_from_parts(self.raw.as_ref(), &self.ct, mmap, name)
    }

    pub fn qmatmul(&mut self, name: &str) -> Result<QMatMul> {
        QMatMul::from_qtensor(self.qtensor(name)?)
    }

    pub fn rms_norm(&mut self, name: &str, eps: f64) -> Result<RmsNorm> {
        RmsNorm::from_qtensor(self.qtensor(name)?, eps)
    }

    pub fn rms_norm_opt(&mut self, name: &str, eps: f64) -> Result<Option<RmsNorm>> {
        self.has(name).then(|| self.rms_norm(name, eps)).transpose()
    }

    pub fn f32_tensor(&mut self, name: &str) -> Result<Tensor> {
        self.qtensor(name)?
            .dequantize(&self.device)?
            .to_dtype(DType::F32)
    }

    pub fn f32_opt(&mut self, name: &str) -> Result<Option<Tensor>> {
        self.has(name).then(|| self.f32_tensor(name)).transpose()
    }

    pub fn has(&self, name: &str) -> bool {
        if name == "per_layer_token_embd.scale" {
            if let Some(i) = self.ple_override_shard() {
                return self.extra[i].has(name);
            }
        }
        if self.extra_shard_index(name).is_some() {
            return true;
        }
        self.ct.tensor_infos.contains_key(name) || self.raw_dtype(name).is_some()
    }

    /// The GGUF dtype id of a tensor only the raw header carries.
    pub fn raw_dtype(&self, name: &str) -> Option<u32> {
        self.raw_info(name).map(|i| i.dtype)
    }

    /// The raw header info of a tensor only the raw header carries.
    pub fn raw_info(&self, name: &str) -> Option<&RawTensorInfo> {
        if name == "per_layer_token_embd.scale" {
            if let Some(i) = self.ple_override_shard() {
                return self.extra[i].raw_info(name);
            }
        }
        if let Some(idx) = self.extra_shard_index(name) {
            return self.extra[idx].raw_info(name);
        }
        let info = self.raw.as_ref()?.tensors.get(name)?;
        (!crate::gguf_ext::is_candle_supported(info.dtype)).then_some(info)
    }

    /// Read the raw on-disk block bytes of `name` from its owning shard (used
    /// for packed non-candle formats such as Nemotron NVFP4 across split shards).
    pub fn read_raw_bytes(&mut self, name: &str) -> Result<Option<Vec<u8>>> {
        if let Some(idx) = self.extra_shard_index(name) {
            let shard = &self.extra[idx];
            let Some(raw) = shard.raw.as_ref() else {
                return Ok(None);
            };
            if !raw.tensors.contains_key(name) {
                return Ok(None);
            }
            let mut cursor = Cursor::new(&shard.mmap[..]);
            return Ok(Some(raw.read_tensor_bytes(&mut cursor, name)?));
        }
        if name == "per_layer_token_embd.scale" && self.ple_override_shard().is_some() {
            return Ok(None);
        }
        let Some(raw) = self.raw.as_ref() else {
            return Ok(None);
        };
        if !raw.tensors.contains_key(name) {
            return Ok(None);
        }
        Ok(Some(raw.read_tensor_bytes(&mut self.reader, name)?))
    }

    /// Split a raw-dtype routed-expert tensor across its owning shard.
    pub fn split_raw_experts<B: RawBlock>(
        &mut self,
        name: &str,
        expert_device: &Device,
        n_expert: usize,
    ) -> Option<Result<Vec<crate::moe::BorrowedExpert>>> {
        if let Some(idx) = self.extra_shard_index(name) {
            let shard = &self.extra[idx];
            let raw = shard.raw.as_ref()?;
            let info = raw.tensors.get(name)?.clone();
            let mut cursor = Cursor::new(&shard.mmap[..]);
            return Some(crate::moe::split_raw_experts::<B, _>(
                self.arch,
                raw,
                &mut cursor,
                Some(&shard.mmap),
                expert_device,
                name,
                &info,
                n_expert,
            ));
        }
        let raw = self.raw.as_ref()?;
        let info = raw.tensors.get(name)?.clone();
        Some(crate::moe::split_raw_experts::<B, R>(
            self.arch,
            raw,
            &mut self.reader,
            self.mmap.as_ref(),
            expert_device,
            name,
            &info,
            n_expert,
        ))
    }

    /// The `Content` and `Mmap` of the shard owning `name`.
    pub fn shard_content_and_mmap(
        &self,
        name: &str,
    ) -> (&gguf_file::Content, Option<&Arc<memmap2::Mmap>>) {
        if let Some(idx) = self.extra_shard_index(name) {
            let s = &self.extra[idx];
            (&s.ct, Some(&s.mmap))
        } else {
            (&self.ct, self.mmap.as_ref())
        }
    }

    /// Look up a stacked routed-expert tensor for per-expert slicing.  The
    /// expert paths slice candle-typed blocks, so a raw-format expert stack
    /// is refused with its dtype rather than reported missing.
    pub fn expert_tensor(&self, name: &str, n_expert: usize) -> Result<crate::moe::ExpertTensor> {
        if let Some(dtype) = self.raw_dtype(name) {
            candle_core::bail!(
                "{}: routed-expert tensor `{name}` has GGUF dtype {dtype}, which this loader \
                 only supports for dense weights",
                self.arch
            );
        }
        let (ct, _) = self.shard_content_and_mmap(name);
        crate::moe::ExpertTensor::lookup(ct, self.arch, name, n_expert)
    }

    /// Read a stacked routed-expert tensor's per-expert `QTensor` slices from
    /// its owning shard (fallback when not borrowed from mmap).
    pub fn read_expert_slices(
        &mut self,
        name: &str,
        et: &crate::moe::ExpertTensor,
        expert_device: &Device,
    ) -> Result<Vec<QTensor>> {
        if let Some(idx) = self.extra_shard_index(name) {
            let shard = &self.extra[idx];
            let mut cursor = Cursor::new(&shard.mmap[..]);
            return et.read_and_split(&shard.ct, &mut cursor, self.arch, expert_device);
        }
        et.read_and_split(&self.ct, &mut self.reader, self.arch, expert_device)
    }
}
