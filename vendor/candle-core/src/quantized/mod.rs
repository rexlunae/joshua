use crate::{
    backend::BackendStorage, CpuStorage, DType, Device, Result, Shape, Storage, Tensor, D,
};
use k_quants::*;
use std::{borrow::Cow, sync::OnceLock};

#[cfg(target_feature = "avx2")]
pub mod avx;
mod dummy_cuda;
mod dummy_metal;
pub mod ggml_file;
pub mod gguf_file;
pub mod imatrix_file;
pub mod iq2xxs;
pub mod k_quants;
#[cfg(feature = "metal")]
pub mod metal;
#[cfg(not(target_arch = "wasm32"))]
pub mod tokenizer;
#[cfg(not(feature = "metal"))]
mod metal {
    pub use super::dummy_metal::*;
}
#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "cuda")]
pub mod fast_mmq;
#[cfg(feature = "cuda")]
pub mod fast_mmvq;
#[cfg(not(feature = "cuda"))]
mod cuda {
    pub use super::dummy_cuda::*;
}

#[cfg(target_feature = "neon")]
pub mod neon;
#[cfg(target_feature = "simd128")]
pub mod simd128;
pub mod utils;
use half::{bf16, f16};

pub use iq2xxs::BlockIq2Xxs;
pub use k_quants::GgmlType;

fn as_t_slice<T>(data: &[u8]) -> &[T] {
    let size = std::mem::size_of::<T>();
    assert_eq!(
        data.len() % size,
        0,
        "Data length must be a multiple of T's size"
    );
    let ptr = data.as_ptr();
    assert_eq!(
        (ptr as usize) % std::mem::align_of::<T>(),
        0,
        "Data pointer must be aligned to T's alignment"
    );
    unsafe { std::slice::from_raw_parts(ptr as *const T, data.len() / size) }
}

pub struct QTensor {
    storage: QStorage,
    shape: Shape,
    /// Lazily initialized storage for repacked quantized data. Currently raw bits, could be `QStorage` in the future.
    /// Not always used.
    #[allow(dead_code)]
    repacked_qs: OnceLock<Option<Vec<u8>>>,
}

impl Device {
    fn qzeros(&self, elem_count: usize, dtype: GgmlDType) -> Result<QStorage> {
        match self {
            Device::Cpu => {
                let storage = dtype.cpu_zeros(elem_count);
                Ok(QStorage::Cpu(storage))
            }
            Device::Metal(metal) => {
                let storage = metal::QMetalStorage::zeros(metal, elem_count, dtype)?;
                Ok(QStorage::Metal(storage))
            }
            Device::Cuda(cuda) => {
                let storage = cuda::QCudaStorage::zeros(cuda, elem_count, dtype)?;
                Ok(QStorage::Cuda(storage))
            }
            Device::OpenCl(ocl) => {
                // Blocks stay in their GGUF format on the device; the OpenCL
                // kernels dequantize inside the matmul.
                Ok(QStorage::OpenCl(crate::QOpenClStorage::zeros(ocl, elem_count, dtype)?))
            }
            Device::Sycl(ocl) => {
                // Blocks stay in their GGUF format on the device; the SYCL
                // kernels dequantize inside the matmul.
                Ok(QStorage::Sycl(crate::QSyclStorage::zeros(ocl, elem_count, dtype)?))
            }
            Device::Vulkan(vk) => {
                // Blocks stay in their GGUF format on the device; the Vulkan
                // kernels dequantize inside the matmul.
                Ok(QStorage::Vulkan(crate::QVulkanStorage::zeros(vk, elem_count, dtype)?))
            }
        }
    }
}

/// Quantize `xs` on the CPU into `dst`'s block format and upload it.
fn opencl_quantize(dst: &mut crate::QOpenClStorage, xs: &[f32]) -> Result<()> {
    let mut cpu = dst.dtype().cpu_zeros(dst.elem_count);
    cpu.from_float(xs);
    // # Safety: the storage owns `storage_size_in_bytes` bytes at `as_ptr`.
    let bytes = unsafe { std::slice::from_raw_parts(cpu.as_ptr(), cpu.storage_size_in_bytes()) };
    *dst = crate::QOpenClStorage::from_bytes(dst.device(), dst.dtype(), dst.elem_count, bytes)?;
    Ok(())
}

/// Quantize `xs` on the CPU into `dst`'s block format and upload it.
fn sycl_quantize(dst: &mut crate::QSyclStorage, xs: &[f32]) -> Result<()> {
    let mut cpu = dst.dtype().cpu_zeros(dst.elem_count);
    cpu.from_float(xs);
    // # Safety: the storage owns `storage_size_in_bytes` bytes at `as_ptr`.
    let bytes = unsafe { std::slice::from_raw_parts(cpu.as_ptr(), cpu.storage_size_in_bytes()) };
    *dst = crate::QSyclStorage::from_bytes(dst.device(), dst.dtype(), dst.elem_count, bytes)?;
    Ok(())
}

/// Quantize `xs` on the CPU into `dst`'s block format and upload it.
fn vulkan_quantize(dst: &mut crate::QVulkanStorage, xs: &[f32]) -> Result<()> {
    let mut cpu = dst.dtype().cpu_zeros(dst.elem_count());
    cpu.from_float(xs);
    // # Safety: the storage owns `storage_size_in_bytes` bytes at `as_ptr`.
    let bytes = unsafe { std::slice::from_raw_parts(cpu.as_ptr(), cpu.storage_size_in_bytes()) };
    *dst = crate::QVulkanStorage::from_bytes(dst.device(), dst.dtype(), dst.elem_count(), bytes)?;
    Ok(())
}

/// Importance-weighted quantization on the CPU into raw block bytes, for the
/// accelerators that hold blocks as-is (OpenCL / Vulkan).
fn cpu_imatrix_blocks(
    dtype: GgmlDType,
    elem_count: usize,
    xs: &[f32],
    imatrix_weights: &[f32],
    n_per_row: usize,
) -> Vec<u8> {
    let mut cpu = dtype.cpu_zeros(elem_count);
    cpu.from_float_imatrix(xs, imatrix_weights, n_per_row);
    // # Safety: the storage owns `storage_size_in_bytes` bytes at `as_ptr`.
    unsafe { std::slice::from_raw_parts(cpu.as_ptr(), cpu.storage_size_in_bytes()) }.to_vec()
}

/// Whether the OpenCL native kernels are on (`false` without the feature).
#[cfg(feature = "opencl")]
fn opencl_native() -> bool {
    crate::opencl_backend::native_enabled()
}

/// Whether the SYCL native kernels are on (`false` without the feature).
#[cfg(feature = "sycl")]
fn sycl_native() -> bool {
    crate::sycl_backend::native_enabled()
}
#[cfg(not(feature = "opencl"))]
fn opencl_native() -> bool {
    false
}

#[cfg(not(feature = "sycl"))]
fn sycl_native() -> bool {
    false
}
#[cfg(feature = "opencl")]
fn opencl_note_fallback(op: &str, why: Option<&crate::Error>) {
    crate::opencl_backend::kernels::note_fallback(op, why)
}

#[cfg(feature = "sycl")]
fn sycl_note_fallback(op: &str, why: Option<&crate::Error>) {
    crate::sycl_backend::kernels::note_fallback(op, why)
}
#[cfg(not(feature = "opencl"))]
fn opencl_note_fallback(_op: &str, _why: Option<&crate::Error>) {}

#[cfg(not(feature = "sycl"))]
fn sycl_note_fallback(_op: &str, _why: Option<&crate::Error>) {}

/// Whether the Vulkan native kernels are on (`false` without the feature).
#[cfg(feature = "vulkan")]
fn vulkan_native() -> bool {
    crate::vulkan_backend::native_enabled()
}
#[cfg(not(feature = "vulkan"))]
fn vulkan_native() -> bool {
    false
}
#[cfg(feature = "vulkan")]
fn vulkan_note_fallback(op: &str, why: Option<&crate::Error>) {
    crate::vulkan_backend::kernels::note_fallback(op, why)
}
#[cfg(not(feature = "vulkan"))]
fn vulkan_note_fallback(_op: &str, _why: Option<&crate::Error>) {}

pub enum QStorage {
    Cpu(Box<dyn QuantizedType>),
    Metal(metal::QMetalStorage),
    Cuda(cuda::QCudaStorage),
    OpenCl(crate::QOpenClStorage),
    Sycl(crate::QSyclStorage),
    Vulkan(crate::QVulkanStorage),
}

impl QStorage {
    pub fn from_data(data: Cow<'_, [u8]>, device: &Device, dtype: GgmlDType) -> Result<Self> {
        let data: &[u8] = &data;
        match device {
            Device::Cpu => Ok(Self::Cpu(dtype.from_data(Cow::Borrowed(data)))),
            Device::Metal(d) => match dtype {
                GgmlDType::F32 => metal::load_quantized(d, as_t_slice::<f32>(data)),
                GgmlDType::F16 => metal::load_quantized(d, as_t_slice::<f16>(data)),
                GgmlDType::Q4_0 => metal::load_quantized(d, as_t_slice::<BlockQ4_0>(data)),
                GgmlDType::Q4_1 => metal::load_quantized(d, as_t_slice::<BlockQ4_1>(data)),
                GgmlDType::Q5_0 => metal::load_quantized(d, as_t_slice::<BlockQ5_0>(data)),
                GgmlDType::Q5_1 => metal::load_quantized(d, as_t_slice::<BlockQ5_1>(data)),
                GgmlDType::Q8_0 => metal::load_quantized(d, as_t_slice::<BlockQ8_0>(data)),
                GgmlDType::Q8_1 => metal::load_quantized(d, as_t_slice::<BlockQ8_1>(data)),
                GgmlDType::Q2K => metal::load_quantized(d, as_t_slice::<BlockQ2K>(data)),
                GgmlDType::Q3K => metal::load_quantized(d, as_t_slice::<BlockQ3K>(data)),
                GgmlDType::Q4K => metal::load_quantized(d, as_t_slice::<BlockQ4K>(data)),
                GgmlDType::Q5K => metal::load_quantized(d, as_t_slice::<BlockQ5K>(data)),
                GgmlDType::Q6K => metal::load_quantized(d, as_t_slice::<BlockQ6K>(data)),
                GgmlDType::Q8K => metal::load_quantized(d, as_t_slice::<BlockQ8K>(data)),
                GgmlDType::Iq2Xxs => crate::bail!("IQ2_XXS weights are not supported on Metal"),
                GgmlDType::BF16 => metal::load_quantized(d, as_t_slice::<bf16>(data)),
            },
            Device::Cuda(d) => match dtype {
                GgmlDType::F32 => cuda::load_quantized(d, as_t_slice::<f32>(data)),
                GgmlDType::F16 => cuda::load_quantized(d, as_t_slice::<f16>(data)),
                GgmlDType::Q4_0 => cuda::load_quantized(d, as_t_slice::<BlockQ4_0>(data)),
                GgmlDType::Q4_1 => cuda::load_quantized(d, as_t_slice::<BlockQ4_1>(data)),
                GgmlDType::Q5_0 => cuda::load_quantized(d, as_t_slice::<BlockQ5_0>(data)),
                GgmlDType::Q5_1 => cuda::load_quantized(d, as_t_slice::<BlockQ5_1>(data)),
                GgmlDType::Q8_0 => cuda::load_quantized(d, as_t_slice::<BlockQ8_0>(data)),
                GgmlDType::Q8_1 => cuda::load_quantized(d, as_t_slice::<BlockQ8_1>(data)),
                GgmlDType::Q2K => cuda::load_quantized(d, as_t_slice::<BlockQ2K>(data)),
                GgmlDType::Q3K => cuda::load_quantized(d, as_t_slice::<BlockQ3K>(data)),
                GgmlDType::Q4K => cuda::load_quantized(d, as_t_slice::<BlockQ4K>(data)),
                GgmlDType::Q5K => cuda::load_quantized(d, as_t_slice::<BlockQ5K>(data)),
                GgmlDType::Q6K => cuda::load_quantized(d, as_t_slice::<BlockQ6K>(data)),
                GgmlDType::Q8K => cuda::load_quantized(d, as_t_slice::<BlockQ8K>(data)),
                GgmlDType::Iq2Xxs => cuda::load_quantized(d, as_t_slice::<BlockIq2Xxs>(data)),
                GgmlDType::BF16 => cuda::load_quantized(d, as_t_slice::<bf16>(data)),
            },
            Device::OpenCl(d) => {
                // Every block format is uploaded as-is; see `QOpenClStorage`.
                let elem_count = data.len() / dtype.type_size() * dtype.block_size();
                Ok(QStorage::OpenCl(crate::QOpenClStorage::from_bytes(d, dtype, elem_count, data)?))
            }
            Device::Sycl(d) => {
                // Every block format is uploaded as-is; see `QSyclStorage`.
                let elem_count = data.len() / dtype.type_size() * dtype.block_size();
                Ok(QStorage::Sycl(crate::QSyclStorage::from_bytes(d, dtype, elem_count, data)?))
            }
            Device::Vulkan(d) => {
                // Every block format is uploaded as-is; see `QVulkanStorage`.
                let elem_count = data.len() / dtype.type_size() * dtype.block_size();
                Ok(QStorage::Vulkan(crate::QVulkanStorage::from_bytes(d, dtype, elem_count, data)?))
            }
        }
    }

    /// [`QStorage::from_data`] for a background uploader: on an OpenCL
    /// device the bytes go through the device's transfer queue
    /// (`QOpenClStorage::from_bytes_transfer`), so the blocking write neither
    /// waits for nor delays the compute queue's kernels. CUDA uses a lazily
    /// shared transfer stream and completes its writes before returning;
    /// other backends retain their existing transfer path.
    pub fn from_data_transfer(data: Cow<'_, [u8]>, device: &Device, dtype: GgmlDType) -> Result<Self> {
        match device {
            #[cfg(feature = "cuda")]
            Device::Cuda(d) => cuda::load_quantized_transfer(d, &data, dtype),
            Device::OpenCl(d) => {
                let data: &[u8] = &data;
                let elem_count = data.len() / dtype.type_size() * dtype.block_size();
                Ok(QStorage::OpenCl(crate::QOpenClStorage::from_bytes_transfer(d, dtype, elem_count, data)?))
            }
            Device::Sycl(d) => {
                let data: &[u8] = &data;
                let elem_count = data.len() / dtype.type_size() * dtype.block_size();
                Ok(QStorage::Sycl(crate::QSyclStorage::from_bytes_transfer(d, dtype, elem_count, data)?))
            }
            _ => Self::from_data(data, device, dtype),
        }
    }

    fn block_size(&self) -> usize {
        match self {
            QStorage::Cpu(storage) => storage.block_size(),
            QStorage::Metal(storage) => storage.dtype().block_size(),
            QStorage::Cuda(storage) => storage.dtype().block_size(),
            QStorage::OpenCl(storage) => storage.dtype().block_size(),
            QStorage::Sycl(storage) => storage.dtype().block_size(),
            QStorage::Vulkan(storage) => storage.dtype().block_size(),
        }
    }

    fn dtype(&self) -> GgmlDType {
        match self {
            QStorage::Cpu(storage) => storage.dtype(),
            QStorage::Metal(storage) => storage.dtype(),
            QStorage::Cuda(storage) => storage.dtype(),
            QStorage::OpenCl(storage) => storage.dtype(),
            QStorage::Sycl(storage) => storage.dtype(),
            QStorage::Vulkan(storage) => storage.dtype(),
        }
    }

    fn device(&self) -> Device {
        match self {
            QStorage::Cpu(_storage) => Device::Cpu,
            QStorage::Metal(storage) => Device::Metal(storage.device().clone()),
            QStorage::Cuda(storage) => Device::Cuda(storage.device().clone()),
            QStorage::OpenCl(storage) => Device::OpenCl(storage.device().clone()),
            QStorage::Sycl(storage) => Device::Sycl(storage.device().clone()),
            QStorage::Vulkan(storage) => Device::Vulkan(storage.device().clone()),
        }
    }

    fn ggml_type(&self) -> u32 {
        match self {
            QStorage::Cpu(storage) => storage.ggml_type(),
            _ => self.dtype().to_u32(),
        }
    }

    fn size_in_bytes(&self) -> usize {
        match self {
            QStorage::Cpu(storage) => storage.storage_size_in_bytes(),
            QStorage::Metal(storage) => storage.storage_size_in_bytes(),
            QStorage::Cuda(storage) => storage.storage_size_in_bytes(),
            QStorage::OpenCl(storage) => storage.storage_size_in_bytes(),
            QStorage::Sycl(storage) => storage.storage_size_in_bytes(),
            QStorage::Vulkan(storage) => storage.storage_size_in_bytes(),
        }
    }

    fn quantize(&mut self, src: &Storage) -> Result<()> {
        match (self, src) {
            (QStorage::Cpu(storage), Storage::Cpu(src)) => {
                storage.from_float(src.as_slice::<f32>()?);
            }
            (QStorage::Metal(storage), Storage::Metal(src)) => storage.quantize(src)?,
            (QStorage::Cuda(storage), Storage::Cuda(src)) => storage.quantize(src)?,
            (QStorage::OpenCl(dst), Storage::OpenCl(src)) => {
                let cpu = src.to_cpu_storage()?;
                opencl_quantize(dst, cpu.as_slice::<f32>()?)?;
            }
            (QStorage::Sycl(dst), Storage::Sycl(src)) => {
                let cpu = src.to_cpu_storage()?;
                sycl_quantize(dst, cpu.as_slice::<f32>()?)?;
            }
            (QStorage::OpenCl(dst), Storage::Cpu(src)) => {
                opencl_quantize(dst, src.as_slice::<f32>()?)?;
            }
            (QStorage::Sycl(dst), Storage::Cpu(src)) => {
                sycl_quantize(dst, src.as_slice::<f32>()?)?;
            }
            (QStorage::Vulkan(dst), Storage::Vulkan(src)) => {
                let cpu = src.to_cpu_storage()?;
                vulkan_quantize(dst, cpu.as_slice::<f32>()?)?;
            }
            (QStorage::Vulkan(dst), Storage::Cpu(src)) => {
                vulkan_quantize(dst, src.as_slice::<f32>()?)?;
            }
            _ => crate::bail!("Invalid quantize storage locations do not match"),
        }
        Ok(())
    }

    fn quantize_imatrix(
        &mut self,
        src: &Storage,
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()> {
        match (self, src) {
            (QStorage::Cpu(storage), Storage::Cpu(src)) => {
                storage.from_float_imatrix(src.as_slice::<f32>()?, imatrix_weights, n_per_row);
            }
            (QStorage::Metal(storage), Storage::Metal(src)) => {
                storage.quantize_imatrix(src, imatrix_weights, n_per_row)?
            }
            (QStorage::Cuda(storage), Storage::Cuda(src)) => {
                storage.quantize_imatrix(src, imatrix_weights, n_per_row)?
            }
            (QStorage::OpenCl(dst), Storage::OpenCl(src)) => {
                let cpu = src.to_cpu_storage()?;
                let bytes = cpu_imatrix_blocks(dst.dtype(), dst.elem_count, cpu.as_slice::<f32>()?, imatrix_weights, n_per_row);
                *dst = crate::QOpenClStorage::from_bytes(dst.device(), dst.dtype(), dst.elem_count, &bytes)?;
            }
            (QStorage::Sycl(dst), Storage::Sycl(src)) => {
                let cpu = src.to_cpu_storage()?;
                let bytes = cpu_imatrix_blocks(dst.dtype(), dst.elem_count, cpu.as_slice::<f32>()?, imatrix_weights, n_per_row);
                *dst = crate::QSyclStorage::from_bytes(dst.device(), dst.dtype(), dst.elem_count, &bytes)?;
            }
            (QStorage::Vulkan(dst), Storage::Vulkan(src)) => {
                let cpu = src.to_cpu_storage()?;
                let bytes = cpu_imatrix_blocks(dst.dtype(), dst.elem_count(), cpu.as_slice::<f32>()?, imatrix_weights, n_per_row);
                *dst = crate::QVulkanStorage::from_bytes(dst.device(), dst.dtype(), dst.elem_count(), &bytes)?;
            }
            _ => crate::bail!("Invalid quantize storage locations do not match"),
        }
        Ok(())
    }

    fn quantize_onto(&mut self, src: &Storage) -> Result<()> {
        match (self, src) {
            (QStorage::Cpu(storage), Storage::Cpu(src)) => {
                storage.from_float(src.as_slice::<f32>()?);
            }
            (QStorage::Metal(storage), Storage::Cpu(src)) => storage.quantize_onto(src)?,
            (QStorage::Cuda(storage), Storage::Cpu(src)) => storage.quantize_onto(src)?,
            (QStorage::OpenCl(dst), Storage::Cpu(src)) => {
                opencl_quantize(dst, src.as_slice::<f32>()?)?;
            }
            (QStorage::Sycl(dst), Storage::Cpu(src)) => {
                sycl_quantize(dst, src.as_slice::<f32>()?)?;
            }
            (QStorage::Vulkan(dst), Storage::Cpu(src)) => {
                vulkan_quantize(dst, src.as_slice::<f32>()?)?;
            }
            _ => crate::bail!("Invalid quantize source storage locations: not on cpu"),
        }
        Ok(())
    }

    fn quantize_imatrix_onto(
        &mut self,
        src: &Storage,
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()> {
        match (self, src) {
            (QStorage::Cpu(storage), Storage::Cpu(src)) => {
                storage.from_float_imatrix(src.as_slice::<f32>()?, imatrix_weights, n_per_row);
            }
            (QStorage::Metal(storage), Storage::Cpu(src)) => {
                storage.quantize_imatrix_onto(src, imatrix_weights, n_per_row)?
            }
            (QStorage::Cuda(storage), Storage::Cpu(src)) => {
                storage.quantize_imatrix_onto(src, imatrix_weights, n_per_row)?
            }
            (QStorage::OpenCl(dst), Storage::Cpu(src)) => {
                let bytes = cpu_imatrix_blocks(dst.dtype(), dst.elem_count, src.as_slice::<f32>()?, imatrix_weights, n_per_row);
                *dst = crate::QOpenClStorage::from_bytes(dst.device(), dst.dtype(), dst.elem_count, &bytes)?;
            }
            (QStorage::Sycl(dst), Storage::Cpu(src)) => {
                let bytes = cpu_imatrix_blocks(dst.dtype(), dst.elem_count, src.as_slice::<f32>()?, imatrix_weights, n_per_row);
                *dst = crate::QSyclStorage::from_bytes(dst.device(), dst.dtype(), dst.elem_count, &bytes)?;
            }
            (QStorage::Vulkan(dst), Storage::Cpu(src)) => {
                let bytes = cpu_imatrix_blocks(dst.dtype(), dst.elem_count(), src.as_slice::<f32>()?, imatrix_weights, n_per_row);
                *dst = crate::QVulkanStorage::from_bytes(dst.device(), dst.dtype(), dst.elem_count(), &bytes)?;
            }
            _ => crate::bail!("Invalid quantize storage locations do not match"),
        }
        Ok(())
    }

    fn dequantize(&self, elem_count: usize) -> Result<Storage> {
        match self {
            QStorage::Cpu(storage) => Ok(Storage::Cpu(storage.dequantize(elem_count)?)),
            QStorage::Metal(storage) => Ok(Storage::Metal(storage.dequantize(elem_count)?)),
            QStorage::Cuda(storage) => Ok(Storage::Cuda(storage.dequantize(elem_count)?)),
            QStorage::OpenCl(storage) => Ok(Storage::OpenCl(storage.dequantize(elem_count)?)),
            QStorage::Sycl(storage) => Ok(Storage::Sycl(storage.dequantize(elem_count)?)),
            QStorage::Vulkan(storage) => Ok(Storage::Vulkan(storage.dequantize(elem_count)?)),
        }
    }

    fn data(&self) -> Result<Cow<'_, [u8]>> {
        match self {
            QStorage::Cpu(storage) => {
                let data_ptr = storage.as_ptr();
                let size_in_bytes = storage.storage_size_in_bytes();
                let data = unsafe { std::slice::from_raw_parts(data_ptr, size_in_bytes) };
                Ok(Cow::from(data))
            }
            QStorage::Cuda(storage) => Ok(Cow::from(storage.data()?)),
            QStorage::Metal(storage) => Ok(Cow::from(storage.data()?)),
            QStorage::OpenCl(storage) => Ok(Cow::from(storage.data()?)),
            QStorage::Sycl(storage) => Ok(Cow::from(storage.data()?)),
            QStorage::Vulkan(storage) => Ok(Cow::from(storage.data()?)),
        }
    }

    pub fn device_ptr(&self) -> Result<*const u8> {
        match self {
            QStorage::Cuda(storage) => storage.device_ptr(),
            QStorage::OpenCl(_) | QStorage::Sycl(_) | QStorage::Metal(_) | QStorage::Cpu(_) | QStorage::Vulkan(_) => {
                crate::bail!("not implemented");
            }
        }
    }

    #[cfg(feature = "cuda")]
    pub fn device_ptr_with_guard<'a>(
        &'a self,
        stream: &'a crate::cuda_backend::cudarc::driver::CudaStream,
    ) -> Result<(
        *const u8,
        crate::cuda_backend::cudarc::driver::SyncOnDrop<'a>,
    )> {
        match self {
            QStorage::Cuda(storage) => storage.device_ptr_with_guard(stream),
            QStorage::Metal(_) | QStorage::Cpu(_) | QStorage::OpenCl(_) | QStorage::Sycl(_) | QStorage::Vulkan(_) => {
                crate::bail!("not implemented");
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlDType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    /// 2.0625-bit trellis blocks (ggml type 16), see [`iq2xxs`].
    Iq2Xxs,
}

impl GgmlDType {
    pub(crate) fn from_u32(u: u32) -> Result<Self> {
        let dtype = match u {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            16 => Self::Iq2Xxs,
            // https://github.com/ggerganov/ggml/blob/29d87fc6676e7ed0cdfdec0804b06001d9c2bb44/include/ggml.h#L389
            30 => Self::BF16,
            _ => crate::bail!("unknown dtype for tensor {u}"),
        };
        Ok(dtype)
    }

    pub(crate) fn to_u32(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q8_1 => 9,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Q8K => 15,
            Self::Iq2Xxs => 16,
            // https://github.com/ggerganov/ggml/blob/29d87fc6676e7ed0cdfdec0804b06001d9c2bb44/include/ggml.h#L389
            Self::BF16 => 30,
        }
    }

    /// The block dtype
    pub fn cpu_zeros(&self, elem_count: usize) -> Box<dyn QuantizedType> {
        match self {
            Self::F32 => Box::new(vec![f32::zeros(); elem_count]),
            Self::F16 => Box::new(vec![f16::zeros(); elem_count]),
            Self::Q4_0 => Box::new(vec![BlockQ4_0::zeros(); elem_count / BlockQ4_0::BLCK_SIZE]),
            Self::Q4_1 => Box::new(vec![BlockQ4_1::zeros(); elem_count / BlockQ4_1::BLCK_SIZE]),
            Self::Q5_0 => Box::new(vec![BlockQ5_0::zeros(); elem_count / BlockQ5_0::BLCK_SIZE]),
            Self::Q5_1 => Box::new(vec![BlockQ5_1::zeros(); elem_count / BlockQ5_1::BLCK_SIZE]),
            Self::Q8_0 => Box::new(vec![BlockQ8_0::zeros(); elem_count / BlockQ8_0::BLCK_SIZE]),
            Self::Q8_1 => Box::new(vec![BlockQ8_1::zeros(); elem_count / BlockQ8_1::BLCK_SIZE]),
            Self::Q2K => Box::new(vec![BlockQ2K::zeros(); elem_count / BlockQ2K::BLCK_SIZE]),
            Self::Q3K => Box::new(vec![BlockQ3K::zeros(); elem_count / BlockQ3K::BLCK_SIZE]),
            Self::Q4K => Box::new(vec![BlockQ4K::zeros(); elem_count / BlockQ4K::BLCK_SIZE]),
            Self::Q5K => Box::new(vec![BlockQ5K::zeros(); elem_count / BlockQ5K::BLCK_SIZE]),
            Self::Q6K => Box::new(vec![BlockQ6K::zeros(); elem_count / BlockQ6K::BLCK_SIZE]),
            Self::Q8K => Box::new(vec![BlockQ8K::zeros(); elem_count / BlockQ8K::BLCK_SIZE]),
            Self::Iq2Xxs => Box::new(vec![BlockIq2Xxs::zeros(); elem_count / BlockIq2Xxs::BLCK_SIZE]),
            Self::BF16 => Box::new(vec![bf16::zeros(); elem_count]),
        }
    }

    pub fn from_data(&self, data: Cow<'_, [u8]>) -> Box<dyn QuantizedType> {
        let data: &[u8] = &data;
        match self {
            Self::F32 => Box::new(as_t_slice::<f32>(data).to_vec()),
            Self::F16 => Box::new(as_t_slice::<f16>(data).to_vec()),
            Self::Q4_0 => Box::new(as_t_slice::<BlockQ4_0>(data).to_vec()),
            Self::Q4_1 => Box::new(as_t_slice::<BlockQ4_1>(data).to_vec()),
            Self::Q5_0 => Box::new(as_t_slice::<BlockQ5_0>(data).to_vec()),
            Self::Q5_1 => Box::new(as_t_slice::<BlockQ5_1>(data).to_vec()),
            Self::Q8_0 => Box::new(as_t_slice::<BlockQ8_0>(data).to_vec()),
            Self::Q8_1 => Box::new(as_t_slice::<BlockQ8_1>(data).to_vec()),
            Self::Q2K => Box::new(as_t_slice::<BlockQ2K>(data).to_vec()),
            Self::Q3K => Box::new(as_t_slice::<BlockQ3K>(data).to_vec()),
            Self::Q4K => Box::new(as_t_slice::<BlockQ4K>(data).to_vec()),
            Self::Q5K => Box::new(as_t_slice::<BlockQ5K>(data).to_vec()),
            Self::Q6K => Box::new(as_t_slice::<BlockQ6K>(data).to_vec()),
            Self::Q8K => Box::new(as_t_slice::<BlockQ8K>(data).to_vec()),
            Self::Iq2Xxs => Box::new(as_t_slice::<BlockIq2Xxs>(data).to_vec()),
            Self::BF16 => Box::new(as_t_slice::<bf16>(data).to_vec()),
        }
    }

    /// The type size for blocks in bytes.
    pub fn type_size(&self) -> usize {
        use k_quants::*;
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => std::mem::size_of::<BlockQ4_0>(),
            Self::Q4_1 => std::mem::size_of::<BlockQ4_1>(),
            Self::Q5_0 => std::mem::size_of::<BlockQ5_0>(),
            Self::Q5_1 => std::mem::size_of::<BlockQ5_1>(),
            // https://github.com/ggerganov/llama.cpp/blob/468ea24fb4633a0d681f7ac84089566c1c6190cb/ggml.c#L932
            Self::Q8_0 => std::mem::size_of::<BlockQ8_0>(),
            Self::Q8_1 => std::mem::size_of::<BlockQ8_1>(),
            Self::Q2K => std::mem::size_of::<BlockQ2K>(),
            Self::Q3K => std::mem::size_of::<BlockQ3K>(),
            Self::Q4K => std::mem::size_of::<BlockQ4K>(),
            Self::Q5K => std::mem::size_of::<BlockQ5K>(),
            Self::Q6K => std::mem::size_of::<BlockQ6K>(),
            Self::Q8K => std::mem::size_of::<BlockQ8K>(),
            Self::Iq2Xxs => std::mem::size_of::<BlockIq2Xxs>(),
        }
    }

    /// The block size, i.e. the number of elements stored in each block.
    pub fn block_size(&self) -> usize {
        match self {
            Self::F32 => 1,
            Self::F16 | Self::BF16 => 1,
            Self::Q4_0 => k_quants::QK4_0,
            Self::Q4_1 => k_quants::QK4_1,
            Self::Q5_0 => k_quants::QK5_0,
            Self::Q5_1 => k_quants::QK5_1,
            Self::Q8_0 => k_quants::QK8_0,
            Self::Q8_1 => k_quants::QK8_1,
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K | Self::Q8K | Self::Iq2Xxs => k_quants::QK_K,
        }
    }
}

// A version of GgmlType without `vec_dot` so that it can be dyn boxed.
pub trait QuantizedType: Send + Sync {
    /// Optional selected-group contract. Ordinary owned/borrowed storage keeps
    /// its existing activation and accumulation semantics unless it opts in.
    fn supports_grouped_q8(&self) -> bool { false }
    /// Separate capability: decode-only adapters retain their original input contract.
    fn supports_grouped_q8_prefill(&self) -> bool { false }
    fn grouped_q8_matmul(&self, _groups: usize, _k: usize, _n: usize, _lhs: &[f32], _dst: &mut [f32]) -> Result<()> {
        crate::bail!("selected-group CPU Q8 is unsupported by this storage")
    }
    fn dtype(&self) -> GgmlDType;
    /// The GGUF type id of the stored block bytes.  A storage for a format
    /// candle has no [`GgmlDType`] variant for reports a placeholder from
    /// [`QuantizedType::dtype`] and its real id here, so code that hands the
    /// bytes to another decoder (a device upload) can tell the two apart.
    fn ggml_type(&self) -> u32 {
        self.dtype().to_u32()
    }
    fn matmul_t(&self, mkn: (usize, usize, usize), lhs: &[f32], dst: &mut [f32]) -> Result<()>;
    fn matmul_t_f16(&self, mkn: (usize, usize, usize), lhs: &[f16], dst: &mut [f16]) -> Result<()>;
    fn embedding(&self, ids: &[u32], rows: usize, hidden: usize) -> Result<CpuStorage>;
    fn dequantize(&self, elem_count: usize) -> Result<CpuStorage>;
    fn storage_size_in_bytes(&self) -> usize;
    fn as_ptr(&self) -> *const u8;
    fn block_size(&self) -> usize;
    #[allow(clippy::wrong_self_convention)]
    fn from_float(&mut self, xs: &[f32]);
    #[allow(clippy::wrong_self_convention)]
    fn from_float_imatrix(&mut self, xs: &[f32], imatrix_weights: &[f32], n_per_row: usize);
    fn size(&self) -> usize;
}

impl<T: k_quants::GgmlType + Send + Sync> QuantizedType for Vec<T> {
    fn matmul_t(&self, mkn: (usize, usize, usize), lhs: &[f32], dst: &mut [f32]) -> Result<()> {
        k_quants::matmul(mkn, lhs, self.as_slice(), dst)
    }
    fn matmul_t_f16(&self, mkn: (usize, usize, usize), lhs: &[f16], dst: &mut [f16]) -> Result<()> {
        k_quants::matmul_f16(mkn, lhs, self.as_slice(), dst)
    }

    fn embedding(&self, ids: &[u32], rows: usize, hidden: usize) -> Result<CpuStorage> {
        if !hidden.is_multiple_of(T::BLCK_SIZE) {
            crate::bail!(
                "quantized embedding hidden size {hidden} is not divisible by block size {}",
                T::BLCK_SIZE
            )
        }
        let row_blocks = hidden / T::BLCK_SIZE;
        if self.len() != rows * row_blocks {
            crate::bail!(
                "quantized tensor has {} blocks, expected {}",
                self.len(),
                rows * row_blocks
            )
        }
        let mut out = vec![0f32; ids.len() * hidden];
        for (out_row, &row_id) in ids.iter().enumerate() {
            let row = row_id as usize;
            if row >= rows {
                crate::bail!("embedding id {row} is out of range for {rows} rows")
            }
            let src = &self[row * row_blocks..(row + 1) * row_blocks];
            let dst = &mut out[out_row * hidden..(out_row + 1) * hidden];
            T::to_float(src, dst);
        }
        Ok(CpuStorage::F32(out))
    }

    fn size(&self) -> usize {
        self.len() * core::mem::size_of::<T>()
    }

    fn from_float(&mut self, xs: &[f32]) {
        T::from_float(xs, self)
    }

    fn from_float_imatrix(&mut self, xs: &[f32], imatrix_weights: &[f32], n_per_row: usize) {
        T::from_float_imatrix(xs, self, imatrix_weights, n_per_row)
    }

    fn dtype(&self) -> GgmlDType {
        T::DTYPE
    }

    fn block_size(&self) -> usize {
        T::BLCK_SIZE
    }

    fn dequantize(&self, elem_count: usize) -> Result<CpuStorage> {
        let mut ys = vec![0.0f32; elem_count];
        T::to_float(self.as_slice(), &mut ys);
        Ok(CpuStorage::F32(ys))
    }

    fn storage_size_in_bytes(&self) -> usize {
        self.len() * std::mem::size_of::<T>()
    }

    fn as_ptr(&self) -> *const u8 {
        self.as_ptr() as *const u8
    }
}

impl std::fmt::Debug for QTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "QTensor[{:?}; {:?}]", self.shape, self.dtype())
    }
}

fn check_shape(shape: &Shape, block_size: usize) -> Result<()> {
    let dims = shape.dims();
    if dims.is_empty() {
        crate::bail!("scalar tensor cannot be quantized {shape:?}")
    }
    if !dims[dims.len() - 1].is_multiple_of(block_size) {
        crate::bail!(
            "quantized tensor must have their last dim divisible by block size {shape:?} {}",
            block_size
        )
    }
    Ok(())
}

impl QTensor {
    pub fn new<S: Into<Shape>>(storage: QStorage, shape: S) -> Result<Self> {
        let shape = shape.into();
        check_shape(&shape, storage.block_size())?;
        Ok(Self {
            storage,
            shape,
            repacked_qs: OnceLock::new(),
        })
    }

    pub fn quantize(src: &Tensor, dtype: GgmlDType) -> Result<Self> {
        if dtype == GgmlDType::Iq2Xxs {
            crate::bail!(
                "IQ2_XXS cannot be quantized from float: it needs an importance matrix (use llama.cpp's quantizer)"
            )
        }
        let shape = src.shape();
        let block_size = dtype.block_size();
        check_shape(shape, block_size)?;
        let src = src.to_dtype(crate::DType::F32)?.flatten_all()?;
        let elem_count = shape.elem_count();
        if !elem_count.is_multiple_of(block_size) {
            crate::bail!(
                "tensor size ({shape:?}) is not divisible by block size {}",
                block_size
            )
        }
        let mut storage = src.device().qzeros(elem_count, dtype)?;
        storage.quantize(&src.storage())?;
        Ok(Self {
            storage,
            shape: shape.clone(),
            repacked_qs: OnceLock::new(),
        })
    }

    pub fn quantize_imatrix(
        src: &Tensor,
        imatrix_weights: &[f32],
        dtype: GgmlDType,
    ) -> Result<Self> {
        // (n_per_row/QK_K-1)*QK_K+(QK_K/32-1)*32+32=n_per_row
        // Size of imatrix == last dim of tensor
        let n_per_row = src.dim(D::Minus1)?;
        if imatrix_weights.len() != n_per_row {
            crate::bail!(
                "imatrix weights must have the same length {} as the last dim of src {}",
                imatrix_weights.len(),
                src.dim(D::Minus1)?
            );
        }

        let shape = src.shape();
        let block_size = dtype.block_size();
        check_shape(shape, block_size)?;
        let src = src.to_dtype(crate::DType::F32)?.flatten_all()?;
        let elem_count = shape.elem_count();
        if !elem_count.is_multiple_of(block_size) {
            crate::bail!(
                "tensor size ({shape:?}) is not divisible by block size {}",
                block_size
            );
        }
        let mut storage = src.device().qzeros(elem_count, dtype)?;
        storage.quantize_imatrix(&src.storage(), imatrix_weights, n_per_row)?;
        Ok(Self {
            storage,
            shape: shape.clone(),
            repacked_qs: OnceLock::new(),
        })
    }

    /// Quantize `src` (currently on the CPU) to a QTensor on `dev`
    pub fn quantize_imatrix_onto(
        src: &Tensor,
        imatrix_weights: &[f32],
        dtype: GgmlDType,
        dev: &Device,
    ) -> Result<Self> {
        if !src.device().is_cpu() {
            crate::bail!(
                "`quantize_onto` expects a `src` to be on the cpu, got {:?}.",
                src.device()
            )
        }
        // (n_per_row/QK_K-1)*QK_K+(QK_K/32-1)*32+32=n_per_row
        // Size of imatrix == last dim of tensor
        let n_per_row = src.dim(D::Minus1)?;
        if imatrix_weights.len() != n_per_row {
            crate::bail!(
                "imatrix weights must have the same length {} as the last dim of src {}",
                imatrix_weights.len(),
                src.dim(D::Minus1)?
            );
        }
        let shape = src.shape();
        let block_size = dtype.block_size();
        check_shape(shape, block_size)?;
        let src = src.to_dtype(crate::DType::F32)?.flatten_all()?;
        let elem_count = shape.elem_count();
        if !elem_count.is_multiple_of(block_size) {
            crate::bail!(
                "tensor size ({shape:?}) is not divisible by block size {}",
                block_size
            )
        }
        // storage is on the `dev`, src is on `cpu`
        let mut storage = dev.qzeros(elem_count, dtype)?;
        storage.quantize_imatrix_onto(&src.storage(), imatrix_weights, n_per_row)?;
        Ok(Self {
            storage,
            shape: shape.clone(),
            repacked_qs: OnceLock::new(),
        })
    }

    /// Quantize `src` (currently on the CPU) to a QTensor on `dev`
    pub fn quantize_onto(src: &Tensor, dtype: GgmlDType, dev: &Device) -> Result<Self> {
        if !src.device().is_cpu() {
            crate::bail!(
                "`quantize_onto` expects a `src` to be on the cpu, got {:?}.",
                src.device()
            )
        }
        let shape = src.shape();
        let block_size = dtype.block_size();
        check_shape(shape, block_size)?;
        let src = src.to_dtype(crate::DType::F32)?.flatten_all()?;
        let elem_count = shape.elem_count();
        if !elem_count.is_multiple_of(block_size) {
            crate::bail!(
                "tensor size ({shape:?}) is not divisible by block size {}",
                block_size
            )
        }
        // storage is on the `dev`, src is on `cpu`
        let mut storage = dev.qzeros(elem_count, dtype)?;
        storage.quantize_onto(&src.storage())?;
        Ok(Self {
            storage,
            shape: shape.clone(),
            repacked_qs: OnceLock::new(),
        })
    }

    /// The block storage (backend kernels outside this module, e.g. the
    /// SYCL decode megakernel, address the weights directly).
    pub fn storage(&self) -> &QStorage {
        &self.storage
    }

    pub fn dtype(&self) -> GgmlDType {
        self.storage.dtype()
    }

    /// The GGUF type id of this tensor's block bytes (see
    /// [`QuantizedType::ggml_type`]).  It differs from `dtype()` only for a
    /// CPU storage whose format candle cannot name; such bytes must not be
    /// handed to a decoder that trusts `dtype()`.
    pub fn ggml_type(&self) -> u32 {
        self.storage.ggml_type()
    }

    pub fn device(&self) -> Device {
        self.storage.device()
    }

    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn dequantize(&self, device: &Device) -> Result<Tensor> {
        let storage = self.storage.dequantize(self.shape.elem_count())?;
        let none = crate::op::BackpropOp::none();
        crate::tensor::from_storage(storage, self.shape.clone(), none, false).to_device(device)
    }

    pub fn dequantize_f16(&self, device: &Device) -> Result<Tensor> {
        // In the CUDA case, we have a specialized kernel as this can be useful for volta
        // architectures. https://github.com/huggingface/candle/issues/2136
        match &self.storage {
            QStorage::Cuda(s) => {
                let s = s.dequantize_f16(self.shape.elem_count())?;
                let none = crate::op::BackpropOp::none();
                crate::tensor::from_storage(Storage::Cuda(s), self.shape.clone(), none, false)
                    .to_device(device)
            }
            _ => {
                let s = self.dequantize(device)?.to_dtype(crate::DType::F16)?;
                Ok(s)
            }
        }
    }

    pub fn embedding(&self, ids: &Tensor) -> Result<Tensor> {
        let (rows, hidden) = self.shape.dims2()?;
        // The storage's own block size, as `QTensor::new` checks: CPU storage
        // for a block format outside `GgmlDType` reports a placeholder dtype.
        let block_size = self.storage.block_size();
        if !hidden.is_multiple_of(block_size) {
            crate::bail!(
                "quantized embedding hidden size {hidden} is not divisible by block size {block_size}"
            )
        }
        let mut out_shape = ids.dims().to_vec();
        out_shape.push(hidden);
        let device = self.device();
        let ids = ids
            .to_device(&device)?
            .to_dtype(DType::U32)?
            .flatten_all()?
            .contiguous()?;
        let storage = match &self.storage {
            QStorage::Cpu(storage) => {
                let ids = ids.to_vec1::<u32>()?;
                Storage::Cpu(storage.embedding(&ids, rows, hidden)?)
            }
            QStorage::Metal(storage) => match &*ids.storage() {
                Storage::Metal(ids_storage) => {
                    Storage::Metal(storage.embedding(rows, hidden, ids_storage, ids.layout())?)
                }
                _ => unreachable!("ids were moved to the QTensor device"),
            },
            QStorage::Cuda(storage) => match &*ids.storage() {
                Storage::Cuda(ids_storage) => {
                    Storage::Cuda(storage.embedding(rows, hidden, ids_storage, ids.layout())?)
                }
                _ => unreachable!("ids were moved to the QTensor device"),
            },
            QStorage::OpenCl(storage) => {
                use crate::backend::BackendDevice;
                let native = if opencl_native() {
                    match &*ids.storage() {
                        Storage::OpenCl(ids_storage) => {
                            match storage.embedding(rows, hidden, ids_storage, ids.layout()) {
                                Ok(out) => Some(out),
                                Err(e) => {
                                    opencl_note_fallback("qembedding", Some(&e));
                                    None
                                }
                            }
                        }
                        _ => unreachable!("ids were moved to the QTensor device"),
                    }
                } else {
                    opencl_note_fallback("qembedding", None);
                    None
                };
                match native {
                    Some(out) => Storage::OpenCl(out),
                    None => {
                        let out = self.cpu_embedding(&ids, rows, hidden)?;
                        Storage::OpenCl(storage.device().storage_from_cpu_storage(&out)?)
                    }
                }
            }
            QStorage::Sycl(storage) => {
                use crate::backend::BackendDevice;
                let native = if sycl_native() {
                    match &*ids.storage() {
                        Storage::Sycl(ids_storage) => {
                            match storage.embedding(rows, hidden, ids_storage, ids.layout()) {
                                Ok(out) => Some(out),
                                Err(e) => {
                                    sycl_note_fallback("qembedding", Some(&e));
                                    None
                                }
                            }
                        }
                        _ => unreachable!("ids were moved to the QTensor device"),
                    }
                } else {
                    sycl_note_fallback("qembedding", None);
                    None
                };
                match native {
                    Some(out) => Storage::Sycl(out),
                    None => {
                        let out = self.cpu_embedding(&ids, rows, hidden)?;
                        Storage::Sycl(storage.device().storage_from_cpu_storage(&out)?)
                    }
                }
            }
            QStorage::Vulkan(storage) => {
                use crate::backend::BackendDevice;
                let native = if vulkan_native() {
                    match &*ids.storage() {
                        Storage::Vulkan(ids_storage) => {
                            match storage.embedding(rows, hidden, ids_storage, ids.layout()) {
                                Ok(out) => Some(out),
                                Err(e) => {
                                    vulkan_note_fallback("qembedding", Some(&e));
                                    None
                                }
                            }
                        }
                        _ => unreachable!("ids were moved to the QTensor device"),
                    }
                } else {
                    vulkan_note_fallback("qembedding", None);
                    None
                };
                match native {
                    Some(out) => Storage::Vulkan(out),
                    None => {
                        let out = self.cpu_embedding(&ids, rows, hidden)?;
                        Storage::Vulkan(storage.device().storage_from_cpu_storage(&out)?)
                    }
                }
            }
        };
        let none = crate::op::BackpropOp::none();
        Ok(crate::tensor::from_storage(storage, out_shape, none, false))
    }

    pub fn storage_size_in_bytes(&self) -> usize {
        self.storage.size_in_bytes()
    }

    pub fn data(&self) -> Result<Cow<'_, [u8]>> {
        self.storage.data()
    }

    /// A CPU copy of this tensor (its block bytes read back from the
    /// device): the reference path the OpenCL / Vulkan hooks take when
    /// native kernels are off or the device rejects a launch.
    fn cpu_copy(&self) -> Result<QTensor> {
        let storage = QStorage::from_data(self.data()?, &Device::Cpu, self.dtype())?;
        QTensor::new(storage, self.shape.clone())
    }

    /// The embedding gather on a CPU copy of the table.
    fn cpu_embedding(&self, ids: &Tensor, rows: usize, hidden: usize) -> Result<CpuStorage> {
        let ids = ids.to_vec1::<u32>()?;
        let cpu = self.cpu_copy()?;
        match &cpu.storage {
            QStorage::Cpu(storage) => storage.embedding(&ids, rows, hidden),
            _ => unreachable!("cpu_copy builds a CPU storage"),
        }
    }

    pub fn indexed_moe_forward(&self, x: &Tensor, ids: &Tensor) -> Result<Tensor> {
        match &self.storage {
            QStorage::Cuda(s) => match (&*x.storage(), &*ids.storage()) {
                (Storage::Cuda(x_storage), Storage::Cuda(ids_storage)) => {
                    let (storage, out_shape) = s.indexed_moe_forward(
                        self.shape(),
                        x_storage,
                        x.layout(),
                        ids_storage,
                        ids.layout(),
                    )?;
                    Ok(crate::tensor::from_storage(
                        Storage::Cuda(storage),
                        out_shape,
                        crate::op::BackpropOp::none(),
                        false,
                    ))
                }
                _ => {
                    panic!("Non-cuda indexed_moe_forward is not implemented!");
                }
            },
            QStorage::Metal(s) => match (&*x.storage(), &*ids.storage()) {
                (Storage::Metal(x_storage), Storage::Metal(ids_storage)) => {
                    let (storage, out_shape) = s.indexed_moe_forward(
                        self.shape(),
                        x_storage,
                        x.layout(),
                        ids_storage,
                        ids.layout(),
                    )?;
                    Ok(crate::tensor::from_storage(
                        Storage::Metal(storage),
                        out_shape,
                        crate::op::BackpropOp::none(),
                        false,
                    ))
                }
                _ => {
                    crate::bail!("Non-metal inputs for Metal indexed_moe_forward");
                }
            },
            _ => {
                panic!("indexed_moe_forward is not implemented in this platform!");
            }
        }
    }

    pub fn device_ptr(&self) -> Result<*const u8> {
        match &self.storage {
            QStorage::Cuda(storage) => storage.device_ptr(),
            QStorage::OpenCl(_) | QStorage::Sycl(_) | QStorage::Metal(_) | QStorage::Cpu(_) | QStorage::Vulkan(_) => {
                crate::bail!("not implemented");
            }
        }
    }

    #[cfg(feature = "cuda")]
    pub fn device_ptr_with_guard<'a>(
        &'a self,
        stream: &'a crate::cuda_backend::cudarc::driver::CudaStream,
    ) -> Result<(
        *const u8,
        crate::cuda_backend::cudarc::driver::SyncOnDrop<'a>,
    )> {
        self.storage.device_ptr_with_guard(stream)
    }
}

#[derive(Clone, Debug)]
pub enum QMatMul {
    QTensor(std::sync::Arc<QTensor>),
    Tensor(Tensor),
    TensorF16(Tensor),
}

thread_local! {
    static DEQUANTIZE_ALL: bool = {
        match std::env::var("CANDLE_DEQUANTIZE_ALL") {
            Ok(s) => {
                !s.is_empty() && s != "0"
            },
            Err(_) => false,
        }
    }
}

thread_local! {
    static DEQUANTIZE_ALL_F16: bool = {
        match std::env::var("CANDLE_DEQUANTIZE_ALL_F16") {
            Ok(s) => {
                !s.is_empty() && s != "0"
            },
            Err(_) => false,
        }
    }
}

impl QMatMul {
    pub fn from_arc(qtensor: std::sync::Arc<QTensor>) -> Result<Self> {
        let dequantize = match qtensor.dtype() {
            GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16 => true,
            _ => DEQUANTIZE_ALL.with(|b| *b),
        };
        let t = if dequantize {
            let tensor = qtensor.dequantize(&qtensor.device())?;
            Self::Tensor(tensor)
        } else if DEQUANTIZE_ALL_F16.with(|b| *b) {
            let tensor = qtensor.dequantize_f16(&qtensor.device())?;
            Self::TensorF16(tensor)
        } else {
            Self::QTensor(qtensor)
        };
        Ok(t)
    }

    pub fn from_qtensor(qtensor: QTensor) -> Result<Self> {
        Self::from_arc(std::sync::Arc::new(qtensor))
    }

    pub fn dequantize_f16(&self) -> Result<Tensor> {
        match self {
            Self::QTensor(t) => t.dequantize_f16(&t.device()),
            Self::Tensor(t) => t.to_dtype(DType::F16),
            Self::TensorF16(t) => Ok(t.clone()),
        }
    }

    /// Try a native selected-group projection. None preserves the caller's
    /// ordinary matmul/gather path on other backends, dtypes and batch sizes.
    /// Inputs are [groups,k] for decode or [rows,groups,k] for qualified
    /// precise CPU/Vulkan prefill; both produce [rows,n] selected outputs.
    pub fn try_grouped_q8(&self, xs: &Tensor, groups: usize) -> Result<Option<Tensor>> {
        if let Self::QTensor(t) = self {
            if let QStorage::Cpu(w) = &t.storage {
                let (n,k) = t.shape.dims2()?;
                if groups>0 && n>0 && k>0 && n%groups==0 && w.supports_grouped_q8()
                    && t.dtype()==GgmlDType::Q8_0 && xs.dtype()==DType::F32
                    && xs.is_contiguous() && (xs.dims()==[groups,k] || matches!(xs.dims(),[rows,g,width] if *rows>0 && (*g,*width)==(groups,k) && w.supports_grouped_q8_prefill()))
                    && xs.device().same_device(&t.device()) {
                    return xs.apply_op1_no_bwd(&GroupedQ8{tensor:t,groups}).map(Some);
                }
            }
        }
        #[cfg(feature = "vulkan")]
        if let Self::QTensor(t) = self {
            if let QStorage::Vulkan(w) = &t.storage {
                let (n, k) = t.shape.dims2()?;
                if vulkan_native() && xs.dtype() == DType::F32 && xs.is_contiguous()
                    && (xs.dims() == [groups, k] || matches!(xs.dims(), [rows,g,width]
                        if (*g,*width)==(groups,k) && crate::vulkan_backend::kernels::precise_prefill_optimized(w.device(),*rows)))
                    && xs.device().same_device(&t.device()) && w.grouped_q8_eligible(groups, n, k) {
                    return xs.apply_op1_no_bwd(&GroupedQ8 { tensor: t, groups }).map(Some);
                }
            }
        }
        let _ = (xs, groups);
        Ok(None)
    }

    /// `xs @ W_g^T` for every weight `ws[g]` in as few launches as the
    /// backend allows, on backends with a grouped matvec (SYCL): `xs` is one
    /// `[m, k]` input shared by every weight, or (`shared` false) `G` inputs
    /// stacked `[G * m, k]`.  The result is `[G * m, n]`, group by group, and
    /// each group's rows are bitwise what `ws[g].forward` returns for its rows.
    /// `Ok(None)` when the weights or the input do not fit (another backend,
    /// mixed dtypes or shapes, too many rows, an older kernel library), so the
    /// caller runs the weights one by one.
    pub fn grouped_matvec(ws: &[&QMatMul], xs: &Tensor, shared: bool) -> Result<Option<Tensor>> {
        #[cfg(feature = "sycl")]
        {
            let mut qs = Vec::with_capacity(ws.len());
            for w in ws {
                match w {
                    Self::QTensor(t) => match &t.storage {
                        QStorage::Sycl(s) => qs.push((s, &t.shape)),
                        _ => return Ok(None),
                    },
                    _ => return Ok(None),
                }
            }
            if qs.is_empty() || !sycl_native() || !matches!(xs.device(), crate::Device::Sycl(_)) {
                return Ok(None);
            }
            let (storage, layout) = xs.storage_and_layout();
            let crate::Storage::Sycl(x) = &*storage else { return Ok(None) };
            return match crate::QSyclStorage::fwd_grouped(&qs, x, layout, shared) {
                Ok(Some((out, shape))) => {
                    let none = crate::op::BackpropOp::none();
                    Ok(Some(crate::tensor::from_storage(crate::Storage::Sycl(out), shape, none, false)))
                }
                Ok(None) => Ok(None),
                // An older kernel library without the grouped kernels, or a
                // launch it refused: the caller's one-by-one path still works.
                Err(e) => {
                    sycl_note_fallback("qmatmul_grouped", Some(&e));
                    Ok(None)
                }
            };
        }
        #[cfg(not(feature = "sycl"))]
        {
            let _ = (ws, xs, shared);
            Ok(None)
        }
    }

    pub fn forward_via_f16(&self, xs: &Tensor) -> Result<Tensor> {
        let w = self.dequantize_f16()?;
        let in_dtype = xs.dtype();
        let w = match *xs.dims() {
            [b1, b2, _, _] => w.broadcast_left((b1, b2))?.t()?,
            [bsize, _, _] => w.broadcast_left(bsize)?.t()?,
            _ => w.t()?,
        };
        xs.to_dtype(DType::F16)?.matmul(&w)?.to_dtype(in_dtype)
    }

    pub fn indexed_moe_forward(&self, x: &Tensor, ids: &Tensor) -> Result<Tensor> {
        match self {
            Self::QTensor(t) => t.indexed_moe_forward(x, ids),
            _ => {
                panic!("Not implemented!")
            }
        }
    }

    pub fn embedding(&self, ids: &Tensor) -> Result<Tensor> {
        match self {
            Self::QTensor(t) => t.embedding(ids),
            Self::Tensor(w) | Self::TensorF16(w) => {
                let mut final_dims = ids.dims().to_vec();
                final_dims.push(w.dim(D::Minus1)?);
                let ids = ids.to_device(w.device())?.flatten_all()?;
                w.index_select(&ids, 0)?.reshape(final_dims)
            }
        }
    }
}

struct GroupedQ8<'a> {
    tensor: &'a QTensor,
    groups: usize,
}

impl crate::CustomOp1 for GroupedQ8<'_> {
    fn name(&self) -> &'static str { "grouped_q8" }
    fn cpu_fwd(&self, s: &crate::CpuStorage, l: &crate::Layout) -> Result<(crate::CpuStorage, Shape)> {
        let QStorage::Cpu(w)=&self.tensor.storage else{crate::bail!("grouped_q8 requires CPU weights")};
        let(n,k)=self.tensor.shape.dims2()?;
        let Some((lo,hi))=l.contiguous_offsets() else{crate::bail!("grouped_q8 requires contiguous activations")};
        let rows=match l.dims() {
            [g,width] if (*g,*width)==(self.groups,k)=>1,
            [rows,g,width] if *rows>0 && (*g,*width)==(self.groups,k) && w.supports_grouped_q8_prefill()=>*rows,
            _=>crate::bail!("invalid grouped_q8 geometry"),
        };
        if self.groups==0 || n%self.groups!=0 || !w.supports_grouped_q8(){crate::bail!("invalid grouped_q8 geometry")}
        let mut out=vec![0f32;rows*n];
        w.grouped_q8_matmul(self.groups,k,n,&s.as_slice::<f32>()?[lo..hi],&mut out)?;
        Ok((crate::CpuStorage::F32(out),Shape::from((rows,n))))
    }
    #[cfg(feature = "vulkan")]
    fn vulkan_fwd(&self, storage: &crate::VulkanStorage, layout: &crate::Layout)
        -> Result<(crate::VulkanStorage, Shape)> {
        let QStorage::Vulkan(w) = &self.tensor.storage else {
            crate::bail!("grouped_q8 requires Vulkan weights")
        };
        w.grouped_q8_fwd(&self.tensor.shape, storage, layout, self.groups)
    }
}

impl crate::CustomOp1 for QTensor {
    fn name(&self) -> &'static str {
        "qmatmul"
    }

    fn cpu_fwd(
        &self,
        storage: &crate::CpuStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::CpuStorage, Shape)> {
        if !layout.is_contiguous() {
            crate::bail!("input tensor is not contiguous {layout:?}")
        }
        let src_shape = layout.shape();
        // self is transposed so n is first then k.
        let (n, k) = self.shape.dims2()?;
        if src_shape.rank() < 2 {
            crate::bail!("input tensor has only one dimension {layout:?}")
        }
        let mut dst_shape = src_shape.dims().to_vec();
        let last_k = dst_shape.pop().unwrap();
        if last_k != k {
            crate::bail!("input tensor {layout:?} incompatible with {:?}", self.shape)
        }
        dst_shape.push(n);
        let dst_shape = Shape::from(dst_shape);
        #[allow(clippy::infallible_destructuring_match)]
        let self_storage = match &self.storage {
            QStorage::Cpu(storage) => storage,
            QStorage::OpenCl(_) | QStorage::Sycl(_) | QStorage::Metal(_) | QStorage::Cuda(_) | QStorage::Vulkan(_) => {
                crate::bail!("Invalid storage")
            }
        };
        match storage.dtype() {
            DType::F32 => {
                let slice = storage.as_slice::<f32>()?;
                let slice =
                    &slice[layout.start_offset()..layout.start_offset() + src_shape.elem_count()];
                let dq = dst_shape.elem_count();

                // Reuse a warm thread-local output buffer across calls.  The
                // matmul writes straight into an already-resident buffer, so
                // the per-call memset-zero of a fresh vec![0f32; dq] (OS
                // kernel_init_pages) is avoided on the reused region.  The
                // returned storage is a fresh owned Vec cloned out (that
                // clone still allocates new pages), so the win is the
                // reduced re-zero/re-fault churn on the hot reused buffer
                // (measured ~-10% minor faults on CPU decode, not a full
                // no-alloc path).  Bounded below so large calls don't retain
                // peak capacity.
                thread_local! {
                    static F32_SCRATCH: std::cell::RefCell<Vec<f32>> =
                        const { std::cell::RefCell::new(Vec::new()) };
                }
                const MAX_SCRATCH_FLOATS: usize = 1 << 21; // 8 MiB / thread
                let dst_storage: crate::CpuStorage = if dq > MAX_SCRATCH_FLOATS {
                    let mut own = vec![0f32; dq];
                    self_storage.matmul_t((dq / n, k, n), slice, &mut own)?;
                    Ok(crate::CpuStorage::F32(own))
                } else {
                    F32_SCRATCH.with(|cell| {
                    let mut sc = cell.borrow_mut();
                    if sc.len() < dq {
                        sc.resize(dq, 0f32);
                    }
                    let out = &mut sc[..dq];

                    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
                    if self_storage.dtype() == GgmlDType::Q4K && n.is_multiple_of(8) {
                        use zerocopy::{FromBytes, IntoBytes};
                        let total_blocks = self_storage.storage_size_in_bytes()
                            / std::mem::size_of::<BlockQ4K>();
                        let repacked = self.repacked_qs.get_or_init(|| {
                            let blocks = unsafe {
                                std::slice::from_raw_parts(
                                    self_storage.as_ptr() as *const BlockQ4K,
                                    total_blocks,
                                )
                            };
                            let packed = k_quants::pack_to_q4kx8(blocks, n);
                            Some(packed.as_bytes().to_vec())
                        });
                        if let Some(repacked_bytes) = repacked {
                            let block_x8: &[BlockQ4Kx8] =
                                <[BlockQ4Kx8]>::ref_from_bytes(repacked_bytes).map_err(|_| {
                                    crate::Error::Msg(
                                        "repacked_qs alignment invariant violated".to_string(),
                                    )
                                })?;
                            k_quants::matmul_q4k_x8((dq / n, k, n), slice, block_x8, out)?;
                            return Ok(crate::CpuStorage::F32(out.to_vec()));
                        }
                    }

                    self_storage.matmul_t((dq / n, k, n), slice, out)?;
                    Ok::<_, crate::Error>(crate::CpuStorage::F32(out.to_vec()))
                    })
                }?;
                Ok((dst_storage, dst_shape))
            }
            DType::F16 => {
                let slice = storage.as_slice::<f16>()?;
                let slice =
                    &slice[layout.start_offset()..layout.start_offset() + src_shape.elem_count()];
                let mut dst_storage = vec![f16::ZERO; dst_shape.elem_count()];
                self_storage.matmul_t_f16(
                    (dst_shape.elem_count() / n, k, n),
                    slice,
                    &mut dst_storage,
                )?;
                Ok((crate::CpuStorage::F16(dst_storage), dst_shape))
            }
            _ => crate::bail!("Expected f32/f16"),
        }
    }

    fn metal_fwd(
        &self,
        storage: &crate::MetalStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::MetalStorage, Shape)> {
        let self_storage = match &self.storage {
            QStorage::Metal(metal) => metal,
            _ => unreachable!("Cannot call metal matmul on non metal QTensor"),
        };
        self_storage.fwd(&self.shape, storage, layout)
    }

    fn cuda_fwd(
        &self,
        storage: &crate::CudaStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::CudaStorage, Shape)> {
        let self_storage = match &self.storage {
            QStorage::Cuda(cuda) => cuda,
            _ => unreachable!("Cannot call cuda matmul on non cuda QTensor"),
        };
        self_storage.fwd(&self.shape, storage, layout)
    }

    /// Native quantized matmul when the kernels are on and the launch is
    /// accepted; otherwise the CPU reference path (block bytes and the
    /// activation come back to the host, the result goes up), the same
    /// contract as every other operator of the backend.
    fn opencl_fwd(
        &self,
        storage: &crate::OpenClStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::OpenClStorage, Shape)> {
        use crate::backend::BackendDevice;
        let self_storage = match &self.storage {
            QStorage::OpenCl(ocl) => ocl,
            _ => unreachable!("Cannot call opencl matmul on non opencl QTensor"),
        };
        if opencl_native() {
            match self_storage.fwd(&self.shape, storage, layout) {
                Ok(out) => return Ok(out),
                Err(e) => opencl_note_fallback("qmatmul", Some(&e)),
            }
        } else {
            opencl_note_fallback("qmatmul", None);
        }
        let cpu_q = self.cpu_copy()?;
        let cpu_in = storage.to_cpu_storage()?;
        let (out, shape) = crate::CustomOp1::cpu_fwd(&cpu_q, &cpu_in, layout)?;
        Ok((self_storage.device().storage_from_cpu_storage(&out)?, shape))
    }

    /// Native quantized matmul when the kernels are on and the launch is
    /// accepted; otherwise the CPU reference path (block bytes and the
    /// activation come back to the host, the result goes up), the same
    /// contract as every other operator of the backend.
    fn sycl_fwd(
        &self,
        storage: &crate::SyclStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::SyclStorage, Shape)> {
        use crate::backend::BackendDevice;
        let self_storage = match &self.storage {
            QStorage::Sycl(ocl) => ocl,
            _ => unreachable!("Cannot call sycl matmul on non sycl QTensor"),
        };
        if sycl_native() {
            match self_storage.fwd(&self.shape, storage, layout) {
                Ok(out) => return Ok(out),
                Err(e) => sycl_note_fallback("qmatmul", Some(&e)),
            }
        } else {
            sycl_note_fallback("qmatmul", None);
        }
        let cpu_q = self.cpu_copy()?;
        let cpu_in = storage.to_cpu_storage()?;
        let (out, shape) = crate::CustomOp1::cpu_fwd(&cpu_q, &cpu_in, layout)?;
        Ok((self_storage.device().storage_from_cpu_storage(&out)?, shape))
    }

    /// See [`Self::opencl_fwd`].
    fn vulkan_fwd(
        &self,
        storage: &crate::VulkanStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::VulkanStorage, Shape)> {
        use crate::backend::BackendDevice;
        let self_storage = match &self.storage {
            QStorage::Vulkan(vk) => vk,
            _ => unreachable!("Cannot call vulkan matmul on non vulkan QTensor"),
        };
        if vulkan_native() {
            match self_storage.fwd(&self.shape, storage, layout) {
                Ok(out) => return Ok(out),
                Err(e) => vulkan_note_fallback("qmatmul", Some(&e)),
            }
        } else {
            vulkan_note_fallback("qmatmul", None);
        }
        let cpu_q = self.cpu_copy()?;
        let cpu_in = storage.to_cpu_storage()?;
        let (out, shape) = crate::CustomOp1::cpu_fwd(&cpu_q, &cpu_in, layout)?;
        Ok((self_storage.device().storage_from_cpu_storage(&out)?, shape))
    }
}

impl crate::Module for QMatMul {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::QTensor(t) => xs.apply_op1_no_bwd(t.as_ref()),
            Self::Tensor(w) => {
                let w = match *xs.dims() {
                    [b1, b2, _, _] => w.broadcast_left((b1, b2))?.t()?,
                    [bsize, _, _] => w.broadcast_left(bsize)?.t()?,
                    _ => w.t()?,
                };
                xs.matmul(&w)
            }
            Self::TensorF16(w) => {
                let in_dtype = xs.dtype();
                let w = match *xs.dims() {
                    [b1, b2, _, _] => w.broadcast_left((b1, b2))?.t()?,
                    [bsize, _, _] => w.broadcast_left(bsize)?.t()?,
                    _ => w.t()?,
                };
                xs.to_dtype(DType::F16)?.matmul(&w)?.to_dtype(in_dtype)
            }
        }
    }
}
