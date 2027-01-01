//! Vulkan backend for candle-core.
//!
//! Enabled with the `vulkan` feature.  Uses `ash` with its `loaded` feature,
//! so `libvulkan.so` is pulled in at runtime rather than hard-linked, and
//! `naga` to compile the embedded GLSL kernels to SPIR-V, so no external
//! `glslc` is needed to build or run.
//!
//! Every tensor lives in a device buffer sub-allocated from large memory
//! blocks (drivers cap the number of `VkDeviceMemory` allocations, often at
//! 4096) of a host-visible, host-coherent memory type — device-local when
//! the hardware offers a unified type, as an iGPU does — so uploads and
//! read-backs are plain `memcpy`s through the mapped pointer.  Every
//! operator runs as a compute kernel ([`kernels`], [`glsl`]); kernels are
//! recorded into one command buffer per device and submitted lazily (see
//! [`kernels::Exec`]).  Block-quantized weights stay in their GGUF format on
//! the device ([`QVulkanStorage`]) and are dequantized inside the matmul.
#![allow(clippy::missing_safety_doc)]

pub mod argmax;
pub mod cache;
pub mod coop_mat;
pub mod fusions;
pub mod glsl;
pub mod kernels;
pub mod sdpa;
pub mod wgsl;
pub use argmax::VulkanArgmaxScratch;
pub use fusions::QK_FUSE_MAX_HEAD_DIM;
pub use kernels::{barrier_count, fallback_count, native_enabled, native_exec_count, strict_barriers};
pub use sdpa::{sdpa_enabled, VulkanSplitScratch};

/// Enabled only after the end-to-end B50 model qualification is complete.
pub const VALIDATED_B50_PRECISE_MATH: bool = true;

use crate::backend::{BackendDevice, BackendStorage};
use crate::op::{BinaryOpT, CmpOp, ReduceOp, UnaryOpT};
use crate::quantized::GgmlDType;
use crate::{CpuStorage, DType, Error, Layout, Result, Shape};
use ash::vk;
use kernels::{Buf, Idx, MatStrides};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};

/// The `DeviceLocation::Vulkan` variant carries a `gpu_id`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeviceId(usize);

/// Vulkan 1.4 API version constant (not yet named in `ash 0.38`).
const VK_API_VERSION_1_4: u32 = vk::make_api_version(0, 1, 4, 0);

/// Selected cooperative-matrix tile shape (`SUBGROUP` scope, `F16 × F16 → F32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoopMatConfig {
    pub m_tile: u32,
    pub n_tile: u32,
    pub k_tile: u32,
}

/// Device limits and negotiated capabilities the kernels are shaped by.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Work-group size of the 1-D kernels (a power of two ≤ 256).
    pub wg: usize,
    /// Side of the square GEMM work-group (16 → 64×64 tiles, 8 → 32×32).
    pub gemm_tx: usize,
    /// `maxStorageBufferRange`: the largest buffer a kernel may bind.
    pub max_storage_range: u64,
    /// Minimum of `maxPerStageDescriptorStorageBuffers` and
    /// `maxDescriptorSetStorageBuffers`.
    pub max_storage_buffers: u32,
    /// `maxComputeWorkGroupCount[0]`.
    pub max_groups_x: u32,
    /// `maxComputeWorkGroupInvocations`.
    pub max_workgroup_invocations: u32,
    /// `maxComputeWorkGroupSize`.
    pub max_workgroup_size: [u32; 3],
    /// Whether tensor memory is device-local as well as host-visible
    /// (unified memory: an iGPU or a software device).
    pub host_unified: bool,
    /// The quantized-GEMV kernel for this device ([`kernels::Qgemv`]).
    pub qgemv: kernels::Qgemv,
    /// Whether the `shaderIntegerDotProduct` feature is enabled (packed
    /// int8 dot products, SPIR-V `OpSDot`).
    pub int_dot: bool,
    /// Effective Vulkan API version negotiated for this device (clamped instance
    /// version capped by the physical device's `apiVersion`).
    pub api_version: u32,
    /// `VkPhysicalDeviceSubgroupProperties::subgroupSize` (0 if unreported).
    pub subgroup_size: u32,
    /// Whether `VK_SUBGROUP_FEATURE_ARITHMETIC_BIT` is supported in compute shaders.
    pub subgroup_arithmetic: bool,
    /// Whether `VK_SUBGROUP_FEATURE_SHUFFLE_BIT` is supported in compute shaders.
    pub subgroup_shuffle: bool,
    /// Whether `VkPhysicalDeviceVulkan12Features::shaderFloat16` is enabled.
    pub shader_float16: bool,
    /// Whether `VkPhysicalDeviceVulkan11Features::storageBuffer16BitAccess` is enabled.
    pub storage_buffer_16bit: bool,
    /// `VkPhysicalDeviceLimits::minStorageBufferOffsetAlignment`.
    pub min_storage_offset_align: u64,
    /// `minImportedHostPointerAlignment` when `VK_EXT_external_memory_host` is enabled.
    pub host_memory_import_align: Option<u64>,
    /// `VkPhysicalDevicePushDescriptorPropertiesKHR::maxPushDescriptors` when
    /// `VK_KHR_push_descriptor` is enabled (0 otherwise).
    pub max_push_descriptors: u32,
    /// Selected `SUBGROUP`-scope `F16 × F16 → F32` cooperative-matrix tile when
    /// `VK_KHR_cooperative_matrix` is enabled.
    pub coop_mat: Option<CoopMatConfig>,
}

impl Limits {
    /// Whether a compute shader with `@workgroup_size(xyz[0], xyz[1], xyz[2])`
    /// fits within the device's invocation and per-axis workgroup limits.
    pub fn supports_workgroup(&self, xyz: [u32; 3]) -> bool {
        let total = (xyz[0] as u64)
            .saturating_mul(xyz[1] as u64)
            .saturating_mul(xyz[2] as u64);
        total > 0
            && total <= self.max_workgroup_invocations as u64
            && xyz[0] <= self.max_workgroup_size[0]
            && xyz[1] <= self.max_workgroup_size[1]
            && xyz[2] <= self.max_workgroup_size[2]
    }
}

// ─── Memory sub-allocator ────────────────────────────────────────────────────

/// A range inside one memory block.
#[derive(Clone, Copy, Debug)]
pub struct Alloc {
    block: usize,
    offset: u64,
    size: u64,
    #[allow(dead_code)]
    dedicated: bool,
}

struct Block {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
    size: u64,
    /// Free ranges `(offset, len)`, sorted by offset, coalesced.
    free: Vec<(u64, u64)>,
    dedicated: bool,
}

unsafe impl Send for Block {}

/// First-fit sub-allocator over large `VkDeviceMemory` blocks.
/// Non-dedicated blocks own one shared slab `vk::Buffer` so sub-allocations
/// never pay `vkCreateBuffer` / `vkBindBufferMemory` / `vkDestroyBuffer`.
struct Allocator {
    blocks: Vec<Option<Block>>,
    chunk: u64,
    mem_type: u32,
}

/// Default block size; requests above a quarter of it get a dedicated block.
const CHUNK_BYTES: u64 = 128 << 20;

fn align_up(v: u64, a: u64) -> u64 {
    if a <= 1 {
        v
    } else {
        v.div_ceil(a) * a
    }
}

impl Allocator {
    fn alloc(&mut self, device: &ash::Device, size: u64, align: u64) -> Result<(vk::Buffer, Alloc, *mut u8)> {
        let size = size.max(1);
        let dedicated = size > self.chunk / 4;
        if !dedicated {
            for (bi, slot) in self.blocks.iter_mut().enumerate() {
                let Some(b) = slot else { continue };
                if b.dedicated {
                    continue;
                }
                for fi in 0..b.free.len() {
                    let (off, len) = b.free[fi];
                    let start = align_up(off, align);
                    if start + size > off + len {
                        continue;
                    }
                    let end = start + size;
                    let mut repl = Vec::with_capacity(2);
                    if start > off {
                        repl.push((off, start - off));
                    }
                    if off + len > end {
                        repl.push((end, off + len - end));
                    }
                    b.free.splice(fi..fi + 1, repl);
                    let ptr = unsafe { b.mapped.add(start as usize) };
                    return Ok((b.buffer, Alloc { block: bi, offset: start, size, dedicated: false }, ptr));
                }
            }
        }
        let bsize = if dedicated { size } else { self.chunk };
        let buffer = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(bsize)
                    .usage(TENSOR_USAGE)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }
        .map_err(|e| Error::Msg(format!("vulkan create_buffer({bsize} bytes) failed: {e:?}")))?;
        let req = unsafe { device.get_buffer_memory_requirements(buffer) };
        if req.memory_type_bits & (1 << self.mem_type) == 0 {
            unsafe { device.destroy_buffer(buffer, None) };
            return Err(Error::Msg(format!(
                "vulkan: a {bsize}-byte buffer cannot use memory type {} (memoryTypeBits {:#x})",
                self.mem_type, req.memory_type_bits
            )));
        }
        let memory = match unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(self.mem_type),
                None,
            )
        } {
            Ok(m) => m,
            Err(e) => {
                unsafe { device.destroy_buffer(buffer, None) };
                return Err(Error::Msg(format!("vulkan allocate_memory({} bytes) failed: {e:?}", req.size)));
            }
        };
        if let Err(e) = unsafe { device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                device.destroy_buffer(buffer, None);
                device.free_memory(memory, None);
            }
            return Err(Error::Msg(format!("vulkan bind_buffer_memory failed: {e:?}")));
        }
        let mapped = match unsafe { device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) } {
            Ok(p) => p as *mut u8,
            Err(e) => {
                unsafe {
                    device.destroy_buffer(buffer, None);
                    device.free_memory(memory, None);
                }
                return Err(Error::Msg(format!("vulkan map_memory failed: {e:?}")));
            }
        };
        let free = if bsize > size { vec![(size, bsize - size)] } else { Vec::new() };
        let block = Block { buffer, memory, mapped, size: bsize, free, dedicated };
        let bi = match self.blocks.iter().position(|b| b.is_none()) {
            Some(i) => {
                self.blocks[i] = Some(block);
                i
            }
            None => {
                self.blocks.push(Some(block));
                self.blocks.len() - 1
            }
        };
        Ok((buffer, Alloc { block: bi, offset: 0, size, dedicated }, mapped))
    }

    fn free(&mut self, device: &ash::Device, a: Alloc) {
        let Some(Some(b)) = self.blocks.get_mut(a.block) else { return };
        let pos = b.free.partition_point(|&(o, _)| o < a.offset);
        b.free.insert(pos, (a.offset, a.size));
        if pos + 1 < b.free.len() && b.free[pos].0 + b.free[pos].1 == b.free[pos + 1].0 {
            let (_, l2) = b.free.remove(pos + 1);
            b.free[pos].1 += l2;
        }
        if pos > 0 && b.free[pos - 1].0 + b.free[pos - 1].1 == b.free[pos].0 {
            let (_, l) = b.free.remove(pos);
            b.free[pos - 1].1 += l;
        }
        let empty = b.free.len() == 1 && b.free[0] == (0, b.size);
        if empty {
            let dedicated = b.dedicated;
            // Return dedicated blocks at once; keep one empty chunk around.
            let another_empty = self.blocks.iter().enumerate().any(|(i, s)| {
                i != a.block && s.as_ref().is_some_and(|x| !x.dedicated && x.free.len() == 1 && x.free[0] == (0, x.size))
            });
            if dedicated || another_empty {
                let b = self.blocks[a.block].take().unwrap();
                unsafe {
                    device.destroy_buffer(b.buffer, None);
                    device.unmap_memory(b.memory);
                    device.free_memory(b.memory, None);
                }
            }
        }
    }
}

// ─── Device ──────────────────────────────────────────────────────────────────

/// One private, reusable dequantization target. It deliberately owns no
/// VulkanDevice/Arc: storing a VulkanStorage in its device would form a cycle.
struct QuantGemmScratch {
    buffer: vk::Buffer,
    offset: u64,
    alloc: Alloc,
    capacity: u64,
}

/// One imported host-memory chunk shared by tensors falling within its byte range.
pub struct HostImportChunk {
    device: ash::Device,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    _keepalive: Arc<dyn std::any::Any + Send + Sync>,
}

unsafe impl Send for HostImportChunk {}
unsafe impl Sync for HostImportChunk {}

impl Drop for HostImportChunk {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_buffer(self.buffer, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

/// Host page size (bytes), used for aligning `VK_EXT_external_memory_host` chunks.
fn page_size() -> usize {
    static PAGE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PAGE.get_or_init(|| {
        #[cfg(unix)]
        {
            let v = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            if v > 0 {
                return v as usize;
            }
        }
        4096
    })
}

/// Whether zero-copy host-mapped weight imports are enabled
/// (`JOSHUA_VULKAN_ZERO_COPY=0` disables them).
pub fn zero_copy_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("JOSHUA_VULKAN_ZERO_COPY") {
        Ok(s) => !(s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off")),
        Err(_) => true,
    })
}

const FOUR_GIB: u64 = 4u64 << 30;
const HOST_IMPORT_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw() | vk::BufferUsageFlags::TRANSFER_SRC.as_raw(),
);

/// One Vulkan logical device with everything the storage and the kernels
/// share, behind an `Arc` so every clone keeps the handles alive.
struct VulkanContext {
    /// Kept so the loader stays loaded for the life of the instance.
    #[allow(dead_code)]
    entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    name: String,
    adapter_id: (u32,u32),
    shader_float64: bool,
    limits: Limits,
    buffer_align: u64,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    mem: Mutex<Allocator>,
    /// Leaf lock: weak cache of imported host-memory chunks keyed by
    /// `(base_ptr as usize, chunk_start, chunk_len)`.
    host_imports: Mutex<HashMap<(usize, u64, u64), std::sync::Weak<HostImportChunk>>>,
    // Lock order: quant_gemm_scratch -> exec -> mem. Hold this guard through
    // both dispatches so concurrent requests cannot overwrite another GEMM's
    // weights between dequantization and use.
    quant_gemm_scratch: Mutex<Option<QuantGemmScratch>>,
    exec: std::mem::ManuallyDrop<Mutex<kernels::Exec>>,
    pipes: Mutex<kernels::PipeMap>,
    layouts: Mutex<HashMap<u32, Arc<kernels::Layouts>>>,
    disk_cache: cache::Cache,
    vk_pipe_cache: vk::PipelineCache,
    pipe_cache_dirty: std::sync::atomic::AtomicBool,
}

unsafe impl Send for VulkanContext {}
unsafe impl Sync for VulkanContext {}

impl Drop for VulkanContext {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            // The recorder owns its command pool / fences / ring: destroy it
            // before the device.
            std::mem::ManuallyDrop::drop(&mut self.exec);
            // Scratch owns only a sub-allocation or dedicated block; release via
            // the block loop below so shared slab buffers are destroyed once.
            let _ = self.quant_gemm_scratch.get_mut().unwrap_or_else(|p| p.into_inner()).take();
            for (_, p) in self.pipes.lock().unwrap_or_else(|p| p.into_inner()).drain() {
                self.device.destroy_pipeline(p.pipeline, None);
            }
            for (_, l) in self.layouts.lock().unwrap_or_else(|p| p.into_inner()).drain() {
                self.device.destroy_pipeline_layout(l.layout, None);
                self.device.destroy_descriptor_set_layout(l.dsl, None);
            }
            if self.vk_pipe_cache != vk::PipelineCache::null() {
                if self.pipe_cache_dirty.load(std::sync::atomic::Ordering::Relaxed) {
                    if let Ok(data) = self.device.get_pipeline_cache_data(self.vk_pipe_cache) {
                        self.disk_cache.store_pipeline(&data);
                    }
                }
                self.device.destroy_pipeline_cache(self.vk_pipe_cache, None);
            }
            let mut mem = self.mem.lock().unwrap_or_else(|p| p.into_inner());
            for b in mem.blocks.drain(..).flatten() {
                self.device.destroy_buffer(b.buffer, None);
                self.device.unmap_memory(b.memory);
                self.device.free_memory(b.memory, None);
            }
            drop(mem);
            // Serialize teardown with `init_vulkan` so loader/ICD global locks
            // cannot invert between `create_instance` and `destroy_device`
            // (observed on NVIDIA ICD under parallel test teardown).
            let _guard = INIT.lock().unwrap_or_else(|p| p.into_inner());
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
            drop(_guard);
        }
    }
}

/// A Vulkan device: an immutable `gpu_id` + the shared context.
pub struct VulkanDevice {
    gpu_id: usize,
    inner: Arc<VulkanContext>,
    // Per-handle policy, not shared mutable device state. Models may share
    // buffers/queues without changing each other's arithmetic dispatch.
    precise_math: bool,
}

impl Clone for VulkanDevice {
    fn clone(&self) -> Self {
        VulkanDevice { gpu_id: self.gpu_id, inner: self.inner.clone(), precise_math: self.precise_math }
    }
}

impl std::fmt::Debug for VulkanDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanDevice").field("gpu_id", &self.gpu_id).field("name", &self.inner.name).finish()
    }
}

fn cstr_name(raw: &[std::ffi::c_char]) -> String {
    let bytes: Vec<u8> = raw.iter().take_while(|&&c| c != 0).map(|&c| c as u8).collect();
    String::from_utf8_lossy(&bytes).to_string()
}

/// Usage every tensor buffer is created with (and the memory-type probe).
const TENSOR_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw() | vk::BufferUsageFlags::TRANSFER_SRC.as_raw() | vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
);

/// Serialises first-time initialisation (some loaders mis-enumerate under
/// concurrent instance creation).
static INIT: Mutex<()> = Mutex::new(());

/// Pick the preferred `SUBGROUP`-scope `F16 × F16 → F32` cooperative-matrix
/// tile: `16×16×16` first, then `8×8×16`, else the first tile with
/// `M, N, K ∈ {8, 16, 32}`.
fn select_coop_mat(props: &[vk::CooperativeMatrixPropertiesKHR<'_>]) -> Option<CoopMatConfig> {
    let eligible = |p: &&vk::CooperativeMatrixPropertiesKHR<'_>| {
        p.scope == vk::ScopeKHR::SUBGROUP
            && p.a_type == vk::ComponentTypeKHR::FLOAT16
            && p.b_type == vk::ComponentTypeKHR::FLOAT16
            && p.c_type == vk::ComponentTypeKHR::FLOAT32
            && p.result_type == vk::ComponentTypeKHR::FLOAT32
            && p.saturating_accumulation == vk::FALSE
    };
    let is_pow2_tile = |v: u32| matches!(v, 8 | 16 | 32);
    props
        .iter()
        .filter(eligible)
        .find(|p| (p.m_size, p.n_size, p.k_size) == (16, 16, 16))
        .or_else(|| props.iter().filter(eligible).find(|p| (p.m_size, p.n_size, p.k_size) == (8, 8, 16)))
        .or_else(|| {
            props
                .iter()
                .filter(eligible)
                .find(|p| is_pow2_tile(p.m_size) && is_pow2_tile(p.n_size) && is_pow2_tile(p.k_size))
        })
        .map(|p| CoopMatConfig { m_tile: p.m_size, n_tile: p.n_size, k_tile: p.k_size })
}

fn init_vulkan(gpu_id: usize, qgemv: Option<kernels::Qgemv>) -> Result<VulkanDevice> {
    let _guard = INIT.lock().unwrap_or_else(|p| p.into_inner());
    let entry = unsafe { ash::Entry::load() }
        .map_err(|e| Error::Msg(format!("vulkan: failed to load libvulkan.so ({e}); is a Vulkan loader + ICD installed?")))?;
    let instance_api_version = match unsafe { entry.try_enumerate_instance_version() } {
        Ok(Some(v)) => v,
        Ok(None) => vk::API_VERSION_1_0,
        Err(_) => vk::API_VERSION_1_2,
    }
    .clamp(vk::API_VERSION_1_2, VK_API_VERSION_1_4);
    let app_name = std::ffi::CString::new("candle-vulkan").unwrap();
    let app_info = vk::ApplicationInfo::default()
        .application_name(&app_name)
        .application_version(vk::make_api_version(0, 0, 1, 0))
        .api_version(instance_api_version);
    let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app_info), None) }
        .map_err(|e| Error::Msg(format!("vulkan: create_instance failed: {e:?}")))?;
    macro_rules! fail {
        ($($arg:tt)*) => {{
            unsafe { instance.destroy_instance(None) };
            return Err(Error::Msg(format!($($arg)*)));
        }};
    }
    let phys_list = match unsafe { instance.enumerate_physical_devices() } {
        Ok(ps) if !ps.is_empty() => ps,
        Ok(_) => fail!("vulkan: no physical device found"),
        Err(e) => fail!("vulkan: enumerate_physical_devices failed: {e:?}"),
    };
    let Some(&physical) = phys_list.get(gpu_id) else {
        fail!("vulkan: gpu_id {gpu_id} out of range ({} physical device(s) available)", phys_list.len())
    };
    let props = unsafe { instance.get_physical_device_properties(physical) };
    let api_version = instance_api_version.min(props.api_version);
    let name = cstr_name(&props.device_name);
    let queues = unsafe { instance.get_physical_device_queue_family_properties(physical) };
    // Prefer a compute-only family (not shared with graphics), else any
    // compute-capable one.
    let queue_family = queues
        .iter()
        .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE) && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
        .or_else(|| queues.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)));
    let Some(queue_family) = queue_family.map(|i| i as u32) else { fail!("vulkan: device {name} has no compute queue") };
    let priorities = [1.0f32];
    let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(queue_family).queue_priorities(&priorities)];

    let device_exts = unsafe { instance.enumerate_device_extension_properties(physical) }.unwrap_or_default();
    let has_ext = |ext_name: &std::ffi::CStr| {
        device_exts.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == ext_name))
    };
    let is_discrete = props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
    let has_vk11 = api_version >= vk::API_VERSION_1_1;
    let int_dot_ext = has_ext(ash::khr::shader_integer_dot_product::NAME);
    // Gate VK_EXT_external_memory_host on Vulkan 1.1+ (for get_physical_device_properties2)
    // and non-discrete GPUs so ReBAR discrete adapters never attempt automatic zero-copy import.
    let has_ext_mem_host = has_vk11 && !is_discrete && has_ext(ash::ext::external_memory_host::NAME);
    let coop_mat_ext = has_ext(ash::khr::cooperative_matrix::NAME);
    let push_desc_ext = has_vk11 && has_ext(ash::khr::push_descriptor::NAME);

    // Query subgroup properties (Vulkan 1.1 core), optional host-memory import
    // alignment, and optional push-descriptor limit.
    let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
    let mut ext_mem_host_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
    let mut push_desc_props = vk::PhysicalDevicePushDescriptorPropertiesKHR::default();
    if has_vk11 {
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup_props);
        if has_ext_mem_host {
            p2 = p2.push_next(&mut ext_mem_host_props);
        }
        if push_desc_ext {
            p2 = p2.push_next(&mut push_desc_props);
        }
        unsafe { instance.get_physical_device_properties2(physical, &mut p2) };
    }
    let max_push_descriptors = if push_desc_ext && push_desc_props.max_push_descriptors >= 16 {
        push_desc_props.max_push_descriptors
    } else {
        0
    };
    let subgroup_size = if has_vk11 { subgroup_props.subgroup_size } else { 0 };
    let subgroup_arithmetic = has_vk11
        && subgroup_props.supported_stages.contains(vk::ShaderStageFlags::COMPUTE)
        && subgroup_props.supported_operations.contains(vk::SubgroupFeatureFlags::ARITHMETIC);
    let subgroup_shuffle = has_vk11
        && subgroup_props.supported_stages.contains(vk::ShaderStageFlags::COMPUTE)
        && subgroup_props.supported_operations.contains(vk::SubgroupFeatureFlags::SHUFFLE);
    let host_memory_import_align = if has_ext_mem_host {
        let a = ext_mem_host_props.min_imported_host_pointer_alignment;
        (a >= 1 && a.is_power_of_two()).then_some(a)
    } else {
        None
    };

    // Query Vulkan 1.1/1.2 features and optional extension features.
    // Note: keep PhysicalDeviceShaderIntegerDotProductFeatures separate from
    // PhysicalDeviceVulkan13Features (which we do not chain) to satisfy Vulkan VUIDs.
    let has_vk12 = api_version >= vk::API_VERSION_1_2;
    let mut v11_query = vk::PhysicalDeviceVulkan11Features::default();
    let mut v12_query = vk::PhysicalDeviceVulkan12Features::default();
    let mut idp_query = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
    let mut coop_query = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
    {
        let mut f2 = vk::PhysicalDeviceFeatures2::default();
        if has_vk12 {
            f2 = f2.push_next(&mut v11_query).push_next(&mut v12_query);
        }
        if int_dot_ext {
            f2 = f2.push_next(&mut idp_query);
        }
        if coop_mat_ext {
            f2 = f2.push_next(&mut coop_query);
        }
        unsafe { instance.get_physical_device_features2(physical, &mut f2) };
    }
    let storage_buffer_16bit = has_vk12 && v11_query.storage_buffer16_bit_access == vk::TRUE;
    let shader_float16 = has_vk12 && v12_query.shader_float16 == vk::TRUE;
    let vulkan_memory_model = has_vk12 && v12_query.vulkan_memory_model == vk::TRUE;
    let int_dot = int_dot_ext && idp_query.shader_integer_dot_product == vk::TRUE;
    // SPV_KHR_cooperative_matrix requires VulkanMemoryModel; F16×F16→F32
    // cooperative-matrix kernels also require shaderFloat16 and storageBuffer16BitAccess.
    let coop_mat = if coop_mat_ext
        && coop_query.cooperative_matrix == vk::TRUE
        && shader_float16
        && storage_buffer_16bit
        && vulkan_memory_model
    {
        let cm_inst = ash::khr::cooperative_matrix::Instance::new(&entry, &instance);
        unsafe { cm_inst.get_physical_device_cooperative_matrix_properties(physical) }
            .ok()
            .and_then(|list| select_coop_mat(&list))
    } else {
        None
    };

    let f64_rms = kernels::f64_rms_enabled() || kernels::f64_dot_enabled();
    let supported = unsafe { instance.get_physical_device_features(physical) };
    if f64_rms && supported.shader_float64 != vk::TRUE {
        fail!("vulkan: float64 RMS requires shaderFloat64");
    }
    let shader_float64 = f64_rms || (VALIDATED_B50_PRECISE_MATH
        && props.vendor_id==0x8086 && props.device_id==0xE212
        && supported.shader_float64==vk::TRUE);
    let features = vk::PhysicalDeviceFeatures::default().shader_float64(shader_float64);

    // Keep all feature structs and extension pointers alive for `create_device`.
    let mut enabled_exts: Vec<*const std::ffi::c_char> = Vec::new();
    if int_dot {
        enabled_exts.push(ash::khr::shader_integer_dot_product::NAME.as_ptr());
    }
    if host_memory_import_align.is_some() {
        enabled_exts.push(ash::ext::external_memory_host::NAME.as_ptr());
    }
    if coop_mat.is_some() {
        enabled_exts.push(ash::khr::cooperative_matrix::NAME.as_ptr());
    }
    if max_push_descriptors > 0 {
        enabled_exts.push(ash::khr::push_descriptor::NAME.as_ptr());
    }
    let mut v11_on = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(storage_buffer_16bit);
    let mut v12_on = vk::PhysicalDeviceVulkan12Features::default()
        .shader_float16(shader_float16)
        .vulkan_memory_model(coop_mat.is_some());
    let mut idp_on = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default().shader_integer_dot_product(true);
    let mut coop_on = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);

    // `enabled_features` is mutually exclusive with PhysicalDeviceFeatures2 in pNext;
    // only individual feature structs are chained here.
    let mut dci = vk::DeviceCreateInfo::default()
        .queue_create_infos(&qci)
        .enabled_features(&features);
    if !enabled_exts.is_empty() {
        dci = dci.enabled_extension_names(&enabled_exts);
    }
    if storage_buffer_16bit {
        dci = dci.push_next(&mut v11_on);
    }
    if shader_float16 {
        dci = dci.push_next(&mut v12_on);
    }
    if int_dot {
        dci = dci.push_next(&mut idp_on);
    }
    if coop_mat.is_some() {
        dci = dci.push_next(&mut coop_on);
    }
    let device = match unsafe { instance.create_device(physical, &dci, None) } {
        Ok(d) => d,
        Err(e) => fail!("vulkan: create_device on {name} failed: {e:?}"),
    };
    let queue = unsafe { device.get_device_queue(queue_family, 0) };

    // Memory type for tensors: host-visible + coherent, device-local when
    // available, compatible with a buffer of the usage every tensor buffer
    // declares (`alloc_raw`).  Each later allocation still checks its own
    // `memoryTypeBits` against the choice.
    let mem_props = unsafe { instance.get_physical_device_memory_properties(physical) };
    let probe = unsafe {
        device.create_buffer(
            &vk::BufferCreateInfo::default().size(4096).usage(TENSOR_USAGE).sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )
    };
    let probe = match probe {
        Ok(b) => b,
        Err(e) => {
            unsafe { device.destroy_device(None) };
            fail!("vulkan: create_buffer failed: {e:?}")
        }
    };
    let req = unsafe { device.get_buffer_memory_requirements(probe) };
    unsafe { device.destroy_buffer(probe, None) };
    let pick = |want: vk::MemoryPropertyFlags| {
        mem_props.memory_types[..mem_props.memory_type_count as usize]
            .iter()
            .enumerate()
            .find(|(i, mt)| (req.memory_type_bits & (1 << i)) != 0 && mt.property_flags.contains(want))
            .map(|(i, _)| i as u32)
    };
    let hv = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let (mem_type, host_unified) = match pick(hv | vk::MemoryPropertyFlags::DEVICE_LOCAL) {
        Some(i) => (i, !is_discrete),
        None => match pick(hv) {
            Some(i) => (i, false),
            None => {
                unsafe { device.destroy_device(None) };
                fail!("vulkan: {name} exposes no HOST_VISIBLE|HOST_COHERENT memory type")
            }
        },
    };
    let lim = &props.limits;
    let max_inv = lim.max_compute_work_group_invocations.max(64) as usize;
    let max_x = lim.max_compute_work_group_size[0].max(64) as usize;
    let mut wg = 1usize;
    while wg * 2 <= max_inv.min(max_x).min(256) {
        wg *= 2;
    }
    let gemm_tx = if lim.max_compute_work_group_invocations >= 256
        && lim.max_compute_work_group_size[0] >= 16
        && lim.max_compute_work_group_size[1] >= 16
    {
        16
    } else {
        8
    };
    let limits = Limits {
        wg,
        gemm_tx,
        max_storage_range: lim.max_storage_buffer_range as u64,
        max_storage_buffers: lim
            .max_per_stage_descriptor_storage_buffers
            .min(lim.max_descriptor_set_storage_buffers),
        max_groups_x: lim.max_compute_work_group_count[0].max(1),
        max_workgroup_invocations: lim.max_compute_work_group_invocations,
        max_workgroup_size: lim.max_compute_work_group_size,
        host_unified,
        qgemv: qgemv.unwrap_or_else(|| kernels::Qgemv::for_adapter(props.vendor_id, props.device_id, int_dot, subgroup_arithmetic)),
        int_dot,
        api_version,
        subgroup_size,
        subgroup_arithmetic,
        subgroup_shuffle,
        shader_float16,
        storage_buffer_16bit,
        min_storage_offset_align: lim.min_storage_buffer_offset_alignment.max(1),
        host_memory_import_align,
        max_push_descriptors,
        coop_mat,
    };
    let push_desc_dev = (max_push_descriptors > 0)
        .then(|| ash::khr::push_descriptor::Device::new(&instance, &device));
    let disk_cache = cache::Cache::new(
        &name,
        props.vendor_id,
        props.driver_version,
        api_version,
        &props.pipeline_cache_uuid,
    );
    let init_pipe_data = disk_cache.load_pipeline();
    let mut pc_info = vk::PipelineCacheCreateInfo::default();
    if let Some(ref data) = init_pipe_data {
        pc_info = pc_info.initial_data(data);
    }
    let vk_pipe_cache = unsafe { device.create_pipeline_cache(&pc_info, None) }
        .or_else(|_| unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) })
        .unwrap_or(vk::PipelineCache::null());
    let exec = match kernels::Exec::new(
        &device,
        queue,
        queue_family,
        mem_type,
        limits.min_storage_offset_align,
        push_desc_dev,
    ) {
        Ok(e) => e,
        Err(e) => {
            if vk_pipe_cache != vk::PipelineCache::null() {
                unsafe { device.destroy_pipeline_cache(vk_pipe_cache, None) };
            }
            unsafe { device.destroy_device(None) };
            fail!("{e}")
        }
    };
    let chunk = CHUNK_BYTES.min(lim.max_storage_buffer_range as u64).max(4096);
    let device = VulkanDevice {
        gpu_id,
        precise_math: false,
        inner: Arc::new(VulkanContext {
            entry,
            instance,
            device,
            name,
            adapter_id: (props.vendor_id,props.device_id),
            shader_float64,
            limits,
            buffer_align: req.alignment.max(16),
            mem_props,
            mem: Mutex::new(Allocator { blocks: Vec::new(), chunk, mem_type }),
            host_imports: Mutex::new(HashMap::new()),
            quant_gemm_scratch: Mutex::new(None),
            exec: std::mem::ManuallyDrop::new(Mutex::new(exec)),
            pipes: Mutex::new(HashMap::new()),
            layouts: Mutex::new(HashMap::new()),
            disk_cache,
            vk_pipe_cache,
            pipe_cache_dirty: std::sync::atomic::AtomicBool::new(false),
        }),
    };
    // Release INIT before registering the drain hook so INIT stays a leaf lock
    // (never nests INIT -> DRAINS).
    drop(_guard);
    let weak = Arc::downgrade(&device.inner);
    crate::fault_slot::register_drain(Box::new(move |slot| match weak.upgrade() {
        Some(inner) => {
            // A throwaway handle: flush only when `slot` actually bound the
            // fault buffer on this device so unrelated exiting threads do not
            // interrupt in-flight batches.
            let d = VulkanDevice { gpu_id: 0, inner, precise_math: false };
            if d.exec().take_fault_dirty(slot) {
                let _ = d.flush();
            }
            d.exec().clear_fault(slot);
            true
        }
        None => false,
    }));
    Ok(device)
}

impl VulkanDevice {
    pub fn adapter_id(&self) -> (u32,u32) { self.inner.adapter_id }
    pub fn precise_math(&self) -> bool { self.precise_math }
    pub fn supports_precise_math(&self) -> bool { self.inner.shader_float64 }

    /// A model-scoped arithmetic handle over the same logical device and
    /// allocator. Existing handles and tensors retain their original policy.
    pub fn with_precise_math(&self) -> Result<Self> {
        if !self.inner.shader_float64 {
            return Err(Error::Msg("precise Vulkan arithmetic requires shaderFloat64".into()));
        }
        Ok(Self { gpu_id:self.gpu_id,inner:self.inner.clone(),precise_math:true })
    }
    pub fn new(gpu_id: usize) -> Result<Self> {
        init_vulkan(gpu_id, None)
    }

    /// Explicit kernel selection for parity tests and device benchmarks.
    pub fn new_with_qgemv(gpu_id: usize, kernel: kernels::Qgemv) -> Result<Self> {
        init_vulkan(gpu_id, Some(kernel))
    }

    /// Current sub-allocator usage, including allocations awaiting batch
    /// completion. Synchronize first for a quiescent snapshot. The command
    /// ring and driver-owned pipeline memory are fixed/separate from this pool.
    pub fn memory_stats(&self) -> (u64, u64) {
        let mem = self.inner.mem.lock().unwrap_or_else(|p| p.into_inner());
        let mut reserved = 0;
        let mut used = 0;
        for b in mem.blocks.iter().flatten() {
            reserved += b.size;
            used += b.size - b.free.iter().map(|(_, size)| size).sum::<u64>();
        }
        (reserved, used)
    }

    pub fn new_with_stream(gpu_id: usize) -> Result<Self> {
        Self::new(gpu_id)
    }

    pub fn id(&self) -> DeviceId {
        DeviceId(self.gpu_id)
    }

    /// `VkPhysicalDeviceProperties::deviceName`.
    pub fn name(&self) -> String {
        self.inner.name.clone()
    }

    /// Whether tensor memory is unified (device-local and host-visible).
    pub fn host_unified_memory(&self) -> bool {
        self.inner.limits.host_unified
    }

    pub fn limits(&self) -> Limits {
        self.inner.limits
    }

    pub fn supports_host_memory_import(&self) -> bool {
        self.inner.limits.host_memory_import_align.is_some()
    }

    pub fn min_imported_host_pointer_alignment(&self) -> Option<u64> {
        self.inner.limits.host_memory_import_align
    }

    pub fn coop_mat(&self) -> Option<CoopMatConfig> {
        self.inner.limits.coop_mat
    }

    pub fn vendor_id(&self) -> u32 {
        self.inner.adapter_id.0
    }

    /// Fused single-token Vulkan SDPA decode (`b = 1, seq_len = 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_decode(
        &self,
        q: &VulkanStorage,
        q_off: usize,
        k_buf: &VulkanStorage,
        k_off: usize,
        v_buf: &VulkanStorage,
        v_off: usize,
        scratch: &mut Option<VulkanSplitScratch>,
        n_head: usize,
        n_kv: usize,
        seq_total: usize,
        cap: usize,
        dk: usize,
        dv: usize,
        scale: f32,
    ) -> Result<VulkanStorage> {
        kernels::run_sdpa_decode(
            self, q, q_off, k_buf, k_off, v_buf, v_off, scratch, n_head, n_kv, seq_total, cap, dk,
            dv, scale,
        )
    }

    /// Fused Vulkan FlashAttention-2 prefill (`Br = 32, Bc = 32`).
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_prefill(
        &self,
        q: &VulkanStorage,
        q_off: usize,
        k_buf: &VulkanStorage,
        k_off: usize,
        v_buf: &VulkanStorage,
        v_off: usize,
        batch: usize,
        n_head: usize,
        n_kv: usize,
        seq_len: usize,
        past: usize,
        cap: usize,
        dk: usize,
        dv: usize,
        scale: f32,
        causal: bool,
    ) -> Result<VulkanStorage> {
        kernels::run_sdpa_prefill(
            self, q, q_off, k_buf, k_off, v_buf, v_off, batch, n_head, n_kv, seq_len, past, cap,
            dk, dv, scale, causal,
        )
    }

    /// Fused F32 → F16 KV cache append with NaN-preserving clamp to `±65504`
    /// (requires even `dim` and even `dst_off`).
    #[allow(clippy::too_many_arguments)]
    pub fn kv_append_f16(
        &self,
        src: &VulkanStorage,
        src_off: usize,
        dst: &VulkanStorage,
        dst_off: usize,
        heads: usize,
        src_seq: usize,
        dst_cap: usize,
        dst_row: usize,
        dim: usize,
    ) -> Result<()> {
        kernels::run_kv_append_f16(
            self, src, src_off, dst, dst_off, heads, src_seq, dst_cap, dst_row, dim,
        )
    }

    /// Contiguous F32 → F16 cast with NaN-preserving clamp to `±65504`.
    pub fn cast_f32_to_f16_clamped(
        &self,
        src: &VulkanStorage,
        src_off: usize,
        n: usize,
    ) -> Result<VulkanStorage> {
        kernels::run_cast_f32_to_f16_clamped(self, src, src_off, n)
    }

    /// Append contiguous F32 rows into a Q8 KV buffer (`U8` codes + `F32` scales).
    #[allow(clippy::too_many_arguments)]
    pub fn kv_append_q8(
        &self,
        src: &VulkanStorage,
        src_off: usize,
        dst_codes: &VulkanStorage,
        dst_off: usize,
        dst_scales: &VulkanStorage,
        sc_off: usize,
        heads: usize,
        src_seq: usize,
        dst_cap: usize,
        dst_row: usize,
        dim: usize,
        nb: usize,
    ) -> Result<()> {
        kernels::run_kv_append_q8(
            self, src, src_off, dst_codes, dst_off, dst_scales, sc_off, heads, src_seq, dst_cap,
            dst_row, dim, nb,
        )
    }

    /// Dequantize Q8 KV storage (`U8` codes + `F32` scales) into contiguous F32.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_dequant_q8_f32(
        &self,
        codes: &VulkanStorage,
        c_off: usize,
        scales: &VulkanStorage,
        s_off: usize,
        heads: usize,
        cap: usize,
        seq_total: usize,
        dim: usize,
        nb: usize,
    ) -> Result<VulkanStorage> {
        kernels::run_kv_dequant_q8_f32(
            self, codes, c_off, scales, s_off, heads, cap, seq_total, dim, nb,
        )
    }

    /// Fused single-token Vulkan SDPA decode (`b = 1, seq_len = 1`) for Q8 KV.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_decode_q8(
        &self,
        q: &VulkanStorage,
        q_off: usize,
        k_codes: &VulkanStorage,
        k_off: usize,
        k_scales: &VulkanStorage,
        ks_off: usize,
        v_codes: &VulkanStorage,
        v_off: usize,
        v_scales: &VulkanStorage,
        vs_off: usize,
        scratch: &mut Option<VulkanSplitScratch>,
        n_head: usize,
        n_kv: usize,
        seq_total: usize,
        cap: usize,
        dk: usize,
        dv: usize,
        k_nb: usize,
        v_nb: usize,
        scale: f32,
    ) -> Result<VulkanStorage> {
        kernels::run_sdpa_decode_q8(
            self, q, q_off, k_codes, k_off, k_scales, ks_off, v_codes, v_off, v_scales, vs_off,
            scratch, n_head, n_kv, seq_total, cap, dk, dv, k_nb, v_nb, scale,
        )
    }

    /// Fused Vulkan FlashAttention-2 prefill (`Br = 32, Bc = 32`) for Q8 KV.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_prefill_q8(
        &self,
        q: &VulkanStorage,
        q_off: usize,
        k_codes: &VulkanStorage,
        k_off: usize,
        k_scales: &VulkanStorage,
        ks_off: usize,
        v_codes: &VulkanStorage,
        v_off: usize,
        v_scales: &VulkanStorage,
        vs_off: usize,
        batch: usize,
        n_head: usize,
        n_kv: usize,
        seq_len: usize,
        past: usize,
        cap: usize,
        dk: usize,
        dv: usize,
        k_nb: usize,
        v_nb: usize,
        scale: f32,
        causal: bool,
    ) -> Result<VulkanStorage> {
        kernels::run_sdpa_prefill_q8(
            self, q, q_off, k_codes, k_off, k_scales, ks_off, v_codes, v_off, v_scales, vs_off,
            batch, n_head, n_kv, seq_len, past, cap, dk, dv, k_nb, v_nb, scale, causal,
        )
    }

    /// Fused F32 dense SwiGLU: `out[i] = silu(gate[i]) * up[i]`.
    pub fn swiglu_f32(
        &self,
        gate: &VulkanStorage,
        gate_off: usize,
        up: &VulkanStorage,
        up_off: usize,
        n: usize,
    ) -> Result<VulkanStorage> {
        kernels::run_swiglu_f32(self, gate, gate_off, up, up_off, n)
    }

    /// Fused F32 `out_sum = x + h; out_norm = rms_norm(out_sum, w, eps)`.
    #[allow(clippy::too_many_arguments)]
    pub fn residual_add_rms_norm_f32(
        &self,
        x: &VulkanStorage,
        x_off: usize,
        h: &VulkanStorage,
        h_off: usize,
        w: &VulkanStorage,
        w_off: usize,
        rows: usize,
        ncols: usize,
        eps: f32,
    ) -> Result<(VulkanStorage, VulkanStorage)> {
        kernels::run_residual_add_rms_norm_f32(
            self, x, x_off, h, h_off, w, w_off, rows, ncols, eps,
        )
    }

    /// Fused single-token decode `qk_norm + rope + kv_append` (F32 or F16 KV).
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_kv_append(
        &self,
        q_in: &VulkanStorage,
        q_off: usize,
        k_in: &VulkanStorage,
        k_off: usize,
        v_in: &VulkanStorage,
        v_off: usize,
        q_norm: Option<(&VulkanStorage, usize, f32)>,
        k_norm: Option<(&VulkanStorage, usize, f32)>,
        cos: &VulkanStorage,
        cos_off: usize,
        sin: &VulkanStorage,
        sin_off: usize,
        k_dst: &VulkanStorage,
        kd_off: usize,
        v_dst: &VulkanStorage,
        vd_off: usize,
        n_head: usize,
        n_kv: usize,
        cap: usize,
        pos: usize,
        hd: usize,
        q_head_stride: usize,
        n_rot: usize,
        interleaved: bool,
    ) -> Result<VulkanStorage> {
        kernels::run_qk_norm_rope_kv_append(
            self, q_in, q_off, k_in, k_off, v_in, v_off, q_norm, k_norm, cos, cos_off, sin,
            sin_off, k_dst, kd_off, v_dst, vd_off, n_head, n_kv, cap, pos, hd, q_head_stride,
            n_rot, interleaved,
        )
    }

    /// On-device two-stage F32 `argmax` over `src[src_off..src_off + n]` (4-byte D2H).
    pub fn argmax_f32(
        &self,
        src: &VulkanStorage,
        src_off: usize,
        n: usize,
        reject_non_finite: bool,
        scratch: &mut Option<VulkanArgmaxScratch>,
    ) -> Result<Option<u32>> {
        kernels::run_argmax_f32(self, src, src_off, n, reject_non_finite, scratch)
    }

    pub(crate) fn ash(&self) -> &ash::Device {
        &self.inner.device
    }

    pub(crate) fn exec(&self) -> MutexGuard<'_, kernels::Exec> {
        self.inner.exec.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// The device's fault word, bound last by every indexing kernel.
    pub(crate) fn fault_buf(&self) -> kernels::Buf {
        self.exec().fault()
    }

    /// Persistent 4-byte overflow flag reused across `coop_mat` / `qmm_fused_f16` dispatches.
    pub(crate) fn coop_flag_buf(&self) -> kernels::Buf {
        self.exec().coop_flag()
    }

    pub(crate) fn disk_cache(&self) -> &cache::Cache {
        &self.inner.disk_cache
    }

    pub(crate) fn vk_pipe_cache(&self) -> vk::PipelineCache {
        self.inner.vk_pipe_cache
    }

    pub(crate) fn mark_pipe_cache_dirty(&self) {
        self.inner.pipe_cache_dirty.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Report (and clear) an out-of-range id an indexing kernel launched by
    /// this thread flagged in the batches completed so far.  Called at
    /// every host read-back and `synchronize`, the points where the CPU
    /// backend's error for the same input would have been observed.
    pub fn check_fault(&self) -> Result<()> {
        if self.exec().take_fault() {
            return Err(Error::Msg(
                "vulkan: an index_select / gather / scatter / index_add / embedding id was out of range for the indexed dimension (reported at the next host read-back)".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn pipes(&self) -> MutexGuard<'_, kernels::PipeMap> {
        self.inner.pipes.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub(crate) fn layouts(&self, nbuf: u32) -> Result<Arc<kernels::Layouts>> {
        let mut map = self.inner.layouts.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(l) = map.get(&nbuf) {
            return Ok(l.clone());
        }
        let push_desc = self.inner.limits.max_push_descriptors >= nbuf + 1;
        let l = Arc::new(kernels::create_layouts(&self.inner.device, nbuf, push_desc)?);
        map.insert(nbuf, l.clone());
        Ok(l)
    }

    /// Submit and wait for the pending batch(es), then release the buffers they
    /// referenced.
    pub fn flush(&self) -> Result<()> {
        // Exclude another dequantize/GEMM pair until this batch has completed
        // and its scratch has been retired. Ordinary decode never creates it.
        let mut scratch = self.inner.quant_gemm_scratch.lock().unwrap_or_else(|p| p.into_inner());
        let mut exec = self.exec();
        let mut garbage = exec.flush()?;
        exec.batch_limit = kernels::MAX_LAUNCHES;
        drop(exec);
        if let Some(s) = scratch.take() {
            garbage.push(kernels::Garbage::Buffer { alloc: s.alloc });
        }
        self.free_garbage(garbage);
        Ok(())
    }

    pub(crate) fn free_garbage(&self, garbage: Vec<kernels::Garbage>) {
        if garbage.is_empty() {
            return;
        }
        let mut host_chunks = Vec::new();
        let mut mem = self.inner.mem.lock().unwrap_or_else(|p| p.into_inner());
        for g in garbage {
            match g {
                kernels::Garbage::Buffer { alloc } => {
                    mem.free(&self.inner.device, alloc);
                }
                kernels::Garbage::HostChunk(chunk) => host_chunks.push(chunk),
            }
        }
        drop(mem);
        drop(host_chunks);
    }

    /// Release a storage's sub-allocation: at once when nothing is recorded or
    /// in flight, else after the active batch slot completes.
    fn release(&self, alloc: Alloc) {
        let mut exec = self.exec();
        if exec.defer_garbage(kernels::Garbage::Buffer { alloc }) {
            return;
        }
        drop(exec);
        let mut mem = self.inner.mem.lock().unwrap_or_else(|p| p.into_inner());
        mem.free(&self.inner.device, alloc);
    }

    /// Retain an imported host-memory chunk until the active batch finishes.
    fn release_host_chunk(&self, chunk: Arc<HostImportChunk>) {
        let mut exec = self.exec();
        if exec.defer_garbage(kernels::Garbage::HostChunk(chunk.clone())) {
            return;
        }
        drop(exec);
        drop(chunk);
    }

    fn pick_host_import_mem_type(&self, type_bits: u32) -> Option<u32> {
        let types = &self.inner.mem_props.memory_types[..self.inner.mem_props.memory_type_count as usize];
        let find = |want: vk::MemoryPropertyFlags| {
            types
                .iter()
                .enumerate()
                .find(|(i, mt)| (type_bits & (1 << i)) != 0 && mt.property_flags.contains(want))
                .map(|(i, _)| i as u32)
        };
        let dl = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let hv = vk::MemoryPropertyFlags::HOST_VISIBLE;
        let hc = vk::MemoryPropertyFlags::HOST_COHERENT;
        find(dl | hv | hc)
            .or_else(|| find(hv | hc))
            .or_else(|| find(dl | hv))
            .or_else(|| find(hv))
            .or_else(|| (0..types.len()).find(|&i| (type_bits & (1 << i)) != 0).map(|i| i as u32))
    }

    unsafe fn import_host_chunk(
        &self,
        base_ptr: *const u8,
        chunk_start: u64,
        chunk_len: u64,
        keepalive: Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<Arc<HostImportChunk>> {
        let key = (base_ptr as usize, chunk_start, chunk_len);
        let mut cache = self.inner.host_imports.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(chunk) = cache.get(&key).and_then(std::sync::Weak::upgrade) {
            return Ok(chunk);
        }
        if cache.len() >= 64 {
            cache.retain(|_, v| v.strong_count() > 0);
        }

        let dev = &self.inner.device;
        let chunk_ptr = unsafe { base_ptr.add(chunk_start as usize) };
        let mut ext_buf_info = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        let buf_info = vk::BufferCreateInfo::default()
            .push_next(&mut ext_buf_info)
            .size(chunk_len)
            .usage(HOST_IMPORT_USAGE)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { dev.create_buffer(&buf_info, None) }
            .map_err(|e| Error::Msg(format!("vulkan create_buffer(host_import) failed: {e:?}")))?;
        let req = unsafe { dev.get_buffer_memory_requirements(buffer) };
        if req.size > chunk_len {
            unsafe { dev.destroy_buffer(buffer, None) };
            return Err(Error::Msg(format!(
                "vulkan host import buffer requires {} bytes, exceeding chunk length {chunk_len}",
                req.size
            )));
        }
        let ext_mem_host = ash::ext::external_memory_host::Device::new(&self.inner.instance, dev);
        let mut host_ptr_props = vk::MemoryHostPointerPropertiesEXT::default();
        if let Err(e) = unsafe {
            (ext_mem_host.fp().get_memory_host_pointer_properties_ext)(
                dev.handle(),
                vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
                chunk_ptr as *const std::ffi::c_void,
                &mut host_ptr_props,
            )
            .result()
        } {
            unsafe { dev.destroy_buffer(buffer, None) };
            return Err(Error::Msg(format!(
                "vulkan get_memory_host_pointer_properties failed: {e:?}"
            )));
        }
        let bits = req.memory_type_bits & host_ptr_props.memory_type_bits;
        let Some(mem_type) = self.pick_host_import_mem_type(bits) else {
            unsafe { dev.destroy_buffer(buffer, None) };
            return Err(Error::Msg(format!(
                "vulkan host import: no compatible memory type (req={:#x}, host={:#x})",
                req.memory_type_bits, host_ptr_props.memory_type_bits
            )));
        };
        let mut import_info = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT)
            .host_pointer(chunk_ptr as *mut std::ffi::c_void);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .push_next(&mut import_info)
            .allocation_size(chunk_len)
            .memory_type_index(mem_type);
        let memory = match unsafe { dev.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { dev.destroy_buffer(buffer, None) };
                return Err(Error::Msg(format!(
                    "vulkan allocate_memory(host_import, {chunk_len} bytes) failed: {e:?}"
                )));
            }
        };
        if let Err(e) = unsafe { dev.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                dev.destroy_buffer(buffer, None);
                dev.free_memory(memory, None);
            }
            return Err(Error::Msg(format!("vulkan bind_buffer_memory(host_import) failed: {e:?}")));
        }
        let chunk = Arc::new(HostImportChunk {
            device: dev.clone(),
            buffer,
            memory,
            _keepalive: keepalive,
        });
        cache.insert(key, Arc::downgrade(&chunk));
        Ok(chunk)
    }

    /// Allocate an uninitialised buffer for `numel` elements of `dtype`.
    /// The capacity is rounded up to whole words so the packed 1/2-byte
    /// kernels can own every word they write.
    pub fn alloc(&self, dtype: DType, numel: usize) -> Result<VulkanStorage> {
        let bytes = dtype
            .size_in_bytes()
            .checked_mul(numel)
            .ok_or_else(|| Error::Msg("vulkan: overflow in storage size".into()))?;
        let capacity = bytes.div_ceil(4).max(1) * 4;
        let (buffer, alloc, mapped) = self.alloc_raw(capacity as u64)?;
        Ok(VulkanStorage {
            buffer,
            alloc: Some(alloc),
            host_chunk: None,
            buf_offset: alloc.offset,
            buf_bytes: capacity as u64,
            buf_byte_off: 0,
            mapped,
            capacity_bytes: capacity,
            dtype,
            numel,
            device: self.clone(),
        })
    }

    fn alloc_raw(&self, capacity: u64) -> Result<(vk::Buffer, Alloc, *mut u8)> {
        let dev = &self.inner.device;
        let align = self.inner.limits.min_storage_offset_align.max(self.inner.buffer_align).max(16);
        let size = align_up(capacity, 4).max(4);
        let mut mem = self.inner.mem.lock().unwrap_or_else(|p| p.into_inner());
        mem.alloc(dev, size, align)
    }
}

// ─── Storage ─────────────────────────────────────────────────────────────────

/// A Vulkan storage: a `VkBuffer` (+ its mapped host pointer) + dtype +
/// element count.  Quantized weights imported via `VK_EXT_external_memory_host`
/// hold `host_chunk` instead of a sub-allocator `alloc`.
pub struct VulkanStorage {
    pub buffer: vk::Buffer,
    alloc: Option<Alloc>,
    host_chunk: Option<Arc<HostImportChunk>>,
    buf_offset: u64,
    buf_bytes: u64,
    buf_byte_off: u32,
    pub mapped: *mut u8,
    pub capacity_bytes: usize,
    pub dtype: DType,
    pub numel: usize,
    pub device: VulkanDevice,
}

impl std::fmt::Debug for VulkanStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanStorage")
            .field("capacity_bytes", &self.capacity_bytes)
            .field("dtype", &self.dtype)
            .field("numel", &self.numel)
            .field("zero_copy", &self.host_chunk.is_some())
            .field("device", &self.device)
            .finish()
    }
}

unsafe impl Send for VulkanStorage {}
unsafe impl Sync for VulkanStorage {}

impl Drop for VulkanStorage {
    fn drop(&mut self) {
        if let Some(chunk) = self.host_chunk.take() {
            self.device.release_host_chunk(chunk);
        } else if let Some(alloc) = self.alloc.take() {
            self.device.release(alloc);
        }
    }
}

impl VulkanStorage {
    pub fn transfer_to_device(&self, dst: &VulkanDevice) -> Result<Self> {
        let cpu = self.to_cpu_storage()?;
        dst.storage_from_cpu_storage(&cpu)
    }

    pub fn from_vec<T: crate::WithDType>(slice: Vec<T>, device: &VulkanDevice) -> Result<Self> {
        Self::from_slice(&slice, device)
    }

    fn from_slice<T: crate::WithDType>(slice: &[T], device: &VulkanDevice) -> Result<Self> {
        let dtype = T::DTYPE;
        let storage = device.alloc(dtype, slice.len())?;
        let bytes = dtype.size_in_bytes() * slice.len();
        // # Safety: `slice` holds `bytes` valid bytes.
        let data = unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, bytes) };
        unsafe { storage.set_bytes(data) }?;
        Ok(storage)
    }

    /// The buffer as a kernel argument.
    pub fn buf(&self) -> Buf {
        Buf { buffer: self.buffer, offset: self.buf_offset, bytes: self.buf_bytes, byte_off: self.buf_byte_off }
    }

    fn elem_size(&self) -> usize {
        self.dtype.size_in_bytes()
    }

    /// Copy `src` into the mapped buffer (a fresh storage: nothing recorded
    /// reads it yet, and submission makes host writes visible).
    ///
    /// # Safety
    /// `src` must be at most `self.capacity_bytes` long.
    pub(crate) unsafe fn set_bytes(&self, src: &[u8]) -> Result<()> {
        if self.host_chunk.is_some() {
            return Err(Error::Msg("vulkan set_bytes: cannot write to read-only host-mapped storage".into()));
        }
        if src.len() > self.capacity_bytes {
            return Err(Error::Msg(format!("vulkan set_bytes: {} bytes exceed capacity {}", src.len(), self.capacity_bytes)));
        }
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), self.mapped, src.len()) };
        Ok(())
    }

    /// Read `bytes` from the buffer after completing the pending batch.
    pub(crate) fn get_bytes(&self, bytes: usize) -> Result<Vec<u8>> {
        self.device.flush()?;
        self.device.check_fault()?;
        let n = bytes.min(self.capacity_bytes);
        let mut out = vec![0u8; n];
        unsafe { std::ptr::copy_nonoverlapping(self.mapped, out.as_mut_ptr(), n) };
        Ok(out)
    }

    /// A contiguous copy of the elements addressed by `l`, on the device.
    fn contiguous_copy(&self, l: &Layout) -> Result<Self> {
        let n = l.shape().elem_count();
        let out = self.device.alloc(self.dtype, n)?;
        kernels::run_copy_strided(&self.device, self.elem_size(), self.buf(), out.buf(), n, l, 0)?;
        Ok(out)
    }

    /// `(storage, offset)`: the storage itself when `l` is contiguous
    /// (with its start offset), otherwise a contiguous copy at offset 0.
    fn as_contiguous(&self, l: &Layout) -> Result<(std::borrow::Cow<'_, Self>, usize)> {
        match l.contiguous_offsets() {
            Some((o1, _)) => Ok((std::borrow::Cow::Borrowed(self), o1)),
            None => Ok((std::borrow::Cow::Owned(self.contiguous_copy(l)?), 0)),
        }
    }

    /// u32 ids from a u32 / i64 / u8 id storage (cast on the device when
    /// needed); returns the storage and the offset of its first element.
    fn ids_u32(&self, l: &Layout) -> Result<(std::borrow::Cow<'_, Self>, usize)> {
        match self.dtype {
            DType::U32 => self.as_contiguous(l),
            DType::I64 | DType::U8 => {
                let n = l.shape().elem_count();
                let out = self.device.alloc(DType::U32, n)?;
                // i64 ids saturate (negative / beyond u32 → u32::MAX) so the
                // consuming kernel's bounds check faults instead of a
                // truncated id selecting the wrong element.
                if self.dtype == DType::I64 {
                    kernels::run_ids_i64(&self.device, self.buf(), out.buf(), n, l)?;
                } else {
                    kernels::run_cast(&self.device, self.dtype, DType::U32, self.buf(), out.buf(), n, l)?;
                }
                Ok((std::borrow::Cow::Owned(out), 0))
            }
            d => Err(Error::Msg(format!("vulkan: unsupported index dtype {d:?}"))),
        }
    }
}

impl Clone for VulkanStorage {
    /// Whole-buffer device-to-device copy.
    fn clone(&self) -> Self {
        self.try_clone(&Layout::contiguous(self.numel)).expect("vulkan: device buffer copy failed")
    }
}

fn transmute_bytes<T: Copy>(raw: &[u8], numel: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(numel);
    let size = std::mem::size_of::<T>();
    for i in 0..numel {
        // # Safety: raw holds numel * size bytes, T is plain data.
        let v = unsafe { std::ptr::read_unaligned(raw.as_ptr().add(i * size) as *const T) };
        out.push(v);
    }
    out
}

fn native() -> bool {
    kernels::native_enabled()
}

/// Strides of a matmul operand `[batch..., rows, cols]` under `l`, when the
/// batch dims collapse to one stride.  `None` means the operand must be
/// materialised.
fn mat_strides(l: &Layout, batch: usize) -> Option<MatStrides> {
    let dims = l.dims();
    let st = l.stride();
    let r = dims.len();
    if r < 2 {
        return None;
    }
    let row = st[r - 2];
    let col = st[r - 1];
    let batch_stride = if r == 2 {
        0
    } else {
        let bdims = &dims[..r - 2];
        let bst = &st[..r - 2];
        if bdims.iter().product::<usize>() != batch {
            return None;
        }
        if bst.iter().all(|&s| s == 0) {
            0
        } else {
            let inner = bst[bdims.len() - 1];
            for i in 0..bdims.len() - 1 {
                if bdims[i] > 1 && bst[i] != bdims[i + 1] * bst[i + 1] {
                    return None;
                }
            }
            inner
        }
    };
    Some(MatStrides { row, col, offset: l.start_offset(), batch: batch_stride })
}

fn scalar_bits(s: crate::scalar::Scalar) -> Option<u64> {
    use crate::scalar::Scalar::*;
    Some(match s {
        U8(v) => v as u64,
        U32(v) => v as u64,
        I16(v) => v as u16 as u64,
        I32(v) => v as u32 as u64,
        I64(v) => v as u64,
        BF16(v) => v.to_bits() as u64,
        F16(v) => v.to_bits() as u64,
        F32(v) => v.to_bits() as u64,
        F64(v) => v.to_bits(),
        _ => return None,
    })
}

impl BackendStorage for VulkanStorage {
    type Device = VulkanDevice;

    fn try_clone(&self, _layout: &Layout) -> Result<Self> {
        let out = self.device.alloc(self.dtype, self.numel)?;
        if self.numel > 0 {
            // Copy whole words (the capacity is word-padded).
            let words = self.capacity_bytes / 4;
            let l = Layout::contiguous(words);
            kernels::run_copy_strided(&self.device, 4, self.buf(), out.buf(), words, &l, 0)?;
        }
        Ok(out)
    }

    fn dtype(&self) -> DType {
        self.dtype
    }

    fn device(&self) -> &Self::Device {
        &self.device
    }

    fn const_set(&mut self, s: crate::scalar::Scalar, layout: &Layout) -> Result<()> {
        if native() {
            if let Some(bits) = scalar_bits(s) {
                let n = layout.shape().elem_count();
                match kernels::run_fill(&self.device, self.elem_size(), self.buf(), n, layout, bits) {
                    Ok(()) => return Ok(()),
                    Err(e) => kernels::note_fallback("const_set", Some(&e)),
                }
            } else {
                kernels::note_fallback("const_set", None);
            }
        }
        let mut cpu = self.to_cpu_storage()?;
        cpu.const_set(s, layout)?;
        let dev = self.device.clone();
        *self = dev.storage_from_cpu_storage(&cpu)?;
        Ok(())
    }

    fn to_cpu_storage(&self) -> Result<CpuStorage> {
        let bytes = self.elem_size() * self.numel;
        let raw = self.get_bytes(bytes)?;
        Ok(match self.dtype {
            DType::U8 => CpuStorage::U8(raw),
            DType::U32 => CpuStorage::U32(transmute_bytes(&raw, self.numel)),
            DType::I16 => CpuStorage::I16(transmute_bytes(&raw, self.numel)),
            DType::I32 => CpuStorage::I32(transmute_bytes(&raw, self.numel)),
            DType::I64 => CpuStorage::I64(transmute_bytes(&raw, self.numel)),
            DType::F32 => CpuStorage::F32(transmute_bytes(&raw, self.numel)),
            DType::F64 => CpuStorage::F64(transmute_bytes(&raw, self.numel)),
            DType::F16 => CpuStorage::F16(transmute_bytes::<u16>(&raw, self.numel).into_iter().map(half::f16::from_bits).collect()),
            DType::BF16 => CpuStorage::BF16(transmute_bytes::<u16>(&raw, self.numel).into_iter().map(half::bf16::from_bits).collect()),
            other => return Err(Error::Msg(format!("vulkan to_cpu_storage: dtype {other:?} not supported"))),
        })
    }

    fn affine(&self, layout: &Layout, mul: f64, add: f64) -> Result<Self> {
        if native() && self.dtype == DType::F32 {
            let n = layout.shape().elem_count();
            let out = self.device.alloc(DType::F32, n)?;
            match kernels::run_affine(&self.device, self.buf(), out.buf(), n, layout, mul as f32, add as f32) {
                Ok(()) => return Ok(out),
                Err(e) => kernels::note_fallback("affine", Some(&e)),
            }
        } else if native() {
            kernels::note_fallback("affine", None);
        }
        let cpu = self.to_cpu_storage()?;
        let out = cpu.affine(layout, mul, add)?;
        self.device.storage_from_cpu_storage(&out)
    }

    fn powf(&self, layout: &Layout, e: f64) -> Result<Self> {
        if native() && self.dtype == DType::F32 {
            let n = layout.shape().elem_count();
            let out = self.device.alloc(DType::F32, n)?;
            match kernels::run_powf(&self.device, self.buf(), out.buf(), n, layout, e as f32) {
                Ok(()) => return Ok(out),
                Err(err) => kernels::note_fallback("powf", Some(&err)),
            }
        } else if native() {
            kernels::note_fallback("powf", None);
        }
        let cpu = self.to_cpu_storage()?;
        let out = cpu.powf(layout, e)?;
        self.device.storage_from_cpu_storage(&out)
    }

    fn elu(&self, layout: &Layout, alpha: f64) -> Result<Self> {
        if native() && self.dtype == DType::F32 {
            let n = layout.shape().elem_count();
            let out = self.device.alloc(DType::F32, n)?;
            match kernels::run_elu(&self.device, self.buf(), out.buf(), n, layout, alpha as f32) {
                Ok(()) => return Ok(out),
                Err(err) => kernels::note_fallback("elu", Some(&err)),
            }
        } else if native() {
            kernels::note_fallback("elu", None);
        }
        let cpu = self.to_cpu_storage()?;
        let out = cpu.elu(layout, alpha)?;
        self.device.storage_from_cpu_storage(&out)
    }

    fn reduce_op(&self, op: ReduceOp, layout: &Layout, s: &[usize]) -> Result<Self> {
        if native() && self.dtype == DType::F32 {
            match self.reduce_native(op, layout, s) {
                Ok(Some(out)) => return Ok(out),
                Ok(None) => kernels::note_fallback("reduce_op", None),
                Err(e) => kernels::note_fallback("reduce_op", Some(&e)),
            }
        } else if native() {
            kernels::note_fallback("reduce_op", None);
        }
        let cpu = self.to_cpu_storage()?;
        let out = cpu.reduce_op(op, layout, s)?;
        self.device.storage_from_cpu_storage(&out)
    }

    fn cmp(&self, op: CmpOp, rhs: &Self, lhs_l: &Layout, rhs_l: &Layout) -> Result<Self> {
        if native() && self.dtype == rhs.dtype && matches!(self.dtype, DType::F32 | DType::U32) {
            let n = lhs_l.shape().elem_count();
            let out = self.device.alloc(DType::U8, n)?;
            match kernels::run_cmp(&self.device, kernels::cmp_code(op), self.buf(), rhs.buf(), out.buf(), n, lhs_l, rhs_l, self.dtype == DType::U32) {
                Ok(()) => return Ok(out),
                Err(e) => kernels::note_fallback("cmp", Some(&e)),
            }
        } else if native() {
            kernels::note_fallback("cmp", None);
        }
        let lhs = self.to_cpu_storage()?;
        let rhs = rhs.to_cpu_storage()?;
        let out = lhs.cmp(op, &rhs, lhs_l, rhs_l)?;
        self.device.storage_from_cpu_storage(&out)
    }

    fn to_dtype(&self, layout: &Layout, dtype: DType) -> Result<Self> {
        if native() {
            if dtype == self.dtype {
                return self.contiguous_copy(layout);
            }
            if kernels::cast_supported(self.dtype, dtype) {
                let n = layout.shape().elem_count();
                let out = self.device.alloc(dtype, n)?;
                match kernels::run_cast(&self.device, self.dtype, dtype, self.buf(), out.buf(), n, layout) {
                    Ok(()) => return Ok(out),
                    Err(e) => kernels::note_fallback("to_dtype", Some(&e)),
                }
            } else {
                kernels::note_fallback("to_dtype", None);
            }
        }
        let cpu = self.to_cpu_storage()?;
        let out = cpu.to_dtype(layout, dtype)?;
        self.device.storage_from_cpu_storage(&out)
    }

    fn unary_impl<B: UnaryOpT>(&self, layout: &Layout) -> Result<Self> {
        if native() && self.dtype == DType::F32 {
            if let Some(code) = kernels::unary_code(B::NAME) {
                let n = layout.shape().elem_count();
                let out = self.device.alloc(DType::F32, n)?;
                match kernels::run_unary(&self.device, code, self.buf(), out.buf(), n, layout) {
                    Ok(()) => return Ok(out),
                    Err(e) => kernels::note_fallback(B::NAME, Some(&e)),
                }
            } else {
                kernels::note_fallback(B::NAME, None);
            }
        } else if native() {
            kernels::note_fallback(B::NAME, None);
        }
        let cpu = self.to_cpu_storage()?;
        let out = cpu.unary_impl::<B>(layout)?;
        self.device.storage_from_cpu_storage(&out)
    }

    fn binary_impl<B: BinaryOpT>(&self, rhs: &Self, lhs_l: &Layout, rhs_l: &Layout) -> Result<Self> {
        if native() && self.dtype == rhs.dtype && matches!(self.dtype, DType::F32 | DType::U32) {
            if let Some(code) = kernels::binary_code(B::NAME) {
                let n = lhs_l.shape().elem_count();
                let out = self.device.alloc(self.dtype, n)?;
                match kernels::run_binary(&self.device, code, self.buf(), rhs.buf(), out.buf(), n, lhs_l, rhs_l, self.dtype == DType::U32) {
                    Ok(()) => return Ok(out),
                    Err(e) => kernels::note_fallback(B::NAME, Some(&e)),
                }
            } else {
                kernels::note_fallback(B::NAME, None);
            }
        } else if native() {
            kernels::note_fallback(B::NAME, None);
        }
        let lhs = self.to_cpu_storage()?;
        let rhs = rhs.to_cpu_storage()?;
        let out = lhs.binary_impl::<B>(&rhs, lhs_l, rhs_l)?;
        self.device.storage_from_cpu_storage(&out)
    }

    fn where_cond(&self, layout: &Layout, t: &Self, t_l: &Layout, f: &Self, f_l: &Layout) -> Result<Self> {
        if native() && t.dtype == f.dtype && matches!(self.dtype, DType::U8 | DType::U32) && matches!(t.elem_size(), 4 | 8) {
            let n = layout.shape().elem_count();
            let out = self.device.alloc(t.dtype, n)?;
            match kernels::run_where(&self.device, self.buf(), t.buf(), f.buf(), out.buf(), n, layout, t_l, f_l, self.dtype == DType::U32, t.elem_size() == 8) {
                Ok(()) => return Ok(out),
                Err(e) => kernels::note_fallback("where_cond", Some(&e)),
            }
        } else if native() {
            kernels::note_fallback("where_cond", None);
        }
        let cond = self.to_cpu_storage()?;
        let t = t.to_cpu_storage()?;
        let f = f.to_cpu_storage()?;
        let out = cond.where_cond(layout, &t, t_l, &f, f_l)?;
        self.device.storage_from_cpu_storage(&out)
    }

    fn conv1d(&self, l: &Layout, kernel: &Self, kernel_l: &Layout, params: &crate::conv::ParamsConv1D) -> Result<Self> {
        if native() {
            kernels::note_fallback("conv1d", None);
        }
        let inp = self.to_cpu_storage()?;
        let kernel = kernel.to_cpu_storage()?;
        let out = inp.conv1d(l, &kernel, kernel_l, params)?;
        self.device.storage_from_cpu_storage(&out)
    }

    fn conv_transpose1d(&self, l: &Layout, kernel: &Self, kernel_l: &Layout, params: &crate::conv::ParamsConvTranspose1D) -> Result<Self> {
        if native() {
            kernels::note_fallback("conv_transpose1d", None);
        }
        let inp = self.to_cpu_storage()?;
        let kernel = kernel.to_cpu_storage()?;
        let out = inp.conv_transpose1d(l, &kernel, kernel_l, params)?;
        self.device.storage_from_cpu_storage(&out)
    }

    fn conv2d(&self, l: &Layout, kernel: &Self, kernel_l: &Layout, params: &crate::conv::ParamsConv2D) -> Result<Self> {
        if native() {
            kernels::note_fallback("conv2d", None);
        }
        let inp = self.to_cpu_storage()?;
        let kernel = kernel.to_cpu_storage()?;
        let out = inp.conv2d(l, &kernel, kernel_l, params)?;
        self.device.storage_from_cpu_storage(&out)
    }

    fn conv_transpose2d(&self, l: &Layout, kernel: &Self, kernel_l: &Layout, params: &crate::conv::ParamsConvTranspose2D) -> Result<Self> {
        if native() {
            kernels::note_fallback("conv_transpose2d", None);
        }
        let inp = self.to_cpu_storage()?;
        let kernel = kernel.to_cpu_storage()?;
        let out = inp.conv_transpose2d(l, &kernel, kernel_l, params)?;
        self.device.storage_from_cpu_storage(&out)
    }

    fn index_select(&self, ids: &Self, l: &Layout, ids_l: &Layout, dim: usize) -> Result<Self> {
        if native() && matches!(self.elem_size(), 4 | 8) && matches!(ids.dtype, DType::U32 | DType::I64 | DType::U8) {
            match self.index_select_native(ids, l, ids_l, dim) {
                Ok(out) => return Ok(out),
                Err(e) => kernels::note_fallback("index_select", Some(&e)),
            }
        } else if native() {
            kernels::note_fallback("index_select", None);
        }
        let src = self.to_cpu_storage()?;
        let ids = ids.to_cpu_storage()?;
        let out = src.index_select(&ids, l, ids_l, dim)?;
        self.device.storage_from_cpu_storage(&out)
    }

    fn gather(&self, l: &Layout, ids: &Self, ids_l: &Layout, dim: usize) -> Result<Self> {
        if native() && self.elem_size() == 4 && matches!(ids.dtype, DType::U32 | DType::I64 | DType::U8) {
            match self.gather_native(l, ids, ids_l, dim) {
                Ok(out) => return Ok(out),
                Err(e) => kernels::note_fallback("gather", Some(&e)),
            }
        } else if native() {
            kernels::note_fallback("gather", None);
        }
        let src = self.to_cpu_storage()?;
        let ids = ids.to_cpu_storage()?;
        let out = src.gather(l, &ids, ids_l, dim)?;
        self.device.storage_from_cpu_storage(&out)
    }

    fn scatter_set(&mut self, l: &Layout, ids: &Self, ids_l: &Layout, src: &Self, src_l: &Layout, dim: usize) -> Result<()> {
        if native() && self.elem_size() == 4 && src.dtype == self.dtype && l.is_contiguous() {
            match self.scatter_native(false, l, ids, ids_l, src, src_l, dim) {
                Ok(()) => return Ok(()),
                Err(e) => kernels::note_fallback("scatter_set", Some(&e)),
            }
        } else if native() {
            kernels::note_fallback("scatter_set", None);
        }
        let mut tgt = self.to_cpu_storage()?;
        let ids = ids.to_cpu_storage()?;
        let src = src.to_cpu_storage()?;
        tgt.scatter_set(l, &ids, ids_l, &src, src_l, dim)?;
        let dev = self.device.clone();
        *self = dev.storage_from_cpu_storage(&tgt)?;
        Ok(())
    }

    fn scatter_add_set(&mut self, l: &Layout, ids: &Self, ids_l: &Layout, src: &Self, src_l: &Layout, dim: usize) -> Result<()> {
        if native() && self.dtype == DType::F32 && src.dtype == DType::F32 && l.is_contiguous() {
            match self.scatter_native(true, l, ids, ids_l, src, src_l, dim) {
                Ok(()) => return Ok(()),
                Err(e) => kernels::note_fallback("scatter_add", Some(&e)),
            }
        } else if native() {
            kernels::note_fallback("scatter_add", None);
        }
        let mut tgt = self.to_cpu_storage()?;
        let ids = ids.to_cpu_storage()?;
        let src = src.to_cpu_storage()?;
        tgt.scatter_add_set(l, &ids, ids_l, &src, src_l, dim)?;
        let dev = self.device.clone();
        *self = dev.storage_from_cpu_storage(&tgt)?;
        Ok(())
    }

    fn index_add(&self, l: &Layout, ids: &Self, ids_l: &Layout, src: &Self, src_l: &Layout, dim: usize) -> Result<Self> {
        if native() && self.dtype == DType::F32 && src.dtype == DType::F32 {
            match self.index_add_native(l, ids, ids_l, src, src_l, dim) {
                Ok(out) => return Ok(out),
                Err(e) => kernels::note_fallback("index_add", Some(&e)),
            }
        } else if native() {
            kernels::note_fallback("index_add", None);
        }
        let tgt = self.to_cpu_storage()?;
        let ids = ids.to_cpu_storage()?;
        let src = src.to_cpu_storage()?;
        let out = tgt.index_add(l, &ids, ids_l, &src, src_l, dim)?;
        self.device.storage_from_cpu_storage(&out)
    }

    fn matmul(&self, rhs: &Self, bmnk: (usize, usize, usize, usize), lhs_l: &Layout, rhs_l: &Layout) -> Result<Self> {
        if native() && self.dtype == DType::F32 && rhs.dtype == DType::F32 {
            match self.matmul_native(rhs, bmnk, lhs_l, rhs_l) {
                Ok(out) => return Ok(out),
                Err(e) => kernels::note_fallback("matmul", Some(&e)),
            }
        } else if native() {
            kernels::note_fallback("matmul", None);
        }
        let lhs = self.to_cpu_storage()?;
        let rhs = rhs.to_cpu_storage()?;
        let out = lhs.matmul(&rhs, bmnk, lhs_l, rhs_l)?;
        self.device.storage_from_cpu_storage(&out)
    }

    fn copy_strided_src(&self, dst: &mut Self, dst_offset: usize, src_l: &Layout) -> Result<()> {
        if native() && dst.dtype == self.dtype {
            let n = src_l.shape().elem_count();
            match kernels::run_copy_strided(&self.device, self.elem_size(), self.buf(), dst.buf(), n, src_l, dst_offset) {
                Ok(()) => return Ok(()),
                Err(e) => kernels::note_fallback("copy_strided_src", Some(&e)),
            }
        } else if native() {
            kernels::note_fallback("copy_strided_src", None);
        }
        let src = self.to_cpu_storage()?;
        let mut dst_cpu = dst.to_cpu_storage()?;
        src.copy_strided_src(&mut dst_cpu, dst_offset, src_l)?;
        let dev = dst.device.clone();
        *dst = dev.storage_from_cpu_storage(&dst_cpu)?;
        Ok(())
    }

    fn copy2d(&self, dst: &mut Self, d1: usize, d2: usize, src_s: usize, dst_s: usize, src_o: usize, dst_o: usize) -> Result<()> {
        if native() && dst.dtype == self.dtype {
            match kernels::run_copy2d(&self.device, self.elem_size(), self.buf(), dst.buf(), d1, d2, src_s, dst_s, src_o, dst_o) {
                Ok(()) => return Ok(()),
                Err(e) => kernels::note_fallback("copy2d", Some(&e)),
            }
        } else if native() {
            kernels::note_fallback("copy2d", None);
        }
        let src = self.to_cpu_storage()?;
        let mut dst_cpu = dst.to_cpu_storage()?;
        src.copy2d(&mut dst_cpu, d1, d2, src_s, dst_s, src_o, dst_o)?;
        let dev = dst.device.clone();
        *dst = dev.storage_from_cpu_storage(&dst_cpu)?;
        Ok(())
    }

    fn avg_pool2d(&self, layout: &Layout, k: (usize, usize), s: (usize, usize)) -> Result<Self> {
        let cpu = self.to_cpu_storage()?;
        let out = cpu.avg_pool2d(layout, k, s)?;
        self.device.storage_from_cpu_storage(&out)
    }

    fn max_pool2d(&self, layout: &Layout, k: (usize, usize), s: (usize, usize)) -> Result<Self> {
        let cpu = self.to_cpu_storage()?;
        let out = cpu.max_pool2d(layout, k, s)?;
        self.device.storage_from_cpu_storage(&out)
    }

    fn upsample_nearest1d(&self, layout: &Layout, sz: usize) -> Result<Self> {
        let cpu = self.to_cpu_storage()?;
        let out = cpu.upsample_nearest1d(layout, sz)?;
        self.device.storage_from_cpu_storage(&out)
    }

    fn upsample_nearest2d(&self, layout: &Layout, h: usize, w: usize) -> Result<Self> {
        let cpu = self.to_cpu_storage()?;
        let out = cpu.upsample_nearest2d(layout, h, w)?;
        self.device.storage_from_cpu_storage(&out)
    }

    fn upsample_bilinear2d(&self, layout: &Layout, h: usize, w: usize, align_corners: bool, scale_h: Option<f64>, scale_w: Option<f64>) -> Result<Self> {
        let cpu = self.to_cpu_storage()?;
        let out = cpu.upsample_bilinear2d(layout, h, w, align_corners, scale_h, scale_w)?;
        self.device.storage_from_cpu_storage(&out)
    }
}

// ─── Native op bodies ────────────────────────────────────────────────────────

impl VulkanStorage {
    fn reduce_native(&self, op: ReduceOp, layout: &Layout, s: &[usize]) -> Result<Option<Self>> {
        let dims = layout.dims();
        let rank = dims.len();
        let code = match op {
            ReduceOp::Sum => kernels::RED_SUM,
            ReduceOp::Max => kernels::RED_MAX,
            ReduceOp::Min => kernels::RED_MIN,
            ReduceOp::ArgMax | ReduceOp::ArgMin => {
                if rank == 0 || s != [rank - 1] {
                    return Ok(None);
                }
                let Some((o1, _)) = layout.contiguous_offsets() else { return Ok(None) };
                let cols = dims[rank - 1];
                let rows = dims[..rank - 1].iter().product::<usize>();
                if cols == 0 {
                    return Ok(None);
                }
                let out = self.device.alloc(DType::U32, rows)?;
                kernels::run_arg_last(&self.device, matches!(op, ReduceOp::ArgMax), self.buf(), out.buf(), rows, cols, o1)?;
                return Ok(Some(out));
            }
        };
        let mut reduced = s.to_vec();
        reduced.sort_unstable();
        reduced.dedup();
        if reduced.iter().any(|&d| d >= rank) {
            return Ok(None);
        }
        let out_dims: Vec<usize> = dims.iter().enumerate().map(|(i, &d)| if reduced.contains(&i) { 1 } else { d }).collect();
        let n_out = out_dims.iter().product::<usize>();
        if let Some((o1, _)) = layout.contiguous_offsets() {
            let n_trailing = reduced.len();
            let trailing_ok = reduced.iter().enumerate().all(|(i, &d)| d == rank - n_trailing + i);
            if trailing_ok && n_trailing > 0 {
                let cols = dims[rank - n_trailing..].iter().product::<usize>();
                let rows = n_out;
                if cols == 0 && code != kernels::RED_SUM {
                    return Ok(None);
                }
                let out = self.device.alloc(DType::F32, rows)?;
                if cols == 0 {
                    kernels::run_fill(&self.device, 4, out.buf(), rows, &Layout::contiguous(rows), 0)?;
                } else {
                    kernels::run_reduce_last(&self.device, code, self.buf(), out.buf(), rows, cols, o1)?;
                }
                return Ok(Some(out));
            }
        }
        let count = reduced.iter().map(|&d| dims[d]).product::<usize>();
        if count == 0 && code != kernels::RED_SUM {
            return Ok(None);
        }
        let st = layout.stride();
        let out_strides: Vec<usize> = st.iter().enumerate().map(|(i, &v)| if reduced.contains(&i) { 0 } else { v }).collect();
        let ix = Idx::new(&out_dims)?.with_strides(0, &out_strides, layout.start_offset())?;
        let rdims: Vec<usize> = reduced.iter().map(|&d| dims[d]).collect();
        let rstrides: Vec<usize> = reduced.iter().map(|&d| st[d]).collect();
        let rd = if rdims.is_empty() { Idx::unit() } else { Idx::new(&rdims)?.with_strides(0, &rstrides, 0)? };
        let out = self.device.alloc(DType::F32, n_out)?;
        kernels::run_reduce_generic(&self.device, code, self.buf(), out.buf(), n_out, ix, rd, count.max(if rdims.is_empty() { 1 } else { 0 }))?;
        Ok(Some(out))
    }

    fn index_select_native(&self, ids: &Self, l: &Layout, ids_l: &Layout, dim: usize) -> Result<Self> {
        let dims = l.dims();
        if dim >= dims.len() {
            return Err(Error::Msg("vulkan index_select: bad dim".into()));
        }
        let (src, src_off) = self.as_contiguous(l)?;
        let n_ids = ids_l.shape().elem_count();
        let left = dims[..dim].iter().product::<usize>();
        let dim_size = dims[dim];
        let right = dims[dim + 1..].iter().product::<usize>();
        let n = left * n_ids * right;
        let out = self.device.alloc(self.dtype, n)?;
        let elem8 = self.elem_size() == 8;
        let (ids_s, ids_off, i64_ids) = match ids.dtype {
            DType::I64 => {
                let (s, o) = ids.as_contiguous(ids_l)?;
                (s, o, true)
            }
            _ => {
                let (s, o) = ids.ids_u32(ids_l)?;
                (s, o, false)
            }
        };
        kernels::run_index_select(&self.device, elem8, i64_ids, src.buf(), ids_s.buf(), out.buf(), n, left, n_ids, right, dim_size, src_off, ids_off)?;
        Ok(out)
    }

    fn gather_native(&self, l: &Layout, ids: &Self, ids_l: &Layout, dim: usize) -> Result<Self> {
        let dims = l.dims();
        if dim >= dims.len() || ids_l.dims().len() != dims.len() {
            return Err(Error::Msg("vulkan gather: bad dim or rank".into()));
        }
        let (ids_s, ids_off) = ids.ids_u32(ids_l)?;
        let ids_layout = Layout::new(ids_l.shape().clone(), ids_l.stride().to_vec(), ids_off);
        let n = ids_l.shape().elem_count();
        let mut src_strides = l.stride().to_vec();
        let dim_stride = src_strides[dim];
        src_strides[dim] = 0;
        let ix = Idx::new(ids_l.dims())?
            .with_layout(0, if matches!(ids_s, std::borrow::Cow::Borrowed(_)) { ids_l } else { &ids_layout })?
            .with_strides(1, &src_strides, l.start_offset())?;
        let out = self.device.alloc(self.dtype, n)?;
        kernels::run_gather(&self.device, self.buf(), ids_s.buf(), out.buf(), n, ix, dim_stride, dims[dim])?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn scatter_native(&mut self, add: bool, l: &Layout, ids: &Self, ids_l: &Layout, src: &Self, src_l: &Layout, dim: usize) -> Result<()> {
        let dims = l.dims();
        if dim >= dims.len() || ids_l.dims().len() != dims.len() || src_l.dims().len() != dims.len() {
            return Err(Error::Msg("vulkan scatter: bad dim or rank".into()));
        }
        let (ids_s, ids_off) = ids.ids_u32(ids_l)?;
        let ids_layout = Layout::new(ids_l.shape().clone(), ids_l.stride().to_vec(), ids_off);
        let ids_l = if matches!(ids_s, std::borrow::Cow::Borrowed(_)) { ids_l } else { &ids_layout };
        // Enumerate the ids space with `dim` collapsed; the kernel walks
        // `dim` itself, in order.
        let mut cdims = ids_l.dims().to_vec();
        let n_j = cdims[dim];
        cdims[dim] = 1;
        let n = cdims.iter().product::<usize>();
        let ix = Idx::new(&cdims)?.with_layout(0, ids_l)?.with_layout(1, src_l)?.with_layout(2, l)?;
        kernels::run_scatter(
            &self.device,
            add,
            self.buf(),
            ids_s.buf(),
            src.buf(),
            n,
            ix,
            n_j,
            ids_l.stride()[dim],
            src_l.stride()[dim],
            l.stride()[dim],
            dims[dim],
        )
    }

    fn index_add_native(&self, l: &Layout, ids: &Self, ids_l: &Layout, src: &Self, src_l: &Layout, dim: usize) -> Result<Self> {
        let dims = l.dims();
        if dim >= dims.len() {
            return Err(Error::Msg("vulkan index_add: bad dim".into()));
        }
        let dst = self.contiguous_copy(l)?;
        let (src_c, src_off) = src.as_contiguous(src_l)?;
        let (ids_s, ids_off) = ids.ids_u32(ids_l)?;
        let n_ids = ids_l.shape().elem_count();
        let left = dims[..dim].iter().product::<usize>();
        let right = dims[dim + 1..].iter().product::<usize>();
        kernels::run_index_add(&self.device, dst.buf(), ids_s.buf(), src_c.buf(), left, n_ids, right, dims[dim], src_off, ids_off)?;
        Ok(dst)
    }

    fn matmul_native(&self, rhs: &Self, bmnk: (usize, usize, usize, usize), lhs_l: &Layout, rhs_l: &Layout) -> Result<Self> {
        let (batch, m, n, k) = bmnk;
        let out = self.device.alloc(DType::F32, batch * m * n)?;
        let (lhs_buf, sa, _lhs_keep) = match mat_strides(lhs_l, batch) {
            Some(s) => (self.buf(), s, None),
            None => {
                let c = self.contiguous_copy(lhs_l)?;
                (c.buf(), MatStrides { row: k, col: 1, offset: 0, batch: m * k }, Some(c))
            }
        };
        let (rhs_buf, sb, _rhs_keep) = match mat_strides(rhs_l, batch) {
            Some(s) => (rhs.buf(), s, None),
            None => {
                let c = rhs.contiguous_copy(rhs_l)?;
                (c.buf(), MatStrides { row: n, col: 1, offset: 0, batch: k * n }, Some(c))
            }
        };
        kernels::run_matmul(&self.device, lhs_buf, rhs_buf, out.buf(), (batch, m, n, k), sa, sb)?;
        Ok(out)
    }
}

impl BackendDevice for VulkanDevice {
    type Storage = VulkanStorage;

    fn new(gpu_id: usize) -> Result<Self> {
        Self::new(gpu_id)
    }

    fn set_seed(&self, _seed: u64) -> Result<()> {
        Ok(())
    }

    fn get_current_seed(&self) -> Result<u64> {
        Ok(0)
    }

    fn location(&self) -> crate::DeviceLocation {
        crate::DeviceLocation::Vulkan { gpu_id: self.gpu_id }
    }

    fn same_device(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    fn zeros_impl(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        let numel = shape.elem_count();
        let storage = self.alloc(dtype, numel)?;
        // A fresh buffer: the host can clear it directly.
        unsafe { std::ptr::write_bytes(storage.mapped, 0, storage.capacity_bytes) };
        Ok(storage)
    }

    unsafe fn alloc_uninit(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        self.alloc(dtype, shape.elem_count())
    }

    fn storage_from_slice<T: crate::WithDType>(&self, s: &[T]) -> Result<Self::Storage> {
        VulkanStorage::from_slice(s, self)
    }

    fn storage_from_cpu_storage(&self, cpu: &CpuStorage) -> Result<Self::Storage> {
        match cpu {
            CpuStorage::U8(v) => VulkanStorage::from_slice(v, self),
            CpuStorage::U32(v) => VulkanStorage::from_slice(v, self),
            CpuStorage::I16(v) => VulkanStorage::from_slice(v, self),
            CpuStorage::I32(v) => VulkanStorage::from_slice(v, self),
            CpuStorage::I64(v) => VulkanStorage::from_slice(v, self),
            CpuStorage::F32(v) => VulkanStorage::from_slice(v, self),
            CpuStorage::F64(v) => VulkanStorage::from_slice(v, self),
            CpuStorage::F16(v) => VulkanStorage::from_slice(v, self),
            CpuStorage::BF16(v) => VulkanStorage::from_slice(v, self),
            other => Err(Error::Msg(format!("vulkan storage_from_cpu_storage: dtype {:?} not supported", other.dtype()))),
        }
    }

    fn storage_from_cpu_storage_owned(&self, cpu: CpuStorage) -> Result<Self::Storage> {
        self.storage_from_cpu_storage(&cpu)
    }

    fn rand_uniform(&self, shape: &Shape, dtype: DType, lo: f64, hi: f64) -> Result<Self::Storage> {
        let cpu = crate::cpu_backend::CpuDevice.rand_uniform(shape, dtype, lo, hi)?;
        self.storage_from_cpu_storage(&cpu)
    }

    fn rand_normal(&self, shape: &Shape, dtype: DType, mean: f64, std: f64) -> Result<Self::Storage> {
        let cpu = crate::cpu_backend::CpuDevice.rand_normal(shape, dtype, mean, std)?;
        self.storage_from_cpu_storage(&cpu)
    }

    fn synchronize(&self) -> Result<()> {
        self.flush()?;
        self.check_fault()
    }
}

// ─── Block-quantized weights on the device ───────────────────────────────────

/// Rows below which a quantized matmul dequantizes inside the GEMV kernel;
/// larger inputs (prefill) dequantize the weight to a scratch f32 buffer
/// once and run the tiled GEMM.
const QGEMV_MAX_ROWS: usize = 16;

/// A GGUF-block-quantized tensor held on the device in its on-disk format.
pub struct QVulkanStorage {
    inner: VulkanStorage,
    dtype: GgmlDType,
    elem_count: usize,
}

impl std::fmt::Debug for QVulkanStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "QVulkanStorage({:?}, {} elems)", self.dtype, self.elem_count)
    }
}

impl QVulkanStorage {
    fn bytes_for(dtype: GgmlDType, elem_count: usize) -> Result<usize> {
        let bs = dtype.block_size();
        if !elem_count.is_multiple_of(bs) {
            return Err(Error::Msg(format!("vulkan: {elem_count} elements is not a whole number of {dtype:?} blocks")));
        }
        Ok(elem_count / bs * dtype.type_size())
    }

    pub fn zeros(device: &VulkanDevice, elem_count: usize, dtype: GgmlDType) -> Result<Self> {
        let bytes = Self::bytes_for(dtype, elem_count)?;
        let inner = device.zeros_impl(&Shape::from(bytes), DType::U8)?;
        Ok(Self { inner, dtype, elem_count })
    }

    /// Upload raw block bytes.
    pub fn from_bytes(device: &VulkanDevice, dtype: GgmlDType, elem_count: usize, data: &[u8]) -> Result<Self> {
        let bytes = Self::bytes_for(dtype, elem_count)?;
        if data.len() < bytes {
            return Err(Error::Msg(format!("vulkan: {} bytes given for a {dtype:?} tensor needing {bytes}", data.len())));
        }
        let inner = device.alloc(DType::U8, bytes)?;
        unsafe { inner.set_bytes(&data[..bytes]) }?;
        Ok(Self { inner, dtype, elem_count })
    }

    /// Alias `elem_count` quantized elements at `byte_offset` inside a host
    /// mapping (`base_ptr`, `map_len`) through `VK_EXT_external_memory_host`.
    ///
    /// # Safety
    /// `base_ptr` must point to `map_len` readable bytes that remain valid and
    /// unmodified for as long as `keepalive` is alive.
    pub unsafe fn from_host_mapping(
        device: &VulkanDevice,
        dtype: GgmlDType,
        elem_count: usize,
        base_ptr: *const u8,
        map_len: usize,
        byte_offset: usize,
        keepalive: Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<Self> {
        let import_align = device
            .min_imported_host_pointer_alignment()
            .ok_or_else(|| Error::Msg("vulkan: VK_EXT_external_memory_host unavailable".into()))?;
        let align = (page_size() as u64).max(import_align);
        if !align.is_power_of_two() || !(base_ptr as usize).is_multiple_of(align as usize) {
            return Err(Error::Msg(format!(
                "vulkan host import: base pointer {:p} is not aligned to {align}",
                base_ptr
            )));
        }
        if (base_ptr as usize).checked_add(map_len).is_none() {
            return Err(Error::Msg("vulkan host import: mapping address range overflow".into()));
        }
        let bytes = Self::bytes_for(dtype, elem_count)?;
        if bytes == 0 {
            return Err(Error::Msg("vulkan host import: empty tensor".into()));
        }
        let lim = device.limits();
        let off_align = lim.min_storage_offset_align.max(1);
        let t_start = byte_offset as u64;
        let t_end = t_start
            .checked_add(bytes as u64)
            .filter(|&e| e <= map_len as u64)
            .ok_or_else(|| Error::Msg("vulkan host import: tensor range exceeds host mapping".into()))?;
        let chunk_cap = (FOUR_GIB.min(lim.max_storage_range) / align) * align;
        if chunk_cap == 0 {
            return Err(Error::Msg("vulkan host import: maxStorageBufferRange below alignment".into()));
        }
        let fixed_start = (t_start / chunk_cap) * chunk_cap;
        let fixed_end = fixed_start.saturating_add(chunk_cap);
        let tail_end = (map_len as u64 / align) * align;
        let aligned_start = (t_start / align) * align;
        let aligned_end = t_end
            .checked_add(align - 1)
            .map(|v| (v / align) * align)
            .ok_or_else(|| Error::Msg("vulkan host import: aligned tail overflow".into()))?;
        let (chunk_start, chunk_len) = if t_end <= fixed_end && fixed_end <= map_len as u64 {
            (fixed_start, chunk_cap)
        } else if t_end <= tail_end && fixed_start < tail_end && tail_end - fixed_start <= chunk_cap {
            (fixed_start, tail_end - fixed_start)
        } else if aligned_end <= map_len as u64 && aligned_end - aligned_start <= chunk_cap {
            (aligned_start, aligned_end - aligned_start)
        } else {
            return Err(Error::Msg(format!(
                "vulkan host import: aligned range [{aligned_start}, {aligned_end}) exceeds mapping ({map_len}) or chunk cap ({chunk_cap})"
            )));
        };
        let off_in_chunk = t_start - chunk_start;
        let desc_offset = (off_in_chunk / off_align) * off_align;
        let w_byte_off_u64 = off_in_chunk - desc_offset;
        let w_byte_off = u32::try_from(w_byte_off_u64)
            .map_err(|_| Error::Msg("vulkan host import: sub-alignment offset overflow".into()))?;
        if dtype == GgmlDType::F32 && w_byte_off != 0 {
            return Err(Error::Msg(format!(
                "vulkan host import: F32 offset {byte_offset} (sub-alignment {w_byte_off}) is not aligned to {off_align}"
            )));
        }
        let desc_bytes = align_up(w_byte_off_u64 + bytes as u64, 4);
        if desc_offset + desc_bytes > chunk_len || desc_bytes > lim.max_storage_range {
            return Err(Error::Msg(format!(
                "vulkan host import: descriptor range [{desc_offset}, + {desc_bytes}) exceeds chunk ({chunk_len}) or maxStorageBufferRange ({})",
                lim.max_storage_range
            )));
        }
        let chunk = unsafe { device.import_host_chunk(base_ptr, chunk_start, chunk_len, keepalive) }?;
        let inner = VulkanStorage {
            buffer: chunk.buffer,
            alloc: None,
            host_chunk: Some(chunk),
            buf_offset: desc_offset,
            buf_bytes: desc_bytes,
            buf_byte_off: w_byte_off,
            mapped: unsafe { base_ptr.add(byte_offset) as *mut u8 },
            capacity_bytes: bytes,
            dtype: DType::U8,
            numel: bytes,
            device: device.clone(),
        };
        Ok(Self { inner, dtype, elem_count })
    }

    /// Whether this weight aliases a host-mapped buffer instead of a device copy.
    pub fn is_zero_copy(&self) -> bool {
        self.inner.host_chunk.is_some()
    }

    pub fn dtype(&self) -> GgmlDType {
        self.dtype
    }

    pub fn device(&self) -> &VulkanDevice {
        &self.inner.device
    }

    pub fn elem_count(&self) -> usize {
        self.elem_count
    }

    pub fn storage_size_in_bytes(&self) -> usize {
        Self::bytes_for(self.dtype, self.elem_count).unwrap_or(0)
    }

    /// Read the block bytes back to the host.
    pub fn data(&self) -> Result<Vec<u8>> {
        self.inner.get_bytes(self.storage_size_in_bytes())
    }

    /// Dequantize to an f32 storage on the device.
    pub fn dequantize(&self, elem_count: usize) -> Result<VulkanStorage> {
        let out = self.inner.device.alloc(DType::F32, elem_count)?;
        match self.dtype {
            GgmlDType::F32 => {
                let l = Layout::contiguous(elem_count);
                kernels::run_copy_strided(&self.inner.device, 4, self.inner.buf(), out.buf(), elem_count, &l, 0)?;
            }
            _ => kernels::run_dequant(&self.inner.device, self.dtype, self.inner.buf(), out.buf(), elem_count)?,
        }
        Ok(out)
    }

    pub fn grouped_q8_eligible(&self, groups: usize, n: usize, k: usize) -> bool {
        self.dtype == GgmlDType::Q8_0
            && self.inner.buf().byte_off == 0
            && kernels::grouped_q8_eligible(self.device(), groups, n, k)
    }

    pub fn grouped_q8_fwd(&self, shape: &Shape, storage: &VulkanStorage,
        layout: &Layout, groups: usize) -> Result<(VulkanStorage, Shape)> {
        let (n, k) = shape.dims2()?;
        let dev = self.device();
        let rows = match layout.dims() {
            [g, width] if (*g, *width) == (groups, k) => 1,
            [rows, g, width] if (*g, *width) == (groups, k)
                && kernels::precise_prefill_optimized(dev, *rows) => *rows,
            _ => return Err(Error::Msg("vulkan grouped Q8: incompatible shape".into())),
        };
        if storage.dtype != DType::F32 || !dev.same_device(&storage.device)
            || !self.grouped_q8_eligible(groups, n, k) {
            return Err(Error::Msg("vulkan grouped Q8: incompatible input".into()));
        }
        let Some((offset, _)) = layout.contiguous_offsets() else {
            return Err(Error::Msg("vulkan grouped Q8: noncontiguous input".into()));
        };
        let out = dev.alloc(DType::F32, rows * n)?;
        if rows == 1 {
            kernels::run_grouped_q8(dev, storage.buf(), self.inner.buf(), out.buf(), groups, n, k, offset)?;
        } else {
            kernels::run_grouped_q8_prefill(dev, storage.buf(), self.inner.buf(), out.buf(), rows, groups, n, k, offset)?;
        }
        Ok((out, Shape::from((rows, n))))
    }

    /// `x @ W^T` for `x` on the device (f32, contiguous) and this `[n, k]` weight.
    pub fn fwd(&self, self_shape: &Shape, storage: &VulkanStorage, layout: &Layout) -> Result<(VulkanStorage, Shape)> {
        if storage.dtype != DType::F32 {
            return Err(Error::Msg(format!("vulkan qmatmul: input must be f32, got {:?}", storage.dtype)));
        }
        let Some((o1, _)) = layout.contiguous_offsets() else {
            return Err(Error::Msg(format!("vulkan qmatmul: input tensor is not contiguous {layout:?}")));
        };
        let (n, k) = self_shape.dims2()?;
        let src_shape = layout.shape();
        if src_shape.rank() < 2 {
            return Err(Error::Msg(format!("vulkan qmatmul: input has only one dimension {layout:?}")));
        }
        let mut dst_dims = src_shape.dims().to_vec();
        let last_k = dst_dims.pop().unwrap();
        if last_k != k {
            return Err(Error::Msg(format!("vulkan qmatmul: input {layout:?} incompatible with {self_shape:?}")));
        }
        dst_dims.push(n);
        let dst_shape = Shape::from(dst_dims);
        let m = src_shape.elem_count() / k;
        let dev = &self.inner.device;
        let out = dev.alloc(DType::F32, m * n)?;
        let w = self.inner.buf();
        let wide_dot = w.byte_off == 0 && kernels::f64_dot_enabled_on(dev) && (matches!(self.dtype,GgmlDType::Q8_0|GgmlDType::Q4K)
            || (self.dtype == GgmlDType::Q2K && n == 24 && k == 20480));
        if wide_dot {
            if m > QGEMV_MAX_ROWS {
                dev.exec().batch_limit = kernels::PREFILL_MAX_LAUNCHES;
            }
            kernels::run_qgemv_f64(dev, self.dtype, storage.buf(), w, out.buf(), m, n, k, o1, 1)?;
            return Ok((out, dst_shape));
        }
        let coop_mat_on = kernels::coop_mat_enabled_on(dev);
        match self.dtype {
            GgmlDType::F32 => {
                let sa = MatStrides { row: k, col: 1, offset: o1, batch: 0 };
                let sb = MatStrides { row: 1, col: k, offset: 0, batch: 0 };
                kernels::run_matmul_with_precision(dev, storage.buf(), w, out.buf(), (1,m,n,k),sa,sb,kernels::f64_dot_enabled_on(dev))?;
            }
            GgmlDType::F16 | GgmlDType::BF16 if m <= QGEMV_MAX_ROWS => {
                kernels::run_hgemv(dev, self.dtype == GgmlDType::BF16, storage.buf(), w, out.buf(), m, n, k, o1)?;
            }
            _ if m <= QGEMV_MAX_ROWS => {
                kernels::run_qgemv(dev, self.dtype, storage.buf(), w, out.buf(), m, n, k, o1)?;
            }
            GgmlDType::F16 if coop_mat_on => {
                dev.exec().batch_limit = kernels::PREFILL_MAX_LAUNCHES;
                kernels::run_coop_gemm_f16(dev, storage.buf(), w, out.buf(), m, n, k, o1)?;
            }
            dt if coop_mat_on
                && matches!(
                    dt,
                    GgmlDType::Q4_0
                        | GgmlDType::Q4K
                        | GgmlDType::Q5K
                        | GgmlDType::Q6K
                        | GgmlDType::Q8_0
                        | GgmlDType::Q2K
                        | GgmlDType::Q3K
                        | GgmlDType::BF16
                )
                && k % dt.block_size() == 0 =>
            {
                dev.exec().batch_limit = kernels::PREFILL_MAX_LAUNCHES;
                kernels::run_coop_qmm_f16(dev, dt, storage.buf(), w, out.buf(), m, n, k, o1)?;
            }
            dt if !matches!(dt, GgmlDType::F16 | GgmlDType::BF16)
                && k % dt.block_size() == 0
                && dev.limits().supports_workgroup([16, 16, 1]) =>
            {
                dev.exec().batch_limit = kernels::PREFILL_MAX_LAUNCHES;
                let use_f16 = kernels::prefill_fp16_enabled_on(dev);
                kernels::run_qmm_fused(dev, dt, storage.buf(), w, out.buf(), m, n, k, o1, use_f16)?;
            }
            _ => {
                let bytes = n.checked_mul(k).and_then(|v| v.checked_mul(4))
                    .ok_or_else(|| Error::Msg("vulkan qgemm scratch size overflow".into()))?.max(4) as u64;
                let mut scratch = dev.inner.quant_gemm_scratch.lock().unwrap_or_else(|p| p.into_inner());
                // Bound queued activations as well as expanded weights. Keep
                // submission in the recorder, after complete dispatch recording.
                dev.exec().batch_limit = kernels::PREFILL_MAX_LAUNCHES;
                if scratch.as_ref().is_none_or(|s| s.capacity < bytes) {
                    let (buffer, alloc, _) = dev.alloc_raw(bytes)?;
                    let capacity = alloc.size;
                    if let Some(old) = scratch.replace(QuantGemmScratch { buffer, offset: alloc.offset, alloc, capacity }) {
                        // The previous capacity may still be read by queued work.
                        dev.release(old.alloc);
                    }
                }
                let s = scratch.as_ref().unwrap();
                let wf = Buf { buffer: s.buffer, offset: s.offset, bytes: s.capacity, byte_off: 0 };
                // The existing compute->compute barrier orders the previous
                // GEMM's reads before this overwrite, then makes the new
                // dequantized weights visible to GEMM. The recorder still governs submission; no additional copy.
                kernels::run_dequant(dev, self.dtype, w, wf, n * k)?;
                let sa = MatStrides { row: k, col: 1, offset: o1, batch: 0 };
                let sb = MatStrides { row: 1, col: k, offset: 0, batch: 0 };
                kernels::run_matmul_with_precision(dev, storage.buf(), wf, out.buf(), (1,m,n,k), sa,sb,wide_dot)?;
            }
        }
        Ok((out, dst_shape))
    }

    /// Gather rows `ids` of this `[rows, hidden]` table as f32 `[n_ids, hidden]`.
    pub fn embedding(&self, rows: usize, hidden: usize, ids: &VulkanStorage, ids_l: &Layout) -> Result<VulkanStorage> {
        let (ids_s, ids_off) = ids.ids_u32(ids_l)?;
        let n_ids = ids_l.shape().elem_count();
        let dev = &self.inner.device;
        let out = dev.alloc(DType::F32, n_ids * hidden)?;
        match self.dtype {
            GgmlDType::F32 => {
                kernels::run_index_select(dev, false, false, self.inner.buf(), ids_s.buf(), out.buf(), n_ids * hidden, 1, n_ids, hidden, rows, 0, ids_off)?;
            }
            GgmlDType::F16 | GgmlDType::BF16 => {
                kernels::run_hembed(dev, self.dtype == GgmlDType::BF16, self.inner.buf(), ids_s.buf(), out.buf(), n_ids, hidden, rows, ids_off)?;
            }
            _ => kernels::run_qembed(dev, self.dtype, self.inner.buf(), ids_s.buf(), out.buf(), n_ids, hidden, rows, ids_off)?,
        }
        Ok(out)
    }
}

/// Returns `true` when a `VulkanDevice::new` error reflects a loader,
/// instance, enumeration, or end-of-list failure that makes probing higher
/// `gpu_id`s futile.
#[cfg(all(test, feature = "vulkan"))]
pub(crate) fn is_fatal_vulkan_enum_error(msg: &str) -> bool {
    msg.contains("out of range")
        || msg.contains("no physical device")
        || msg.contains("failed to load libvulkan.so")
        || msg.contains("create_instance failed")
        || msg.contains("enumerate_physical_devices failed")
}

/// Probe enumerated Vulkan adapters to find one matching `predicate`,
/// skipping non-compute adapters without panicking.
#[cfg(all(test, feature = "vulkan"))]
pub(crate) fn find_vulkan_device(
    qgemv: Option<kernels::Qgemv>,
    predicate: impl Fn(&VulkanDevice) -> bool,
) -> Option<VulkanDevice> {
    for gpu_id in 0.. {
        let vd = match qgemv {
            Some(k) => VulkanDevice::new_with_qgemv(gpu_id, k),
            None => VulkanDevice::new(gpu_id),
        };
        match vd {
            Ok(d) if predicate(&d) => return Some(d),
            Ok(_) => continue,
            Err(e) => {
                let msg = e.to_string();
                if is_fatal_vulkan_enum_error(&msg) {
                    break;
                }
                if msg.contains("no compute queue") {
                    continue;
                }
                eprintln!("skipping vulkan gpu_id {gpu_id}: {msg}");
            }
        }
    }
    None
}

#[cfg(all(test, feature = "vulkan"))]
mod tests {
    use super::*;
    use crate::{Device, Tensor};

    #[test]
    fn find_vulkan_device_fatal_error_classification() {
        assert!(is_fatal_vulkan_enum_error(
            "vulkan: failed to load libvulkan.so (not found)"
        ));
        assert!(is_fatal_vulkan_enum_error(
            "vulkan: create_instance failed: ERROR_INCOMPATIBLE_DRIVER"
        ));
        assert!(is_fatal_vulkan_enum_error(
            "vulkan: enumerate_physical_devices failed: ERROR_INITIALIZATION_FAILED"
        ));
        assert!(is_fatal_vulkan_enum_error(
            "vulkan: gpu_id 2 out of range (2 physical device(s) available)"
        ));
        assert!(is_fatal_vulkan_enum_error("vulkan: no physical device found"));
        assert!(!is_fatal_vulkan_enum_error(
            "vulkan: device foo has no compute queue"
        ));
        assert!(!is_fatal_vulkan_enum_error(
            "vulkan: create_device on bar failed: ERROR_DEVICE_LOST"
        ));
    }

    /// One device shared by every test in the module (they run on parallel
    /// threads; a context per test is not a real configuration).
    fn device() -> Option<Device> {
        static DEVICE: std::sync::OnceLock<Option<Device>> = std::sync::OnceLock::new();
        DEVICE
            .get_or_init(|| match Device::new_vulkan(0) {
                Ok(d) => Some(d),
                Err(e) => {
                    eprintln!("skipping vulkan test: {e}");
                    None
                }
            })
            .clone()
    }

    fn close(a: &Tensor, b: &Tensor, tol: f32, what: &str) {
        let a: Vec<f32> = a.to_device(&Device::Cpu).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        let b: Vec<f32> = b.flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(a.len(), b.len(), "{what}: length");
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            let d = (x - y).abs();
            let scale = x.abs().max(y.abs()).max(1.0);
            assert!(d <= tol * scale, "{what}: element {i} differs: device {x} vs cpu {y}");
        }
    }

    #[test]
    fn vulkan_model_scoped_precision_policy() -> crate::Result<()> {
        let Some(Device::Vulkan(fast)) = device() else {
            return Ok(());
        };
        if !fast.inner.shader_float64 {
            return Ok(());
        }
        let accurate = fast.with_precise_math()?;
        assert!(!fast.precise_math());
        assert!(accurate.precise_math());
        assert!(Arc::ptr_eq(&fast.inner, &accurate.inner));
        if std::env::var_os("JOSHUA_VULKAN_PREFILL_OPT").is_none() && kernels::native_enabled() {
            // An automatic compact-prefill choice belongs to this model's
            // handle; sharing its queue/allocator must not enable callers.
            assert!(!kernels::precise_prefill_optimized(&fast, 32));
            for rows in [2, 25, 32] {
                assert!(kernels::precise_prefill_optimized(&accurate, rows));
            }
            for rows in [0, 1, 33] {
                assert!(!kernels::precise_prefill_optimized(&accurate, rows));
            }
        }
        let fast_device = Device::Vulkan(fast.clone());
        let accurate_device = Device::Vulkan(accurate);
        assert!(fast_device.same_device(&accurate_device));
        let values: Vec<f32> = (0..64).map(|i| i as f32 / 31.).collect();
        let table = Tensor::from_vec(values, (2, 32), &accurate_device)?;
        let table = crate::quantized::QTensor::quantize(&table, GgmlDType::Q8_0)?;
        // Caller IDs may use the original device handle. The gathered
        // activation must inherit the owning model's policy from its storage.
        let ids = Tensor::new(&[1u32], &fast_device)?;
        let rows = table.embedding(&ids)?;
        let Device::Vulkan(rows_device) = rows.device() else {
            panic!("device transfer")
        };
        assert!(rows_device.precise_math());
        assert!(!fast.precise_math());
        Ok(())
    }

    /// Write f32 to a device buffer and read it back.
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
        assert_eq!(vd.supports_host_memory_import(), lim.host_memory_import_align.is_some());
        assert_eq!(vd.min_imported_host_pointer_alignment(), lim.host_memory_import_align);
        assert_eq!(vd.coop_mat(), lim.coop_mat);
        assert_eq!(vd.vendor_id(), vd.adapter_id().0);

        // Probe every enumerated Vulkan device (including discrete, unified, and llvmpipe).
        let mut probed = 0usize;
        for gpu_id in 0.. {
            let dev_i = match Device::new_vulkan(gpu_id) {
                Ok(d) => d,
                Err(e) if format!("{e}").contains("out of range") => break,
                Err(e) if format!("{e}").contains("no compute queue") => continue,
                Err(e) => panic!("vulkan gpu_id {gpu_id} failed to initialize: {e}"),
            };
            let vdi = dev_i.as_vulkan_device().unwrap();
            let limi = vdi.limits();
            assert!(limi.api_version >= vk::API_VERSION_1_2, "gpu {gpu_id}: api_version");
            assert!(
                limi.min_storage_offset_align >= 1 && limi.min_storage_offset_align.is_power_of_two(),
                "gpu {gpu_id}: min_storage_offset_align"
            );
            assert!(
                limi.subgroup_size == 0 || limi.subgroup_size.is_power_of_two(),
                "gpu {gpu_id}: subgroup_size"
            );
            if let Some(align) = limi.host_memory_import_align {
                assert!(align >= 1 && align.is_power_of_two(), "gpu {gpu_id}: host_memory_import_align");
            }
            if let Some(cm) = limi.coop_mat {
                assert!(cm.m_tile >= 8 && cm.n_tile >= 8 && cm.k_tile >= 8, "gpu {gpu_id}: coop_mat");
                assert!(limi.shader_float16 && limi.storage_buffer_16bit, "gpu {gpu_id}: coop_mat requires f16 and sb16");
            }
            assert_eq!(vdi.supports_host_memory_import(), limi.host_memory_import_align.is_some());
            assert_eq!(vdi.min_imported_host_pointer_alignment(), limi.host_memory_import_align);
            assert_eq!(vdi.coop_mat(), limi.coop_mat);
            assert_eq!(vdi.vendor_id(), vdi.adapter_id().0);
            eprintln!(
                "gpu {gpu_id} ({}, vendor={:#x}): api={}.{}.{} sg={} sg_arith={} f16={} sb16={} off_align={} host_import={:?} coop_mat={:?} int_dot={} unified={}",
                vdi.name(),
                vdi.vendor_id(),
                vk::api_version_major(limi.api_version),
                vk::api_version_minor(limi.api_version),
                vk::api_version_patch(limi.api_version),
                limi.subgroup_size,
                limi.subgroup_arithmetic,
                limi.shader_float16,
                limi.storage_buffer_16bit,
                limi.min_storage_offset_align,
                limi.host_memory_import_align,
                limi.coop_mat,
                limi.int_dot,
                limi.host_unified,
            );
            probed += 1;
        }
        assert!(probed >= 1);
    }

    #[test]
    fn select_coop_mat_prefers_16_then_8_then_first_pow2() {
        let prop = |scope, a, b, c, r, m, n, k| {
            vk::CooperativeMatrixPropertiesKHR::default()
                .scope(scope)
                .a_type(a)
                .b_type(b)
                .c_type(c)
                .result_type(r)
                .m_size(m)
                .n_size(n)
                .k_size(k)
        };
        let f16 = vk::ComponentTypeKHR::FLOAT16;
        let f32 = vk::ComponentTypeKHR::FLOAT32;
        let i8 = vk::ComponentTypeKHR::SINT8;

        // Ignores wrong scope, wrong types, and non-{8,16,32} tile sizes.
        assert_eq!(
            select_coop_mat(&[
                prop(vk::ScopeKHR::WORKGROUP, f16, f16, f32, f32, 16, 16, 16),
                prop(vk::ScopeKHR::SUBGROUP, i8, i8, f32, f32, 16, 16, 16),
                prop(vk::ScopeKHR::SUBGROUP, f16, f16, f16, f16, 16, 16, 16),
                prop(vk::ScopeKHR::SUBGROUP, f16, f16, f32, f32, 12, 16, 16),
            ]),
            None
        );
        // Prefers 16x16x16 even when 8x8x16 and 32x32x16 appear earlier.
        assert_eq!(
            select_coop_mat(&[
                prop(vk::ScopeKHR::SUBGROUP, f16, f16, f32, f32, 32, 32, 16),
                prop(vk::ScopeKHR::SUBGROUP, f16, f16, f32, f32, 8, 8, 16),
                prop(vk::ScopeKHR::SUBGROUP, f16, f16, f32, f32, 16, 16, 16),
            ]),
            Some(CoopMatConfig { m_tile: 16, n_tile: 16, k_tile: 16 })
        );
        // Prefers 8x8x16 over other {8,16,32} shapes.
        assert_eq!(
            select_coop_mat(&[
                prop(vk::ScopeKHR::SUBGROUP, f16, f16, f32, f32, 16, 8, 16),
                prop(vk::ScopeKHR::SUBGROUP, f16, f16, f32, f32, 8, 8, 16),
            ]),
            Some(CoopMatConfig { m_tile: 8, n_tile: 8, k_tile: 16 })
        );
        // Falls back to the first power-of-two tile in {8,16,32}.
        assert_eq!(
            select_coop_mat(&[
                prop(vk::ScopeKHR::SUBGROUP, f16, f16, f32, f32, 64, 16, 16),
                prop(vk::ScopeKHR::SUBGROUP, f16, f16, f32, f32, 16, 8, 32),
                prop(vk::ScopeKHR::SUBGROUP, f16, f16, f32, f32, 8, 32, 16),
            ]),
            Some(CoopMatConfig { m_tile: 16, n_tile: 8, k_tile: 32 })
        );
    }

    #[test]
    fn vulkan_buf_offset_binds_subrange() -> crate::Result<()> {
        let Some(dev) = device() else { return Ok(()) };
        let vd = dev.as_vulkan_device().unwrap();
        let align = vd.limits().min_storage_offset_align.max(16);
        let total_f32 = (align as usize / 4) + 4;
        let storage = vd.alloc(DType::F32, total_f32)?;
        unsafe { std::ptr::write_bytes(storage.mapped, 0, storage.capacity_bytes) };

        let whole = Buf::whole(storage.buffer, storage.capacity_bytes as u64);
        assert_eq!((whole.offset, whole.bytes, whole.byte_off), (0, storage.capacity_bytes as u64, 0));

        // `run_fill` ignores `byte_off`; keep it 0 so this test focuses on descriptor `offset`.
        let base = storage.buf().offset;
        let slice = Buf { buffer: storage.buffer, offset: base + align, bytes: 16, byte_off: 0 };
        assert_eq!(slice.byte_off, 0);
        let fill_bits = 42.5f32.to_bits() as u64;
        kernels::run_fill(vd, 4, slice, 4, &Layout::contiguous(4), fill_bits)?;
        let raw = storage.get_bytes(storage.capacity_bytes)?;
        let vals: Vec<f32> = transmute_bytes(&raw, total_f32);
        let start = align as usize / 4;
        assert!(vals[..start].iter().all(|&v| v == 0.0), "prefix before descriptor offset must be untouched");
        assert_eq!(&vals[start..start + 4], &[42.5; 4], "fill must land at descriptor offset");
        Ok(())
    }

    #[test]
    fn f32_roundtrip_via_tensor() -> crate::Result<()> {
        let Some(dev) = device() else { return Ok(()) };
        let v: Vec<f32> = (0..1000).map(|i| i as f32 * 0.25 - 3.0).collect();
        let t = Tensor::from_vec(v.clone(), 1000, &dev)?;
        let back: Vec<f32> = t.to_device(&Device::Cpu)?.to_vec1()?;
        assert_eq!(v, back);
        Ok(())
    }

    /// Every native kernel agrees with the CPU backend on contiguous,
    /// broadcast, transposed and narrowed views.
    #[test]
    fn vulkan_parity_native() -> crate::Result<()> {
        let Some(dev) = device() else { return Ok(()) };
        let cpu = Device::Cpu;
        let before = kernels::native_exec_count();
        let x = Tensor::arange(0f32, 96f32, &cpu)?.reshape((4, 24))?.affine(0.05, -1.7)?;
        let y = Tensor::arange(0f32, 96f32, &cpu)?.reshape((4, 24))?.affine(-0.03, 0.9)?;
        let xd = x.to_device(&dev)?;
        let yd = y.to_device(&dev)?;

        close(&xd.affine(1.5, -0.25)?, &x.affine(1.5, -0.25)?, 1e-6, "affine");
        close(&xd.exp()?, &x.exp()?, 1e-5, "exp");
        close(&xd.t()?.contiguous()?, &x.t()?.contiguous()?, 0.0, "transpose copy");
        close(&xd.silu()?, &x.silu()?, 1e-5, "silu");
        close(&xd.gelu()?, &x.gelu()?, 1e-5, "gelu");
        close(&xd.gelu_erf()?, &x.gelu_erf()?, 1e-5, "gelu_erf");
        close(&(&xd + &yd)?, &(&x + &y)?, 1e-6, "add");
        close(&xd.broadcast_mul(&yd.narrow(0, 0, 1)?)?, &x.broadcast_mul(&y.narrow(0, 0, 1)?)?, 1e-6, "broadcast mul");
        close(&xd.t()?.broadcast_add(&yd.narrow(1, 3, 1)?.t()?)?, &x.t()?.broadcast_add(&y.narrow(1, 3, 1)?.t()?)?, 1e-6, "strided broadcast add");
        close(&xd.narrow(1, 5, 7)?.sqr()?, &x.narrow(1, 5, 7)?.sqr()?, 1e-6, "narrow sqr");
        close(&xd.abs()?.powf(2.5)?, &x.abs()?.powf(2.5)?, 1e-5, "powf");
        close(&xd.clamp(-0.5f32, 0.5f32)?, &x.clamp(-0.5f32, 0.5f32)?, 0.0, "clamp");
        close(&xd.round()?, &x.round()?, 0.0, "round");

        close(&xd.sum_keepdim(1)?, &x.sum_keepdim(1)?, 1e-5, "sum last");
        close(&xd.max_keepdim(1)?, &x.max_keepdim(1)?, 0.0, "max last");
        close(&xd.min_keepdim(1)?, &x.min_keepdim(1)?, 0.0, "min last");
        close(&xd.sum_keepdim(0)?, &x.sum_keepdim(0)?, 1e-5, "sum dim0 (generic)");
        close(&xd.sum_all()?, &x.sum_all()?, 1e-4, "sum all");
        close(&xd.t()?.sum_keepdim(1)?, &x.t()?.sum_keepdim(1)?, 1e-5, "sum over strided");
        let am: Vec<u32> = xd.argmax(1)?.to_device(&cpu)?.to_vec1()?;
        assert_eq!(am, x.argmax(1)?.to_vec1::<u32>()?, "argmax");

        let mask = xd.gt(&yd)?;
        assert_eq!(mask.to_device(&cpu)?.to_vec2::<u8>()?, x.gt(&y)?.to_vec2::<u8>()?, "gt");
        close(&mask.where_cond(&xd, &yd)?, &x.gt(&y)?.where_cond(&x, &y)?, 0.0, "where");
        let u: Vec<u32> = xd.abs()?.to_dtype(DType::U32)?.to_device(&cpu)?.flatten_all()?.to_vec1()?;
        assert_eq!(u, x.abs()?.to_dtype(DType::U32)?.flatten_all()?.to_vec1::<u32>()?, "cast u32");
        close(&xd.to_dtype(DType::F16)?.to_dtype(DType::F32)?, &x.to_dtype(DType::F16)?.to_dtype(DType::F32)?, 0.0, "f16 round trip");
        close(&xd.to_dtype(DType::BF16)?.to_dtype(DType::F32)?, &x.to_dtype(DType::BF16)?.to_dtype(DType::F32)?, 0.0, "bf16 round trip");
        close(&mask.to_dtype(DType::F32)?, &x.gt(&y)?.to_dtype(DType::F32)?, 0.0, "u8 -> f32");
        let mi: Vec<i64> = xd.to_dtype(DType::I64)?.to_device(&cpu)?.flatten_all()?.to_vec1()?;
        assert_eq!(mi, x.to_dtype(DType::I64)?.flatten_all()?.to_vec1::<i64>()?, "cast i64");

        close(&Tensor::cat(&[&xd, &yd], 1)?, &Tensor::cat(&[&x, &y], 1)?, 0.0, "cat dim1");
        close(&Tensor::cat(&[&xd.narrow(0, 1, 2)?, &yd.narrow(0, 0, 1)?], 0)?, &Tensor::cat(&[&x.narrow(0, 1, 2)?, &y.narrow(0, 0, 1)?], 0)?, 0.0, "cat dim0");
        let m1 = x.gt(&y)?;
        let m2 = x.lt(&y)?;
        let mcat = Tensor::cat(&[&mask.narrow(1, 1, 5)?, &xd.lt(&yd)?.narrow(1, 0, 3)?], 1)?;
        assert_eq!(
            mcat.to_device(&cpu)?.to_vec2::<u8>()?,
            Tensor::cat(&[&m1.narrow(1, 1, 5)?, &m2.narrow(1, 0, 3)?], 1)?.to_vec2::<u8>()?,
            "u8 cat (packed copy)"
        );

        let ids = Tensor::new(&[3u32, 0, 2, 3], &cpu)?;
        close(&xd.index_select(&ids.to_device(&dev)?, 0)?, &x.index_select(&ids, 0)?, 0.0, "index_select dim0");
        close(&xd.index_select(&ids.to_device(&dev)?, 1)?, &x.index_select(&ids, 1)?, 0.0, "index_select dim1");
        let ids64 = Tensor::new(&[1i64, 1, 0], &cpu)?;
        close(&xd.index_select(&ids64.to_device(&dev)?, 0)?, &x.index_select(&ids64, 0)?, 0.0, "index_select i64");
        let gids = Tensor::new(&[[0u32, 5, 23], [1, 1, 2], [22, 0, 7], [3, 4, 5]], &cpu)?;
        close(&xd.gather(&gids.to_device(&dev)?, 1)?, &x.gather(&gids, 1)?, 0.0, "gather");
        let add_ids = Tensor::new(&[1u32, 3, 1], &cpu)?;
        let src = Tensor::arange(0f32, 72f32, &cpu)?.reshape((3, 24))?;
        close(&xd.index_add(&add_ids.to_device(&dev)?, &src.to_device(&dev)?, 0)?, &x.index_add(&add_ids, &src, 0)?, 1e-6, "index_add");
        let sc_ids = Tensor::new(&[[0u32, 1, 2], [3, 2, 1]], &cpu)?;
        let sc_src = Tensor::new(&[[10f32, 11., 12.], [13., 14., 15.]], &cpu)?;
        let base = Tensor::zeros((4, 3), DType::F32, &cpu)?;
        close(&base.to_device(&dev)?.scatter_add(&sc_ids.to_device(&dev)?, &sc_src.to_device(&dev)?, 0)?, &base.scatter_add(&sc_ids, &sc_src, 0)?, 0.0, "scatter_add");
        close(&base.to_device(&dev)?.scatter(&sc_ids.to_device(&dev)?, &sc_src.to_device(&dev)?, 0)?, &base.scatter(&sc_ids, &sc_src, 0)?, 0.0, "scatter");
        // Duplicate ids resolve like the sequential CPU loop (last write wins).
        let dup_ids = Tensor::new(&[[0u32, 1, 1], [0, 1, 1]], &cpu)?;
        close(&base.to_device(&dev)?.scatter(&dup_ids.to_device(&dev)?, &sc_src.to_device(&dev)?, 0)?, &base.scatter(&dup_ids, &sc_src, 0)?, 0.0, "scatter duplicate ids");
        close(&base.to_device(&dev)?.scatter_add(&dup_ids.to_device(&dev)?, &sc_src.to_device(&dev)?, 0)?, &base.scatter_add(&dup_ids, &sc_src, 0)?, 0.0, "scatter_add duplicate ids");
        // An empty contraction is a zero matrix, not whatever the fresh
        // output buffer held.
        let e0 = Tensor::zeros((3, 0), DType::F32, &dev)?;
        let e1 = Tensor::zeros((0, 5), DType::F32, &dev)?;
        close(&e0.matmul(&e1)?, &Tensor::zeros((3, 5), DType::F32, &cpu)?, 0.0, "matmul with K == 0");
        // i64 → f32 keeps the high word.
        let big = Tensor::new(&[4_294_967_296i64, -4_294_967_297, 5, -1], &cpu)?;
        close(&big.to_device(&dev)?.to_dtype(DType::F32)?, &big.to_dtype(DType::F32)?, 0.0, "cast large i64 to f32");
        // An out-of-range id is reported at the next host read-back; the
        // device stays usable afterwards.
        let bad = Tensor::new(&[1u32, 9], &dev)?;
        assert!(xd.index_select(&bad, 0)?.to_device(&cpu).is_err(), "out-of-range index_select must fail");
        // An i64 id beyond u32 (or negative) is out of range, not truncated.
        let big_id = Tensor::new(&[4_294_967_297i64, 1], &dev)?;
        assert!(xd.gather(&big_id.reshape((2, 1))?.broadcast_as((2, 24))?.contiguous()?, 0).and_then(|t| t.to_device(&cpu)).is_err(), "i64 id beyond u32 must fail");
        let neg_id = Tensor::new(&[-1i64, 1], &dev)?;
        assert!(xd.index_select(&neg_id, 0)?.to_device(&cpu).is_err(), "negative i64 id must fail");
        close(&xd.index_select(&ids.to_device(&dev)?, 0)?, &x.index_select(&ids, 0)?, 0.0, "index_select after a fault");

        let a = Tensor::arange(0f32, 24f32 * 40f32, &cpu)?.reshape((24, 40))?.affine(1e-3, -0.4)?;
        let w = Tensor::arange(0f32, 40f32 * 17f32, &cpu)?.reshape((17, 40))?.affine(-2e-3, 0.3)?;
        let (ad, wd) = (a.to_device(&dev)?, w.to_device(&dev)?);
        close(&ad.matmul(&wd.t()?)?, &a.matmul(&w.t()?)?, 1e-4, "gemm NT");
        close(&ad.t()?.contiguous()?.t()?.matmul(&wd.t()?)?, &a.matmul(&w.t()?)?, 1e-4, "gemm NT strided lhs");
        close(&wd.matmul(&ad.t()?)?, &w.matmul(&a.t()?)?, 1e-4, "gemm NT 2");
        let b = Tensor::arange(0f32, 40f32 * 9f32, &cpu)?.reshape((40, 9))?.affine(3e-3, -0.2)?;
        close(&ad.matmul(&b.to_device(&dev)?)?, &a.matmul(&b)?, 1e-4, "gemm NN");
        let q = Tensor::arange(0f32, 2f32 * 3f32 * 40f32, &cpu)?.reshape((2, 3, 1, 40))?.affine(1e-2, -0.5)?;
        let kk = Tensor::arange(0f32, 2f32 * 3f32 * 5f32 * 40f32, &cpu)?.reshape((2, 3, 5, 40))?.affine(-1e-2, 0.2)?;
        close(&q.to_device(&dev)?.matmul(&kk.to_device(&dev)?.transpose(2, 3)?)?, &q.matmul(&kk.transpose(2, 3)?)?, 1e-4, "batched decode attention QK^T");
        let scores = q.matmul(&kk.transpose(2, 3)?)?;
        close(&scores.to_device(&dev)?.matmul(&kk.to_device(&dev)?)?, &scores.matmul(&kk)?, 1e-4, "batched decode attention scores V");
        let row = a.narrow(0, 2, 1)?;
        close(&row.to_device(&dev)?.matmul(&wd.t()?)?, &row.matmul(&w.t()?)?, 1e-4, "gemv NT");
        close(&row.to_device(&dev)?.matmul(&b.to_device(&dev)?)?, &row.matmul(&b)?, 1e-4, "gemv NN");
        let big = Tensor::arange(0f32, 130f32 * 70f32, &cpu)?.reshape((130, 70))?.affine(1e-3, -0.05)?;
        let bw = Tensor::arange(0f32, 70f32 * 131f32, &cpu)?.reshape((131, 70))?.affine(-1e-3, 0.04)?;
        close(&big.to_device(&dev)?.matmul(&bw.to_device(&dev)?.t()?)?, &big.matmul(&bw.t()?)?, 1e-4, "gemm edges");

        let z = Tensor::zeros((3, 5), DType::F32, &dev)?;
        close(&z, &Tensor::zeros((3, 5), DType::F32, &cpu)?, 0.0, "zeros");
        close(&xd.copy()?, &x, 0.0, "clone");
        let o = Tensor::ones((2, 7), DType::F32, &dev)?;
        close(&o, &Tensor::ones((2, 7), DType::F32, &cpu)?, 0.0, "ones (fill)");

        let n = kernels::native_exec_count() - before;
        eprintln!("vulkan parity: {n} native kernel launches, {} fallbacks", kernels::fallback_count());
        assert!(n >= 40, "native kernels must actually run (got {n})");
        Ok(())
    }

    /// Block-quantized weights: dequantize, GEMV, GEMM and embedding gather
    /// on the device match candle's CPU reference for every block format.
    #[test]
    fn vulkan_quantized_parity() -> crate::Result<()> {
        use crate::quantized::{GgmlDType, QMatMul, QTensor};
        let Some(dev) = device() else { return Ok(()) };
        let cpu = Device::Cpu;
        let (n, k) = (12usize, 512usize);
        let w = Tensor::arange(0f32, (n * k) as f32, &cpu)?.reshape((n, k))?.affine(7e-4, -2.1)?.sin()?;
        let x1 = Tensor::arange(0f32, k as f32, &cpu)?.reshape((1, k))?.affine(3e-3, -0.7)?.cos()?;
        let xm = Tensor::arange(0f32, (40 * k) as f32, &cpu)?.reshape((40, k))?.affine(1e-3, -0.9)?.sin()?;
        for dtype in [
            GgmlDType::F32,
            GgmlDType::F16,
            GgmlDType::BF16,
            GgmlDType::Q8_0,
            GgmlDType::Q8_1,
            GgmlDType::Q4_0,
            GgmlDType::Q4_1,
            GgmlDType::Q5_0,
            GgmlDType::Q5_1,
            GgmlDType::Q2K,
            GgmlDType::Q3K,
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
            GgmlDType::Q8K,
        ] {
            let q_cpu = QTensor::quantize(&w, dtype)?;
            let bytes = q_cpu.data()?.into_owned();
            let q_dev = QTensor::new(crate::quantized::QStorage::from_data(std::borrow::Cow::Borrowed(&bytes), &dev, dtype)?, (n, k))?;
            let what = format!("{dtype:?}");
            close(&q_dev.dequantize(&dev)?, &q_cpu.dequantize(&cpu)?, 1e-6, &format!("{what} dequantize"));
            assert_eq!(q_dev.data()?.into_owned(), bytes, "{what} data round trip");
            let w_ref = q_cpu.dequantize(&cpu)?;
            let mm_cpu = QMatMul::from_qtensor(q_cpu)?;
            let mm_dev = QMatMul::from_qtensor(q_dev)?;
            use crate::Module;
            let ref1 = x1.matmul(&w_ref.t()?)?;
            let refm = xm.matmul(&w_ref.t()?)?;
            let dev1 = mm_dev.forward(&x1.to_device(&dev)?)?;
            let devm = mm_dev.forward(&xm.to_device(&dev)?)?;
            let vd = dev.as_vulkan_device().unwrap();
            let int8_gemv = matches!(
                vd.limits().qgemv,
                kernels::Qgemv::SubgroupInt8 | kernels::Qgemv::MaliInt8 { .. }
            );
            let fp16_gemm = kernels::coop_mat_enabled_on(vd)
                && matches!(
                    dtype,
                    GgmlDType::F16
                        | GgmlDType::BF16
                        | GgmlDType::Q4_0
                        | GgmlDType::Q4K
                        | GgmlDType::Q5K
                        | GgmlDType::Q6K
                        | GgmlDType::Q8_0
                        | GgmlDType::Q2K
                        | GgmlDType::Q3K
                );
            if !int8_gemv {
                close(&dev1, &ref1, 1e-4, &format!("{what} gemv vs f32"));
            }
            if !fp16_gemm {
                close(&devm, &refm, 1e-4, &format!("{what} gemm vs f32"));
            } else {
                // Hardware coop_mat (NVIDIA Tensor Core / Intel XMX) stages inputs in FP16
                // (OpFConvert rounding on unscaled k=512 sin/cos can differ slightly from CPU f16/f32).
                let round_f16 = |t: &Tensor| -> crate::Result<Tensor> {
                    let v: Vec<f32> = t
                        .flatten_all()?
                        .to_vec1::<f32>()?
                        .into_iter()
                        .map(|x| half::f16::from_f32(x).to_f32())
                        .collect();
                    Tensor::from_vec(v, t.shape(), &cpu)
                };
                let refm_f16 = round_f16(&xm)?.matmul(&round_f16(&w_ref)?.t()?)?;
                close(&devm, &refm_f16, 1e-3, &format!("{what} coop_mat gemm vs f16_ref"));
                close(&devm, &refm, 3e-3, &format!("{what} coop_mat gemm vs f32"));
            }
            close(&dev1, &mm_cpu.forward(&x1)?, 2e-2, &format!("{what} gemv vs cpu"));
            close(&devm, &mm_cpu.forward(&xm)?, 2e-2, &format!("{what} gemm vs cpu"));
            let ids = Tensor::new(&[3u32, 0, 11, 3], &cpu)?;
            close(&mm_dev.embedding(&ids.to_device(&dev)?)?, &mm_cpu.embedding(&ids)?, 1e-6, &format!("{what} embedding"));
        }
        Ok(())
    }

    /// Many small allocations and frees exercise the sub-allocator and the
    /// deferred release of buffers referenced by an open batch.
    #[test]
    fn vulkan_allocator_churn() -> crate::Result<()> {
        let Some(dev) = device() else { return Ok(()) };
        let cpu = Device::Cpu;
        let mut acc = Tensor::zeros((64, 64), DType::F32, &dev)?;
        let mut acc_cpu = Tensor::zeros((64, 64), DType::F32, &cpu)?;
        for i in 0..300 {
            let t = Tensor::full(i as f32 * 0.01, (64, 64), &dev)?;
            let tc = Tensor::full(i as f32 * 0.01, (64, 64), &cpu)?;
            acc = (acc + t.exp()?)?;
            acc_cpu = (acc_cpu + tc.exp()?)?;
            if i % 97 == 0 {
                // A large tensor forces a dedicated block.
                let big = Tensor::ones((1024, 1024), DType::F32, &dev)?;
                acc = acc.broadcast_add(&big.sum_all()?.affine(1e-6, 0.0)?)?;
                acc_cpu = acc_cpu.broadcast_add(&Tensor::ones((1024, 1024), DType::F32, &cpu)?.sum_all()?.affine(1e-6, 0.0)?)?;
            }
        }
        close(&acc, &acc_cpu, 1e-4, "allocator churn");
        Ok(())
    }

    /// Repeated prefill GEMMs must not retain one f32 weight matrix per
    /// dispatch. Alternate weights and grow scratch while old work is queued.
    #[test]
    fn vulkan_quantized_gemm_reuses_bounded_scratch() -> crate::Result<()> {
        use crate::quantized::{QMatMul, QStorage, QTensor};
        use crate::Module;
        let vk = VulkanDevice::new(0)?;
        let weak = Arc::downgrade(&vk.inner);
        {
            let dev = Device::Vulkan(vk.clone());
            let x = Tensor::arange(0f32, (192 * 512) as f32, &Device::Cpu)?
                .affine(0.003, -1.0)?.sin()?.reshape((192, 512))?.to_device(&dev)?;
            let mut matrices = Vec::new();
            let mut expected = Vec::new();
            for (n, scale) in [(513, 0.002), (1024, 0.005)] {
                let w = Tensor::arange(0f32, (n * 512) as f32, &Device::Cpu)?
                    .affine(scale, -0.5)?.cos()?.reshape((n, 512))?;
                let q = QTensor::quantize(&w, GgmlDType::Q8_0)?;
                let q = QTensor::new(QStorage::from_data(q.data()?, &dev, GgmlDType::Q8_0)?, (n, 512))?;
                let w_deq = q.dequantize(&Device::Cpu)?;
                let ref_f32 = x.matmul(&q.dequantize(&dev)?.t()?)?;
                let mm = QMatMul::from_qtensor(q)?;
                if kernels::coop_mat_enabled_on(&vk) {
                    let round_f16 = |t: &Tensor| -> crate::Result<Tensor> {
                        let v: Vec<f32> = t
                            .to_device(&Device::Cpu)?
                            .flatten_all()?
                            .to_vec1::<f32>()?
                            .into_iter()
                            .map(|x| half::f16::from_f32(x).to_f32())
                            .collect();
                        Tensor::from_vec(v, t.shape(), &Device::Cpu)
                    };
                    let ref_f16 = round_f16(&x)?.matmul(&round_f16(&w_deq)?.t()?)?;
                    let single = mm.forward(&x)?;
                    close(&single, &ref_f16, 5e-4, "coop_mat Q8_0 vs f16_ref");
                    expected.push(single.flatten_all()?.to_vec1::<f32>()?);
                } else {
                    expected.push(ref_f32.flatten_all()?.to_vec1::<f32>()?);
                }
                matrices.push(mm);
            }
            vk.flush()?;
            let before = vk.memory_stats();
            let mut retained = Vec::new();
            // 512 dispatches: exercise the bounded prefill submission limit.
            // The old path retains 384 MiB of expanded matrices here.
            for i in 0..256 {
                let out = matrices[i % 2].forward(&x)?;
                if i < 2 || i >= 254 { retained.push((i % 2, out)); }
            }
            let queued = vk.memory_stats();
            assert_eq!(vk.exec().batch_limit, kernels::PREFILL_MAX_LAUNCHES);
            assert!(queued.0 <= before.0 + CHUNK_BYTES, "unbounded reservations: {before:?} -> {queued:?}");
            assert!(queued.1 <= before.1 + (192 << 20), "expanded matrices retained: {before:?} -> {queued:?}");
            for (which, out) in retained {
                let actual = out.flatten_all()?.to_vec1::<f32>()?;
                assert_eq!(actual, expected[which], "scratch overwrite changed queued output");
            }
            vk.flush()?;
            assert_eq!(before, vk.memory_stats(), "scratch must retire at host readback");
            assert_eq!(vk.exec().batch_limit, kernels::MAX_LAUNCHES, "readback must restore decode batching");
            // Leave scratch queued again: dropping the device must not leak a
            // self-owning VulkanStorage through the cache.
            drop(matrices[0].forward(&x)?);
        }
        drop(vk);
        assert!(weak.upgrade().is_none(), "scratch owns its device in an Arc cycle");
        Ok(())
    }

    #[test]
    fn vulkan_allocation_keeps_pending_arguments_alive() -> crate::Result<()> {
        let vk = VulkanDevice::new(0)?;
        let temporary = vk.alloc(DType::F32, 1)?;
        kernels::run_fill(&vk, 4, temporary.buf(), 1, &Layout::contiguous(1), 0)?;
        drop(temporary);
        // Allocation can happen after raw arguments have been prepared. It
        // must not submit and destroy their deferred owners at chunk pressure.
        for _ in 0..33 {
            drop(vk.alloc(DType::U8, 4 << 20)?);
        }
        assert!(vk.exec().is_recording(), "allocation submitted pending arguments");
        assert_eq!(vk.exec().pending_garbage_len(), 34, "allocation retired prepared buffers");
        vk.flush()?;
        Ok(())
    }

    #[test]
    fn vulkan_quantized_gemm_scratch_is_shared_safely_between_threads() -> crate::Result<()> {
        use crate::quantized::{QMatMul, QStorage, QTensor};
        use crate::Module;
        let vk = VulkanDevice::new(0)?;
        let dev = Device::Vulkan(vk.clone());
        let x = Tensor::arange(0f32, (32 * 512) as f32, &Device::Cpu)?
            .affine(0.001, -0.5)?.sin()?.reshape((32, 512))?.to_device(&dev)?;
        let mut jobs = Vec::new();
        let barrier = Arc::new(std::sync::Barrier::new(2));
        for scale in [0.002, 0.005] {
            let w = Tensor::arange(0f32, (512 * 512) as f32, &Device::Cpu)?
                .affine(scale, -1.0)?.cos()?.reshape((512, 512))?;
            let q = QTensor::quantize(&w, GgmlDType::Q8_0)?;
            let q = QTensor::new(QStorage::from_data(q.data()?, &dev, GgmlDType::Q8_0)?, (512, 512))?;
            let w_deq = q.dequantize(&Device::Cpu)?;
            let ref_f32 = x.matmul(&q.dequantize(&dev)?.t()?)?;
            let mm = QMatMul::from_qtensor(q)?;
            let expected = if kernels::coop_mat_enabled_on(&vk) {
                let round_f16 = |t: &Tensor| -> crate::Result<Tensor> {
                    let v: Vec<f32> = t
                        .to_device(&Device::Cpu)?
                        .flatten_all()?
                        .to_vec1::<f32>()?
                        .into_iter()
                        .map(|x| half::f16::from_f32(x).to_f32())
                        .collect();
                    Tensor::from_vec(v, t.shape(), &Device::Cpu)
                };
                let ref_f16 = round_f16(&x)?.matmul(&round_f16(&w_deq)?.t()?)?;
                let single = mm.forward(&x)?;
                close(&single, &ref_f16, 5e-4, "coop_mat concurrent Q8_0 vs f16_ref");
                single.flatten_all()?.to_vec1::<f32>()?
            } else {
                ref_f32.flatten_all()?.to_vec1::<f32>()?
            };
            jobs.push((mm, expected));
        }
        let threads: Vec<_> = jobs.into_iter().map(|(mm, expected)| {
            let x = x.clone(); let barrier = barrier.clone();
            std::thread::spawn(move || -> crate::Result<()> {
                barrier.wait();
                for _ in 0..32 {
                    let out = mm.forward(&x)?.flatten_all()?.to_vec1::<f32>()?;
                    assert_eq!(out, expected, "concurrent projection overwrote scratch");
                }
                Ok(())
            })
        }).collect();
        for t in threads { t.join().unwrap()?; }
        Ok(())
    }

    /// Importance-weighted quantization on the device yields the CPU's blocks.
    #[test]
    fn vulkan_imatrix_quantize() -> crate::Result<()> {
        let Some(dev) = device() else { return Ok(()) };
        let cpu = Device::Cpu;
        let x = Tensor::arange(0f32, 512f32, &cpu)?.affine(0.01, -2.0)?.reshape((2, 256))?;
        let w: Vec<f32> = (0..256).map(|i| 1.0 + (i % 7) as f32).collect();
        for dtype in [GgmlDType::Q4K, GgmlDType::Q6K] {
            let q_cpu = crate::quantized::QTensor::quantize_imatrix(&x, &w, dtype)?;
            let q_dev = crate::quantized::QTensor::quantize_imatrix(&x.to_device(&dev)?, &w, dtype)?;
            assert_eq!(q_cpu.data()?.as_ref(), q_dev.data()?.as_ref(), "{dtype:?}: imatrix blocks");
            let q_onto = crate::quantized::QTensor::quantize_imatrix_onto(&x, &w, dtype, &dev)?;
            assert_eq!(q_cpu.data()?.as_ref(), q_onto.data()?.as_ref(), "{dtype:?}: imatrix blocks (onto)");
        }
        Ok(())
    }

    /// A fault raised by one thread's launch is reported to that thread only:
    /// a thread doing valid work on the same device never sees it.
    #[test]
    fn vulkan_fault_is_per_thread() -> crate::Result<()> {
        let Some(dev) = device() else { return Ok(()) };
        let cpu = Device::Cpu;
        let x = Tensor::arange(0f32, 32f32, &cpu)?.reshape((4, 8))?.to_device(&dev)?;
        let bad = Tensor::new(&[1u32, 9], &dev)?;
        let good = Tensor::new(&[1u32, 3], &dev)?;
        let faulty = std::thread::spawn({
            let (x, bad, cpu) = (x.clone(), bad.clone(), cpu.clone());
            move || (0..20).all(|_| x.index_select(&bad, 0).and_then(|t| t.to_device(&cpu)).is_err())
        });
        let clean = std::thread::spawn({
            let (x, good, cpu) = (x.clone(), good.clone(), cpu.clone());
            move || (0..200).all(|_| x.index_select(&good, 0).and_then(|t| t.to_device(&cpu)).is_ok())
        });
        assert!(faulty.join().unwrap(), "the faulting thread must see its error every time");
        assert!(clean.join().unwrap(), "the clean thread must never see another thread's fault");
        Ok(())
    }

    /// A thread that exits with a faulting launch still in flight does not
    /// hand its fault to the next owner of its slot.
    #[test]
    fn vulkan_fault_slot_is_drained_on_thread_exit() -> crate::Result<()> {
        let Some(dev) = device() else { return Ok(()) };
        let cpu = Device::Cpu;
        let x = Tensor::arange(0f32, 32f32, &cpu)?.reshape((4, 8))?.to_device(&dev)?;
        let bad = Tensor::new(&[1u32, 9], &dev)?;
        let good = Tensor::new(&[1u32, 3], &dev)?;
        for _ in 0..4 {
            std::thread::spawn({
                let (x, bad) = (x.clone(), bad.clone());
                // Launch and drop without any read-back, then exit.
                move || drop(x.index_select(&bad, 0))
            })
            .join()
            .unwrap();
            let clean = std::thread::spawn({
                let (x, good, cpu) = (x.clone(), good.clone(), cpu.clone());
                move || (0..20).all(|_| x.index_select(&good, 0).and_then(|t| t.to_device(&cpu)).is_ok())
            });
            assert!(clean.join().unwrap(), "a recycled slot must come back clean");
        }
        Ok(())
    }

    /// A quantized matmul with a small, block-aligned inner dimension runs
    /// `xs` quantized per 32 values as `k_quant_x8` does (llama.cpp's
    /// `quantize_row_q8_0`) and dequantized again: `d · round(x / d)`.
    fn q8_round_trip(xs: &[f32]) -> Vec<f32> {
        xs.chunks(32)
            .flat_map(|b| {
                let amax = b.iter().fold(0f32, |a, v| a.max(v.abs()));
                let d = amax / 127.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                b.iter().map(move |v| d * (v * id).round()).collect::<Vec<_>>()
            })
            .collect()
    }

    /// Every quantized-GEMV kernel — the generic one, the Mali one and its
    /// int8 form (with the hardware dot product when the device has it, and
    /// the polyfill), forced here whatever the device — matches a CPU reference for every
    /// block format, with `N` off the Mali kernel's 16-column tiles and
    /// every `M` up to the GEMV limit (partial 4-row slices included).
    #[test]
    fn vulkan_qgemv_kernels_match_cpu() -> crate::Result<()> {
        use crate::backend::{BackendDevice, BackendStorage};
        use crate::quantized::{GgmlDType, QTensor};
        let Some(dev) = device() else { return Ok(()) };
        let Device::Vulkan(vd) = &dev else { unreachable!() };
        let cpu = Device::Cpu;
        let (n, k) = (37usize, 512usize);
        let w = Tensor::arange(0f32, (n * k) as f32, &cpu)?.reshape((n, k))?.affine(7e-4, -2.1)?.sin()?;
        let x = Tensor::arange(0f32, ((QGEMV_MAX_ROWS + 1) * k) as f32, &cpu)?.affine(1.3e-3, -0.9)?.cos()?;
        let xv: Vec<f32> = x.to_vec1()?;
        for dtype in [
            GgmlDType::Q8_0,
            GgmlDType::Q8_1,
            GgmlDType::Q4_0,
            GgmlDType::Q4_1,
            GgmlDType::Q5_0,
            GgmlDType::Q5_1,
            GgmlDType::Q2K,
            GgmlDType::Q3K,
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
            GgmlDType::Q8K,
        ] {
            let q = QTensor::quantize(&w, dtype)?;
            let wref = q.dequantize(&cpu)?;
            let bytes = q.data()?.into_owned();
            let wbuf = vd.storage_from_slice(&bytes)?;
            let xbuf = vd.storage_from_slice(&xv)?;
            let mut variants = vec![kernels::Qgemv::Generic, kernels::Qgemv::CubeCl, kernels::Qgemv::CubeClExpanded, kernels::Qgemv::Mali, kernels::Qgemv::MaliInt8 { hw_dot: false }];
            if vd.limits().int_dot {
                variants.push(kernels::Qgemv::MaliInt8 { hw_dot: true });
            }
            let wv: Vec<f32> = wref.flatten_all()?.to_vec1()?;
            for kernel in variants {
                for rows in [1usize, 2, 3, 4, 5, 7, 8, QGEMV_MAX_ROWS] {
                    // Offset the activations by one row to exercise `xoff`.
                    let out = vd.alloc(DType::F32, rows * n)?;
                    kernels::run_qgemv_with(vd, kernel, dtype, xbuf.buf(), wbuf.buf(), out.buf(), rows, n, k, k)?;
                    let got = match out.to_cpu_storage()? {
                        crate::CpuStorage::F32(v) => Tensor::from_vec(v, (rows, n), &cpu)?,
                        _ => unreachable!(),
                    };
                    let xr = x.narrow(0, k, rows * k)?;
                    let want = match kernel {
                        // The int8 kernel sees the activations as llama.cpp's
                        // Q8_0 rounding leaves them: compare with exactly that.
                        kernels::Qgemv::MaliInt8 { .. } => {
                            let xq = q8_round_trip(&xr.to_vec1()?);
                            let mut c = vec![0f32; rows * n];
                            for r in 0..rows {
                                for j in 0..n {
                                    c[r * n + j] = (0..k).map(|i| xq[r * k + i] as f64 * wv[j * k + i] as f64).sum::<f64>() as f32;
                                }
                            }
                            Tensor::from_vec(c, (rows, n), &cpu)?
                        }
                        _ => xr.reshape((rows, k))?.matmul(&wref.t()?)?,
                    };
                    // The int8 path is checked against its own exact
                    // reference, so it is held tighter (it agrees within 2e-6).
                    let tol = if matches!(kernel, kernels::Qgemv::MaliInt8 { .. }) { 1e-5 } else { 1e-4 };
                    close(&got, &want, tol, &format!("{kernel:?} {dtype:?} m={rows}"));
                }
            }
        }
        Ok(())
    }

    /// the fused GEMV (m <= 16) and the dequantize + GEMM branch (m > 16)
    /// and matches the CPU on both.
    #[test]
    fn vulkan_quantized_matmul_small_k() -> crate::Result<()> {
        use crate::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
        use crate::Module;
        let Some(dev) = device() else { return Ok(()) };
        let vd = dev.as_vulkan_device().unwrap();
        let cpu = Device::Cpu;
        let (n, k) = (5usize, 96usize);
        let w = Tensor::arange(0f32, (n * k) as f32, &cpu)?.affine(0.01, -0.3)?.reshape((n, k))?;
        let q_cpu = QTensor::quantize(&w, GgmlDType::Q8_0)?;
        let q_dev = QTensor::new(QStorage::from_data(q_cpu.data()?, &dev, GgmlDType::Q8_0)?, (n, k))?;
        let (mm_cpu, mm_dev) = (QMatMul::from_qtensor(q_cpu)?, QMatMul::from_qtensor(q_dev)?);
        let tol = if matches!(vd.limits().qgemv, kernels::Qgemv::SubgroupInt8 | kernels::Qgemv::MaliInt8 { .. }) {
            5e-3
        } else {
            2e-3
        };
        for m in [1usize, 20] {
            let x = Tensor::arange(0f32, (m * k) as f32, &cpu)?.affine(0.002, -0.1)?.reshape((m, k))?;
            close(&mm_dev.forward(&x.to_device(&dev)?)?, &mm_cpu.forward(&x)?, tol, "quantized matmul k=96");
        }
        Ok(())
    }

    #[cfg(unix)]
    struct AnonMap {
        ptr: *mut u8,
        len: usize,
        on_drop: Option<Arc<std::sync::atomic::AtomicBool>>,
    }

    #[cfg(unix)]
    unsafe impl Send for AnonMap {}
    #[cfg(unix)]
    unsafe impl Sync for AnonMap {}

    #[cfg(unix)]
    impl AnonMap {
        fn new(len: usize, fill: u8) -> Self {
            Self::new_with_flag(len, fill, None)
        }

        fn new_with_flag(len: usize, fill: u8, on_drop: Option<Arc<std::sync::atomic::AtomicBool>>) -> Self {
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            assert_ne!(ptr, libc::MAP_FAILED, "anonymous mmap failed");
            let ptr = ptr as *mut u8;
            unsafe { std::ptr::write_bytes(ptr, fill, len) };
            Self { ptr, len, on_drop }
        }

        fn write_at(&self, offset: usize, bytes: &[u8]) {
            assert!(offset + bytes.len() <= self.len);
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr.add(offset), bytes.len()) };
        }
    }

    #[cfg(unix)]
    impl Drop for AnonMap {
        fn drop(&mut self) {
            unsafe { libc::munmap(self.ptr as *mut libc::c_void, self.len) };
            if let Some(flag) = &self.on_drop {
                flag.store(true, std::sync::atomic::Ordering::Release);
            }
        }
    }

    fn raw_bytes_for(dtype: GgmlDType, n: usize, k: usize) -> Vec<u8> {
        let cpu = Device::Cpu;
        if dtype == GgmlDType::Iq2Xxs {
            let nblk = (n * k) / dtype.block_size();
            let mut out = Vec::with_capacity(nblk * dtype.type_size());
            let d = half::f16::from_f32(0.25).to_le_bytes();
            for b in 0..nblk {
                out.extend_from_slice(&d);
                for j in 0..64 {
                    out.push(((b * 37 + j * 13 + 7) & 0xff) as u8);
                }
            }
            return out;
        }
        let w = Tensor::arange(0f32, (n * k) as f32, &cpu)
            .unwrap()
            .reshape((n, k))
            .unwrap()
            .affine(7e-4, -2.1)
            .unwrap()
            .sin()
            .unwrap();
        crate::quantized::QTensor::quantize(&w, dtype)
            .unwrap()
            .data()
            .unwrap()
            .into_owned()
    }

    #[cfg(unix)]
    #[test]
    fn vulkan_zero_copy_host_mapping_parity_and_subalignment() -> crate::Result<()> {
        let Some(vd_val) = find_vulkan_device(None, |d| d.supports_host_memory_import()) else {
            eprintln!("skipping zero-copy test: no Vulkan adapter with VK_EXT_external_memory_host");
            return Ok(());
        };
        let dev = Device::Vulkan(vd_val);
        let vd = dev.as_vulkan_device().unwrap();
        eprintln!("running vulkan_zero_copy_host_mapping_parity_and_subalignment on gpu_id={} ({})", vd.gpu_id, vd.name());
        assert!(zero_copy_enabled());

        let cpu = Device::Cpu;
        let (n, k) = (12usize, 512usize);
        let x1 = Tensor::arange(0f32, k as f32, &cpu)?.reshape((1, k))?.affine(3e-3, -0.7)?.cos()?;
        let xm = Tensor::arange(0f32, (20 * k) as f32, &cpu)?.reshape((20, k))?.affine(1e-3, -0.9)?.sin()?;
        let x1_dev = x1.to_device(&dev)?;
        let xm_dev = xm.to_device(&dev)?;
        let ids = Tensor::new(&[3u32, 0, 11, 3], &dev)?;
        let off_align = vd.limits().min_storage_offset_align;
        let page = page_size();
        let mut saw_nonzero_byte_off = false;

        for dtype in [GgmlDType::Q4K, GgmlDType::Q8_0, GgmlDType::F16, GgmlDType::Iq2Xxs] {
            let bytes = raw_bytes_for(dtype, n, k);
            let uploaded = QVulkanStorage::from_bytes(vd, dtype, n * k, &bytes)?;
            let mm_ref = crate::quantized::QMatMul::from_qtensor(crate::quantized::QTensor::new(
                crate::quantized::QStorage::Vulkan(uploaded),
                (n, k),
            )?)?;
            let ref_dq = Tensor::from_storage(
                crate::Storage::Vulkan(
                    QVulkanStorage::from_bytes(vd, dtype, n * k, &bytes)?.dequantize(n * k)?,
                ),
                (n, k),
                crate::op::BackpropOp::none(),
                false,
            )
            .to_device(&cpu)?;
            let ref_m1 = {
                use crate::Module;
                mm_ref.forward(&x1_dev)?.to_device(&cpu)?
            };
            let ref_mm = {
                use crate::Module;
                mm_ref.forward(&xm_dev)?.to_device(&cpu)?
            };
            let ref_emb = mm_ref.embedding(&ids)?.to_device(&cpu)?;

            // Test aligned (0), non-256 (32), and non-4/non-16 (34) offsets.
            for off in [0usize, 32, 34] {
                let map_len = (off + bytes.len()).div_ceil(page).max(1) * page;
                let map = Arc::new(AnonMap::new(map_len, 0xA5));
                map.write_at(off, &bytes);
                let zc = unsafe {
                    QVulkanStorage::from_host_mapping(
                        vd,
                        dtype,
                        n * k,
                        map.ptr,
                        map.len,
                        off,
                        map.clone(),
                    )?
                };
                assert!(zc.is_zero_copy(), "{dtype:?} off={off} must be zero-copy");
                if (off as u64) % off_align != 0 {
                    assert_ne!(zc.inner.buf().byte_off, 0, "{dtype:?} off={off} must exercise w_byte_off");
                    saw_nonzero_byte_off = true;
                } else {
                    assert_eq!(zc.inner.buf().byte_off, 0);
                }
                assert_eq!(zc.data()?, bytes, "{dtype:?} off={off} data()");

                let dq = Tensor::from_storage(
                    crate::Storage::Vulkan(zc.dequantize(n * k)?),
                    (n, k),
                    crate::op::BackpropOp::none(),
                    false,
                );
                let mm_zc = crate::quantized::QMatMul::from_qtensor(crate::quantized::QTensor::new(
                    crate::quantized::QStorage::Vulkan(zc),
                    (n, k),
                )?)?;
                use crate::Module;
                let got_m1 = mm_zc.forward(&x1_dev)?;
                let got_mm = mm_zc.forward(&xm_dev)?;
                let got_emb = mm_zc.embedding(&ids)?;
                close(&dq, &ref_dq, 1e-5, &format!("{dtype:?} off={off} dequantize"));
                close(&got_m1, &ref_m1, 1e-5, &format!("{dtype:?} off={off} gemv"));
                close(&got_mm, &ref_mm, 1e-5, &format!("{dtype:?} off={off} gemm"));
                close(&got_emb, &ref_emb, 1e-5, &format!("{dtype:?} off={off} embedding"));
            }
        }
        assert!(saw_nonzero_byte_off, "test must exercise non-zero w_byte_off");

        // F32 at a sub-aligned offset must decline cleanly (upload fallback).
        let f32_bytes = raw_bytes_for(GgmlDType::F32, 4, 32);
        let map = Arc::new(AnonMap::new(page * 2, 0xA5));
        let bad_off = if off_align >= 4 { 2usize } else { 1usize };
        map.write_at(bad_off, &f32_bytes);
        let res = unsafe {
            QVulkanStorage::from_host_mapping(vd, GgmlDType::F32, 4 * 32, map.ptr, map.len, bad_off, map.clone())
        };
        if off_align > 1 {
            assert!(res.is_err(), "sub-aligned F32 must decline host import");
        }
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn vulkan_zero_copy_tail_exceeding_mmap_declines_cleanly() -> crate::Result<()> {
        let Some(vd_val) = find_vulkan_device(None, |d| d.supports_host_memory_import()) else {
            eprintln!("skipping zero-copy tail test: no Vulkan adapter with VK_EXT_external_memory_host");
            return Ok(());
        };
        let vd = &vd_val;
        eprintln!("running vulkan_zero_copy_tail_exceeding_mmap_declines_cleanly on gpu_id={} ({})", vd.gpu_id, vd.name());
        let align = vd.min_imported_host_pointer_alignment().unwrap().max(page_size() as u64) as usize;
        // Allocate two full aligned pages so the underlying memory exists,
        // while claiming map_len ends 100 bytes into the second page.
        let map = Arc::new(AnonMap::new(align * 2, 0));
        let claimed_len = align + 100;
        let bytes = raw_bytes_for(GgmlDType::F16, 1, 32); // 64 bytes
        map.write_at(align, &bytes);
        let err = unsafe {
            QVulkanStorage::from_host_mapping(
                vd,
                GgmlDType::F16,
                32,
                map.ptr,
                claimed_len,
                align,
                map.clone(),
            )
        };
        assert!(err.is_err(), "page-rounded tail exceeding map_len must return Err");
        // Also decline when the tensor itself runs past map_len.
        let oob = unsafe {
            QVulkanStorage::from_host_mapping(
                vd,
                GgmlDType::F16,
                32,
                map.ptr,
                claimed_len,
                claimed_len - 16,
                map,
            )
        };
        assert!(oob.is_err(), "tensor ending past map_len must return Err");
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn vulkan_zero_copy_drop_in_flight_keeps_chunk_alive() -> crate::Result<()> {
        let Some(vk) = find_vulkan_device(None, |d| d.supports_host_memory_import()) else {
            eprintln!("skipping zero-copy drop test: no Vulkan adapter with VK_EXT_external_memory_host");
            return Ok(());
        };
        eprintln!("running vulkan_zero_copy_drop_in_flight_keeps_chunk_alive on gpu_id={} ({})", vk.gpu_id, vk.name());
        let dev = Device::Vulkan(vk.clone());
        let cpu = Device::Cpu;
        let (n, k) = (12usize, 512usize);
        let bytes = raw_bytes_for(GgmlDType::Q8_0, n, k);
        let ref_st = QVulkanStorage::from_bytes(&vk, GgmlDType::Q8_0, n * k, &bytes)?;
        let ref_mm = crate::quantized::QMatMul::from_qtensor(crate::quantized::QTensor::new(
            crate::quantized::QStorage::Vulkan(ref_st),
            (n, k),
        )?)?;
        let x = Tensor::arange(0f32, k as f32, &cpu)?.reshape((1, k))?.affine(3e-3, -0.7)?.cos()?;
        let x_dev = x.to_device(&dev)?;
        use crate::Module;
        let want = ref_mm.forward(&x_dev)?.to_device(&cpu)?;

        let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let map_len = (34 + bytes.len()).div_ceil(page_size()).max(1) * page_size();
        let map = Arc::new(AnonMap::new_with_flag(map_len, 0x55, Some(dropped.clone())));
        map.write_at(34, &bytes);
        let zc = unsafe {
            QVulkanStorage::from_host_mapping(
                &vk,
                GgmlDType::Q8_0,
                n * k,
                map.ptr,
                map.len,
                34,
                map,
            )?
        };
        let qt = crate::quantized::QTensor::new(crate::quantized::QStorage::Vulkan(zc), (n, k))?;
        let mm = crate::quantized::QMatMul::from_qtensor(qt)?;
        // Enqueue matmul and drop the zero-copy QTensor BEFORE flush().
        let out = mm.forward(&x_dev)?;
        drop(mm);
        assert!(vk.exec().is_recording(), "expected batch to still be recording before flush");
        assert!(
            !dropped.load(std::sync::atomic::Ordering::Acquire),
            "host mapping was dropped before queued GPU batch flushed"
        );
        // Reading back triggers flush(), completes the GPU work, and frees garbage.
        close(&out, &want, 1e-5, "drop-in-flight zero-copy matmul");
        assert!(
            dropped.load(std::sync::atomic::Ordering::Acquire),
            "host mapping must be released once batch fence completes"
        );
        Ok(())
    }

    #[test]
    fn qgemv_selects_apple_agx_for_vendor_0x106b() {
        if std::env::var_os("JOSHUA_VULKAN_QGEMV").is_none() {
            assert_eq!(
                kernels::Qgemv::for_adapter(0x106B, 0, false, true),
                kernels::Qgemv::AppleAgx
            );
            assert_eq!(
                kernels::Qgemv::for_adapter(0x106B, 0, false, false),
                kernels::Qgemv::Generic
            );
            assert_eq!(
                kernels::Qgemv::for_adapter(0x8086, 0xE212, false, true),
                kernels::Qgemv::CubeClProduction
            );
            assert_eq!(
                kernels::Qgemv::for_adapter(0x8086, 0xE212, true, true),
                kernels::Qgemv::SubgroupInt8
            );
            assert_eq!(
                kernels::Qgemv::for_adapter(0x10DE, 0x2D04, true, true),
                kernels::Qgemv::SubgroupInt8
            );
            assert_eq!(
                kernels::Qgemv::for_adapter(0x10005, 0, true, true),
                kernels::Qgemv::Generic
            );
            assert_eq!(
                kernels::Qgemv::for_adapter(0x13B5, 0, true, true),
                kernels::Qgemv::MaliInt8 { hw_dot: true }
            );
            assert_eq!(
                kernels::Qgemv::for_adapter(0x13B5, 0, false, true),
                kernels::Qgemv::Mali
            );
        }
    }

    #[test]
    fn vulkan_qgemv_apple_agx_wgsl_compiles_to_spirv() {
        let src = wgsl::k_qgemv_agx();
        let words = kernels::wgsl_to_spirv(&src).expect("k_qgemv_agx WGSL must compile to SPIR-V");
        assert!(words.len() > 5, "expected non-empty SPIR-V module");
        assert_eq!(words[0], 0x0723_0203, "expected SPIR-V magic number");
        // Verify OpGroupNonUniformFAdd (opcode 350) is emitted for subgroupAdd.
        let mut cursor = 5usize;
        let mut fadd_count = 0usize;
        while cursor < words.len() {
            let count = (words[cursor] >> 16) as usize;
            assert!(count > 0 && cursor + count <= words.len());
            if words[cursor] & 0xffff == 350 {
                fadd_count += 1;
            }
            cursor += count;
        }
        assert!(fadd_count >= 4, "expected 4 OpGroupNonUniformFAdd ops (4 rows), got {fadd_count}");
    }

    #[test]
    fn vulkan_qgemv_apple_agx_matches_cpu_all_formats_and_edges() -> crate::Result<()> {
        use crate::backend::{BackendDevice, BackendStorage};
        use crate::quantized::iq2xxs::{BlockIq2Xxs, QK_IQ2_XXS};
        use crate::quantized::QTensor;

        let Some(vd) = find_vulkan_device(Some(kernels::Qgemv::AppleAgx), |d| d.limits().subgroup_arithmetic) else {
            eprintln!("SKIP: no Vulkan adapter with subgroup arithmetic");
            return Ok(());
        };
        let cpu = Device::Cpu;
        let all_dtypes = [
            GgmlDType::Q4_0,
            GgmlDType::Q4_1,
            GgmlDType::Q5_0,
            GgmlDType::Q5_1,
            GgmlDType::Q8_0,
            GgmlDType::Q8_1,
            GgmlDType::Q2K,
            GgmlDType::Q3K,
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
            GgmlDType::Q8K,
            GgmlDType::Iq2Xxs,
        ];
        let dequant_cpu = |dtype: GgmlDType, bytes: &[u8], n: usize, k: usize| -> crate::Result<Tensor> {
            if dtype == GgmlDType::Iq2Xxs {
                let bsz = std::mem::size_of::<BlockIq2Xxs>();
                let mut vals = vec![0f32; n * k];
                for (bi, chunk) in bytes.chunks_exact(bsz).enumerate() {
                    let mut d = [0u8; 2];
                    d.copy_from_slice(&chunk[..2]);
                    let mut qs = [0u8; 64];
                    qs.copy_from_slice(&chunk[2..2 + 64]);
                    let blk = BlockIq2Xxs { d, qs };
                    let dst: &mut [f32; QK_IQ2_XXS] = (&mut vals[bi * QK_IQ2_XXS..(bi + 1) * QK_IQ2_XXS])
                        .try_into()
                        .unwrap();
                    blk.dequantize(dst);
                }
                return Tensor::from_vec(vals, (n, k), &cpu);
            }
            let qt = QTensor::new(
                crate::quantized::QStorage::from_data(std::borrow::Cow::Borrowed(bytes), &cpu, dtype)?,
                (n, k),
            )?;
            qt.dequantize(&cpu)
        };

        let mut worst_scaled = 0f32;
        let mut worst_abs = 0f32;
        for dtype in all_dtypes {
            let ks: &[usize] = if dtype.block_size() == 32 { &[96, 256, 512] } else { &[256, 512] };
            for &k in ks {
                let x_all = Tensor::arange(0f32, (17 * k) as f32, &cpu)?
                    .affine(1.3e-3, -0.9)?
                    .cos()?;
                let xv: Vec<f32> = x_all.to_vec1()?;
                let xbuf = vd.storage_from_slice(&xv)?;
                for &n in &[1usize, 13, 33, 64] {
                    let bytes = raw_bytes_for(dtype, n, k);
                    let wref = dequant_cpu(dtype, &bytes, n, k)?;
                    let wbuf_aligned = vd.storage_from_slice(&bytes)?;
                    // Prepend 34 garbage bytes to exercise non-zero w_byte_off
                    // (and ensure any ignored offset corrupts the output).
                    let mut padded = vec![0xA5u8; 34];
                    padded.extend_from_slice(&bytes);
                    let wbuf_off_storage = vd.storage_from_slice(&padded)?;
                    let mut wbuf_off = wbuf_off_storage.buf();
                    wbuf_off.byte_off = 34;

                    for &m in &[1usize, 2, 3, 4, 5, 16] {
                        let xr = x_all.narrow(0, k, m * k)?.reshape((m, k))?;
                        let want = xr.matmul(&wref.t()?)?;
                        let wv: Vec<f32> = want.flatten_all()?.to_vec1()?;
                        for (label, wbuf) in [("aligned", wbuf_aligned.buf()), ("byte_off=34", wbuf_off)] {
                            let out = vd.alloc(DType::F32, m * n)?;
                            kernels::run_qgemv_with(
                                &vd,
                                kernels::Qgemv::AppleAgx,
                                dtype,
                                xbuf.buf(),
                                wbuf,
                                out.buf(),
                                m,
                                n,
                                k,
                                k,
                            )?;
                            let got_vec = match out.to_cpu_storage()? {
                                crate::CpuStorage::F32(v) => v,
                                _ => unreachable!(),
                            };
                            let got = Tensor::from_vec(got_vec.clone(), (m, n), &cpu)?;
                            let what = format!(
                                "AppleAgx {dtype:?} {label} m={m} n={n} k={k} sg={}",
                                vd.limits().subgroup_size
                            );
                            close(&got, &want, 1e-4, &what);
                            for (&a, &b) in got_vec.iter().zip(&wv) {
                                let d = (a - b).abs();
                                let s = a.abs().max(b.abs()).max(1.0);
                                worst_abs = worst_abs.max(d);
                                worst_scaled = worst_scaled.max(d / s);
                            }
                        }
                    }
                }
            }
        }
        eprintln!(
            "AppleAgx parity OK on {} (sg={}): worst abs = {worst_abs:.3e}, worst scaled = {worst_scaled:.3e}",
            vd.name(),
            vd.limits().subgroup_size
        );
        Ok(())
    }

    #[test]
    fn vulkan_qgemv_apple_agx_handles_mismatched_runtime_subgroup_sizes() -> crate::Result<()> {
        use crate::backend::{BackendDevice, BackendStorage};
        use crate::quantized::QTensor;

        let Some(vd) = find_vulkan_device(Some(kernels::Qgemv::AppleAgx), |d| d.limits().subgroup_arithmetic) else {
            eprintln!("SKIP: no Vulkan adapter with subgroup arithmetic");
            return Ok(());
        };
        let cpu = Device::Cpu;
        let (m, n, k) = (5usize, 33usize, 512usize);
        let x_all = Tensor::arange(0f32, ((m + 1) * k) as f32, &cpu)?
            .affine(1.3e-3, -0.9)?
            .cos()?;
        let xbuf = vd.storage_from_slice(&x_all.to_vec1::<f32>()?)?;
        let dtype = GgmlDType::Q4K;
        let bytes = raw_bytes_for(dtype, n, k);
        let wref = QTensor::new(
            crate::quantized::QStorage::from_data(std::borrow::Cow::Borrowed(&bytes), &cpu, dtype)?,
            (n, k),
        )?
        .dequantize(&cpu)?;
        let mut padded = vec![0xA5u8; 34];
        padded.extend_from_slice(&bytes);
        let wbuf_storage = vd.storage_from_slice(&padded)?;
        let mut wbuf = wbuf_storage.buf();
        wbuf.byte_off = 34;
        let want = x_all.narrow(0, k, m * k)?.reshape((m, k))?.matmul(&wref.t()?)?;
        let lim = vd.limits();

        // Force cols=2 (team=64), cols=4 (team=32), cols=8 (team=16) so every
        // device exercises sg_size < team, sg_size == team, and sg_size > team
        // (e.g. cols=8 forces sg_size > team on sg=32 B50 and sg=64 RADV).
        for cols in [1u32, 2, 4, 8] {
            let out = vd.alloc(DType::F32, m * n)?;
            let push = kernels::Push::default()
                .us(n)?
                .us(k)?
                .i(kernels::qtype_code(dtype))
                .us(dtype.block_size())?
                .us(dtype.type_size())?
                .us(k)?
                .i(0)
                .us(m)?
                .u(wbuf.byte_off)
                .u(cols);
            let groups_x = n.div_ceil(cols as usize).min(lim.max_groups_x as usize).max(1) as u32;
            let groups_y = n.div_ceil(cols as usize).div_ceil(groups_x as usize) as u32;
            let groups = [groups_x, groups_y, m.div_ceil(wgsl::QGEMV_AGX_ROWS) as u32];
            vd.launch_spirv(
                "qgemv_agx",
                |_| kernels::wgsl_to_spirv(&wgsl::k_qgemv_agx()),
                &[xbuf.buf(), wbuf, out.buf()],
                push,
                &[],
                groups,
            )?;
            let got = match out.to_cpu_storage()? {
                crate::CpuStorage::F32(v) => Tensor::from_vec(v, (m, n), &cpu)?,
                _ => unreachable!(),
            };
            let what = format!("AppleAgx cols={cols} team={} sg={}", wgsl::QGEMV_AGX_WG as u32 / cols, lim.subgroup_size);
            close(&got, &want, 1e-4, &what);
        }
        eprintln!(
            "AppleAgx mismatched subgroup-size test OK on {} (sg={})",
            vd.name(),
            lim.subgroup_size
        );
        Ok(())
    }

    #[test]
    fn vulkan_qmm_fused_f32_parity_and_zero_scratch_growth() -> crate::Result<()> {
        use crate::backend::{BackendDevice, BackendStorage};
        use crate::quantized::iq2xxs::{BlockIq2Xxs, QK_IQ2_XXS};
        use crate::quantized::{QMatMul, QStorage, QTensor};
        use crate::Module;

        let Some(vd) = find_vulkan_device(None, |_| true) else {
            eprintln!("SKIP: no Vulkan compute adapter");
            return Ok(());
        };
        let cpu = Device::Cpu;
        let dtypes = [
            GgmlDType::Q4_0,
            GgmlDType::Q8_0,
            GgmlDType::Q2K,
            GgmlDType::Q4K,
            GgmlDType::Q6K,
            GgmlDType::Iq2Xxs,
        ];
        let dequant_cpu = |dtype: GgmlDType, bytes: &[u8], n: usize, k: usize| -> crate::Result<Tensor> {
            if dtype == GgmlDType::Iq2Xxs {
                let bsz = std::mem::size_of::<BlockIq2Xxs>();
                let mut vals = vec![0f32; n * k];
                for (bi, chunk) in bytes.chunks_exact(bsz).enumerate() {
                    let mut d = [0u8; 2];
                    d.copy_from_slice(&chunk[..2]);
                    let mut qs = [0u8; 64];
                    qs.copy_from_slice(&chunk[2..2 + 64]);
                    let blk = BlockIq2Xxs { d, qs };
                    let dst: &mut [f32; QK_IQ2_XXS] = (&mut vals[bi * QK_IQ2_XXS..(bi + 1) * QK_IQ2_XXS])
                        .try_into()
                        .unwrap();
                    blk.dequantize(dst);
                }
                return Tensor::from_vec(vals, (n, k), &cpu);
            }
            let qt = QTensor::new(
                QStorage::from_data(std::borrow::Cow::Borrowed(bytes), &cpu, dtype)?,
                (n, k),
            )?;
            qt.dequantize(&cpu)
        };

        let dev = Device::Vulkan(vd.clone());
        let mut worst_scaled = 0f32;
        for dtype in dtypes {
            for &k in &[256usize, 512] {
                let x_all = Tensor::arange(0f32, (66 * k) as f32, &cpu)?
                    .affine(1.1e-3, -0.8)?
                    .sin()?;
                let xbuf = vd.storage_from_slice(&x_all.to_vec1::<f32>()?)?;
                for &n in &[13usize, 64, 128] {
                    let bytes = raw_bytes_for(dtype, n, k);
                    let wref = dequant_cpu(dtype, &bytes, n, k)?;
                    let wbuf_aligned = vd.storage_from_slice(&bytes)?;
                    let mut padded = vec![0xA5u8; 34];
                    padded.extend_from_slice(&bytes);
                    let wbuf_off_storage = vd.storage_from_slice(&padded)?;
                    let mut wbuf_off = wbuf_off_storage.buf();
                    wbuf_off.byte_off = 34;
                    for &m in &[17usize, 33, 40, 65] {
                        let xr = x_all.narrow(0, k, m * k)?.reshape((m, k))?;
                        let want = xr.matmul(&wref.t()?)?;
                        let wv: Vec<f32> = want.flatten_all()?.to_vec1()?;
                        for (label, wbuf) in [("aligned", wbuf_aligned.buf()), ("byte_off=34", wbuf_off)] {
                            let out = vd.alloc(DType::F32, m * n)?;
                            kernels::run_qmm_fused(
                                &vd,
                                dtype,
                                xbuf.buf(),
                                wbuf,
                                out.buf(),
                                m,
                                n,
                                k,
                                k,
                                false,
                            )?;
                            let got_vec = match out.to_cpu_storage()? {
                                crate::CpuStorage::F32(v) => v,
                                _ => unreachable!(),
                            };
                            let got = Tensor::from_vec(got_vec.clone(), (m, n), &cpu)?;
                            let what = format!("qmm_fused_f32 {dtype:?} {label} m={m} n={n} k={k}");
                            close(&got, &want, 1e-4, &what);
                            for (&a, &b) in got_vec.iter().zip(&wv) {
                                let d = (a - b).abs();
                                let s = a.abs().max(b.abs()).max(1.0);
                                worst_scaled = worst_scaled.max(d / s);
                            }
                        }
                    }
                    // Also route m = 40 through QVulkanStorage::fwd / QMatMul::forward
                    // and verify zero global F32 weight scratch allocation.
                    if k == 256 && n == 64 {
                        let q_dev = QTensor::new(
                            QStorage::Vulkan(QVulkanStorage::from_bytes(&vd, dtype, n * k, &bytes)?),
                            (n, k),
                        )?;
                        let mm_dev = QMatMul::from_qtensor(q_dev)?;
                        let xr = x_all.narrow(0, 0, 40 * k)?.reshape((40, k))?;
                        let got = mm_dev.forward(&xr.to_device(&dev)?)?;
                        if kernels::prefill_fp16_enabled_on(&vd)
                            || (kernels::coop_mat_enabled_on(&vd) && dtype != GgmlDType::Iq2Xxs)
                        {
                            let round_f16 = |t: &Tensor| -> crate::Result<Tensor> {
                                let v: Vec<f32> = t
                                    .flatten_all()?
                                    .to_vec1::<f32>()?
                                    .into_iter()
                                    .map(|x| half::f16::from_f32(x).to_f32())
                                    .collect();
                                Tensor::from_vec(v, t.shape(), &cpu)
                            };
                            let want_f16 = round_f16(&xr)?.matmul(&round_f16(&wref)?.t()?)?;
                            close(&got, &want_f16, 1e-4, &format!("fwd qmm_fused_f16 {dtype:?} m=40"));
                        } else {
                            let want = xr.matmul(&wref.t()?)?;
                            close(&got, &want, 1e-4, &format!("fwd qmm_fused_f32 {dtype:?} m=40"));
                        }
                    }
                }
            }
        }
        assert!(
            vd.inner.quant_gemm_scratch.lock().unwrap().is_none(),
            "k_qmm_fused must not allocate global F32 quant_gemm_scratch"
        );
        eprintln!(
            "qmm_fused_f32 parity OK on {} (worst scaled = {worst_scaled:.3e}, scratch=None)",
            vd.name()
        );
        Ok(())
    }

    #[test]
    fn vulkan_qmm_fused_f16_parity_and_overflow_fallback() -> crate::Result<()> {
        use crate::backend::{BackendDevice, BackendStorage};
        use crate::quantized::iq2xxs::{BlockIq2Xxs, QK_IQ2_XXS};
        use crate::quantized::{QStorage, QTensor};

        let Some(vd) = find_vulkan_device(None, |d| d.limits().shader_float16) else {
            eprintln!("SKIP: no Vulkan adapter with shader_float16");
            return Ok(());
        };
        let cpu = Device::Cpu;
        let dtypes = [
            GgmlDType::Q4_0,
            GgmlDType::Q8_0,
            GgmlDType::Q2K,
            GgmlDType::Q4K,
            GgmlDType::Q6K,
            GgmlDType::Iq2Xxs,
        ];
        let dequant_cpu = |dtype: GgmlDType, bytes: &[u8], n: usize, k: usize| -> crate::Result<Tensor> {
            if dtype == GgmlDType::Iq2Xxs {
                let bsz = std::mem::size_of::<BlockIq2Xxs>();
                let mut vals = vec![0f32; n * k];
                for (bi, chunk) in bytes.chunks_exact(bsz).enumerate() {
                    let mut d = [0u8; 2];
                    d.copy_from_slice(&chunk[..2]);
                    let mut qs = [0u8; 64];
                    qs.copy_from_slice(&chunk[2..2 + 64]);
                    let blk = BlockIq2Xxs { d, qs };
                    let dst: &mut [f32; QK_IQ2_XXS] = (&mut vals[bi * QK_IQ2_XXS..(bi + 1) * QK_IQ2_XXS])
                        .try_into()
                        .unwrap();
                    blk.dequantize(dst);
                }
                return Tensor::from_vec(vals, (n, k), &cpu);
            }
            let qt = QTensor::new(
                QStorage::from_data(std::borrow::Cow::Borrowed(bytes), &cpu, dtype)?,
                (n, k),
            )?;
            qt.dequantize(&cpu)
        };

        let round_f16 = |t: &Tensor| -> crate::Result<Tensor> {
            let v: Vec<f32> = t
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .map(|x| half::f16::from_f32(x).to_f32())
                .collect();
            Tensor::from_vec(v, t.shape(), &cpu)
        };
        let mut worst_vs_f32 = 0f32;
        let mut worst_vs_f16_ref = 0f32;
        let mut per_dtype_vs_f32 = Vec::new();
        for dtype in dtypes {
            let mut dtype_vs_f32 = 0f32;
            for &k in &[256usize, 512] {
                let x_all = Tensor::arange(0f32, (65 * k) as f32, &cpu)?
                    .affine(1.1e-3, -0.8)?
                    .sin()?;
                let xbuf = vd.storage_from_slice(&x_all.to_vec1::<f32>()?)?;
                for &n in &[13usize, 64] {
                    let bytes = raw_bytes_for(dtype, n, k);
                    let wref = dequant_cpu(dtype, &bytes, n, k)?;
                    let wref_f16 = round_f16(&wref)?;
                    let mut padded = vec![0xA5u8; 34];
                    padded.extend_from_slice(&bytes);
                    let wbuf_storage = vd.storage_from_slice(&padded)?;
                    let mut wbuf = wbuf_storage.buf();
                    wbuf.byte_off = 34;
                    for &m in &[17usize, 64] {
                        let xr = x_all.narrow(0, k, m * k)?.reshape((m, k))?;
                        let want = xr.matmul(&wref.t()?)?;
                        let want_f16 = round_f16(&xr)?.matmul(&wref_f16.t()?)?;
                        let out = vd.alloc(DType::F32, m * n)?;
                        kernels::run_qmm_fused(
                            &vd,
                            dtype,
                            xbuf.buf(),
                            wbuf,
                            out.buf(),
                            m,
                            n,
                            k,
                            k,
                            true,
                        )?;
                        let got_vec = match out.to_cpu_storage()? {
                            crate::CpuStorage::F32(v) => v,
                            _ => unreachable!(),
                        };
                        let got = Tensor::from_vec(got_vec.clone(), (m, n), &cpu)?;
                        let what = format!("qmm_fused_f16 {dtype:?} m={m} n={n} k={k}");
                        // Exact parity against FP16-staged, FP32-accumulated CPU reference.
                        close(&got, &want_f16, 1e-4, &format!("{what} vs f16_ref"));
                        // Check against full F32 reference too (FP16 operand rounding on k=512
                        // unit-amplitude inputs can exceed 1e-3 slightly due to cancellation).
                        let w32: Vec<f32> = want.flatten_all()?.to_vec1()?;
                        let w16: Vec<f32> = want_f16.flatten_all()?.to_vec1()?;
                        for ((&a, &b32), &b16) in got_vec.iter().zip(&w32).zip(&w16) {
                            let d32 = (a - b32).abs() / a.abs().max(b32.abs()).max(1.0);
                            let d16 = (a - b16).abs() / a.abs().max(b16.abs()).max(1.0);
                            dtype_vs_f32 = dtype_vs_f32.max(d32);
                            worst_vs_f32 = worst_vs_f32.max(d32);
                            worst_vs_f16_ref = worst_vs_f16_ref.max(d16);
                        }
                    }
                }
            }
            per_dtype_vs_f32.push(format!("{dtype:?}={dtype_vs_f32:.3e}"));
        }
        eprintln!(
            "qmm_fused_f16 worst scaled: vs_f16_ref={worst_vs_f16_ref:.3e}, vs_f32={worst_vs_f32:.3e} ({})",
            per_dtype_vs_f32.join(", ")
        );

        // Normal-magnitude inputs (typical transformer hidden-state scale) meet <= 1e-3 vs F32.
        {
            let (m, n, k) = (64usize, 64usize, 256usize);
            let xr = Tensor::arange(0f32, (m * k) as f32, &cpu)?
                .affine(1.1e-3, -0.8)?
                .sin()?
                .affine(0.25, 0.0)?
                .reshape((m, k))?;
            let xbuf = vd.storage_from_slice(&xr.flatten_all()?.to_vec1::<f32>()?)?;
            let bytes = raw_bytes_for(GgmlDType::Q4K, n, k);
            let wref = dequant_cpu(GgmlDType::Q4K, &bytes, n, k)?;
            let wbuf = vd.storage_from_slice(&bytes)?;
            let want = xr.matmul(&wref.t()?)?;
            let out = vd.alloc(DType::F32, m * n)?;
            kernels::run_qmm_fused(&vd, GgmlDType::Q4K, xbuf.buf(), wbuf.buf(), out.buf(), m, n, k, 0, true)?;
            let got = match out.to_cpu_storage()? {
                crate::CpuStorage::F32(v) => Tensor::from_vec(v, (m, n), &cpu)?,
                _ => unreachable!(),
            };
            close(&got, &want, 1e-3, "qmm_fused_f16 normal scale vs f32");
        }

        // FP16 overflow guard: activation 70000.0 (> 65504.0) must trigger
        // automatic fallback to f32 and produce finite, <= 1e-4 accurate output.
        let (m, n, k) = (17usize, 64usize, 256usize);
        let mut xv = Tensor::arange(0f32, (m * k) as f32, &cpu)?
            .affine(1.0e-3, -0.5)?
            .sin()?
            .to_vec1::<f32>()?;
        xv[9 * k + 137] = 70_000.0;
        let xbuf_ov = vd.storage_from_slice(&xv)?;
        let xr_ov = Tensor::from_vec(xv, (m, k), &cpu)?;
        let bytes = raw_bytes_for(GgmlDType::Q4K, n, k);
        let wref = dequant_cpu(GgmlDType::Q4K, &bytes, n, k)?;
        let wbuf = vd.storage_from_slice(&bytes)?;
        let want = xr_ov.matmul(&wref.t()?)?;
        let out = vd.alloc(DType::F32, m * n)?;
        kernels::run_qmm_fused(&vd, GgmlDType::Q4K, xbuf_ov.buf(), wbuf.buf(), out.buf(), m, n, k, 0, true)?;
        let got_vec = match out.to_cpu_storage()? {
            crate::CpuStorage::F32(v) => v,
            _ => unreachable!(),
        };
        assert!(got_vec.iter().all(|v| v.is_finite()), "overflow fallback must stay finite");
        let got = Tensor::from_vec(got_vec, (m, n), &cpu)?;
        close(&got, &want, 1e-4, "qmm_fused_f16 overflow fallback (70000.0)");

        // Reusable FP16 range check helper checks exact boundary, >65504, inf, nan.
        let ok_buf = vd.storage_from_slice(&[0.0f32, -65_504.0, 65_504.0, 1.5])?;
        assert!(kernels::activations_fit_fp16(&vd, ok_buf.buf(), 4, 0)?);
        let ov_buf = vd.storage_from_slice(&[0.0f32, 70_000.0, 1.0, 2.0])?;
        assert!(!kernels::activations_fit_fp16(&vd, ov_buf.buf(), 4, 0)?);
        let neg_ov_buf = vd.storage_from_slice(&[0.0f32, -70_000.0, 1.0, 2.0])?;
        assert!(!kernels::activations_fit_fp16(&vd, neg_ov_buf.buf(), 4, 0)?);
        let inf_buf = vd.storage_from_slice(&[0.0f32, f32::INFINITY])?;
        assert!(!kernels::activations_fit_fp16(&vd, inf_buf.buf(), 2, 0)?);
        let nan_buf = vd.storage_from_slice(&[0.0f32, f32::NAN])?;
        assert!(!kernels::activations_fit_fp16(&vd, nan_buf.buf(), 2, 0)?);
        // Offset slice skips earlier overflowing element.
        assert!(kernels::activations_fit_fp16(&vd, ov_buf.buf(), 2, 2)?);
        assert_eq!(65_504.0f32.to_bits(), 0x477F_E000);
        assert!(
            vd.inner.quant_gemm_scratch.lock().unwrap().is_none(),
            "k_qmm_fused_f16 must not allocate global F32 quant_gemm_scratch"
        );
        eprintln!("qmm_fused_f16 parity + overflow fallback OK on {}", vd.name());
        Ok(())
    }

    #[test]
    fn spirv_coop_mat_header_and_capabilities_valid() {
        fn has_extension(words: &[u32], ext: &str) -> bool {
            let mut cursor = 5;
            while cursor < words.len() {
                let count = (words[cursor] >> 16) as usize;
                let op = words[cursor] & 0xffff;
                if count == 0 || cursor + count > words.len() {
                    return false;
                }
                if op == 10 && count >= 2 {
                    let bytes: Vec<u8> = words[cursor + 1..cursor + count]
                        .iter()
                        .flat_map(|w| w.to_le_bytes())
                        .collect();
                    let s = bytes.split(|&b| b == 0).next().unwrap_or(&[]);
                    if s == ext.as_bytes() {
                        return true;
                    }
                }
                cursor += count;
            }
            false
        }
        fn has_capability(words: &[u32], cap: u32) -> bool {
            let mut cursor = 5;
            while cursor < words.len() {
                let count = (words[cursor] >> 16) as usize;
                let op = words[cursor] & 0xffff;
                if count == 0 || cursor + count > words.len() {
                    return false;
                }
                if op == 17 && count == 2 && words[cursor + 1] == cap {
                    return true;
                }
                cursor += count;
            }
            false
        }
        fn has_opcode(words: &[u32], target_op: u32) -> bool {
            let mut cursor = 5;
            while cursor < words.len() {
                let count = (words[cursor] >> 16) as usize;
                let op = words[cursor] & 0xffff;
                if count == 0 || cursor + count > words.len() {
                    return false;
                }
                if op == target_op {
                    return true;
                }
                cursor += count;
            }
            false
        }

        let cfgs = [
            (CoopMatConfig { m_tile: 8, n_tile: 8, k_tile: 8 }, 8u32),
            (CoopMatConfig { m_tile: 8, n_tile: 16, k_tile: 16 }, 32u32),
            (CoopMatConfig { m_tile: 16, n_tile: 16, k_tile: 16 }, 32u32),
            (CoopMatConfig { m_tile: 32, n_tile: 32, k_tile: 32 }, 64u32),
        ];
        for (cfg, sg) in cfgs {
            let mut modules = vec![("gemm_f16", coop_mat::build_coop_gemm_f16_f32(cfg, sg))];
            for dt in [
                GgmlDType::Q4K,
                GgmlDType::Q6K,
                GgmlDType::Q8_0,
                GgmlDType::Q2K,
                GgmlDType::BF16,
            ] {
                let spv = coop_mat::build_coop_qmm_f16_f32(cfg, sg, dt)
                    .unwrap_or_else(|| panic!("build_coop_qmm_f16_f32 must support {dt:?}"));
                modules.push(("qmm", spv));
            }
            assert!(coop_mat::build_coop_qmm_f16_f32(cfg, sg, GgmlDType::F32).is_none());
            assert!(coop_mat::build_coop_qmm_f16_f32(cfg, sg, GgmlDType::F16).is_none());
            assert!(coop_mat::build_coop_qmm_f16_f32(cfg, sg, GgmlDType::Q4_1).is_none());

            for (label, words) in modules {
                assert!(words.len() > 5, "{label} {cfg:?} too short");
                assert_eq!(words[0], 0x0723_0203, "{label} bad magic");
                assert_eq!(words[1], 0x0001_0600, "{label} expected SPIR-V 1.6");
                assert!(words[3] > 0, "{label} bound must be non-zero");
                assert_eq!(words[4], 0, "{label} schema must be 0");
                assert!(
                    has_extension(&words, "SPV_KHR_cooperative_matrix"),
                    "{label} missing SPV_KHR_cooperative_matrix extension"
                );
                assert!(has_capability(&words, 1), "{label} missing Shader capability");
                assert!(has_capability(&words, 9), "{label} missing Float16 capability");
                assert!(
                    has_capability(&words, 5345),
                    "{label} missing VulkanMemoryModel capability"
                );
                assert!(
                    has_capability(&words, 6022),
                    "{label} missing CooperativeMatrixKHR capability"
                );
                assert!(has_opcode(&words, 4456), "{label} missing OpTypeCooperativeMatrixKHR");
                assert!(has_opcode(&words, 4457), "{label} missing OpCooperativeMatrixLoadKHR");
                assert!(has_opcode(&words, 4458), "{label} missing OpCooperativeMatrixStoreKHR");
                assert!(has_opcode(&words, 4459), "{label} missing OpCooperativeMatrixMulAddKHR");
                assert!(has_capability(&words, 61), "{label} missing GroupNonUniform capability");
                // Verify BuiltIn SubgroupId (40) and NumSubgroups (38) decorations.
                let mut has_sg_id = false;
                let mut has_num_sg = false;
                let mut cursor = 5;
                while cursor < words.len() {
                    let count = (words[cursor] >> 16) as usize;
                    let op = words[cursor] & 0xffff;
                    assert!(count > 0 && cursor + count <= words.len(), "{label} malformed instruction at {cursor}");
                    if op == 71 && count == 4 && words[cursor + 2] == 11 {
                        if words[cursor + 3] == 40 {
                            has_sg_id = true;
                        } else if words[cursor + 3] == 38 {
                            has_num_sg = true;
                        }
                    }
                    // Every OpCooperativeMatrixLoadKHR (4457) and StoreKHR (4458) must
                    // pass MemoryAccess::NON_PRIVATE_POINTER (0x20) under VulkanMemoryModel.
                    if op == 4457 {
                        assert_eq!(count, 7, "{label} OpCooperativeMatrixLoadKHR missing memory operand");
                        assert_ne!(words[cursor + 6] & 0x20, 0, "{label} coop load missing NonPrivatePointer");
                    }
                    if op == 4458 {
                        assert_eq!(count, 6, "{label} OpCooperativeMatrixStoreKHR missing memory operand");
                        assert_ne!(words[cursor + 5] & 0x20, 0, "{label} coop store missing NonPrivatePointer");
                    }
                    cursor += count;
                }
                assert!(has_sg_id, "{label} missing BuiltIn SubgroupId decoration");
                assert!(has_num_sg, "{label} missing BuiltIn NumSubgroups decoration");
            }
        }
        for bf16 in [false, true] {
            let words = coop_mat::build_hgemm_f32_cond(bf16);
            assert!(words.len() > 5);
            assert_eq!(words[0], 0x0723_0203);
            assert_eq!(words[1], 0x0001_0600);
            assert!(has_capability(&words, 1), "hgemm fallback missing Shader capability");
            assert!(
                has_capability(&words, 5345),
                "hgemm fallback missing VulkanMemoryModel capability"
            );
            let mut cursor = 5;
            while cursor < words.len() {
                let count = (words[cursor] >> 16) as usize;
                assert!(count > 0 && cursor + count <= words.len());
                cursor += count;
            }
        }
        // Policy check: auto-enable on hardware GPUs (excluding software llvmpipe 0x10005), env override 0|1.
        let apple = kernels::Qgemv::APPLE_VENDOR_ID;
        let sw = kernels::Qgemv::SOFTWARE_VENDOR_ID;
        assert!(kernels::coop_mat_policy(apple, true, false, None));
        assert!(!kernels::coop_mat_policy(apple, true, false, Some("0")));
        assert!(!kernels::coop_mat_policy(apple, false, false, None));
        assert!(!kernels::coop_mat_policy(apple, false, false, Some("1")));
        assert!(!kernels::coop_mat_policy(apple, true, true, None));
        assert!(!kernels::coop_mat_policy(apple, true, true, Some("1")));
        assert!(kernels::coop_mat_policy(0x8086, true, false, None));
        assert!(kernels::coop_mat_policy(0x8086, true, false, Some("1")));
        assert!(!kernels::coop_mat_policy(0x10DE, true, false, Some("0")));
        assert!(!kernels::coop_mat_policy(sw, true, false, None));
        assert!(kernels::coop_mat_policy(sw, true, false, Some("1")));
    }

    #[test]
    fn vulkan_coop_mat_f16_gemm_and_qmm_parity() -> crate::Result<()> {
        use crate::backend::{BackendDevice, BackendStorage};
        use crate::quantized::{QStorage, QTensor};

        let Some(vd) = find_vulkan_device(None, |d| d.coop_mat().is_some()) else {
            eprintln!("SKIP: no Vulkan adapter with VK_KHR_cooperative_matrix");
            return Ok(());
        };
        let cfg = vd.coop_mat().unwrap();
        let cpu = Device::Cpu;
        let dtypes = [
            GgmlDType::F16,
            GgmlDType::BF16,
            GgmlDType::Q8_0,
            GgmlDType::Q4_0,
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
            GgmlDType::Q2K,
            GgmlDType::Q3K,
        ];
        let round_f16 = |t: &Tensor| -> crate::Result<Tensor> {
            let v: Vec<f32> = t
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .map(|x| half::f16::from_f32(x).to_f32())
                .collect();
            Tensor::from_vec(v, t.shape(), &cpu)
        };
        let mut worst_vs_f16 = 0f32;
        let mut worst_vs_f32 = 0f32;
        for dtype in dtypes {
            for &k in &[256usize, 512] {
                let x_all = Tensor::arange(0f32, (130 * k) as f32, &cpu)?
                    .affine(1.1e-3, -0.8)?
                    .sin()?
                    .affine(0.25, 0.0)?;
                let xbuf = vd.storage_from_slice(&x_all.to_vec1::<f32>()?)?;
                for &n in &[13usize, 64, 128] {
                    let bytes = raw_bytes_for(dtype, n, k);
                    let wref = QTensor::new(
                        QStorage::from_data(std::borrow::Cow::Borrowed(&bytes), &cpu, dtype)?,
                        (n, k),
                    )?
                    .dequantize(&cpu)?;
                    let wref_f16 = round_f16(&wref)?;
                    let wbuf_aligned = vd.storage_from_slice(&bytes)?;
                    let mut padded = vec![0xA5u8; 34];
                    padded.extend_from_slice(&bytes);
                    let wbuf_off_storage = vd.storage_from_slice(&padded)?;
                    let mut wbuf_off = wbuf_off_storage.buf();
                    wbuf_off.byte_off = 34;

                    for &m in &[17usize, 32, 64, 129] {
                        let xr = x_all.narrow(0, k, m * k)?.reshape((m, k))?;
                        let want = xr.matmul(&wref.t()?)?;
                        let want_f16 = round_f16(&xr)?.matmul(&wref_f16.t()?)?;
                        let w32: Vec<f32> = want.flatten_all()?.to_vec1()?;
                        let w16: Vec<f32> = want_f16.flatten_all()?.to_vec1()?;
                        for (label, wbuf) in [("aligned", wbuf_aligned.buf()), ("byte_off=34", wbuf_off)] {
                            let out = vd.alloc(DType::F32, m * n)?;
                            if dtype == GgmlDType::F16 {
                                kernels::run_coop_gemm_f16(&vd, xbuf.buf(), wbuf, out.buf(), m, n, k, k)?;
                            } else {
                                kernels::run_coop_qmm_f16(&vd, dtype, xbuf.buf(), wbuf, out.buf(), m, n, k, k)?;
                            }
                            let got_vec = match out.to_cpu_storage()? {
                                crate::CpuStorage::F32(v) => v,
                                _ => unreachable!(),
                            };
                            let got = Tensor::from_vec(got_vec.clone(), (m, n), &cpu)?;
                            let what = format!("coop_mat {dtype:?} {label} m={m} n={n} k={k}");
                            // Exact parity against FP16-staged, FP32-accumulated CPU reference.
                            close(&got, &want_f16, 1e-4, &format!("{what} vs f16_ref"));
                            for ((&a, &b16), &b32) in got_vec.iter().zip(&w16).zip(&w32) {
                                worst_vs_f16 = worst_vs_f16.max((a - b16).abs() / a.abs().max(b16.abs()).max(1.0));
                                worst_vs_f32 = worst_vs_f32.max((a - b32).abs() / a.abs().max(b32.abs()).max(1.0));
                            }
                        }
                    }
                }
            }
        }
        // Normal transformer-scale inputs also satisfy <= 1e-3 directly against CPU F32.
        for dtype in dtypes {
            let (m, n, k) = (64usize, 64usize, 256usize);
            let xr = Tensor::arange(0f32, (m * k) as f32, &cpu)?
                .affine(1.1e-3, -0.8)?
                .sin()?
                .affine(0.25, 0.0)?
                .reshape((m, k))?;
            let xbuf = vd.storage_from_slice(&xr.flatten_all()?.to_vec1::<f32>()?)?;
            let bytes = raw_bytes_for(dtype, n, k);
            let wref = QTensor::new(
                QStorage::from_data(std::borrow::Cow::Borrowed(&bytes), &cpu, dtype)?,
                (n, k),
            )?
            .dequantize(&cpu)?;
            let wbuf = vd.storage_from_slice(&bytes)?;
            let want = xr.matmul(&wref.t()?)?;
            let out = vd.alloc(DType::F32, m * n)?;
            if dtype == GgmlDType::F16 {
                kernels::run_coop_gemm_f16(&vd, xbuf.buf(), wbuf.buf(), out.buf(), m, n, k, 0)?;
            } else {
                kernels::run_coop_qmm_f16(&vd, dtype, xbuf.buf(), wbuf.buf(), out.buf(), m, n, k, 0)?;
            }
            let got = match out.to_cpu_storage()? {
                crate::CpuStorage::F32(v) => Tensor::from_vec(v, (m, n), &cpu)?,
                _ => unreachable!(),
            };
            close(&got, &want, 1e-3, &format!("coop_mat {dtype:?} normal scale vs f32"));
        }
        assert!(
            vd.inner.quant_gemm_scratch.lock().unwrap().is_none(),
            "coop_mat must not allocate global F32 quant_gemm_scratch"
        );
        eprintln!(
            "coop_mat parity OK on {} (cfg={cfg:?}, sg={}, worst_vs_f16={worst_vs_f16:.3e}, worst_vs_f32={worst_vs_f32:.3e})",
            vd.name(),
            vd.limits().subgroup_size
        );
        Ok(())
    }

    #[test]
    fn vulkan_coop_mat_overflow_falls_back_to_f32() -> crate::Result<()> {
        use crate::backend::{BackendDevice, BackendStorage};
        use crate::quantized::{QStorage, QTensor};

        let Some(vd) = find_vulkan_device(None, |d| d.coop_mat().is_some()) else {
            eprintln!("SKIP: no Vulkan adapter with VK_KHR_cooperative_matrix");
            return Ok(());
        };
        let cpu = Device::Cpu;
        let (m, n, k) = (17usize, 64usize, 256usize);
        let mut xv = Tensor::arange(0f32, (m * k) as f32, &cpu)?
            .affine(1.0e-3, -0.5)?
            .sin()?
            .to_vec1::<f32>()?;
        xv[9 * k + 137] = 70_000.0;
        let xbuf = vd.storage_from_slice(&xv)?;
        let xr = Tensor::from_vec(xv, (m, k), &cpu)?;

        for dtype in [
            GgmlDType::F16,
            GgmlDType::BF16,
            GgmlDType::Q8_0,
            GgmlDType::Q4K,
            GgmlDType::Q6K,
            GgmlDType::Q2K,
        ] {
            let bytes = raw_bytes_for(dtype, n, k);
            let wref = QTensor::new(
                QStorage::from_data(std::borrow::Cow::Borrowed(&bytes), &cpu, dtype)?,
                (n, k),
            )?
            .dequantize(&cpu)?;
            let wbuf = vd.storage_from_slice(&bytes)?;
            let want = xr.matmul(&wref.t()?)?;
            let out = vd.alloc(DType::F32, m * n)?;
            if dtype == GgmlDType::F16 {
                kernels::run_coop_gemm_f16(&vd, xbuf.buf(), wbuf.buf(), out.buf(), m, n, k, 0)?;
            } else {
                kernels::run_coop_qmm_f16(&vd, dtype, xbuf.buf(), wbuf.buf(), out.buf(), m, n, k, 0)?;
            }
            let got_vec = match out.to_cpu_storage()? {
                crate::CpuStorage::F32(v) => v,
                _ => unreachable!(),
            };
            assert!(
                got_vec.iter().all(|v| v.is_finite()),
                "coop_mat overflow fallback for {dtype:?} must stay finite"
            );
            let got = Tensor::from_vec(got_vec, (m, n), &cpu)?;
            close(&got, &want, 1e-4, &format!("coop_mat overflow fallback {dtype:?}"));
        }
        // Also test BF16 weight > 65504.0 overflows cleanly to F32.
        let mut bf16_bytes = Vec::with_capacity(n * k * 2);
        for i in 0..(n * k) {
            let v = if i == 5 * k + 17 { 70_000.0f32 } else { ((i as f32) * 0.001).sin() * 0.25 };
            bf16_bytes.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
        }
        let wref_bf16 = QTensor::new(
            QStorage::from_data(std::borrow::Cow::Borrowed(&bf16_bytes), &cpu, GgmlDType::BF16)?,
            (n, k),
        )?
        .dequantize(&cpu)?;
        let xr_ok = Tensor::arange(0f32, (m * k) as f32, &cpu)?
            .affine(1.0e-3, -0.5)?
            .sin()?
            .affine(0.25, 0.0)?
            .reshape((m, k))?;
        let xbuf_ok = vd.storage_from_slice(&xr_ok.flatten_all()?.to_vec1::<f32>()?)?;
        let wbuf_bf16 = vd.storage_from_slice(&bf16_bytes)?;
        let want_bf16 = xr_ok.matmul(&wref_bf16.t()?)?;
        let out_bf16 = vd.alloc(DType::F32, m * n)?;
        kernels::run_coop_qmm_f16(&vd, GgmlDType::BF16, xbuf_ok.buf(), wbuf_bf16.buf(), out_bf16.buf(), m, n, k, 0)?;
        let got_bf16_vec = match out_bf16.to_cpu_storage()? {
            crate::CpuStorage::F32(v) => v,
            _ => unreachable!(),
        };
        assert!(got_bf16_vec.iter().all(|v| v.is_finite()), "coop_mat BF16 weight overflow must stay finite");
        let got_bf16 = Tensor::from_vec(got_bf16_vec, (m, n), &cpu)?;
        close(&got_bf16, &want_bf16, 1e-4, "coop_mat BF16 weight overflow fallback");

        eprintln!("coop_mat overflow fallback OK on {}", vd.name());
        Ok(())
    }

    #[test]
    fn vulkan_hazard_tracker_emits_barrier_on_raw_waw_war_and_aliased_subranges() {
        use ash::vk::Handle;
        use kernels::{has_hazard, ranges_overlap, BufAccess, BufSpan};

        let b1 = vk::Buffer::from_raw(1);
        let b2 = vk::Buffer::from_raw(2);
        let r_a: BufSpan = (b1, 0, 256);
        let r_adj: BufSpan = (b1, 256, 256);
        let r_ov: BufSpan = (b1, 128, 256);
        let r_1b: BufSpan = (b1, 255, 16);
        let r_other: BufSpan = (b2, 0, 256);
        let r_wide: BufSpan = (b1, 0, u64::MAX);

        assert!(!ranges_overlap(r_a, r_adj), "adjacent sub-ranges must not overlap");
        assert!(!ranges_overlap(r_a, r_other), "different buffers must not overlap");
        assert!(ranges_overlap(r_a, r_ov), "overlapping sub-ranges must alias");
        assert!(ranges_overlap(r_a, r_1b), "1-byte overlap must alias");
        assert!(ranges_overlap(r_a, r_wide), "WHOLE_SIZE-like span must alias");
        assert!(!ranges_overlap((b1, 0, 0), r_a), "zero-length span has no overlap");

        // RAR is never a hazard, even on identical or overlapping ranges.
        assert!(!has_hazard(&[(r_a, BufAccess::Read)], &[r_a, r_ov], &[]));
        // Disjoint sub-ranges on a shared zero-copy buffer never hazard.
        assert!(!has_hazard(&[(r_adj, BufAccess::Read)], &[r_a], &[r_a]));
        assert!(!has_hazard(&[(r_adj, BufAccess::Write)], &[r_a], &[r_a]));
        // Different buffers at identical offsets never hazard.
        assert!(!has_hazard(&[(r_other, BufAccess::Read)], &[], &[r_a]));
        assert!(!has_hazard(&[(r_other, BufAccess::Write)], &[r_a], &[r_a]));

        // RAW: read overlaps pending write (exact, partial, 1-byte).
        assert!(has_hazard(&[(r_a, BufAccess::Read)], &[], &[r_a]));
        assert!(has_hazard(&[(r_ov, BufAccess::Read)], &[], &[r_a]));
        assert!(has_hazard(&[(r_1b, BufAccess::Read)], &[], &[r_a]));

        // WAW: write overlaps pending write (exact, partial).
        assert!(has_hazard(&[(r_a, BufAccess::Write)], &[], &[r_a]));
        assert!(has_hazard(&[(r_ov, BufAccess::Write)], &[], &[r_a]));

        // WAR: write overlaps pending read (exact, partial).
        assert!(has_hazard(&[(r_a, BufAccess::Write)], &[r_a], &[]));
        assert!(has_hazard(&[(r_ov, BufAccess::Write)], &[r_a], &[]));

        // Multi-output kernel patterns: second buffer of quant_x8 / flag of qmm_fused_f16
        // / binding 0 dst of scatter_set.
        let xs: BufSpan = (b1, 512, 64);
        let flag: BufSpan = (b1, 768, 4);
        assert!(has_hazard(&[(xs, BufAccess::Read)], &[], &[r_a, xs]));
        assert!(has_hazard(&[(flag, BufAccess::Read)], &[], &[r_a, flag]));
        assert!(has_hazard(&[(r_a, BufAccess::Write), (flag, BufAccess::Write)], &[r_a], &[]));

        // Default write mask covers the last binding and stays conservative > 32.
        assert_eq!(kernels::default_write_mask(0), 0);
        assert_eq!(kernels::default_write_mask(1), 0b1);
        assert_eq!(kernels::default_write_mask(3), 0b100);
        assert_eq!(kernels::default_write_mask(32), 1u32 << 31);
        assert_eq!(kernels::default_write_mask(33), u32::MAX);
    }

    fn private_device_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        LOCK.lock().unwrap_or_else(|p| p.into_inner())
    }

    #[test]
    fn vulkan_hazard_tracker_skips_barriers_for_independent_dispatches() -> crate::Result<()> {
        use crate::backend::BackendStorage;

        let _guard = private_device_lock();
        let Some(vd) = find_vulkan_device(None, |_| true) else {
            eprintln!("SKIP: no Vulkan compute adapter");
            return Ok(());
        };
        let cpu = Device::Cpu;
        let (m, n, k) = (8usize, 64usize, 64usize);
        let xv: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.13).sin()).collect();
        let wqv: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.07).cos()).collect();
        let wkv: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.11).sin()).collect();
        let wvv: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.17).cos()).collect();

        let x = vd.storage_from_slice(&xv)?;
        let wq = vd.storage_from_slice(&wqv)?;
        let wk = vd.storage_from_slice(&wkv)?;
        let wv = vd.storage_from_slice(&wvv)?;
        let q = vd.alloc(DType::F32, m * n)?;
        let kk = vd.alloc(DType::F32, m * n)?;
        let v = vd.alloc(DType::F32, m * n)?;

        let sa = MatStrides { row: k, col: 1, offset: 0, batch: 0 };
        let sb = MatStrides { row: 1, col: k, offset: 0, batch: 0 };

        // Start from a clean, flushed batch with relaxed hazard tracking.
        vd.flush()?;
        vd.exec().set_strict_barriers(false);
        let b_dev_before = vd.exec().barrier_count();
        let b_global_before = kernels::barrier_count();

        kernels::run_matmul(&vd, x.buf(), wq.buf(), q.buf(), (1, m, n, k), sa, sb)?;
        kernels::run_matmul(&vd, x.buf(), wk.buf(), kk.buf(), (1, m, n, k), sa, sb)?;
        kernels::run_matmul(&vd, x.buf(), wv.buf(), v.buf(), (1, m, n, k), sa, sb)?;

        let b_dev_delta = vd.exec().barrier_count() - b_dev_before;
        let b_global_delta = kernels::barrier_count() - b_global_before;
        assert!(
            b_dev_delta < 3,
            "expected < 3 compute barriers for 3 independent Q/K/V matmuls, got {b_dev_delta}"
        );
        assert_eq!(b_dev_delta, 0, "fresh batch Q/K/V matmuls should need 0 compute barriers");
        assert!(b_global_delta >= b_dev_delta, "global barrier_count() must track emitted barriers");

        // A subsequent dispatch reading `q` must emit exactly one RAW barrier.
        let q_out = vd.alloc(DType::F32, m * n)?;
        let b_raw_before = vd.exec().barrier_count();
        let b_raw_global_before = kernels::barrier_count();
        kernels::run_unary(&vd, kernels::unary_code("neg").unwrap(), q.buf(), q_out.buf(), m * n, &Layout::contiguous(m * n))?;
        assert_eq!(vd.exec().barrier_count() - b_raw_before, 1, "RAW on q must emit 1 compute barrier");
        assert!(kernels::barrier_count() - b_raw_global_before >= 1, "global barrier_count() must increment on RAW barrier");

        let xr = Tensor::from_vec(xv, (m, k), &cpu)?;
        let q_ref = xr.matmul(&Tensor::from_vec(wqv, (n, k), &cpu)?.t()?)?;
        let k_ref = xr.matmul(&Tensor::from_vec(wkv, (n, k), &cpu)?.t()?)?;
        let v_ref = xr.matmul(&Tensor::from_vec(wvv, (n, k), &cpu)?.t()?)?;
        let read_t = |s: &VulkanStorage| -> crate::Result<Tensor> {
            match s.to_cpu_storage()? {
                crate::CpuStorage::F32(vals) => Tensor::from_vec(vals, (m, n), &cpu),
                _ => unreachable!(),
            }
        };
        close(&read_t(&q)?, &q_ref, 1e-4, "hazard q");
        close(&read_t(&kk)?, &k_ref, 1e-4, "hazard k");
        close(&read_t(&v)?, &v_ref, 1e-4, "hazard v");

        // Compare against strict barriers on the same 3 launches.
        vd.flush()?;
        vd.exec().set_strict_barriers(true);
        let b_strict_before = vd.exec().barrier_count();
        kernels::run_matmul(&vd, x.buf(), wq.buf(), q.buf(), (1, m, n, k), sa, sb)?;
        kernels::run_matmul(&vd, x.buf(), wk.buf(), kk.buf(), (1, m, n, k), sa, sb)?;
        kernels::run_matmul(&vd, x.buf(), wv.buf(), v.buf(), (1, m, n, k), sa, sb)?;
        let b_strict_delta = vd.exec().barrier_count() - b_strict_before;
        vd.flush()?;
        assert!(
            b_strict_delta >= 2 && b_dev_delta < b_strict_delta,
            "expected relaxed ({b_dev_delta}) < strict ({b_strict_delta}) >= 2"
        );
        Ok(())
    }

    #[test]
    fn vulkan_model_parity_relaxed_vs_strict_barriers() -> crate::Result<()> {
        let _guard = private_device_lock();
        let Some(vd) = find_vulkan_device(None, |_| true) else {
            eprintln!("SKIP: no Vulkan compute adapter");
            return Ok(());
        };
        let dev = Device::Vulkan(vd.clone());
        let cpu = Device::Cpu;
        let (vocab, seq, d_model, d_ff) = (32usize, 12usize, 64usize, 128usize);
        let mk_qt = |rows: usize, cols: usize, seed: f32| -> crate::Result<crate::quantized::QTensor> {
            let data: Vec<f32> = (0..rows * cols)
                .map(|i| (((i as f32) + seed) * 0.173).sin() * 0.25)
                .collect();
            let t = Tensor::from_vec(data, (rows, cols), &cpu)?;
            let qt = crate::quantized::QTensor::quantize(&t, GgmlDType::Q8_0)?;
            let raw = qt.data()?;
            let qs = crate::quantized::QStorage::from_data(raw, &dev, GgmlDType::Q8_0)?;
            crate::quantized::QTensor::new(qs, (rows, cols))
        };
        let mk_qm = |rows: usize, cols: usize, seed: f32| -> crate::Result<crate::quantized::QMatMul> {
            crate::quantized::QMatMul::from_qtensor(mk_qt(rows, cols, seed)?)
        };
        let mk_v = |len: usize, seed: f32| -> crate::Result<Tensor> {
            let data: Vec<f32> = (0..len)
                .map(|i| 0.5 + 0.25 * (((i as f32) + seed) * 0.09).cos())
                .collect();
            Tensor::from_vec(data, len, &dev)
        };
        let embed = mk_qt(vocab, d_model, 1.0)?;
        let rms1 = mk_v(d_model, 2.0)?;
        let wq = mk_qm(d_model, d_model, 3.0)?;
        let wk = mk_qm(d_model, d_model, 4.0)?;
        let wv = mk_qm(d_model, d_model, 5.0)?;
        let wo = mk_qm(d_model, d_model, 6.0)?;
        let rms2 = mk_v(d_model, 7.0)?;
        let w_gate = mk_qm(d_ff, d_model, 8.0)?;
        let w_up = mk_qm(d_ff, d_model, 9.0)?;
        let w_down = mk_qm(d_model, d_ff, 10.0)?;
        let rms_out = mk_v(d_model, 11.0)?;
        let lm_head = mk_qm(vocab, d_model, 12.0)?;
        let ids = Tensor::new(&[1u32, 5, 3, 7, 2, 11, 4, 9, 0, 6, 8, 10], &dev)?;
        let qmm = |qm: &crate::quantized::QMatMul, x: &Tensor| -> crate::Result<Tensor> {
            crate::Module::forward(qm, x)
        };
        let softmax_last = |x: &Tensor| -> crate::Result<Tensor> {
            let m = x.max_keepdim(crate::D::Minus1)?;
            let e = x.broadcast_sub(&m)?.exp()?;
            e.broadcast_div(&e.sum_keepdim(crate::D::Minus1)?)
        };
        let rmsnorm = |x: &Tensor, w: &Tensor| -> crate::Result<Tensor> {
            let mean_sq = x.sqr()?.mean_keepdim(crate::D::Minus1)?;
            let inv = (mean_sq + 1e-5)?.sqrt()?.recip()?;
            x.broadcast_mul(&inv)?.broadcast_mul(w)
        };
        let run_once = |strict: bool| -> crate::Result<(Vec<f32>, usize)> {
            vd.flush()?;
            vd.exec().set_strict_barriers(strict);
            let before = vd.exec().barrier_count();
            let h = embed.embedding(&ids)?;
            let n1 = rmsnorm(&h, &rms1)?;
            // 3 independent projections reading n1 (tests omitted barriers on Q/K/V).
            let q = qmm(&wq, &n1)?;
            let k = qmm(&wk, &n1)?;
            let v = qmm(&wv, &n1)?;
            let scale = 1.0 / (d_model as f64).sqrt();
            let att = (q.matmul(&k.t()?)? * scale)?;
            let probs = softmax_last(&att)?;
            let ctx = probs.matmul(&v)?;
            let h = (h + qmm(&wo, &ctx)?)?;
            let n2 = rmsnorm(&h, &rms2)?;
            // 2 independent projections reading n2 (tests omitted barriers on gate/up).
            let gate = qmm(&w_gate, &n2)?.silu()?;
            let up = qmm(&w_up, &n2)?;
            let h = (h + qmm(&w_down, &(gate * up)?)?)?;
            let h = rmsnorm(&h, &rms_out)?;
            let last = h.narrow(0, seq - 1, 1)?;
            let logits = qmm(&lm_head, &last)?
                .to_device(&cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let used = vd.exec().barrier_count() - before;
            Ok((logits, used))
        };

        let (relaxed_logits, relaxed_barriers) = run_once(false)?;
        let (strict_logits, strict_barriers) = run_once(true)?;
        assert!(relaxed_logits.iter().all(|v| v.is_finite()));
        assert!(
            relaxed_barriers < strict_barriers,
            "expected relaxed barriers ({relaxed_barriers}) < strict ({strict_barriers})"
        );
        let relaxed_bits: Vec<u32> = relaxed_logits.iter().map(|v| v.to_bits()).collect();
        let strict_bits: Vec<u32> = strict_logits.iter().map(|v| v.to_bits()).collect();
        assert_eq!(relaxed_bits, strict_bits, "relaxed and strict barrier logits must match identically");
        eprintln!(
            "barrier parity OK on {}: relaxed={relaxed_barriers} strict={strict_barriers}",
            vd.name()
        );
        Ok(())
    }

    #[test]
    fn subgroup_int8_wgsl_compiles_and_emits_sdot() {
        let count_sdot = |src: String| -> usize {
            let words = kernels::wgsl_to_spirv(&src).expect("SubgroupInt8 WGSL must compile");
            assert_eq!(words[0], 0x0723_0203);
            let (mut cursor, mut n) = (5, 0);
            while cursor < words.len() {
                let count = (words[cursor] >> 16) as usize;
                assert!(count > 0 && cursor + count <= words.len());
                n += usize::from(words[cursor] & 0xffff == 4450); // OpSDot
                cursor += count;
            }
            n
        };
        for rows in [1usize, 4] {
            assert!(count_sdot(wgsl::k_q4k_sdot(rows)) > 0, "q4k_sdot r={rows} must emit OpSDot");
            assert!(count_sdot(wgsl::k_q6k_sdot(rows)) > 0, "q6k_sdot r={rows} must emit OpSDot");
            assert!(count_sdot(wgsl::k_q8_0_sdot(rows)) > 0, "q8_0_sdot r={rows} must emit OpSDot");
            assert!(count_sdot(wgsl::k_qgemv_sdot_gen(rows)) > 0, "qgemv_sdot_gen r={rows} must emit OpSDot");
        }
    }

    #[test]
    fn vulkan_subgroup_int8_parity() -> crate::Result<()> {
        use crate::backend::BackendStorage;
        use crate::quantized::{QStorage, QTensor};

        let Some(vd) = find_vulkan_device(
            Some(kernels::Qgemv::SubgroupInt8),
            |d| d.limits().int_dot && d.limits().subgroup_arithmetic,
        ) else {
            eprintln!("SKIP: no Vulkan adapter with int_dot + subgroup_arithmetic");
            return Ok(());
        };
        let cpu = Device::Cpu;
        let dtypes = [
            GgmlDType::Q4K,
            GgmlDType::Q6K,
            GgmlDType::Q8_0,
            GgmlDType::Q4_0,
            GgmlDType::Q5K,
            GgmlDType::Q2K,
            GgmlDType::Q3K,
            GgmlDType::Iq2Xxs,
        ];
        for dtype in dtypes {
            let k = 256usize;
            for &n in &[13usize, 64] {
                let bytes = raw_bytes_for(dtype, n, k);
                let wref = QTensor::new(
                    QStorage::from_data(std::borrow::Cow::Borrowed(&bytes), &cpu, dtype)?,
                    (n, k),
                )?
                .dequantize(&cpu)?;
                let w_aligned = vd.storage_from_slice(&bytes)?;
                let mut padded = vec![0xA5u8; 34];
                padded.extend_from_slice(&bytes);
                let w_off_store = vd.storage_from_slice(&padded)?;
                let mut w_off = w_off_store.buf();
                w_off.byte_off = 34;

                for &m in &[1usize, 4, 7] {
                    let xr = Tensor::arange(0f32, (m * k) as f32, &cpu)?
                        .affine(0.013, -0.7)?
                        .sin()?
                        .reshape((m, k))?;
                    let xbuf = vd.storage_from_slice(&xr.flatten_all()?.to_vec1::<f32>()?)?;
                    let want = xr.matmul(&wref.t()?)?;
                    for (label, wbuf) in [("aligned", w_aligned.buf()), ("byte_off=34", w_off)] {
                        let out = vd.alloc(DType::F32, m * n)?;
                        kernels::run_qgemv_with(
                            &vd,
                            kernels::Qgemv::SubgroupInt8,
                            dtype,
                            xbuf.buf(),
                            wbuf,
                            out.buf(),
                            m,
                            n,
                            k,
                            0,
                        )?;
                        let got = match out.to_cpu_storage()? {
                            crate::CpuStorage::F32(v) => Tensor::from_vec(v, (m, n), &cpu)?,
                            _ => unreachable!(),
                        };
                        // Q8_0 activation quantization differs slightly from F32 dot products.
                        let tol = 0.05;
                        close(&got, &want, tol, &format!("SubgroupInt8 {dtype:?} {label} m={m} n={n}"));
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn vulkan_slab_suballoc_and_double_buffer_order() -> crate::Result<()> {
        use crate::backend::BackendStorage;
        // Dedicated device so mutating batch_limit=1 cannot perturb parallel tests on device().
        let vd = match VulkanDevice::new(0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("skipping vulkan slab test: {e}");
                return Ok(());
            }
        };
        let a = vd.alloc(DType::F32, 64)?;
        let b = vd.alloc(DType::F32, 64)?;
        assert!(!a.alloc.unwrap().dedicated);
        assert!(!b.alloc.unwrap().dedicated);
        assert_eq!(a.buffer, b.buffer, "small allocations must share one slab vk::Buffer");
        assert_ne!(a.buf_offset, b.buf_offset, "slab sub-allocations must not overlap");

        let n = 128usize;
        let l = Layout::contiguous(n);
        let add_op = kernels::binary_code("add").unwrap();
        let init: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let one: Vec<f32> = vec![1.0f32; n];
        let ones = vd.storage_from_slice(&one)?;
        let mut cur = vd.storage_from_slice(&init)?;
        {
            vd.exec().batch_limit = 1;
        }
        // 6 async double-buffered batches chaining producer -> consumer.
        for _ in 0..6 {
            let next = vd.alloc(DType::F32, n)?;
            kernels::run_binary(&vd, add_op, cur.buf(), ones.buf(), next.buf(), n, &l, &l, false)?;
            cur = next;
        }
        let crate::CpuStorage::F32(got) = cur.to_cpu_storage()? else {
            unreachable!()
        };
        for (i, &v) in got.iter().enumerate() {
            assert_eq!(v, i as f32 + 6.0, "double-buffer chain mismatch at {i}");
        }
        Ok(())
    }
}
