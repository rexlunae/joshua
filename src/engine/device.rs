//! Compute backend selection, ordinal resolution, and cross-backend
//! physical-device identity checks for [`super::Engine`].

use candle_core::Device;

use crate::error::{JoshuaError, Result};

/// Compute backend for the engine.
///
/// [`ComputeBackend::Auto`] (the default) picks the best backend this build
/// was compiled with, trying each compiled-in one in the order CUDA, Metal,
/// OpenCL, Vulkan, SYCL and falling back to CPU with a warning when none is
/// available at runtime.  An explicit GPU request instead fails the load
/// when that backend is not compiled in or cannot be initialised, so a wrong
/// `--device` flag is never silently ignored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ComputeBackend {
    /// Best backend compiled in (CUDA > Metal > OpenCL > Vulkan > SYCL),
    /// falling back to CPU.
    #[default]
    Auto,
    /// CPU inference (always available).
    Cpu,
    /// Apple Metal.  Requires the `metal` cargo feature and a Metal-capable
    /// macOS machine.
    Metal,
    /// NVIDIA CUDA.  Requires the `cuda` cargo feature and a CUDA toolkit.
    Cuda,
    /// OpenCL (any vendor ICD: Intel iGPU/Arc, NVIDIA via the OpenCL ICD,
    /// ...).  Requires the `opencl` cargo feature and a system libOpenCL.
    OpenCl,
    /// Vulkan (any ICD: AMD RADV, Intel ANV, ...).  Requires the `vulkan`
    /// cargo feature and a system libvulkan.so.  Bring-up target is the AMD
    /// Renoir iGPU (unified memory, host-visible+coherent round-trip fast path).
    Vulkan,
    /// SYCL 2020 (Intel oneAPI/LLVM `--features sycl` bridge looped through a
    /// dynamically loaded C++ library — no SYCL toolchain needed to build the
    /// Rust crate).  Requires the `sycl` cargo feature and a `libjoshua_sycl`
    /// bridge built with a SYCL compiler.  Use `--device sycl`, or set
    /// `JOSHUA_SYCL_LIBRARY` to point at a non-standard bridge path.
    Sycl,
}

/// Backend plus optional device ordinal (e.g. `cuda:1`), used by
/// `--overflow-expert-cache-device`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceSelector {
    pub backend: ComputeBackend,
    pub ordinal: Option<usize>,
}

impl From<ComputeBackend> for DeviceSelector {
    fn from(backend: ComputeBackend) -> Self {
        Self {
            backend,
            ordinal: None,
        }
    }
}

/// Baseline availability order for [`ComputeBackend::Auto`].
///
/// Tries compiled backends in CUDA, Metal, OpenCL, Vulkan, SYCL order,
/// then CPU. This selects an available backend; dense placement is
/// measured separately after opening it. Qualified model preferences
/// are applied by the constructor within their benchmarked bounds.
/// Create a CUDA device on a non-blocking stream with per-slice event tracking
/// disabled so single-stream CUDA Graph capture does not record slice events.
#[cfg(feature = "cuda")]
fn new_cuda_device(ordinal: usize) -> candle_core::Result<Device> {
    static TF32_INIT: std::sync::Once = std::sync::Once::new();
    TF32_INIT.call_once(|| {
        let enabled = !matches!(std::env::var("JOSHUA_CUDA_TF32").as_deref(), Ok("0"));
        candle_core::cuda_backend::set_gemm_reduced_precision_f32(enabled);
        if enabled {
            tracing::debug!("CUDA cuBLAS TF32 enabled (set JOSHUA_CUDA_TF32=0 to disable)");
        }
    });
    let device = Device::new_cuda_with_stream(ordinal)?;
    // SAFETY: Joshua disables cudarc per-slice event tracking at device creation
    // and synchronizes cross-stream transfers and transfer-stream drops explicitly.
    unsafe { device.as_cuda_device()?.disable_event_tracking() };
    Ok(device)
}

pub(super) fn default_device() -> Device {
    #[cfg(feature = "cuda")]
    {
        match new_cuda_device(0) {
            Ok(device) => return device,
            Err(e) => tracing::warn!("CUDA unavailable, falling back to CPU: {e}"),
        }
    }
    #[cfg(feature = "metal")]
    {
        match Device::new_metal(0) {
            Ok(device) => return device,
            Err(e) => tracing::warn!("Metal unavailable, falling back to CPU: {e}"),
        }
    }
    #[cfg(feature = "opencl")]
    {
        match Device::new_opencl(0) {
            Ok(device) => {
                log_opencl_device(&device);
                return device;
            }
            Err(e) => tracing::warn!("OpenCL unavailable, falling back to CPU: {e}"),
        }
    }
    #[cfg(feature = "vulkan")]
    {
        match Device::new_vulkan(0) {
            Ok(device) => {
                log_vulkan_device(&device);
                return device;
            }
            Err(e) => tracing::warn!("Vulkan unavailable, falling back to CPU: {e}"),
        }
    }
    #[cfg(feature = "sycl")]
    {
        match Device::new_sycl(0) {
            Ok(device) => {
                log_sycl_device(&device);
                return device;
            }
            Err(e) => tracing::warn!("SYCL unavailable, falling back to CPU: {e}"),
        }
    }
    Device::Cpu
}

#[cfg(feature = "sycl")]
pub(super) fn validated_b50_sycl(device: &Device) -> bool {
    device
        .as_sycl_device()
        .is_ok_and(|d| d.ctx().canonical_quantized)
        && candle_core::sycl_backend::kernels::native_enabled()
}

#[cfg(feature = "sycl")]
pub(super) fn prefer_validated_qwen_sycl(current: Device) -> Device {
    // Only replace a backend already targeting B50. CUDA, Metal, CPU,
    // other adapters, and explicit backend requests keep their policy.
    let current_b50 = match &current {
        #[cfg(feature = "vulkan")]
        Device::Vulkan(d) => d.name().to_ascii_lowercase().contains("pro b50"),
        #[cfg(feature = "opencl")]
        Device::OpenCl(d) => d.name().to_ascii_lowercase().contains("pro b50"),
        _ => false,
    };
    if current_b50 {
        if let Ok(device) = Device::new_sycl(0) {
            if validated_b50_sycl(&device) {
                log_sycl_device(&device);
                return device;
            }
        }
    }
    current
}

/// Log which OpenCL device was opened and how it holds weights, so a
/// slow run can be read off the log: a device without host-unified
/// memory (a discrete card) copies the weights, one with it (an iGPU or
/// a CPU runtime) aliases the memory-mapped file in place.
#[cfg(feature = "opencl")]
pub(super) fn log_opencl_device(device: &Device) {
    if let Ok(ocl) = device.as_opencl_device() {
        let unified = ocl.host_unified_memory();
        tracing::info!(
            "OpenCL device: {} ({} MiB global memory, {}; native kernels {}, zero-copy weights {})",
            ocl.name(),
            ocl.global_mem_size().unwrap_or(0) >> 20,
            if unified {
                "host-unified memory"
            } else {
                "discrete memory"
            },
            if candle_core::opencl_backend::native_enabled() {
                "on"
            } else {
                "off"
            },
            if unified && candle_core::opencl_backend::zero_copy_enabled() {
                "on"
            } else {
                "off"
            },
        );
    }
}

/// Log which Vulkan device was opened and how it holds weights.
#[cfg(feature = "vulkan")]
pub(super) fn log_vulkan_device(device: &Device) {
    if let Ok(vk) = device.as_vulkan_device() {
        let lim = vk.limits();
        let zero_copy = vk.host_unified_memory()
            && vk.supports_host_memory_import()
            && candle_core::vulkan_backend::zero_copy_enabled();
        tracing::info!(
            "Vulkan device: {} ({}; native kernels {}; zero-copy weights {}; quantized GEMV {:?}, int8 dot product {}, subgroup={}, fp16={})",
            vk.name(),
            if vk.host_unified_memory() {
                "host-unified memory"
            } else {
                "discrete memory, host-visible staging"
            },
            if candle_core::vulkan_backend::native_enabled() {
                "on"
            } else {
                "off"
            },
            if zero_copy { "on" } else { "off" },
            lim.qgemv,
            if lim.int_dot { "on" } else { "off" },
            lim.subgroup_size,
            if lim.shader_float16 { "on" } else { "off" },
        );
    }
}

/// Log which SYCL device was opened and whether its native kernels are on.
#[cfg(feature = "sycl")]
pub(super) fn log_sycl_device(device: &Device) {
    if let Ok(sycl) = device.as_sycl_device() {
        tracing::info!(
            "SYCL device: {} ({}; native kernels {}; bridge {})",
            sycl.name(),
            if sycl.host_unified_memory() {
                "host-unified memory"
            } else {
                "discrete memory"
            },
            if candle_core::sycl_backend::kernels::native_enabled() {
                "on"
            } else {
                "off"
            },
            candle_core::sycl_backend::bridge_library_path().map_or_else(
                || "?".to_string(),
                // A bare file name was found by the dynamic loader's own
                // search, which does not report the directory it used.
                |p| if p.parent().is_some_and(|d| !d.as_os_str().is_empty()) {
                    p.display().to_string()
                } else {
                    format!("{} from the system library search path", p.display())
                },
            ),
        );
    }
}

/// Bounds-check a requested Metal enumeration ordinal before calling into the
/// Metal backend so out-of-range ordinals always produce a clean error rather
/// than panicking.
#[cfg_attr(not(any(feature = "metal", test)), allow(dead_code))]
fn check_metal_ordinal_in_bounds(ordinal: usize, available_count: usize) -> std::result::Result<(), String> {
    if ordinal >= available_count {
        return Err(format!(
            "Metal device ordinal {ordinal} out of range ({available_count} device(s) available)"
        ));
    }
    Ok(())
}

/// Resolve the [`ComputeBackend`] requested in [`super::EngineOptions`] to a
/// concrete candle [`Device`].
///
/// [`ComputeBackend::Auto`] follows [`default_device`], degrading to
/// CPU with a warning.  An explicit GPU request is strict: failing to
/// initialise the device — or a build without the matching cargo feature —
/// is a load error, never a silent CPU fallback.
pub(crate) fn resolve_device(backend: ComputeBackend) -> Result<Device> {
    resolve_device_ordinal(backend, 0)
}

pub(super) fn resolve_device_ordinal(backend: ComputeBackend, ordinal: usize) -> Result<Device> {
    match backend {
        ComputeBackend::Auto => Ok(default_device()),
        ComputeBackend::Cpu => Ok(Device::Cpu),
        ComputeBackend::Metal => {
            #[cfg(feature = "metal")]
            {
                let count = candle_metal_kernels::metal::Device::all().len();
                if let Err(msg) = check_metal_ordinal_in_bounds(ordinal, count) {
                    return Err(JoshuaError::ModelLoad(format!(
                        "Metal device {ordinal} requested but unavailable: {msg}. \
                         Build with `--features metal` and run on a Metal-capable Mac, \
                         or pass --device cpu / auto."
                    )));
                }
                Device::new_metal(ordinal).map_err(|e| {
                    JoshuaError::ModelLoad(format!(
                        "Metal device {ordinal} requested but unavailable: {e}. \
                         Build with `--features metal` and run on a Metal-capable Mac, \
                         or pass --device cpu / auto."
                    ))
                })
            }
            #[cfg(not(feature = "metal"))]
            {
                let _ = ordinal;
                Err(JoshuaError::ModelLoad(
                    "Metal device requested but this build has no `metal` feature. \
                     Rebuild with `cargo build --features metal`, or pass --device cpu / auto."
                        .to_string(),
                ))
            }
        }
        ComputeBackend::Cuda => {
            #[cfg(feature = "cuda")]
            {
                new_cuda_device(ordinal).map_err(|e| {
                    JoshuaError::ModelLoad(format!(
                        "CUDA device {ordinal} requested but unavailable: {e}. \
                         Build with `--features cuda` and a CUDA toolkit, \
                         or pass --device cpu / auto."
                    ))
                })
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = ordinal;
                Err(JoshuaError::ModelLoad(
                    "CUDA device requested but this build has no `cuda` feature. \
                     Rebuild with `cargo build --features cuda`, or pass --device cpu / auto."
                        .to_string(),
                ))
            }
        }
        ComputeBackend::OpenCl => {
            #[cfg(feature = "opencl")]
            {
                let device = Device::new_opencl(ordinal).map_err(|e| {
                    JoshuaError::ModelLoad(format!(
                        "OpenCL device {ordinal} requested but unavailable: {e}. \
                         Build with `--features opencl` on a host with libOpenCL \
                         (Intel iGPU/Arc, NVIDIA ICD, ...), or pass --device cpu / auto."
                    ))
                })?;
                log_opencl_device(&device);
                Ok(device)
            }
            #[cfg(not(feature = "opencl"))]
            {
                let _ = ordinal;
                Err(JoshuaError::ModelLoad(
                    "OpenCL device requested but this build has no `opencl` feature. \
                     Rebuild with `cargo build --features opencl`, or pass --device cpu / auto."
                        .to_string(),
                ))
            }
        }
        ComputeBackend::Vulkan => {
            #[cfg(feature = "vulkan")]
            {
                let device = Device::new_vulkan(ordinal).map_err(|e| {
                    JoshuaError::ModelLoad(format!(
                        "Vulkan device {ordinal} requested but unavailable: {e}. \
                         Build with `--features vulkan` on a host with libvulkan.so \
                         (AMD RADV, Intel ANV, ...), or pass --device cpu / auto."
                    ))
                })?;
                log_vulkan_device(&device);
                Ok(device)
            }
            #[cfg(not(feature = "vulkan"))]
            {
                let _ = ordinal;
                Err(JoshuaError::ModelLoad(
                    "Vulkan device requested but this build has no `vulkan` feature. \
                     Rebuild with `cargo build --features vulkan`, or pass --device cpu / auto."
                        .to_string(),
                ))
            }
        }
        ComputeBackend::Sycl => {
            #[cfg(feature = "sycl")]
            {
                let device = Device::new_sycl(ordinal).map_err(|e| {
                    JoshuaError::ModelLoad(format!(
                        "SYCL device {ordinal} requested but unavailable: {e}. \
                         Build `--features sycl` and point JOSHUA_SYCL_LIBRARY at the built \
                         libjoshua_sycl (SYCL 2020 oneAPI/LLVM bridge), or pass --device cpu / auto."
                    ))
                })?;
                log_sycl_device(&device);
                Ok(device)
            }
            #[cfg(not(feature = "sycl"))]
            {
                let _ = ordinal;
                Err(JoshuaError::ModelLoad(
                    "SYCL device requested but this build has no `sycl` feature. \
                     Rebuild with `cargo build --features sycl`, or pass --device cpu / auto."
                        .to_string(),
                ))
            }
        }
    }
}

pub(super) fn backend_matches_device(cb: ComputeBackend, dev: &Device) -> bool {
    match cb {
        ComputeBackend::Auto => false,
        ComputeBackend::Cpu => dev.is_cpu(),
        ComputeBackend::Cuda => dev.is_cuda(),
        ComputeBackend::Metal => dev.is_metal(),
        ComputeBackend::OpenCl => dev.is_opencl(),
        ComputeBackend::Vulkan => dev.is_vulkan(),
        ComputeBackend::Sycl => dev.is_sycl(),
    }
}

/// Map a Metal IOKit `registry_id` (carried in `DeviceLocation::Metal { gpu_id }`)
/// back to its enumeration ordinal in `enumerated_registry_ids`.
#[cfg_attr(not(any(feature = "metal", test)), allow(dead_code))]
fn metal_ordinal_for_registry_id_in(
    enumerated_registry_ids: &[usize],
    registry_id: usize,
) -> Option<usize> {
    enumerated_registry_ids
        .iter()
        .position(|&id| id == registry_id)
}

/// Return the enumeration ordinal of `dev` within its backend.
///
/// For CUDA, OpenCL, Vulkan, and SYCL, `DeviceLocation::*::gpu_id` is already
/// the 0-based enumeration ordinal.  For Metal, `DeviceLocation::Metal { gpu_id }`
/// stores the macOS IOKit `registry_id`, so we resolve it back against the
/// enumerated Metal devices instead of returning the registry ID as an ordinal.
pub(super) fn device_ordinal(dev: &Device) -> Option<usize> {
    match dev.location() {
        candle_core::DeviceLocation::Cpu => None,
        candle_core::DeviceLocation::Cuda { gpu_id }
        | candle_core::DeviceLocation::OpenCl { gpu_id }
        | candle_core::DeviceLocation::Vulkan { gpu_id }
        | candle_core::DeviceLocation::Sycl { gpu_id } => Some(gpu_id),
        candle_core::DeviceLocation::Metal { gpu_id } => {
            #[cfg(feature = "metal")]
            {
                let enumerated: Vec<usize> = candle_metal_kernels::metal::Device::all()
                    .into_iter()
                    .map(|d| d.registry_id() as usize)
                    .collect();
                metal_ordinal_for_registry_id_in(&enumerated, gpu_id)
            }
            #[cfg(not(feature = "metal"))]
            {
                let _ = gpu_id;
                None
            }
        }
    }
}

/// Pick the smallest 0-based enumeration ordinal not present in `used_ordinals`.
fn next_unused_ordinal(used_ordinals: &[usize]) -> usize {
    (0usize..).find(|o| !used_ordinals.contains(o)).unwrap_or(0)
}

/// Choose the first Metal enumeration ordinal whose registry ID is not in
/// `used_registry_ids`, or `enumerated_registry_ids.len()` (out of range, so
/// device resolution fails cleanly instead of reusing an occupied GPU) when
/// every Metal GPU is already in use.
#[cfg_attr(not(any(feature = "metal", test)), allow(dead_code))]
fn next_unused_metal_ordinal(
    enumerated_registry_ids: &[usize],
    used_registry_ids: &[usize],
) -> usize {
    enumerated_registry_ids
        .iter()
        .position(|id| !used_registry_ids.contains(id))
        .unwrap_or(enumerated_registry_ids.len())
}

/// Choose the backend ordinal for an overflow [`DeviceSelector`].
///
/// An explicit `sel.ordinal` is honoured verbatim; a bare backend skips any
/// ordinals (or Metal registry IDs) already occupied by `used_devices`.
pub(super) fn select_overflow_ordinal(sel: DeviceSelector, used_devices: &[&Device]) -> usize {
    if let Some(ord) = sel.ordinal {
        return ord;
    }
    if sel.backend == ComputeBackend::Metal {
        #[cfg(feature = "metal")]
        {
            let used_registry_ids: Vec<usize> = used_devices
                .iter()
                .filter_map(|d| match d.location() {
                    candle_core::DeviceLocation::Metal { gpu_id } => Some(gpu_id),
                    _ => None,
                })
                .collect();
            let enumerated_registry_ids: Vec<usize> = candle_metal_kernels::metal::Device::all()
                .into_iter()
                .map(|d| d.registry_id() as usize)
                .collect();
            return next_unused_metal_ordinal(&enumerated_registry_ids, &used_registry_ids);
        }
        #[cfg(not(feature = "metal"))]
        {
            return 0;
        }
    }
    let used: Vec<usize> = used_devices
        .iter()
        .filter(|d| backend_matches_device(sel.backend, d))
        .filter_map(|d| device_ordinal(d))
        .collect();
    next_unused_ordinal(&used)
}

/// Resolve `--overflow-expert-cache-device` to a distinct non-CPU accelerator.
pub(super) fn resolve_overflow_device(
    sel: DeviceSelector,
    device: &Device,
    dense_device: &Device,
    explicit_cache_device: Option<&Device>,
) -> Result<Device> {
    if sel.backend == ComputeBackend::Cpu {
        return Err(JoshuaError::ModelLoad(
            "--overflow-expert-cache-device requires an accelerator GPU, not CPU".into(),
        ));
    }
    let mut used_devices = Vec::with_capacity(3);
    used_devices.push(device);
    used_devices.push(dense_device);
    if let Some(cd) = explicit_cache_device {
        used_devices.push(cd);
    }
    let ordinal = select_overflow_ordinal(sel, &used_devices);
    let candidate = resolve_device_ordinal(sel.backend, ordinal)?;
    if candidate.is_cpu() || candidate.is_sycl_cpu() {
        return Err(JoshuaError::ModelLoad(
            "--overflow-expert-cache-device requires an accelerator GPU, not CPU".into(),
        ));
    }
    let primary_cache_dev = explicit_cache_device.unwrap_or(device);
    if same_physical_device(&candidate, primary_cache_dev)
        || same_physical_device(&candidate, device)
        || same_physical_device(&candidate, dense_device)
    {
        return Err(JoshuaError::ModelLoad(
            "--overflow-expert-cache-device must be a distinct physical GPU from \
             --device and --expert-cache-device"
                .into(),
        ));
    }
    Ok(candidate)
}

pub(crate) fn adapter_name(dev: &Device) -> Option<String> {
    match dev {
        #[cfg(feature = "cuda")]
        Device::Cuda(d) => d
            .cuda_stream()
            .context()
            .name()
            .ok()
            .map(|s| s.trim().to_ascii_lowercase()),
        #[cfg(feature = "opencl")]
        Device::OpenCl(d) => Some(d.name().trim().to_ascii_lowercase()),
        #[cfg(feature = "sycl")]
        Device::Sycl(d) => Some(d.name().trim().to_ascii_lowercase()),
        #[cfg(feature = "vulkan")]
        Device::Vulkan(d) => Some(d.name().trim().to_ascii_lowercase()),
        _ => None,
    }
}

pub(super) fn same_physical_device_from_meta(
    same_location: bool,
    same_backend: bool,
    name_a: Option<&str>,
    name_b: Option<&str>,
) -> bool {
    if same_location {
        return true;
    }
    if same_backend {
        // Distinct ordinals on the same backend (e.g. Cuda(0) vs Cuda(1))
        // are distinct physical cards even when they share the same model name.
        return false;
    }
    let norm = |s: &str| {
        s.split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_lowercase()
    };
    match (name_a.map(norm), name_b.map(norm)) {
        (Some(na), Some(nb)) if !na.is_empty() && !nb.is_empty() => {
            na == nb || na.contains(&nb) || nb.contains(&na)
        }
        // Cross-backend identities cannot be compared: refuse to treat two
        // runtimes as distinct GPUs to prevent double-budgeting VRAM.
        _ => true,
    }
}

pub(super) fn same_physical_device(a: &Device, b: &Device) -> bool {
    if a.is_cpu() || b.is_cpu() {
        return a.is_cpu() && b.is_cpu();
    }
    let loc_a = a.location();
    let loc_b = b.location();
    let same_location = loc_a == loc_b;
    let same_backend = std::mem::discriminant(&loc_a) == std::mem::discriminant(&loc_b);
    let na = adapter_name(a);
    let nb = adapter_name(b);
    same_physical_device_from_meta(same_location, same_backend, na.as_deref(), nb.as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_matches_device_checks_variant() {
        assert!(backend_matches_device(ComputeBackend::Cpu, &Device::Cpu));
        assert!(!backend_matches_device(ComputeBackend::Auto, &Device::Cpu));
        assert!(!backend_matches_device(ComputeBackend::Cuda, &Device::Cpu));
        assert!(!backend_matches_device(ComputeBackend::Metal, &Device::Cpu));
    }

    #[test]
    fn same_physical_device_guards_cross_backend_and_allows_distinct_ordinals() {
        assert!(same_physical_device_from_meta(true, true, None, None));
        // Two identical cards on the same backend with different ordinals.
        assert!(!same_physical_device_from_meta(
            false,
            true,
            Some("NVIDIA GeForce RTX 5060 Ti"),
            Some("NVIDIA GeForce RTX 5060 Ti"),
        ));
        // Same card seen through two runtimes with slightly different prefixes.
        assert!(same_physical_device_from_meta(
            false,
            false,
            Some("NVIDIA GeForce RTX 5060 Ti"),
            Some("GeForce RTX 5060 Ti"),
        ));
        // Distinct physical cards across runtimes.
        assert!(!same_physical_device_from_meta(
            false,
            false,
            Some("NVIDIA GeForce RTX 5060 Ti"),
            Some("Intel(R) Arc(TM) Pro B50 Graphics"),
        ));
        // Missing or empty cross-backend adapter name fails closed.
        assert!(same_physical_device_from_meta(
            false,
            false,
            None,
            Some("NVIDIA GeForce RTX 5060 Ti"),
        ));
        assert!(same_physical_device_from_meta(
            false,
            false,
            Some(""),
            Some("foo")
        ));
    }

    /// Regression for #5011666275: out-of-range Metal ordinals (e.g. `metal:1`
    /// on a single-GPU Mac or `metal:0` when no Metal device exists) must
    /// produce an error instead of panicking inside `MetalDevice::new`.
    #[test]
    fn out_of_range_metal_ordinal_returns_error_instead_of_panicking() {
        assert!(check_metal_ordinal_in_bounds(0, 1).is_ok());
        assert!(check_metal_ordinal_in_bounds(1, 2).is_ok());

        let single_gpu_err = check_metal_ordinal_in_bounds(1, 1).unwrap_err();
        assert!(
            single_gpu_err.contains("ordinal 1 out of range (1 device(s) available)"),
            "got: {single_gpu_err}"
        );

        let no_gpu_err = check_metal_ordinal_in_bounds(0, 0).unwrap_err();
        assert!(
            no_gpu_err.contains("ordinal 0 out of range (0 device(s) available)"),
            "got: {no_gpu_err}"
        );

        // `resolve_device_ordinal(ComputeBackend::Metal, 1)` must return a
        // `JoshuaError::ModelLoad` cleanly (never panic) on every build,
        // whether `metal` is compiled in or not.
        let err = resolve_device_ordinal(ComputeBackend::Metal, 1).unwrap_err();
        assert!(
            matches!(err, JoshuaError::ModelLoad(_)),
            "expected ModelLoad error, got: {err:?}"
        );
    }

    /// Regression for #5011666399: Metal's `DeviceLocation::Metal { gpu_id }`
    /// carries the IOKit registry ID (e.g. `0x1000004a5`), not the 0-based
    /// enumeration ordinal. Bare `--overflow-expert-cache-device metal` must
    /// compare registry IDs against enumerated devices rather than comparing
    /// a registry ID against `0, 1, ...`.
    #[test]
    fn metal_bare_selector_picks_second_gpu_by_registry_id() {
        const REG_GPU0: usize = 0x1000_004a5;
        const REG_GPU1: usize = 0x1000_004b2;

        // Mapping registry IDs back to enumeration ordinals.
        assert_eq!(
            metal_ordinal_for_registry_id_in(&[REG_GPU0, REG_GPU1], REG_GPU0),
            Some(0)
        );
        assert_eq!(
            metal_ordinal_for_registry_id_in(&[REG_GPU0, REG_GPU1], REG_GPU1),
            Some(1)
        );
        assert_eq!(
            metal_ordinal_for_registry_id_in(&[REG_GPU0], REG_GPU1),
            None
        );

        // Dual-GPU Mac with GPU 0 in use: bare `metal` picks ordinal 1 (not 0!).
        assert_eq!(
            next_unused_metal_ordinal(&[REG_GPU0, REG_GPU1], &[REG_GPU0]),
            1
        );
        // Dual-GPU Mac with GPU 1 in use: bare `metal` picks ordinal 0.
        assert_eq!(
            next_unused_metal_ordinal(&[REG_GPU0, REG_GPU1], &[REG_GPU1]),
            0
        );
        // Dual-GPU Mac with neither GPU in use (e.g. `--device cpu`): picks ordinal 0.
        assert_eq!(next_unused_metal_ordinal(&[REG_GPU0, REG_GPU1], &[]), 0);
        // Single-GPU Mac with GPU 0 in use: returns out-of-range ordinal 1 so
        // `resolve_device_ordinal` fails cleanly instead of reopening GPU 0.
        assert_eq!(next_unused_metal_ordinal(&[REG_GPU0], &[REG_GPU0]), 1);
        // Dual-GPU Mac with both GPUs already in use: returns out-of-range 2.
        assert_eq!(
            next_unused_metal_ordinal(&[REG_GPU0, REG_GPU1], &[REG_GPU0, REG_GPU1]),
            2
        );
        // No Metal GPUs available: returns 0 (which fails out-of-range cleanly).
        assert_eq!(next_unused_metal_ordinal(&[], &[]), 0);
    }

    #[test]
    fn next_unused_ordinal_skips_occupied_slots() {
        assert_eq!(next_unused_ordinal(&[]), 0);
        assert_eq!(next_unused_ordinal(&[0]), 1);
        assert_eq!(next_unused_ordinal(&[1]), 0);
        assert_eq!(next_unused_ordinal(&[0, 1]), 2);
        assert_eq!(next_unused_ordinal(&[0, 2]), 1);
    }

    #[test]
    fn resolve_overflow_device_rejects_cpu_selector() {
        let err = resolve_overflow_device(
            DeviceSelector::from(ComputeBackend::Cpu),
            &Device::Cpu,
            &Device::Cpu,
            None,
        )
        .unwrap_err();
        assert!(matches!(err, JoshuaError::ModelLoad(_)));
        assert!(err.to_string().contains("not CPU"), "got: {err}");
    }
}
