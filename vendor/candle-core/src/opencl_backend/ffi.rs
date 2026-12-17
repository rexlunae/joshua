//! The OpenCL entry points, opened from the system's OpenCL library at run
//! time rather than linked. A program built with the `opencl` feature then
//! starts where no OpenCL library is on its loader path (a host without
//! one, or a sandbox that mounts only the system libraries); the library
//! is opened when a device is first looked for, and a missing one means no
//! OpenCL devices.
//!
//! Each entry point keeps its C name and signature as an `unsafe fn` here,
//! so callers read as they did against the linked library. They may only
//! be called after [`load`] succeeded, which every caller reaches through
//! device discovery. Code outside the backend that compiles its own
//! programs (joshua's conv1d and NVFP4 kernels) calls these too, so no part
//! of a build links the OpenCL library.

#![allow(non_snake_case, clippy::too_many_arguments)]

use std::ffi::c_void;
use std::sync::OnceLock;

/// The names the OpenCL ICD loader goes by, most specific first.
const LIBRARY_NAMES: &[&str] = &[
    "libOpenCL.so.1",
    "libOpenCL.so",
    "/System/Library/Frameworks/OpenCL.framework/OpenCL",
    "OpenCL.dll",
];

type Notify = Option<unsafe extern "C" fn(*const c_void, *const c_void, usize, *mut c_void)>;

macro_rules! opencl_api {
    ($( fn $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty; )*) => {
        struct Api {
            _library: libloading::Library,
            $( $name: unsafe extern "C" fn($($ty),*) -> $ret, )*
        }

        fn open() -> Result<Api, String> {
            // SAFETY: opening the ICD loader runs only its initializers.
            let library = LIBRARY_NAMES
                .iter()
                .find_map(|name| unsafe { libloading::Library::new(name) }.ok())
                .ok_or_else(|| {
                    format!("cannot open the OpenCL library (tried {})", LIBRARY_NAMES.join(", "))
                })?;
            // SAFETY: each symbol is the OpenCL 1.2 entry point of that name,
            // declared with its C signature; the library outlives the pointers
            // because `Api` keeps it.
            unsafe {
                $(
                    let $name = *library
                        .get::<unsafe extern "C" fn($($ty),*) -> $ret>(
                            concat!(stringify!($name), "\0").as_bytes(),
                        )
                        .map_err(|e| format!("the OpenCL library lacks {}: {e}", stringify!($name)))?;
                )*
                Ok(Api { _library: library, $( $name, )* })
            }
        }

        $(
            /// The OpenCL entry point of this name; see the module docs.
            ///
            /// # Safety
            ///
            /// As for the C function, and only after [`load`] succeeded.
            pub unsafe fn $name($($arg: $ty),*) -> $ret {
                (api().$name)($($arg),*)
            }
        )*
    };
}

opencl_api! {
    fn clGetPlatformIDs(num_entries: u32, platforms: *mut usize, num_platforms: *mut u32) -> i32;
    fn clGetDeviceIDs(platform: usize, device_type: u64, num_entries: u32, devices: *mut usize, num_devices: *mut u32) -> i32;
    fn clGetDeviceInfo(device: usize, param: u32, size: usize, value: *mut c_void, ret: *mut usize) -> i32;
    fn clCreateContext(properties: *const c_void, num_devices: u32, devices: *const usize, pfn_notify: Notify, user_data: *mut c_void, errcode_ret: *mut i32) -> usize;
    fn clCreateCommandQueue(context: usize, device: usize, properties: u64, errcode_ret: *mut i32) -> usize;
    fn clCreateBuffer(context: usize, flags: u64, size: usize, host_ptr: *mut c_void, errcode_ret: *mut i32) -> usize;
    fn clEnqueueWriteBuffer(command_queue: usize, buffer: usize, blocking_write: u8, offset: usize, size: usize, ptr: *const c_void, num_events_in_wait_list: u32, event_wait_list: *const usize, event: *mut usize) -> i32;
    fn clEnqueueReadBuffer(command_queue: usize, buffer: usize, blocking_read: u8, offset: usize, size: usize, ptr: *mut c_void, num_events_in_wait_list: u32, event_wait_list: *const usize, event: *mut usize) -> i32;
    fn clEnqueueCopyBuffer(command_queue: usize, src: usize, dst: usize, src_offset: usize, dst_offset: usize, size: usize, num_events_in_wait_list: u32, event_wait_list: *const usize, event: *mut usize) -> i32;
    fn clFinish(command_queue: usize) -> i32;
    fn clReleaseMemObject(memobj: usize) -> i32;
    fn clReleaseCommandQueue(command_queue: usize) -> i32;
    fn clReleaseContext(context: usize) -> i32;
    fn clCreateProgramWithSource(context: usize, count: u32, strings: *const *const c_void, lengths: *const usize, err: *mut i32) -> usize;
    fn clBuildProgram(program: usize, ndev: u32, devices: *const usize, opts: *const c_void, cb: *const c_void, ud: *const c_void) -> i32;
    fn clGetProgramBuildInfo(program: usize, device: usize, param: u32, size: usize, value: *mut c_void, ret: *mut usize) -> i32;
    fn clCreateKernel(program: usize, name: *const c_void, err: *mut i32) -> usize;
    fn clSetKernelArg(kernel: usize, index: u32, size: usize, value: *const c_void) -> i32;
    fn clEnqueueNDRangeKernel(q: usize, kernel: usize, dim: u32, off: *const usize, gsz: *const usize, lsz: *const usize, nev: u32, ev: *const usize, e: *mut usize) -> i32;
    fn clReleaseProgram(program: usize) -> i32;
    fn clReleaseKernel(kernel: usize) -> i32;
}

static API: OnceLock<Result<Api, String>> = OnceLock::new();

/// Open the OpenCL library once; the reason it could not be, if not.
pub fn load() -> Result<(), String> {
    API.get_or_init(open).as_ref().map(|_| ()).map_err(Clone::clone)
}

fn api() -> &'static Api {
    match API.get() {
        Some(Ok(api)) => api,
        // Every entry point is reached through a device, and devices are
        // only found after `load` succeeded.
        _ => panic!("an OpenCL entry point was called before the library was opened"),
    }
}
