use cudaforge::{KernelBuilder, Result};
use std::env;
use std::path::PathBuf;

fn main() -> Result<()> {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=src/compatibility.cuh");
    println!("cargo::rerun-if-changed=src/cuda_utils.cuh");
    println!("cargo::rerun-if-changed=src/kv_utils.cuh");
    println!("cargo::rerun-if-changed=src/binary_op_macros.cuh");
    println!("cargo::rerun-if-changed=src/gated_delta.cu");
    println!("cargo::rerun-if-changed=src/qwen4hc.cu");
    println!("cargo::rerun-if-changed=src/qwen4delta.cu");
    println!("cargo::rerun-if-changed=src/routing_weights.cu");
    println!("cargo::rerun-if-changed=src/mlp_ops.cu");
    println!("cargo::rerun-if-changed=src/swiglu.cu");
    println!("cargo::rerun-if-changed=src/flash_attn.cu");
    println!("cargo::rerun-if-changed=src/flash_attn_tc.cu");
    println!("cargo::rerun-if-changed=src/argmax.cu");

    // Build for PTX
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let ptx_path = out_dir.join("ptx.rs");
    let bindings = KernelBuilder::new()
        .source_dir("src") // Scan src/ for .cu files
        .exclude(&["moe_*.cu", "mmvq_gguf.cu", "mmq_*.cu"]) // Exclude statically compiled kernels from ptx build
        .arg("--expt-relaxed-constexpr")
        .arg("-std=c++17")
        .arg("-O3")
        .build_ptx()?;

    bindings.write(&ptx_path)?;

    // The WMMA (tensor-core) MoE kernels need compute capability >= 7.0.
    // They export `moe_gemm_wmma` / `moe_gemm_gguf_prefill`, neither of which
    // candle-core 0.11 calls (the live MoE path is `indexed_moe_forward`,
    // compiled to PTX separately), so on pre-Volta parts they are omitted
    // rather than failing the whole crate on `load_matrix_sync`.
    let compute_cap = cudaforge::detect_compute_cap()
        .map(|arch| arch.base())
        .unwrap_or(80);
    let mut moe_sources = vec![
        "src/moe/moe_gguf.cu",
        "src/mmvq_gguf.cu",
            "src/mmq_gguf/mmq_quantize.cu",
            "src/mmq_gguf/mmq_instance_q4_0.cu",
            "src/mmq_gguf/mmq_instance_q4_1.cu",
            "src/mmq_gguf/mmq_instance_q5_0.cu",
            "src/mmq_gguf/mmq_instance_q5_1.cu",
            "src/mmq_gguf/mmq_instance_q8_0.cu",
            "src/mmq_gguf/mmq_instance_q2_k.cu",
            "src/mmq_gguf/mmq_instance_q3_k.cu",
            "src/mmq_gguf/mmq_instance_q4_k.cu",
            "src/mmq_gguf/mmq_instance_q5_k.cu",
            "src/mmq_gguf/mmq_instance_q6_k.cu",
    ];
    if compute_cap >= 70 {
        moe_sources.push("src/moe/moe_wmma.cu");
        moe_sources.push("src/moe/moe_wmma_gguf.cu");
    }
    let mut moe_builder = KernelBuilder::default()
        .source_files(moe_sources)
        .arg("--expt-relaxed-constexpr")
        .arg("-std=c++17")
        .arg("-O3");

    // Disable bf16 WMMA kernels on GPUs older than sm_80 (Ampere).
    // bf16 WMMA fragments require compute capability >= 8.0.
    if compute_cap < 80 {
        moe_builder = moe_builder.arg("-DNO_BF16_KERNEL");
    }

    let mut is_target_msvc = false;
    if let Ok(target) = std::env::var("TARGET") {
        if target.contains("msvc") {
            is_target_msvc = true;
            moe_builder = moe_builder.arg("-D_USE_MATH_DEFINES");
        }
    }

    if !is_target_msvc {
        moe_builder = moe_builder.arg("-Xcompiler").arg("-fPIC");
    }

    moe_builder.build_lib(out_dir.join("libmoe.a"))?;
    println!("cargo:rustc-link-search={}", out_dir.display());
    println!("cargo:rustc-link-lib=moe");
    // cudarc opens its libraries at run time, so it no longer adds the
    // toolkit's library directory to the link; the runtime needs it.
    let toolkit = cudaforge::CudaToolkit::detect()?;
    println!(
        "cargo:rustc-link-search=native={}",
        toolkit.lib_dir.display()
    );
    if is_target_msvc {
        println!("cargo:rustc-link-lib=dylib=cudart");
    } else {
        // The CUDA runtime is linked statically, so a program built with
        // these kernels starts without the toolkit's library directory on
        // its loader path: an app that runs copies of itself in a sandbox,
        // where only the system libraries are mounted, still starts. The
        // driver (libcuda) is opened at run time by cudarc either way.
        println!("cargo:rustc-link-lib=static=cudart_static");
        for system in ["dl", "rt", "pthread", "stdc++"] {
            println!("cargo:rustc-link-lib={system}");
        }
    }
    Ok(())
}
