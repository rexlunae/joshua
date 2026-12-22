//! Grouped quantized matvec (`QMatMul::grouped_matvec`) on SYCL: every
//! group's rows are bitwise what the one-weight matmul returns, for the
//! one-row (`k_qgemv`) and multi-row (`k_qgemv_mr`) kernels, a shared input
//! and stacked per-group inputs, and more weights than one launch takes.
//!
//! Runs on a SYCL device, or on the CPU through the bridge's host emulation:
//!   c++ -std=c++20 -O2 -fPIC -shared -Ivendor/candle-core/src/sycl_backend/emu \
//!       vendor/candle-core/src/sycl_backend/bridge.cpp -o /tmp/libjoshua_sycl.so
//!   JOSHUA_SYCL_LIBRARY=/tmp/libjoshua_sycl.so \
//!       cargo test --release --features sycl --test sycl_grouped_matvec_tests
#![cfg(all(feature = "sycl", target_os = "linux"))]

use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{Device, Module, Result, Tensor};
use std::sync::Arc;

fn weights(dev: &Device, dtype: GgmlDType, g: usize, n: usize, k: usize) -> Result<Vec<QMatMul>> {
    (0..g)
        .map(|i| {
            let w = Tensor::randn(0f32, 1f32, (n, k), &Device::Cpu)?.affine(1.0, i as f64 * 0.01)?;
            let q = QTensor::quantize(&w, dtype)?;
            let q = QTensor::new(
                candle_core::quantized::QStorage::from_data(std::borrow::Cow::Owned(q.data()?.into_owned()), dev, dtype)?,
                (n, k),
            )?;
            Ok(QMatMul::QTensor(Arc::new(q)))
        })
        .collect()
}

fn bits(t: &Tensor) -> Result<Vec<u32>> {
    Ok(t.flatten_all()?.to_vec1::<f32>()?.into_iter().map(f32::to_bits).collect())
}

#[test]
fn grouped_matvec_matches_one_weight_at_a_time_bitwise() -> Result<()> {
    let Ok(dev) = Device::new_sycl(0) else {
        eprintln!("no SYCL device; skipping");
        return Ok(());
    };
    // Q8_0 takes the one-row kernel, Q4_K the multi-row kernel.
    for dtype in [GgmlDType::Q8_0, GgmlDType::Q4K, GgmlDType::Q6K] {
        for g in [1usize, 3, 10] {
            let (n, k) = (48usize, 512usize);
            let ws = weights(&dev, dtype, g, n, k)?;
            let refs: Vec<&QMatMul> = ws.iter().collect();
            let x = Tensor::randn(0f32, 1f32, (1, k), &Device::Cpu)?.to_device(&dev)?;

            let got = QMatMul::grouped_matvec(&refs, &x, true)?
                .unwrap_or_else(|| panic!("{dtype:?} g={g}: grouped matvec refused"));
            assert_eq!(got.dims(), [g, n]);
            for (i, w) in ws.iter().enumerate() {
                let want = w.forward(&x)?;
                assert_eq!(bits(&got.narrow(0, i, 1)?)?, bits(&want)?, "{dtype:?} g={g} shared, group {i}");
            }

            // Stacked inputs: group i reads row i.
            let xs = Tensor::randn(0f32, 1f32, (g, k), &Device::Cpu)?.to_device(&dev)?;
            let got = QMatMul::grouped_matvec(&refs, &xs, false)?
                .unwrap_or_else(|| panic!("{dtype:?} g={g}: grouped matvec refused"));
            for (i, w) in ws.iter().enumerate() {
                let want = w.forward(&xs.narrow(0, i, 1)?.contiguous()?)?;
                assert_eq!(bits(&got.narrow(0, i, 1)?)?, bits(&want)?, "{dtype:?} g={g} stacked, group {i}");
            }
        }
    }

    // Mixed shapes fall back to the caller.
    let a = weights(&dev, GgmlDType::Q8_0, 1, 48, 512)?;
    let b = weights(&dev, GgmlDType::Q8_0, 1, 32, 512)?;
    let x = Tensor::randn(0f32, 1f32, (1, 512), &Device::Cpu)?.to_device(&dev)?;
    assert!(QMatMul::grouped_matvec(&[&a[0], &b[0]], &x, true)?.is_none());
    Ok(())
}
