//! Decode attention time and KV memory per `--kv-cache-type`.
//!
//! Fills one layer's cache to each context length with the same rows in
//! each format (f32, f16, q8), then times single-token decode steps through
//! `cached_attention_typed` (the fused CPU decode kernel: append one row,
//! attend over the whole context).  Geometry is a typical GQA layer (32
//! query heads, 8 KV heads, head dim 128).  CPU only:
//! `cargo run --release --example bench_kv_cache_type`.

use std::time::Instant;

use candle_core::{Device, Tensor};
use joshua::attention::{cached_attention_typed, kv_bytes, KvCache, KvCacheType};

fn main() -> candle_core::Result<()> {
    let dev = Device::Cpu;
    let (n_head, n_kv, d) = (32usize, 8usize, 128usize);
    let steps = 256usize;
    let scale = 1.0 / (d as f64).sqrt();
    println!("ctx\ttype\tKV MiB/layer\tus/step\tvs f32");
    for ctx in [1024usize, 4096, 16384] {
        let k = Tensor::randn(0f32, 1f32, (1, n_kv, ctx, d), &dev)?;
        let v = Tensor::randn(0f32, 1f32, (1, n_kv, ctx, d), &dev)?;
        let q1 = Tensor::randn(0f32, 1f32, (1, n_head, 1, d), &dev)?;
        let k1 = Tensor::randn(0f32, 1f32, (1, n_kv, 1, d), &dev)?;
        let v1 = Tensor::randn(0f32, 1f32, (1, n_kv, 1, d), &dev)?;
        let mut base = 0f64;
        for ty in [KvCacheType::F32, KvCacheType::F16, KvCacheType::Q8] {
            let mut kv: KvCache = None;
            // Fill without a query cost worth timing: one prefill-sized chunk
            // per 512 rows (the attention output is discarded).
            for at in (0..ctx).step_by(512) {
                let n = 512.min(ctx - at);
                let q = Tensor::zeros((1, n_head, n, d), candle_core::DType::F32, &dev)?;
                let mask = joshua::moe::causal_mask(n, at, &dev)?;
                cached_attention_typed(
                    &mut kv,
                    ty,
                    &q,
                    k.narrow(2, at, n)?,
                    v.narrow(2, at, n)?,
                    Some(&mask),
                    scale,
                )?;
            }
            let mib = kv_bytes(&kv) as f64 / (1 << 20) as f64;
            // Warm up, then time `steps` decode steps.
            cached_attention_typed(&mut kv, ty, &q1, k1.clone(), v1.clone(), None, scale)?;
            let start = Instant::now();
            for _ in 0..steps {
                cached_attention_typed(&mut kv, ty, &q1, k1.clone(), v1.clone(), None, scale)?;
            }
            let us = start.elapsed().as_secs_f64() * 1e6 / steps as f64;
            if ty == KvCacheType::F32 {
                base = us;
            }
            println!("{ctx}\t{ty}\t{mib:.1}\t{us:.1}\t{:.2}x", base / us);
        }
    }
    Ok(())
}
