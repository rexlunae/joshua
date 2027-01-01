use super::*;
use super::cpu::*;
#[cfg(feature = "cuda")]
use super::cuda::*;
use super::kv_cache::*;
use super::metal::*;
use super::rope::*;
#[cfg(feature = "vulkan")]
use super::vulkan::*;
use crate::kv_compress::{q8_blocks, KvRows};
use candle_core::{Device, DType, Result, Tensor};
use candle_nn::ops::softmax_last_dim;

    #[test]
    fn a_mask_that_does_not_match_the_cache_is_rebuilt() -> Result<()> {
        let dev = Device::Cpu;
        let (seq_len, seq_total) = (4usize, 10usize);

        // What a rewound/pooled session hands over: a mask for 6 positions while the cache
        // holds 10.  Adding it to the scores used to fail the whole turn (issue #264).
        let stale = crate::moe::causal_mask(seq_len, 2, &dev)?;
        let fixed = mask_for(Some(&stale), seq_len, seq_total, &dev)?.expect("rebuilt mask");
        assert_eq!(fixed.dims4()?, (1, 1, seq_len, seq_total));

        // Causal, so row i sees 0..=i+past and nothing after it.
        let values = fixed.flatten_all()?.to_vec1::<f32>()?;
        let past = seq_total - seq_len;
        for row in 0..seq_len {
            for col in 0..seq_total {
                let allowed = col <= row + past;
                let value = values[row * seq_total + col];
                assert_eq!(value.is_finite(), allowed, "row {row} col {col}: {value}");
            }
        }

        // A mask that already matches is passed through untouched.
        let matching = crate::moe::causal_mask(seq_len, past, &dev)?;
        let kept = mask_for(Some(&matching), seq_len, seq_total, &dev)?.expect("kept mask");
        assert_eq!(kept.dims4()?, matching.dims4()?);

        // No mask stays no mask.
        assert!(mask_for(None, seq_len, seq_total, &dev)?.is_none());
        Ok(())
    }

    #[test]
    fn interleaved_rope_rotation_matches_f64_and_cache_chunks() -> Result<()> {
        let (batch, heads, seq, dim, offset) = (2, 4, 33, 64, 17);
        let data: Vec<f32> = (0..batch*heads*seq*dim)
            .map(|i| ((i%251) as f32-125.)*0.25).collect();
        #[allow(unused_mut)] // accelerator builds push their devices
        let mut devices = vec![Device::Cpu];
        #[cfg(feature = "vulkan")]
        if let Ok(dev) = Device::new_vulkan(0) { devices.push(dev); }
        for dev in devices {
            let rope = Rope::new(dim, 10000., offset+seq, RopeStyle::Interleaved, &dev)?;
            let (cos,sin) = rope.tables();
            let cos = cos.to_vec2::<f32>()?;
            let sin = sin.to_vec2::<f32>()?;
            let x = Tensor::from_vec(data.clone(), (batch,heads,seq,dim), &dev)?;
            let whole = rope.apply(&x, offset)?.flatten_all()?.to_vec1::<f32>()?;
            let mut chunks = Vec::with_capacity(seq);
            for t in 0..seq {
                chunks.push(rope.apply(&x.narrow(2,t,1)?.contiguous()?, offset+t)?);
            }
            let chunked = Tensor::cat(&chunks,2)?.flatten_all()?.to_vec1::<f32>()?;
            assert_eq!(whole, chunked, "{dev:?} prefill/decode");
            let wide = if dev.is_cpu() {
                std::env::var("JOSHUA_CPU_DOT_F64").is_ok_and(|v| v=="1")
            } else {
                std::env::var("JOSHUA_VULKAN_DOT_F64").is_ok_and(|v| v=="1")
            };
            for bh in 0..batch*heads { for t in 0..seq { for pair in 0..dim/2 {
                let i = (bh*seq+t)*dim+2*pair;
                let (a,b,c,s) = (data[i] as f64, data[i+1] as f64,
                    cos[offset+t][pair] as f64, sin[offset+t][pair] as f64);
                for (got,want) in [(whole[i],(a*c-b*s) as f32),(whole[i+1],(a*s+b*c) as f32)] {
                    if wide { assert_eq!(got,want,"{dev:?} bh={bh} t={t} pair={pair}"); }
                    else { assert!((got-want).abs()<=1e-5); }
                }
            }}}
        }
        Ok(())
    }

    #[test]
    fn rope_tables_match_independent_high_precision_reference() -> Result<()> {
        // 80-decimal-digit mpmath evaluation of position * exact f32 frequency.
        // Include B50's small-angle failure and phases where f32 multiplication
        // loses enough precision to affect a long-context rotation.
        let cases = [
            (1, 0, 0.008001041911156768, 0.9999679911518847),
            (249, 0, 0.9124826688588965, -0.4091153615206173),
            (65535, 0, 0.2879608746577615, -0.9576421746489328),
            (65535, 1, 0.9813275592311402, 0.19234401860586398),
            (65535, 2, 0.06548809955881085, 0.9978533503557401),
        ];
        #[allow(unused_mut)] // accelerator builds push their devices
        let mut devices = vec![Device::Cpu];
        #[cfg(feature = "vulkan")]
        if let Ok(dev) = Device::new_vulkan(0) {
            devices.push(dev);
        }
        #[cfg(feature = "sycl")]
        if let Ok(dev) = Device::new_sycl(0) {
            devices.push(dev);
        }
        for dev in &devices {
            for scale in [1f32, 1.25] {
                let rope = Rope::from_inv_freq(
                    vec![0.008001127280294895f32, 1., 1e-6],
                    65536, scale, RopeStyle::Interleaved, dev,
                )?;
                let (cos, sin) = rope.tables();
                let sin = sin.to_vec2::<f32>()?;
                let cos = cos.to_vec2::<f32>()?;
                for &(pos, freq, s, c) in &cases {
                    assert_eq!(sin[pos][freq], (s * scale as f64) as f32);
                    assert_eq!(cos[pos][freq], (c * scale as f64) as f32);
                }
            }
        }
        Ok(())
    }

    /// The bytes charged for a cache are its cached rows, and a fork holds
    /// exactly those rows in a buffer of their own, so the two agree even
    /// when the live cache has room for more.
    #[test]
    fn kv_bytes_count_cached_rows_and_forks_are_exact() -> Result<()> {
        let dev = Device::Cpu;
        let row = |i: usize| Tensor::full(i as f32, (1, 2, 1, 3), &dev);
        // `new` only sizes the buffers; the rows come from `append`.
        let mut cache = SeqKvCache::new(&row(0)?, &row(0)?)?;
        for i in 0..5 {
            cache.append(&row(i)?, &row(i)?)?;
        }
        let kv = Some(cache);
        let cap = kv.as_ref().unwrap().k().dim(2)?;
        assert!(cap > 5, "the buffer grew past the rows used ({cap})");
        let per_row = 2 * 3 * 4 * 2; // heads × dim × f32 × (k and v)
        assert_eq!(kv_bytes(&kv), 5 * per_row);
        let fork = fork_kv(&kv, 3, &dev)?;
        let f = fork.as_ref().unwrap();
        assert_eq!((f.len(), f.k().dim(2)?), (3, 3));
        assert_eq!(kv_bytes(&fork), 3 * per_row);
        let rows: Vec<f32> = f.k().narrow(1, 0, 1)?.narrow(3, 0, 1)?.flatten_all()?.to_vec1()?;
        assert_eq!(rows, [0.0, 1.0, 2.0]);
        // A compact copy of a view owns only the view's elements.
        let view = kv.as_ref().unwrap().k().narrow(2, 0, 2)?;
        let copy = compact_copy(&view)?;
        assert_eq!(copy.storage_and_layout().1.start_offset(), 0);
        assert_eq!(copy.dims(), view.dims());
        Ok(())
    }

    /// Run a prefill of `prefill` rows then single-token decode steps (which
    /// take the fused CPU decode kernel, crossing several `grow`s) with a
    /// cache of type `ty`; returns every step's context, concatenated.
    fn run_typed(ty: KvCacheType, q: &Tensor, k: &Tensor, v: &Tensor, prefill: usize) -> Result<(Tensor, KvCache)> {
        let total = q.dim(2)?;
        let mut kv: KvCache = None;
        let mut out = vec![cached_attention_typed(
            &mut kv,
            ty,
            &q.narrow(2, 0, prefill)?,
            k.narrow(2, 0, prefill)?,
            v.narrow(2, 0, prefill)?,
            Some(&crate::moe::causal_mask(prefill, 0, q.device())?),
            0.3,
        )?];
        for t in prefill..total {
            out.push(cached_attention_typed(
                &mut kv,
                ty,
                &q.narrow(2, t, 1)?,
                k.narrow(2, t, 1)?,
                v.narrow(2, t, 1)?,
                None,
                0.3,
            )?);
        }
        Ok((Tensor::cat(&out, 1)?, kv))
    }

    /// Deterministic pseudo-normal values (sum of uniforms), so tolerances
    /// below are fixed rather than tuned against a random draw.
    fn det_normal(n: usize, seed: u64, dims: (usize, usize, usize, usize), dev: &Device) -> Result<Tensor> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut uni = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f32 / (1u64 << 53) as f32
        };
        let vals: Vec<f32> = (0..n).map(|_| (0..4).map(|_| uni()).sum::<f32>() * 1.732 - 3.464).collect();
        Tensor::from_vec(vals, dims, dev)
    }

    fn kv_sample(dev: &Device, total: usize) -> Result<(Tensor, Tensor, Tensor)> {
        let (n_head, n_kv, dk, dv) = (4usize, 2usize, 64usize, 32usize);
        let q = det_normal(n_head * total * dk, 1, (1, n_head, total, dk), dev)?;
        // A large-magnitude key channel, the case per-block scales are for.
        let spike = Tensor::zeros((1, n_kv, total, dk), DType::F32, dev)?
            .slice_assign(&[0..1, 0..n_kv, 0..total, 5..6], &Tensor::full(20f32, (1, n_kv, total, 1), dev)?)?;
        let k = (det_normal(n_kv * total * dk, 2, (1, n_kv, total, dk), dev)? + spike)?;
        let v = det_normal(n_kv * total * dv, 3, (1, n_kv, total, dv), dev)?;
        Ok((q, k, v))
    }

    /// F16 and Q8 caches stay close to the f32 cache through prefill and
    /// decode, and an f32 "typed" cache is the plain one, bit for bit.
    #[test]
    fn compressed_kv_cache_tracks_f32() -> Result<()> {
        let dev = Device::Cpu;
        let (q, k, v) = kv_sample(&dev, 70)?;
        let (want, _) = run_typed(KvCacheType::F32, &q, &k, &v, 7)?;
        let mut plain: KvCache = None;
        let first = cached_attention(&mut plain, &q.narrow(2, 0, 7)?, k.narrow(2, 0, 7)?, v.narrow(2, 0, 7)?,
            Some(&crate::moe::causal_mask(7, 0, &dev)?), 0.3)?;
        assert_eq!(max_abs_diff(&first, &want.narrow(1, 0, 7)?)?, 0.0);
        // Round-trip K/V through the format by hand: an f32 cache fed those
        // rows must give the compressed cache's output (up to summation
        // order), so the only change is the rounding of the stored rows.
        let round_trip = |t: &Tensor, ty: KvCacheType| -> Result<Tensor> {
            let d = t.dim(3)?;
            let mut x: Vec<f32> = t.flatten_all()?.to_vec1()?;
            for row in x.chunks_mut(d) {
                let src = row.to_vec();
                if ty == KvCacheType::F16 {
                    let mut h = vec![half::f16::ZERO; d];
                    crate::kv_compress::encode_f16(&src, &mut h);
                    let _ = KvRows::F16(&h).row(0, d, row);
                } else {
                    let nb = q8_blocks(d);
                    let (mut c, mut sc) = (vec![0u8; d], vec![0f32; nb]);
                    crate::kv_compress::encode_q8(&src, &mut c, &mut sc);
                    let _ = KvRows::Q8 { codes: &c, scales: &sc, nb }.row(0, d, row).len();
                }
            }
            Tensor::from_vec(x, t.shape(), t.device())
        };
        // Bounds on the drift from the exact f32 output for these inputs
        // (unit-normal q/k/v plus a ±20 key channel, the hard case for Q8).
        for (ty, tol) in [(KvCacheType::F16, 1e-2), (KvCacheType::Q8, 0.35)] {
            let (got, kv) = run_typed(ty, &q, &k, &v, 7)?;
            let c = kv.as_ref().unwrap();
            assert_eq!(c.cache_type(), ty);
            assert_eq!(c.len(), 70);
            let (same, _) = run_typed(KvCacheType::F32, &q, &round_trip(&k, ty)?, &round_trip(&v, ty)?, 7)?;
            let exact = max_abs_diff(&got, &same)?;
            assert!(exact < 1e-5, "{ty}: differs from f32 over its own rounded rows by {exact}");
            let err = max_abs_diff(&got, &want)?;
            assert!(err < tol, "{ty}: max |Δ| {err} >= {tol}");
        }
        Ok(())
    }

    /// The fused decode kernel and the expand-then-gemm path read a
    /// compressed cache the same way.
    #[test]
    fn compressed_kv_decode_kernel_matches_gemm_path() -> Result<()> {
        let dev = Device::Cpu;
        let (q, k, v) = kv_sample(&dev, 40)?;
        for ty in [KvCacheType::F16, KvCacheType::Q8] {
            let (_, mut kv) = run_typed(ty, &q, &k, &v, 39)?;
            let mut kv2 = fork_kv(&kv, 39, &dev)?;
            let (q1, k1, v1) = (q.narrow(2, 39, 1)?, k.narrow(2, 39, 1)?, v.narrow(2, 39, 1)?);
            truncate_kv(&mut kv, 39);
            let fused = cached_attention_typed(&mut kv, ty, &q1, k1.clone(), v1.clone(), None, 0.3)?;
            // An all-zero mask of the right width forces the gemm path.
            let zero = Tensor::zeros((1, 1, 1, 40), DType::F32, &dev)?;
            let gemm = cached_attention_typed(&mut kv2, ty, &q1, k1, v1, Some(&zero), 0.3)?;
            let err = max_abs_diff(&fused, &gemm)?;
            assert!(err < 1e-5, "{ty}: fused vs gemm {err}");
        }
        Ok(())
    }

    /// Compressed caches count their codes and scales, fork with them, and
    /// keep decoding after a fork exactly like the original.
    #[test]
    fn compressed_kv_bytes_and_forks() -> Result<()> {
        let dev = Device::Cpu;
        let (q, k, v) = kv_sample(&dev, 30)?;
        for ty in [KvCacheType::F16, KvCacheType::Q8] {
            let (_, kv) = run_typed(ty, &q, &k, &v, 20)?;
            // 2 KV heads, dk 64, dv 32.
            let per_row = 2 * (ty.row_bytes(64) + ty.row_bytes(32)) as u64;
            assert_eq!(kv_bytes(&kv), 30 * per_row, "{ty}");
            let mut fork = fork_kv(&kv, 25, &dev)?;
            assert_eq!(kv_bytes(&fork), 25 * per_row, "{ty}");
            let mut orig = kv;
            truncate_kv(&mut orig, 25);
            for t in 25..30 {
                let step = |c: &mut KvCache| {
                    cached_attention_typed(c, ty, &q.narrow(2, t, 1)?, k.narrow(2, t, 1)?, v.narrow(2, t, 1)?, None, 0.3)
                };
                let a = step(&mut orig)?;
                let b = step(&mut fork)?;
                assert_eq!(max_abs_diff(&a, &b)?, 0.0, "{ty} step {t}");
            }
        }
        Ok(())
    }

    /// Grouped attention must equal the textbook form: K/V repeated per query
    /// head, softmax(q·kᵀ·scale + mask)·v — over a prefill followed by decode
    /// steps appended one token at a time.
    #[test]
    fn gqa_cached_attention_matches_repeated_kv_reference() -> Result<()> {
        let dev = Device::Cpu;
        let (b, n_head, n_kv, d, dv) = (1usize, 4usize, 2usize, 6usize, 5usize);
        let rep = n_head / n_kv;
        let scale = 0.37;

        let reference = |q: &Tensor, k: &Tensor, v: &Tensor, mask: &Tensor| -> Result<Tensor> {
            let (k, v) = (repeat_kv(k.clone(), rep)?, repeat_kv(v.clone(), rep)?);
            let scores = (q.matmul(&k.t()?)? * scale)?.broadcast_add(mask)?;
            let ctx = softmax_last_dim(&scores)?.matmul(&v)?; // [b, h, s, dv]
            let s = ctx.dim(2)?;
            ctx.transpose(1, 2)?
                .contiguous()?
                .reshape((b, s, n_head * dv))
        };

        let total = 10usize;
        let prefill = 3usize;
        let q = Tensor::randn(0f32, 1f32, (b, n_head, total, d), &dev)?;
        let k = Tensor::randn(0f32, 1f32, (b, n_kv, total, d), &dev)?;
        let v = Tensor::randn(0f32, 1f32, (b, n_kv, total, dv), &dev)?;

        let mut kv: KvCache = None;
        let mut got = cached_attention(
            &mut kv,
            &q.narrow(2, 0, prefill)?,
            k.narrow(2, 0, prefill)?,
            v.narrow(2, 0, prefill)?,
            Some(&crate::moe::causal_mask(prefill, 0, &dev)?),
            scale,
        )?;
        for i in prefill..total {
            let ctx = cached_attention(
                &mut kv,
                &q.narrow(2, i, 1)?,
                k.narrow(2, i, 1)?,
                v.narrow(2, i, 1)?,
                None,
                scale,
            )?;
            got = Tensor::cat(&[got, ctx], 1)?;
        }
        let want = reference(&q, &k, &v, &crate::moe::causal_mask(total, 0, &dev)?)?;

        let max = (got - want)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        assert!(
            max < 1e-5,
            "grouped attention diverges from reference: {max}"
        );
        let cache = kv.as_ref().unwrap();
        assert_eq!(cache.len(), total, "cache tracks the appended positions");
        assert_eq!(
            cache.k.dims(),
            &[b, n_kv, KV_CACHE_MIN_CAP, d],
            "the cache keeps the un-repeated KV heads in preallocated buffers"
        );
        assert_eq!(cache.v.dims(), &[b, n_kv, KV_CACHE_MIN_CAP, dv]);
        Ok(())
    }

    /// The CPU context step (`probs · v` from the cached rows) must equal the
    /// `vᵀ · probsᵀ` form accelerators run bit for bit, over chunked
    /// prefill and decode through a cache that grows.  The shapes cover each
    /// way gemm dispatches the product: single-row decode (gemv), contexts
    /// of one or two positions (k ≤ 2), small and large tiles, contexts long
    /// enough to split the reduction into k blocks, dk ≠ dv, and a batch of
    /// two (the batch stride gemm skips between products).
    ///
    /// The identity rests on gemm's internals: it runs both forms as one
    /// column-major problem whose k blocking depends only on k and the
    /// kernel shape.  If this fails after a gemm or candle upgrade, the CPU
    /// `probs · v` branch no longer matches the accelerator form: re-justify
    /// that branch or remove it.  Do not relax this test to a tolerance.
    #[test]
    fn cpu_context_is_bit_identical_to_transposed_probs_form() -> Result<()> {
        let dev = Device::Cpu;
        let bits = |t: &Tensor| -> Result<Vec<u32>> {
            Ok(t.flatten_all()?
                .to_vec1::<f32>()?
                .iter()
                .map(|x| x.to_bits())
                .collect())
        };
        // (b, n_head, n_kv, dk, dv, chunk lengths); a chunk of 1 is a decode
        // step.
        let cases: [(usize, usize, usize, usize, usize, &[usize]); 7] = [
            (1, 4, 4, 64, 64, &[3, 1, 2, 1]),
            (1, 16, 8, 128, 128, &[5, 1, 70, 1]),
            (1, 32, 2, 64, 96, &[1, 1, 1, 9]),
            (1, 8, 1, 192, 128, &[7, 1]),
            (1, 4, 2, 64, 128, &[520, 600, 1]),
            (1, 4, 2, 64, 64, &[600, 16, 1]),
            (2, 8, 2, 64, 96, &[1, 40, 1, 600, 1]),
        ];
        let scale = 0.125;
        for (b, n_head, n_kv, dk, dv, chunks) in cases {
            let rep = n_head / n_kv;
            let total: usize = chunks.iter().sum();
            let fill = |shape: (usize, usize, usize, usize), salt: f32| -> Result<Tensor> {
                let n = shape.0 * shape.1 * shape.2 * shape.3;
                let data: Vec<f32> = (0..n).map(|i| (i as f32 * 0.7 + salt).sin()).collect();
                Tensor::from_vec(data, shape, &dev)
            };
            let q = fill((b, n_head, total, dk), 0.1)?;
            let k = fill((b, n_kv, total, dk), 0.2)?;
            let v = fill((b, n_kv, total, dv), 0.3)?;
            let mut kv: KvCache = None;
            let mut offset = 0;
            for &seq in chunks {
                let mask = if seq > 1 {
                    Some(crate::moe::causal_mask(seq, offset, &dev)?)
                } else {
                    None
                };
                let q = q.narrow(2, offset, seq)?;
                let k_new = k.narrow(2, offset, seq)?;
                let v_new = v.narrow(2, offset, seq)?;
                let got_decode = cached_attention(
                    &mut kv,
                    &q,
                    k_new,
                    v_new,
                    mask.as_ref(),
                    scale,
                )?;
                offset += seq;

                // The gemm CPU `probs · v` form must stay bit-identical to the
                // accelerator `vᵀ · probsᵀ` form across every shape.
                let cache = kv.as_ref().unwrap();
                let got = cached_attention_gemm(
                    cache,
                    &q,
                    b,
                    n_head,
                    n_kv,
                    seq,
                    dk,
                    dv,
                    mask.as_ref(),
                    scale,
                )?;
                let k_cache = cache.k.narrow(2, 0, offset)?.transpose(2, 3)?;
                let v_cache = cache.v.narrow(2, 0, offset)?.transpose(2, 3)?;
                let q = q.contiguous()?.reshape((b, n_kv, rep * seq, dk))?;
                let scores = (q.matmul(&k_cache)? * scale)?.reshape((b, n_head, seq, offset))?;
                let scores = match &mask {
                    Some(m) => scores.broadcast_add(m)?,
                    None => scores,
                };
                let probs = softmax_last_dim(&scores)?.reshape((b, n_kv, rep * seq, offset))?;
                let want = v_cache
                    .matmul(&probs.transpose(2, 3)?.contiguous()?)?
                    .reshape((b, n_kv, dv, rep, seq))?
                    .permute((0, 4, 1, 3, 2))?
                    .contiguous()?
                    .reshape((b, seq, n_head * dv))?;
                assert_eq!(got.dims(), want.dims());
                assert!(
                    bits(&got)? == bits(&want)?,
                    "context differs: b {b}, n_head {n_head}, n_kv {n_kv}, dk {dk}, \
                     dv {dv}, seq {seq}, seq_total {offset}"
                );
                // And the fused CPU decode path (`b = 1, seq = 1, mask = None`)
                // must agree with the gemm path to tight f32 rounding parity.
                assert_eq!(got_decode.dims(), want.dims());
                let max_err = (&got_decode - &want)?
                    .abs()?
                    .flatten_all()?
                    .max(0)?
                    .to_scalar::<f32>()?;
                assert!(
                    max_err < 1e-5,
                    "fused decode attention diverged ({max_err}): b {b}, n_head {n_head}, \
                     n_kv {n_kv}, dk {dk}, dv {dv}, seq {seq}, seq_total {offset}"
                );
            }
        }
        Ok(())
    }

    /// Appending past the capacity grows the buffers geometrically and
    /// carries the cached rows over; truncation lowers the logical length
    /// without copying, and later appends overwrite the freed tail.
    #[test]
    fn kv_cache_grows_and_truncates_in_place() -> Result<()> {
        let dev = Device::Cpu;
        let (b, n_kv, d) = (1usize, 2usize, 4usize);
        let mut cache = SeqKvCache {
            k: Tensor::zeros((b, n_kv, 3, d), DType::F32, &dev)?,
            v: Tensor::zeros((b, n_kv, 3, d), DType::F32, &dev)?,
            k_scale: None,
            v_scale: None,
            ty: KvCacheType::F32,
            len: 0,
            grow_base: 0,
            #[cfg(feature = "cuda")]
            split_scratch: None,
            #[cfg(feature = "vulkan")]
            vulkan_split_scratch: None,
        };
        // Five single-row appends: capacity 3 doubles to 6 on the 4th.
        for i in 0..5usize {
            let row: Vec<f32> = (0..b * n_kv * d).map(|x| (i * 100 + x) as f32).collect();
            let k = Tensor::from_vec(row.clone(), (b, n_kv, 1, d), &dev)?;
            let v = Tensor::from_vec(row, (b, n_kv, 1, d), &dev)?;
            cache.append(&k, &v)?;
        }
        assert_eq!(cache.len(), 5);
        assert_eq!(cache.k.dims(), &[b, n_kv, 6, d], "capacity doubled past 3");
        for i in 0..5usize {
            let got: Vec<f32> = cache
                .k
                .narrow(2, i, 1)?
                .flatten_all()?
                .to_vec1()?;
            let want: Vec<f32> = (0..b * n_kv * d).map(|x| (i * 100 + x) as f32).collect();
            assert_eq!(got, want, "row {i} survived the growth");
        }

        let mut kv = Some(cache);
        truncate_kv(&mut kv, 2);
        let cache = kv.as_mut().unwrap();
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.k.dims(), &[b, n_kv, 6, d], "buffers stay allocated");

        // The next append lands at row 2, overwriting the truncated tail.
        let row: Vec<f32> = (0..b * n_kv * d).map(|x| (999 + x) as f32).collect();
        let k = Tensor::from_vec(row.clone(), (b, n_kv, 1, d), &dev)?;
        let v = Tensor::from_vec(row, (b, n_kv, 1, d), &dev)?;
        cache.append(&k, &v)?;
        assert_eq!(cache.len(), 3);
        let tail: Vec<f32> = cache.k.narrow(2, 2, 1)?.flatten_all()?.to_vec1()?;
        let want: Vec<f32> = (0..b * n_kv * d).map(|x| (999 + x) as f32).collect();
        assert_eq!(tail, want, "the new row overwrote the freed tail");
        Ok(())
    }

    /// Append, growth, truncate, and grouped attention on a supported
    /// accelerator — the same checks as the CPU tests, per enabled backend
    /// feature (nothing runs on the CPU-only default build).
    #[cfg(any(feature = "metal", feature = "cuda", feature = "vulkan"))]
    fn device_cache_checks(dev: &Device) -> Result<()> {
        let cpu = Device::Cpu;
        let (b, n_head, n_kv, d, dv) = (1usize, 4usize, 2usize, 6usize, 5usize);
        let rep = n_head / n_kv;
        let scale = 0.37;
        let total = 5usize;
        let prefill = 3usize;
        let q = Tensor::randn(0f32, 1f32, (b, n_head, total, d), &cpu)?.to_device(dev)?;
        let k = Tensor::randn(0f32, 1f32, (b, n_kv, total, d), &cpu)?.to_device(dev)?;
        let v = Tensor::randn(0f32, 1f32, (b, n_kv, total, dv), &cpu)?.to_device(dev)?;

        let mut kv: KvCache = None;
        let mut got = cached_attention(
            &mut kv,
            &q.narrow(2, 0, prefill)?,
            k.narrow(2, 0, prefill)?,
            v.narrow(2, 0, prefill)?,
            Some(&crate::moe::causal_mask(prefill, 0, dev)?),
            scale,
        )?;
        for i in prefill..total {
            let ctx = cached_attention(
                &mut kv,
                &q.narrow(2, i, 1)?,
                k.narrow(2, i, 1)?,
                v.narrow(2, i, 1)?,
                None,
                scale,
            )?;
            got = Tensor::cat(&[got, ctx], 1)?;
        }
        let (kr, vr) = (repeat_kv(k.clone(), rep)?, repeat_kv(v.clone(), rep)?);
        let scores = (q.matmul(&kr.t()?)? * scale)?
            .broadcast_add(&crate::moe::causal_mask(total, 0, dev)?)?;
        let want = softmax_last_dim(&scores)?
            .matmul(&vr)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, total, n_head * dv))?;
        let max = (got - want)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        assert!(max < 1e-4, "grouped attention diverges on {dev:?}: {max}");

        // Growth past the initial capacity, then truncate-then-overwrite.
        let mut cache = Some(SeqKvCache::new(&k.narrow(2, 0, 1)?, &v.narrow(2, 0, 1)?)?);
        let c = cache.as_mut().unwrap();
        assert_eq!(c.k().dims()[2], KV_CACHE_MIN_CAP);
        for i in 1..KV_CACHE_MIN_CAP + 2 {
            c.append(&k.narrow(2, i % total, 1)?, &v.narrow(2, i % total, 1)?)?;
        }
        assert_eq!(c.len(), KV_CACHE_MIN_CAP + 1);
        let cap_before = c.k().dims()[2];
        assert!(cap_before >= c.len(), "buffers grew past the initial capacity");
        let kept: Vec<f32> = c
            .k()
            .narrow(2, 0, 2)?
            .flatten_all()?
            .to_vec1()?;
        truncate_kv(&mut cache, 2);
        let c = cache.as_mut().unwrap();
        assert_eq!(c.len(), 2);
        assert_eq!(c.k().dims()[2], cap_before, "buffers stay allocated");
        c.append(&k.narrow(2, 0, 1)?, &v.narrow(2, 0, 1)?)?;
        assert_eq!(c.len(), 3);
        let kept_after: Vec<f32> = c
            .k()
            .narrow(2, 0, 2)?
            .flatten_all()?
            .to_vec1()?;
        assert_eq!(kept, kept_after, "truncate kept the kept rows");
        Ok(())
    }

    // The engine accepts hosts whose accelerator feature is compiled in but
    // whose device is absent (it falls back to the CPU), so these tests skip
    // on device-creation failure instead of blocking such test runs.
    #[cfg(feature = "metal")]
    #[test]
    fn cache_ops_on_metal() -> Result<()> {
        match Device::new_metal(0) {
            Ok(dev) => device_cache_checks(&dev),
            Err(e) => {
                eprintln!("skipping cache_ops_on_metal: no device ({e})");
                Ok(())
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cache_ops_on_cuda() -> Result<()> {
        match Device::new_cuda(0) {
            Ok(dev) => device_cache_checks(&dev),
            Err(e) => {
                eprintln!("skipping cache_ops_on_cuda: no device ({e})");
                Ok(())
            }
        }
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn cache_ops_on_vulkan() -> Result<()> {
        match Device::new_vulkan(0) {
            Ok(dev) => device_cache_checks(&dev),
            Err(e) => {
                eprintln!("skipping cache_ops_on_vulkan: no device ({e})");
                Ok(())
            }
        }
    }

    /// Qwen3-VL sections `[24, 20, 20, 0]` over 64 frequency pairs: the
    /// interleaved layout leaves pairs 61 and 62 to the (zero) extra
    /// position, and nothing else.
    #[test]
    fn imrope_text_positions_only_zero_the_extra_sector() {
        let mut f = vec![1.0f32; 64];
        mrope_text_mask(&mut f, [24, 20, 20, 0], true);
        let zeroed: Vec<usize> = (0..64).filter(|&i| f[i] == 0.0).collect();
        assert_eq!(zeroed, vec![61, 62]);

        // Plain M-RoPE covering every pair is exactly 1-D RoPE.
        let mut g = vec![1.0f32; 64];
        mrope_text_mask(&mut g, [16, 24, 24, 0], false);
        assert!(g.iter().all(|&x| x == 1.0));
        // …and a short section list leaves the tail to the extra position.
        let mut g = vec![1.0f32; 8];
        mrope_text_mask(&mut g, [2, 1, 1, 0], false);
        assert_eq!(g, vec![1.0; 8], "sections wrap every sum(sections) pairs");
        let mut g = vec![1.0f32; 8];
        mrope_text_mask(&mut g, [2, 1, 1, 2], false);
        assert_eq!(g, vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]);
    }

    /// Partial rotation leaves the trailing dims untouched and rotates the
    /// leading slice exactly like a full-width table over it.
    #[test]
    fn partial_rope_rotates_only_the_leading_slice() -> Result<()> {
        let dev = Device::Cpu;
        let rope = Rope::new(4, 10_000.0, 16, RopeStyle::Neox, &dev)?;
        let x = Tensor::randn(0f32, 1f32, (1, 2, 3, 8), &dev)?;
        let y = rope.apply_leading(&x, 5)?;
        let tail_diff = (y.narrow(3, 4, 4)? - x.narrow(3, 4, 4)?)?
            .abs()?
            .flatten_all()?
            .max(0)?;
        assert_eq!(tail_diff.to_scalar::<f32>()?, 0.0);
        let head = rope.apply(&x.narrow(3, 0, 4)?.contiguous()?, 5)?;
        let head_diff = (y.narrow(3, 0, 4)? - head)?.abs()?.flatten_all()?.max(0)?;
        assert_eq!(head_diff.to_scalar::<f32>()?, 0.0);
        Ok(())
    }

    fn run_multi_chunk_kv(dev: &Device) -> Result<(Tensor, Tensor, Vec<Tensor>)> {
        let cpu = Device::Cpu;
        let (b, n_head, n_kv, d) = (1usize, 16usize, 8usize, 16usize);
        let chunks = [16usize, 12usize, 16usize];
        let total: usize = chunks.iter().sum();
        // Deterministic inputs built on CPU so both backends see identical bits.
        let make_tensor = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
            let len = shape.0 * shape.1 * shape.2 * shape.3;
            let data: Vec<f32> = (0..len)
                .map(|i| ((i as f32) * 0.13 + seed).sin() * 0.5)
                .collect();
            Tensor::from_vec(data, shape, &cpu)?.to_device(dev)
        };
        let q_all = make_tensor((b, n_head, total, d), 1.0)?;
        let k_all = make_tensor((b, n_kv, total, d), 2.0)?;
        let v_all = make_tensor((b, n_kv, total, d), 3.0)?;
        let scale = 1.0 / (d as f64).sqrt();

        let mut kv: KvCache = None;
        let mut outs = Vec::with_capacity(chunks.len());
        let mut pos = 0usize;
        for &len in &chunks {
            let q = q_all.narrow(2, pos, len)?;
            let k = k_all.narrow(2, pos, len)?;
            let v = v_all.narrow(2, pos, len)?;
            let mask = crate::moe::causal_mask(len, pos, dev)?;
            let out = cached_attention(&mut kv, &q, k, v, Some(&mask), scale)?;
            outs.push(out.to_device(&cpu)?);
            pos += len;
        }
        let cache = kv.expect("kv populated");
        let k_fin = cache.k().narrow(2, 0, cache.len())?.contiguous()?.to_device(&cpu)?;
        let v_fin = cache.v().narrow(2, 0, cache.len())?.contiguous()?.to_device(&cpu)?;
        Ok((k_fin, v_fin, outs))
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
        (a - b)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()
    }

    #[test]
    fn kv_cache_multi_chunk_append_and_grow_cpu() -> Result<()> {
        let (k, v, outs) = run_multi_chunk_kv(&Device::Cpu)?;
        assert_eq!(k.dims(), &[1, 8, 44, 16]);
        assert_eq!(v.dims(), &[1, 8, 44, 16]);
        assert_eq!(outs.len(), 3);
        Ok(())
    }

    /// Regression test for contiguous CUDA `copy_strided_src` overrunning
    /// past `src_l.shape().elem_count()` into adjacent KV-cache heads:
    /// chunk 1 (16 rows -> cap 32), chunk 2 (12 rows; 8 * 12 = 96 > 16),
    /// chunk 3 (16 rows -> triggers `grow()`).
    #[cfg(feature = "cuda")]
    #[test]
    fn kv_cache_multi_chunk_append_and_grow_matches_cpu_on_cuda() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let (k_cpu, v_cpu, outs_cpu) = run_multi_chunk_kv(&Device::Cpu)?;
        let (k_gpu, v_gpu, outs_gpu) = run_multi_chunk_kv(&dev)?;
        let dk = max_abs_diff(&k_cpu, &k_gpu)?;
        let dv = max_abs_diff(&v_cpu, &v_gpu)?;
        assert!(dk < 1e-4, "cached K max_abs_diff={dk}");
        assert!(dv < 1e-4, "cached V max_abs_diff={dv}");
        for (i, (oc, og)) in outs_cpu.iter().zip(outs_gpu.iter()).enumerate() {
            let d = max_abs_diff(oc, og)?;
            assert!(d < 1e-4, "chunk {i} attn out max_abs_diff={d}");
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn gqa_cuda_decode_matches_gemm_reference() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let cases: &[(usize, usize, usize, usize, &[usize])] = &[
            (32, 8, 128, 128, &[1, 7, 16, 129, 1025, 3223]),
            (16, 4, 192, 128, &[33, 257]),
            (8, 4, 70, 66, &[17, 300]),
        ];
        for &(n_head, n_kv, dk, dv, lens) in cases {
            let max_len = *lens.iter().max().unwrap();
            let scale = 1.0 / (dk as f64).sqrt();
            let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
                let n = shape.0 * shape.1 * shape.2 * shape.3;
                let v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.113 + seed).sin() * 0.5).collect();
                Tensor::from_vec(v, shape, &cpu)
            };
            let k_all = make((1, n_kv, max_len, dk), 1.3)?;
            let v_all = make((1, n_kv, max_len, dv), 2.7)?;
            let q_step = make((1, n_head, 1, dk), 4.1)?;
            let q_gpu = q_step.to_device(&dev)?;

            let mut kv_gpu: KvCache = None;
            let mut pos = 0usize;
            for &target_len in lens {
                // Append in a mix of prefill bulk and single-token steps so
                // `kv_append_f32` and `grow()` are both exercised.
                let need = target_len - pos;
                if need > 1 {
                    let k_bulk = k_all.narrow(2, pos, need - 1)?.to_device(&dev)?;
                    let v_bulk = v_all.narrow(2, pos, need - 1)?.to_device(&dev)?;
                    if kv_gpu.is_none() {
                        kv_gpu = Some(SeqKvCache::new(&k_bulk, &v_bulk)?);
                    }
                    kv_gpu.as_mut().unwrap().append(&k_bulk, &v_bulk)?;
                    pos += need - 1;
                }
                let k_one = k_all.narrow(2, pos, 1)?.to_device(&dev)?;
                let v_one = v_all.narrow(2, pos, 1)?.to_device(&dev)?;
                let got = cached_attention(&mut kv_gpu, &q_gpu, k_one, v_one, None, scale)?
                    .to_device(&cpu)?;
                pos += 1;
                assert_eq!(pos, target_len);

                let ref_cache = SeqKvCache {
                    k: k_all.narrow(2, 0, target_len)?.contiguous()?,
                    v: v_all.narrow(2, 0, target_len)?.contiguous()?,
                    k_scale: None,
                    v_scale: None,
                    ty: KvCacheType::F32,
                    len: target_len,
                    grow_base: 0,
                    #[cfg(feature = "cuda")]
                    split_scratch: None,
                    #[cfg(feature = "vulkan")]
                    vulkan_split_scratch: None,
                };
                let want = cached_attention_gemm(
                    &ref_cache, &q_step, 1, n_head, n_kv, 1, dk, dv, None, scale,
                )?;
                let diff = max_abs_diff(&got, &want)?;
                assert!(
                    diff < 1e-4,
                    "shape=({n_head},{n_kv},{dk},{dv}) seq_total={target_len}: max_abs_diff={diff}"
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn gqa_cuda_decode_scratch_grows_and_reuses_across_split_threshold() -> Result<()> {
        let Ok(dev) = candle_core::Device::new_cuda_with_stream(0) else {
            return Ok(());
        };
        let (n_head, n_kv, dk, dv, cap) = (32usize, 8usize, 64usize, 64usize, 320usize);
        let scale = 1.0f32 / (dk as f32).sqrt();
        let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
            let n = shape.0 * shape.1 * shape.2 * shape.3;
            let v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.071 + seed).sin() * 0.4).collect();
            Tensor::from_vec(v, shape, &candle_core::Device::Cpu)?.to_device(&dev)
        };
        let q = make((1, n_head, 1, dk), 0.5)?;
        let k = make((1, n_kv, cap, dk), 1.1)?;
        let v = make((1, n_kv, cap, dv), 2.3)?;

        // Start from an empty session-owned scratch slot.
        let mut scratch: Option<CudaSplitScratch> = None;
        CUDA_SPLIT_SCRATCH_ALLOCS.with(|c| c.set(0));

        // Below split threshold (n_splits == 1): allocates initial small scratch.
        let _ = cached_attention_cuda_decode(
            &q, &k, &v, None, &mut scratch, 1, n_head, n_kv, 32, dk, dv, scale,
        )?;
        let after_small = CUDA_SPLIT_SCRATCH_ALLOCS.with(|c| c.get());
        assert_eq!(after_small, 1, "expected 1 allocation for small context");

        // Above split threshold (n_splits == 5): must grow and replace the cached slot.
        let _ = cached_attention_cuda_decode(
            &q, &k, &v, None, &mut scratch, 1, n_head, n_kv, 257, dk, dv, scale,
        )?;
        let after_grow = CUDA_SPLIT_SCRATCH_ALLOCS.with(|c| c.get());
        assert_eq!(after_grow, 2, "expected 1 growth allocation across split threshold");

        // Next call at larger seq_total with the same n_splits (5) must reuse the grown slot.
        let _ = cached_attention_cuda_decode(
            &q, &k, &v, None, &mut scratch, 1, n_head, n_kv, 300, dk, dv, scale,
        )?;
        let after_reuse = CUDA_SPLIT_SCRATCH_ALLOCS.with(|c| c.get());
        assert_eq!(after_reuse, 2, "expected grown scratch slot to be reused");
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn gqa_cuda_decode_concurrent_threads_sharing_device_match_isolated() -> Result<()> {
        let Ok(dev) = candle_core::Device::new_cuda(0) else {
            return Ok(());
        };
        let cpu = candle_core::Device::Cpu;
        let (n_head, n_kv, dk, dv, seq_total) = (16usize, 4usize, 128usize, 128usize, 512usize);
        let scale = 1.0f32 / (dk as f32).sqrt();
        let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
            let n = shape.0 * shape.1 * shape.2 * shape.3;
            let v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.097 + seed).sin() * 0.5).collect();
            Tensor::from_vec(v, shape, &cpu)?.to_device(&dev)
        };
        let inputs = [
            (
                make((1, n_head, 1, dk), 0.3)?,
                make((1, n_kv, seq_total, dk), 1.7)?,
                make((1, n_kv, seq_total, dv), 2.9)?,
            ),
            (
                make((1, n_head, 1, dk), 4.1)?,
                make((1, n_kv, seq_total, dk), 5.3)?,
                make((1, n_kv, seq_total, dv), 6.7)?,
            ),
        ];
        let mut ref_scratch: Option<CudaSplitScratch> = None;
        let refs = [
            cached_attention_cuda_decode(
                &inputs[0].0, &inputs[0].1, &inputs[0].2, None, &mut ref_scratch, 1, n_head, n_kv, seq_total, dk, dv, scale,
            )?
            .to_device(&cpu)?,
            cached_attention_cuda_decode(
                &inputs[1].0, &inputs[1].1, &inputs[1].2, None, &mut ref_scratch, 1, n_head, n_kv, seq_total, dk, dv, scale,
            )?
            .to_device(&cpu)?,
        ];
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
        let handles: Vec<_> = inputs
            .into_iter()
            .zip(refs)
            .map(|((q, k, v), expected)| {
                let barrier = std::sync::Arc::clone(&barrier);
                let cpu = cpu.clone();
                std::thread::spawn(move || -> Result<()> {
                    let mut scratch: Option<CudaSplitScratch> = None;
                    barrier.wait();
                    for iter in 0..32 {
                        let got = cached_attention_cuda_decode(
                            &q, &k, &v, None, &mut scratch, 1, n_head, n_kv, seq_total, dk, dv, scale,
                        )?
                        .to_device(&cpu)?;
                        let diff = max_abs_diff(&got, &expected)?;
                        assert!(diff < 1e-4, "iter {iter}: max_abs_diff={diff}");
                    }
                    Ok(())
                })
            })
            .collect();
        for h in handles {
            h.join().expect("worker thread panicked")?;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_f16_kv_cache_type_bytes_clamp_and_fork() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let (b, n_kv, dk, dv) = (1usize, 2usize, 8usize, 6usize);
        let mk = |seq: usize, d: usize, val: f32| -> Result<Tensor> {
            Tensor::full(val, (b, n_kv, seq, d), &cpu)?.to_device(&dev)
        };
        let k0 = mk(4, dk, 1.5)?;
        let v0 = mk(4, dv, -0.5)?;

        let mut kv_f32 = Some(SeqKvCache::new_typed(&k0, &v0, KvCacheType::F32)?);
        let mut kv_f16 = Some(SeqKvCache::new_typed(&k0, &v0, KvCacheType::F16)?);
        let kv_q8 = SeqKvCache::new_typed(&k0, &v0, KvCacheType::Q8)?;

        assert_eq!(kv_f16.as_ref().unwrap().cache_type(), KvCacheType::F16);
        assert_eq!(kv_f16.as_ref().unwrap().k().dtype(), DType::F16);
        assert_eq!(kv_f16.as_ref().unwrap().v().dtype(), DType::F16);
        // Q8 is now natively supported on CUDA with U8 codes + F32 scales.
        assert_eq!(kv_q8.cache_type(), KvCacheType::Q8);
        assert_eq!(kv_q8.k().dtype(), DType::U8);
        assert_eq!(kv_q8.v().dtype(), DType::U8);
        assert_eq!(kv_q8.k_scale().unwrap().dtype(), DType::F32);
        assert_eq!(kv_q8.v_scale().unwrap().dtype(), DType::F32);

        // Bulk append with values beyond ±65504 and a NaN to verify clamping
        // matches CPU `encode_f16` (finite clamp + NaN preservation).
        let k_vals = [1.5f32, -0.333, 1e6, -1e6, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 0.0];
        let mut k_bulk_vec = Vec::with_capacity(b * n_kv * 2 * dk);
        for _ in 0..b * n_kv * 2 {
            k_bulk_vec.extend_from_slice(&k_vals);
        }
        let k_bulk = Tensor::from_vec(k_bulk_vec, (b, n_kv, 2, dk), &cpu)?.to_device(&dev)?;
        let v_bulk = mk(2, dv, 2.25)?;
        kv_f32.as_mut().unwrap().append(&k_bulk, &v_bulk)?;
        kv_f16.as_mut().unwrap().append(&k_bulk, &v_bulk)?;

        // Single-row append with extreme values as well (`kv_append_f16`).
        let k_one = Tensor::from_vec([k_vals, k_vals].concat(), (b, n_kv, 1, dk), &cpu)?.to_device(&dev)?;
        let v_one = mk(1, dv, -1.75)?;
        kv_f32.as_mut().unwrap().append(&k_one, &v_one)?;
        kv_f16.as_mut().unwrap().append(&k_one, &v_one)?;

        assert_eq!(kv_f16.as_ref().unwrap().len(), 3);
        assert_eq!(kv_bytes(&kv_f16) * 2, kv_bytes(&kv_f32));

        let k_got = kv_f16
            .as_ref()
            .unwrap()
            .k()
            .narrow(2, 0, 3)?
            .to_dtype(DType::F32)?
            .to_device(&cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for row in k_got.chunks_exact(dk) {
            assert_eq!(row[0], 1.5);
            assert!((row[1] + 0.333).abs() < 1e-3);
            assert_eq!(row[2], 65504.0);
            assert_eq!(row[3], -65504.0);
            assert_eq!(row[4], 65504.0);
            assert_eq!(row[5], -65504.0);
            assert!(row[6].is_nan());
            assert_eq!(row[7], 0.0);
        }

        let forked = fork_kv(&kv_f16, 2, &dev)?;
        assert_eq!(forked.as_ref().unwrap().cache_type(), KvCacheType::F16);
        assert_eq!(forked.as_ref().unwrap().k().dtype(), DType::F16);
        assert_eq!(kv_bytes(&forked) * 2, kv_bytes(&fork_kv(&kv_f32, 2, &dev)?));
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn gqa_cuda_decode_f16_matches_f32_reference() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let round_f16 = |t: &Tensor| -> Result<Tensor> {
            let d = t.dim(3)?;
            let mut x: Vec<f32> = t.flatten_all()?.to_vec1()?;
            for row in x.chunks_mut(d) {
                let src = row.to_vec();
                let mut h = vec![half::f16::ZERO; d];
                crate::kv_compress::encode_f16(&src, &mut h);
                let _ = KvRows::F16(&h).row(0, d, row);
            }
            Tensor::from_vec(x, t.shape(), &cpu)
        };
        let cases: &[(usize, usize, usize, usize, &[usize])] = &[
            (32, 8, 128, 128, &[16, 128, 129, 256, 513]),
            (16, 4, 192, 128, &[33, 257]),
            (8, 4, 70, 66, &[17, 300]),
        ];
        for &(n_head, n_kv, dk, dv, lens) in cases {
            let max_len = *lens.iter().max().unwrap();
            let scale = 1.0 / (dk as f64).sqrt();
            let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
                let n = shape.0 * shape.1 * shape.2 * shape.3;
                let v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.113 + seed).sin() * 0.5).collect();
                Tensor::from_vec(v, shape, &cpu)
            };
            let k_all = make((1, n_kv, max_len, dk), 1.3)?;
            let v_all = make((1, n_kv, max_len, dv), 2.7)?;
            let k_f16_ref = round_f16(&k_all)?;
            let v_f16_ref = round_f16(&v_all)?;
            let q_step = make((1, n_head, 1, dk), 4.1)?;
            let q_gpu = q_step.to_device(&dev)?;

            let mut kv_gpu: KvCache = None;
            let mut pos = 0usize;
            for &target_len in lens {
                let need = target_len - pos;
                if need > 1 {
                    let k_bulk = k_all.narrow(2, pos, need - 1)?.to_device(&dev)?;
                    let v_bulk = v_all.narrow(2, pos, need - 1)?.to_device(&dev)?;
                    if kv_gpu.is_none() {
                        kv_gpu = Some(SeqKvCache::new_typed(&k_bulk, &v_bulk, KvCacheType::F16)?);
                    }
                    kv_gpu.as_mut().unwrap().append(&k_bulk, &v_bulk)?;
                    pos += need - 1;
                }
                let k_one = k_all.narrow(2, pos, 1)?.to_device(&dev)?;
                let v_one = v_all.narrow(2, pos, 1)?.to_device(&dev)?;
                let got = cached_attention_typed(
                    &mut kv_gpu,
                    KvCacheType::F16,
                    &q_gpu,
                    k_one,
                    v_one,
                    None,
                    scale,
                )?
                .to_device(&cpu)?;
                pos += 1;
                assert_eq!(pos, target_len);

                let ref_exact = SeqKvCache {
                    k: k_all.narrow(2, 0, target_len)?.contiguous()?,
                    v: v_all.narrow(2, 0, target_len)?.contiguous()?,
                    k_scale: None,
                    v_scale: None,
                    ty: KvCacheType::F32,
                    len: target_len,
                    grow_base: 0,
                    #[cfg(feature = "cuda")]
                    split_scratch: None,
                    #[cfg(feature = "vulkan")]
                    vulkan_split_scratch: None,
                };
                let want_f32 = cached_attention_gemm(
                    &ref_exact, &q_step, 1, n_head, n_kv, 1, dk, dv, None, scale,
                )?;
                let ref_rounded = SeqKvCache {
                    k: k_f16_ref.narrow(2, 0, target_len)?.contiguous()?,
                    v: v_f16_ref.narrow(2, 0, target_len)?.contiguous()?,
                    k_scale: None,
                    v_scale: None,
                    ty: KvCacheType::F32,
                    len: target_len,
                    grow_base: 0,
                    #[cfg(feature = "cuda")]
                    split_scratch: None,
                    #[cfg(feature = "vulkan")]
                    vulkan_split_scratch: None,
                };
                let want_rounded = cached_attention_gemm(
                    &ref_rounded, &q_step, 1, n_head, n_kv, 1, dk, dv, None, scale,
                )?;
                let diff_rounded = max_abs_diff(&got, &want_rounded)?;
                let diff_f32 = max_abs_diff(&got, &want_f32)?;
                assert!(
                    diff_rounded < 1e-4,
                    "shape=({n_head},{n_kv},{dk},{dv}) seq_total={target_len}: vs rounded F32 max_abs_diff={diff_rounded}"
                );
                assert!(
                    diff_f32 < 5e-3,
                    "shape=({n_head},{n_kv},{dk},{dv}) seq_total={target_len}: vs exact F32 max_abs_diff={diff_f32}"
                );
            }

            // Also verify the device-position-indirect `gqa_decode_split_pos_f16` kernel
            // for both `n_splits == 1` and `n_splits > 1`.
            let c = kv_gpu.as_ref().unwrap();
            let cuda_dev = dev.as_cuda_device()?;
            for &seq_check in &[16usize, max_len] {
                let n_splits = if seq_check <= 128 { 1 } else { 4 };
                let (need_ml, need_v) = split_scratch_lens(1, n_head, n_splits, dv);
                let mut ml = cuda_dev.alloc_zeros::<f32>(need_ml)?;
                let mut pv = cuda_dev.alloc_zeros::<f32>(need_v)?;
                let pos_dev = cuda_dev.cuda_stream().clone_htod(&[(seq_check - 1) as u32]).map_err(candle_core::Error::wrap)?;
                let got_pos = cached_attention_cuda_decode_pos(
                    &q_gpu, c.k(), c.v(), None, n_head, n_kv, &pos_dev, n_splits, 1, dk, dv, scale as f32, &mut ml, &mut pv,
                )?.to_device(&cpu)?;
                let ref_rounded = SeqKvCache {
                    k: k_f16_ref.narrow(2, 0, seq_check)?.contiguous()?,
                    v: v_f16_ref.narrow(2, 0, seq_check)?.contiguous()?,
                    k_scale: None,
                    v_scale: None,
                    ty: KvCacheType::F32,
                    len: seq_check,
                    grow_base: 0,
                    #[cfg(feature = "cuda")]
                    split_scratch: None,
                    #[cfg(feature = "vulkan")]
                    vulkan_split_scratch: None,
                };
                let want = cached_attention_gemm(
                    &ref_rounded, &q_step, 1, n_head, n_kv, 1, dk, dv, None, scale,
                )?;
                let diff = max_abs_diff(&got_pos, &want)?;
                assert!(
                    diff < 1e-4,
                    "pos kernel shape=({n_head},{n_kv},{dk},{dv}) seq={seq_check} n_splits={n_splits}: max_abs_diff={diff}"
                );
            }
        }

        // Verify bulk prefill (`cached_attention_gemm` path with mask) on CUDA F16 KV.
        let (n_head, n_kv, dk, dv, seq) = (8usize, 2usize, 64usize, 64usize, 24usize);
        let scale = 1.0 / (dk as f64).sqrt();
        let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
            let n = shape.0 * shape.1 * shape.2 * shape.3;
            let v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.131 + seed).sin() * 0.5).collect();
            Tensor::from_vec(v, shape, &cpu)?.to_device(&dev)
        };
        let q = make((1, n_head, seq, dk), 0.7)?;
        let k = make((1, n_kv, seq, dk), 1.9)?;
        let v = make((1, n_kv, seq, dv), 3.1)?;
        let mask = crate::moe::causal_mask(seq, 0, &dev)?;
        let mut kv_f32: KvCache = None;
        let mut kv_f16: KvCache = None;
        let out_f32 = cached_attention_typed(&mut kv_f32, KvCacheType::F32, &q, k.clone(), v.clone(), Some(&mask), scale)?.to_device(&cpu)?;
        let out_f16 = cached_attention_typed(&mut kv_f16, KvCacheType::F16, &q, k, v, Some(&mask), scale)?.to_device(&cpu)?;
        assert_eq!(kv_f16.as_ref().unwrap().cache_type(), KvCacheType::F16);
        assert_eq!(kv_bytes(&kv_f16) * 2, kv_bytes(&kv_f32));
        let prefill_diff = max_abs_diff(&out_f16, &out_f32)?;
        assert!(prefill_diff < 5e-3, "CUDA F16 prefill max_abs_diff={prefill_diff}");
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn gqa_cuda_decode_batched_f32_and_f16_matches_gemm_reference() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let round_f16 = |t: &Tensor| -> Result<Tensor> {
            let d = t.dim(3)?;
            let mut x: Vec<f32> = t.flatten_all()?.to_vec1()?;
            for row in x.chunks_mut(d) {
                let src = row.to_vec();
                let mut h = vec![half::f16::ZERO; d];
                crate::kv_compress::encode_f16(&src, &mut h);
                let _ = KvRows::F16(&h).row(0, d, row);
            }
            Tensor::from_vec(x, t.shape(), &cpu)
        };
        // Cover b = 2, 4, 8 across both vec4-aligned and unaligned dims,
        // both single-split (seq_total <= 128) and multi-split (n_splits > 1),
        // and both F32 and F16 KV caches.
        let shapes: &[(usize, usize, usize, usize, &[usize])] = &[
            (16, 4, 128, 128, &[17, 128, 257]),
            (8, 4, 70, 66, &[15, 260]),
            (32, 8, 128, 128, &[33, 1025]),
        ];
        for &b in &[2usize, 4, 8] {
            for &(n_head, n_kv, dk, dv, lens) in shapes {
                let max_len = *lens.iter().max().unwrap();
                let scale = 1.0 / (dk as f64).sqrt();
                let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
                    let n = shape.0 * shape.1 * shape.2 * shape.3;
                    let v: Vec<f32> = (0..n)
                        .map(|i| ((i as f32) * 0.113 + seed).sin() * 0.5)
                        .collect();
                    Tensor::from_vec(v, shape, &cpu)
                };
                let k_all = make((b, n_kv, max_len, dk), 1.3 + b as f32)?;
                let v_all = make((b, n_kv, max_len, dv), 2.7 + b as f32)?;
                let k_f16_ref = round_f16(&k_all)?;
                let v_f16_ref = round_f16(&v_all)?;
                let q_step = make((b, n_head, 1, dk), 4.1 + b as f32)?;
                let q_gpu = q_step.to_device(&dev)?;

                for &ty in &[KvCacheType::F32, KvCacheType::F16] {
                    let mut kv_gpu: KvCache = None;
                    let mut pos = 0usize;
                    for &target_len in lens {
                        let need = target_len - pos;
                        if need > 1 {
                            let k_bulk = k_all.narrow(2, pos, need - 1)?.to_device(&dev)?;
                            let v_bulk = v_all.narrow(2, pos, need - 1)?.to_device(&dev)?;
                            if kv_gpu.is_none() {
                                kv_gpu = Some(SeqKvCache::new_typed(&k_bulk, &v_bulk, ty)?);
                            }
                            kv_gpu.as_mut().unwrap().append(&k_bulk, &v_bulk)?;
                            pos += need - 1;
                        }
                        let k_one = k_all.narrow(2, pos, 1)?.to_device(&dev)?;
                        let v_one = v_all.narrow(2, pos, 1)?.to_device(&dev)?;
                        let got = cached_attention_typed(
                            &mut kv_gpu,
                            ty,
                            &q_gpu,
                            k_one,
                            v_one,
                            None,
                            scale,
                        )?
                        .to_device(&cpu)?;
                        pos += 1;
                        assert_eq!(got.dims(), &[b, 1, n_head * dv]);

                        let (rk, rv) = if ty == KvCacheType::F16 {
                            (&k_f16_ref, &v_f16_ref)
                        } else {
                            (&k_all, &v_all)
                        };
                        let ref_cache = SeqKvCache {
                            k: rk.narrow(2, 0, target_len)?.contiguous()?,
                            v: rv.narrow(2, 0, target_len)?.contiguous()?,
                            k_scale: None,
                            v_scale: None,
                            ty: KvCacheType::F32,
                            len: target_len,
                            grow_base: 0,
                            #[cfg(feature = "cuda")]
                            split_scratch: None,
                            #[cfg(feature = "vulkan")]
                            vulkan_split_scratch: None,
                        };
                        let want = cached_attention_gemm(
                            &ref_cache, &q_step, b, n_head, n_kv, 1, dk, dv, None, scale,
                        )?;
                        let diff = max_abs_diff(&got, &want)?;
                        assert!(
                            diff < 1e-4,
                            "b={b} ty={ty:?} shape=({n_head},{n_kv},{dk},{dv}) seq={target_len}: max_abs_diff={diff}"
                        );
                    }

                    // Explicitly test both single-split (n_splits=1) and multi-split (n_splits=4)
                    // across ungrouped (`g_tile=1`) and grouped (`g_tile=4, 8`) kernels.
                    let c = kv_gpu.as_ref().unwrap();
                    let cuda_dev = dev.as_cuda_device()?;
                    let (rk, rv) = if ty == KvCacheType::F16 {
                        (&k_f16_ref, &v_f16_ref)
                    } else {
                        (&k_all, &v_all)
                    };
                    let ref_cache = SeqKvCache {
                        k: rk.contiguous()?,
                        v: rv.contiguous()?,
                        k_scale: None,
                        v_scale: None,
                        ty: KvCacheType::F32,
                        len: max_len,
                        grow_base: 0,
                        #[cfg(feature = "cuda")]
                        split_scratch: None,
                        #[cfg(feature = "vulkan")]
                        vulkan_split_scratch: None,
                    };
                    let want = cached_attention_gemm(
                        &ref_cache, &q_step, b, n_head, n_kv, 1, dk, dv, None, scale,
                    )?;
                    for &g_tile in &[1usize, 4, 8] {
                        for &n_splits in &[1usize, 4] {
                            let (need_ml, need_v) = split_scratch_lens(b, n_head, n_splits, dv);
                            let mut ml = cuda_dev.alloc_zeros::<f32>(need_ml)?;
                            let mut pv = cuda_dev.alloc_zeros::<f32>(need_v)?;
                            let got = launch_gqa_decode_split(
                                cuda_dev,
                                &q_gpu,
                                c.k(),
                                c.v(),
                                b,
                                n_head,
                                n_kv,
                                GqaPosArg::Host(max_len),
                                dk,
                                dv,
                                g_tile,
                                n_splits,
                                scale as f32,
                                &mut ml,
                                &mut pv,
                            )?
                            .to_device(&cpu)?;
                            let diff = max_abs_diff(&got, &want)?;
                            assert!(
                                diff < 1e-4,
                                "direct b={b} ty={ty:?} g_tile={g_tile} n_splits={n_splits} shape=({n_head},{n_kv},{dk},{dv}): max_abs_diff={diff}"
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn gqa_cuda_decode_grouped_tiles_match_reference() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        // Exercise arbitrary GQA ratios (rep = 1, 2, 3, 5, 7, 8, 12), d <= 128 and d > 128
        // (including d=256 and asymmetric 192/128 and non-vec4 70/66), across b = 1 and b = 4.
        let cases: &[(usize, usize, usize, usize, usize, usize)] = &[
            (1, 4, 4, 64, 64, 300),     // rep=1 (MHA)
            (1, 8, 4, 128, 128, 300),   // rep=2
            (1, 12, 4, 128, 128, 300),  // rep=3 (partial g4/g8 tile)
            (1, 20, 4, 128, 128, 300),  // rep=5 (partial g8 tile, 2 g4 tiles)
            (1, 28, 4, 128, 128, 300),  // rep=7 (Qwen2.5-7B shape)
            (1, 32, 4, 128, 128, 300),  // rep=8 (exact g8 tile)
            (1, 24, 2, 256, 256, 300),  // rep=12 (multi-tile g4 & g8, d=256)
            (4, 16, 4, 192, 128, 260),  // rep=4, b=4, asymmetric dk/dv > 128
            (4, 14, 2, 70, 66, 130),    // rep=7, b=4, non-vec4 scalar fallback
        ];
        let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
            let n = shape.0 * shape.1 * shape.2 * shape.3;
            let v: Vec<f32> = (0..n)
                .map(|i| ((i as f32) * 0.107 + seed).sin() * 0.5)
                .collect();
            Tensor::from_vec(v, shape, &cpu)
        };
        let cuda_dev = dev.as_cuda_device()?;
        for &(b, n_head, n_kv, dk, dv, seq_total) in cases {
            let scale = 1.0 / (dk as f64).sqrt();
            let q_cpu = make((b, n_head, 1, dk), 0.7)?;
            let k_cpu = make((b, n_kv, seq_total, dk), 1.9)?;
            let v_cpu = make((b, n_kv, seq_total, dv), 3.1)?;
            let q_gpu = q_cpu.to_device(&dev)?;
            for &ty in &[KvCacheType::F32, KvCacheType::F16] {
                let mut kv_gpu = SeqKvCache::new_typed(&k_cpu.to_device(&dev)?, &v_cpu.to_device(&dev)?, ty)?;
                kv_gpu.append(&k_cpu.to_device(&dev)?, &v_cpu.to_device(&dev)?)?;
                let (k_ref, v_ref) = kv_gpu.f32_rows()?;
                let ref_cache = SeqKvCache {
                    k: k_ref.to_device(&cpu)?,
                    v: v_ref.to_device(&cpu)?,
                    k_scale: None,
                    v_scale: None,
                    ty: KvCacheType::F32,
                    len: seq_total,
                    grow_base: 0,
                    split_scratch: None,
                    #[cfg(feature = "vulkan")]
                    vulkan_split_scratch: None,
                };
                let want = cached_attention_gemm(
                    &ref_cache, &q_cpu, b, n_head, n_kv, 1, dk, dv, None, scale,
                )?;
                let mut scratch = None;
                let got_dispatch = cached_attention_cuda_decode(
                    &q_gpu,
                    kv_gpu.k(),
                    kv_gpu.v(),
                    None,
                    &mut scratch,
                    b,
                    n_head,
                    n_kv,
                    seq_total,
                    dk,
                    dv,
                    scale as f32,
                )?
                .to_device(&cpu)?;
                let diff_d = max_abs_diff(&got_dispatch, &want)?;
                assert!(
                    diff_d < 1e-4,
                    "dispatch b={b} ty={ty:?} ({n_head},{n_kv},{dk},{dv}) seq={seq_total}: diff={diff_d}"
                );
                for &g_tile in &[1usize, 4, 8] {
                    for &n_splits in &[1usize, 4] {
                        let (need_ml, need_v) = split_scratch_lens(b, n_head, n_splits, dv);
                        let mut ml = cuda_dev.alloc_zeros::<f32>(need_ml)?;
                        let mut pv = cuda_dev.alloc_zeros::<f32>(need_v)?;
                        let got = launch_gqa_decode_split(
                            cuda_dev,
                            &q_gpu,
                            kv_gpu.k(),
                            kv_gpu.v(),
                            b,
                            n_head,
                            n_kv,
                            GqaPosArg::Host(seq_total),
                            dk,
                            dv,
                            g_tile,
                            n_splits,
                            scale as f32,
                            &mut ml,
                            &mut pv,
                        )?
                        .to_device(&cpu)?;
                        let diff = max_abs_diff(&got, &want)?;
                        assert!(
                            diff < 1e-4,
                            "grouped b={b} ty={ty:?} g_tile={g_tile} n_splits={n_splits} ({n_head},{n_kv},{dk},{dv}): diff={diff}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn flash_attn_cuda_prefill_matches_gemm_reference() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
            let n = shape.0 * shape.1 * shape.2 * shape.3;
            let v: Vec<f32> = (0..n)
                .map(|i| ((i as f32) * 0.113 + seed).sin() * 0.5)
                .collect();
            Tensor::from_vec(v, shape, &cpu)
        };

        // Cover all three head-dim buckets (d64, d128, d256), GQA ratios,
        // asymmetric (192, 128), non-multiple tail (70, 66), and chunked offsets.
        let shapes: &[(usize, usize, usize, usize)] = &[
            (8, 2, 64, 64),
            (16, 4, 128, 128),
            (32, 8, 128, 128),
            (8, 2, 256, 256),
            (16, 4, 192, 128),
            (4, 4, 192, 128),
            (8, 2, 70, 66),
        ];
        let seq_lens = [2usize, 17, 64, 129, 256];
        let offsets = [0usize, 33, 256];

        for &(n_head, n_kv, dk, dv) in shapes {
            let scale = 1.0 / (dk as f64).sqrt();
            let max_total = offsets.iter().max().unwrap() + seq_lens.iter().max().unwrap();
            let k_cpu = make((1, n_kv, max_total, dk), 1.3)?;
            let v_cpu = make((1, n_kv, max_total, dv), 2.7)?;
            let k_gpu = k_cpu.to_device(&dev)?;
            let v_gpu = v_cpu.to_device(&dev)?;

            let mut mask_builder = crate::moe::CausalMask::new(&dev);
            for &offset in &offsets {
                for &seq_len in &seq_lens {
                    let seq_total = offset + seq_len;
                    let q_cpu = make((1, n_head, seq_len, dk), 0.7 + offset as f32 * 0.01)?;
                    let q_gpu = q_cpu.to_device(&dev)?;
                    let mask_gpu = mask_builder.mask(seq_len, offset)?;

                    // 1) Direct kernel launch against oversized cache buffer (cap > seq_total).
                    let got_direct = cached_attention_cuda_flash_prefill(
                        &q_gpu,
                        &k_gpu,
                        &v_gpu,
                        None,
                        n_head,
                        n_kv,
                        seq_len,
                        offset,
                        dk,
                        dv,
                        scale as f32,
                    )?
                    .to_device(&cpu)?;
                    assert_eq!(got_direct.dims(), &[1, seq_len, n_head * dv]);

                    // 2) Full `cached_attention` dispatch (via CausalMask) on GPU.
                    let mut kv_gpu: KvCache = None;
                    if offset > 0 {
                        let k_pre = k_cpu.narrow(2, 0, offset)?.to_device(&dev)?;
                        let v_pre = v_cpu.narrow(2, 0, offset)?.to_device(&dev)?;
                        let mut c = SeqKvCache::new(&k_pre, &v_pre)?;
                        c.append(&k_pre, &v_pre)?;
                        kv_gpu = Some(c);
                    }
                    let k_new = k_cpu.narrow(2, offset, seq_len)?.to_device(&dev)?;
                    let v_new = v_cpu.narrow(2, offset, seq_len)?.to_device(&dev)?;
                    let got_dispatch = cached_attention(
                        &mut kv_gpu,
                        &q_gpu,
                        k_new,
                        v_new,
                        Some(&mask_gpu),
                        scale,
                    )?
                    .to_device(&cpu)?;
                    assert_eq!(got_dispatch.dims(), &[1, seq_len, n_head * dv]);

                    // Reference: `cached_attention_gemm` on GPU (same math & precision).
                    let ref_cache = SeqKvCache {
                        k: k_gpu.clone(),
                        v: v_gpu.clone(),
                        k_scale: None,
                        v_scale: None,
                        ty: KvCacheType::F32,
                        len: seq_total,
                        grow_base: 0,
                        split_scratch: None,
                        #[cfg(feature = "vulkan")]
                        vulkan_split_scratch: None,
                    };
                    let want = cached_attention_gemm(
                        &ref_cache,
                        &q_gpu,
                        1,
                        n_head,
                        n_kv,
                        seq_len,
                        dk,
                        dv,
                        Some(&mask_gpu),
                        scale,
                    )?
                    .to_device(&cpu)?;
                    assert_eq!(want.dims(), &[1, seq_len, n_head * dv]);

                    let diff_direct = max_abs_diff(&got_direct, &want)?;
                    let diff_dispatch = max_abs_diff(&got_dispatch, &want)?;
                    let uses_tc = should_use_cuda_flash_attn_tc(
                        dev.as_cuda_device()?,
                        seq_len,
                        dk,
                        dv,
                    );
                    let tol = if uses_tc { 2e-3 } else { 1e-4 };
                    assert!(
                        diff_direct < tol,
                        "direct shape=({n_head},{n_kv},{dk},{dv}) seq={seq_len} off={offset}: {diff_direct} (tol={tol})"
                    );
                    assert!(
                        diff_dispatch < tol,
                        "dispatch shape=({n_head},{n_kv},{dk},{dv}) seq={seq_len} off={offset}: {diff_dispatch} (tol={tol})"
                    );
                    if uses_tc {
                        let got_scalar = cached_attention_cuda_flash_scalar_prefill(
                            &q_gpu,
                            &k_gpu,
                            &v_gpu,
                            None,
                            n_head,
                            n_kv,
                            seq_len,
                            offset,
                            dk,
                            dv,
                            scale as f32,
                        )?
                        .to_device(&cpu)?;
                        let diff_scalar = max_abs_diff(&got_scalar, &want)?;
                        assert!(
                            diff_scalar < 1e-4,
                            "scalar shape=({n_head},{n_kv},{dk},{dv}) seq={seq_len} off={offset}: {diff_scalar}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn flash_attn_cuda_prefill_falls_back_for_non_causal_masks() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let (n_head, n_kv, dk, dv, seq_len, offset) = (8usize, 2usize, 64usize, 64usize, 17usize, 9usize);
        let seq_total = seq_len + offset;
        let scale = 1.0 / (dk as f64).sqrt();
        let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
            let n = shape.0 * shape.1 * shape.2 * shape.3;
            let v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.091 + seed).sin() * 0.5).collect();
            Tensor::from_vec(v, shape, &cpu)?.to_device(&dev)
        };
        let q = make((1, n_head, seq_len, dk), 0.3)?;
        let k = make((1, n_kv, seq_total, dk), 1.7)?;
        let v = make((1, n_kv, seq_total, dv), 2.9)?;

        let build_cache = || -> Result<SeqKvCache> {
            let mut c = SeqKvCache::new(&k, &v)?;
            c.append(&k, &v)?;
            Ok(c)
        };
        let ref_c = build_cache()?;
        let k_pre = k.narrow(2, 0, offset)?;
        let v_pre = v.narrow(2, 0, offset)?;
        let k_new = k.narrow(2, offset, seq_len)?;
        let v_new = v.narrow(2, offset, seq_len)?;
        let reset_kv = || -> Result<KvCache> {
            let mut c = SeqKvCache::new(&k_pre, &v_pre)?;
            c.append(&k_pre, &v_pre)?;
            Ok(Some(c))
        };

        // All-zero mask (bidirectional).
        let zero = Tensor::zeros((1, 1, seq_len, seq_total), DType::F32, &dev)?;
        assert!(!crate::moe::is_causal_mask(&zero, seq_len, offset));

        // Sliding-window mask (window = 4).
        let mut sw = vec![0f32; seq_len * seq_total];
        for i in 0..seq_len {
            let qi = i + offset;
            for j in 0..seq_total {
                if j > qi || qi - j >= 4 {
                    sw[i * seq_total + j] = f32::NEG_INFINITY;
                }
            }
        }
        let sliding = Tensor::from_vec(sw, (1, 1, seq_len, seq_total), &dev)?;
        assert!(!crate::moe::is_causal_mask(&sliding, seq_len, offset));

        // Causal mask built for a DIFFERENT offset must not match.
        let wrong_offset = crate::moe::causal_mask(seq_len, offset + 1, &dev)?;
        assert!(!crate::moe::is_causal_mask(&wrong_offset, seq_len, offset));

        for m in [None, Some(&zero), Some(&sliding)] {
            let mut kv_test = reset_kv()?;
            let got = cached_attention(&mut kv_test, &q, k_new.clone(), v_new.clone(), m, scale)?
                .to_device(&cpu)?;
            let want = cached_attention_gemm(&ref_c, &q, 1, n_head, n_kv, seq_len, dk, dv, m, scale)?
                .to_device(&cpu)?;
            let diff = max_abs_diff(&got, &want)?;
            assert_eq!(diff, 0.0, "non-causal mask must match cached_attention_gemm bit-for-bit");
        }
        // Sanity: the sliding-window output genuinely differs from full causal.
        let causal = crate::moe::causal_mask(seq_len, offset, &dev)?;
        assert!(crate::moe::is_causal_mask(&causal, seq_len, offset));
        let out_causal = cached_attention(&mut reset_kv()?, &q, k_new.clone(), v_new.clone(), Some(&causal), scale)?
            .to_device(&cpu)?;
        let out_sliding = cached_attention(&mut reset_kv()?, &q, k_new, v_new, Some(&sliding), scale)?
            .to_device(&cpu)?;
        assert!(max_abs_diff(&out_causal, &out_sliding)? > 1e-2);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn flash_attn_cuda_prefill_f16_matches_reference() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
            let n = shape.0 * shape.1 * shape.2 * shape.3;
            let v: Vec<f32> = (0..n)
                .map(|i| ((i as f32) * 0.113 + seed).sin() * 0.5)
                .collect();
            Tensor::from_vec(v, shape, &cpu)
        };

        let shapes: &[(usize, usize, usize, usize)] = &[
            (8, 2, 64, 64),
            (16, 4, 128, 128),
            (32, 8, 128, 128),
            (8, 2, 256, 256),
            (16, 4, 192, 128),
            (4, 4, 192, 128),
            (8, 2, 70, 66),
        ];
        let seq_lens = [2usize, 17, 64, 129, 256];
        let offsets = [0usize, 33, 256];

        for &(n_head, n_kv, dk, dv) in shapes {
            let scale = 1.0 / (dk as f64).sqrt();
            let max_total = offsets.iter().max().unwrap() + seq_lens.iter().max().unwrap();
            let k_cpu = make((1, n_kv, max_total, dk), 1.3)?;
            let v_cpu = make((1, n_kv, max_total, dv), 2.7)?;
            let k_f16_cpu = k_cpu.to_dtype(DType::F16)?;
            let v_f16_cpu = v_cpu.to_dtype(DType::F16)?;
            let k_f16_gpu = k_f16_cpu.to_device(&dev)?;
            let v_f16_gpu = v_f16_cpu.to_device(&dev)?;
            let k_ref_gpu = k_f16_cpu.to_dtype(DType::F32)?.to_device(&dev)?;
            let v_ref_gpu = v_f16_cpu.to_dtype(DType::F32)?.to_device(&dev)?;

            let mut mask_builder = crate::moe::CausalMask::new(&dev);
            for &offset in &offsets {
                for &seq_len in &seq_lens {
                    let seq_total = offset + seq_len;
                    let q_cpu = make((1, n_head, seq_len, dk), 0.7 + offset as f32 * 0.01)?;
                    let q_gpu = q_cpu.to_device(&dev)?;
                    let mask_gpu = mask_builder.mask(seq_len, offset)?;

                    // 1) Direct kernel launch against oversized F16 buffer (cap > seq_total).
                    let got_direct = cached_attention_cuda_flash_prefill(
                        &q_gpu,
                        &k_f16_gpu,
                        &v_f16_gpu,
                        None,
                        n_head,
                        n_kv,
                        seq_len,
                        offset,
                        dk,
                        dv,
                        scale as f32,
                    )?
                    .to_device(&cpu)?;
                    assert_eq!(got_direct.dims(), &[1, seq_len, n_head * dv]);

                    // 2) Full `cached_attention` dispatch via F16 `SeqKvCache`.
                    let mut kv_gpu: KvCache = None;
                    if offset > 0 {
                        let k_pre = k_cpu.narrow(2, 0, offset)?.to_device(&dev)?;
                        let v_pre = v_cpu.narrow(2, 0, offset)?.to_device(&dev)?;
                        let mut c = SeqKvCache::new_typed(&k_pre, &v_pre, KvCacheType::F16)?;
                        c.append(&k_pre, &v_pre)?;
                        kv_gpu = Some(c);
                    }
                    let k_new = k_cpu.narrow(2, offset, seq_len)?.to_device(&dev)?;
                    let v_new = v_cpu.narrow(2, offset, seq_len)?.to_device(&dev)?;
                    let got_dispatch = cached_attention_typed(
                        &mut kv_gpu,
                        KvCacheType::F16,
                        &q_gpu,
                        k_new,
                        v_new,
                        Some(&mask_gpu),
                        scale,
                    )?
                    .to_device(&cpu)?;
                    assert_eq!(kv_gpu.as_ref().unwrap().k.dtype(), DType::F16);
                    assert_eq!(got_dispatch.dims(), &[1, seq_len, n_head * dv]);

                    // Reference: F32 `cached_attention_gemm` over dequantized F16 K/V.
                    let ref_cache = SeqKvCache {
                        k: k_ref_gpu.clone(),
                        v: v_ref_gpu.clone(),
                        k_scale: None,
                        v_scale: None,
                        ty: KvCacheType::F32,
                        len: seq_total,
                        grow_base: 0,
                        split_scratch: None,
                        #[cfg(feature = "vulkan")]
                        vulkan_split_scratch: None,
                    };
                    let want = cached_attention_gemm(
                        &ref_cache,
                        &q_gpu,
                        1,
                        n_head,
                        n_kv,
                        seq_len,
                        dk,
                        dv,
                        Some(&mask_gpu),
                        scale,
                    )?
                    .to_device(&cpu)?;
                    let diff_direct = max_abs_diff(&got_direct, &want)?;
                    let diff_dispatch = max_abs_diff(&got_dispatch, &want)?;
                    let uses_tc = should_use_cuda_flash_attn_tc(
                        dev.as_cuda_device()?,
                        seq_len,
                        dk,
                        dv,
                    );
                    let tol = if uses_tc { 2e-3 } else { 1e-4 };
                    assert!(
                        diff_direct < tol,
                        "f16 direct shape=({n_head},{n_kv},{dk},{dv}) seq={seq_len} off={offset}: {diff_direct} (tol={tol})"
                    );
                    assert!(
                        diff_dispatch < tol,
                        "f16 dispatch shape=({n_head},{n_kv},{dk},{dv}) seq={seq_len} off={offset}: {diff_dispatch} (tol={tol})"
                    );
                    if uses_tc {
                        let got_scalar = cached_attention_cuda_flash_scalar_prefill(
                            &q_gpu,
                            &k_f16_gpu,
                            &v_f16_gpu,
                            None,
                            n_head,
                            n_kv,
                            seq_len,
                            offset,
                            dk,
                            dv,
                            scale as f32,
                        )?
                        .to_device(&cpu)?;
                        let diff_scalar = max_abs_diff(&got_scalar, &want)?;
                        assert!(
                            diff_scalar < 1e-4,
                            "f16 scalar shape=({n_head},{n_kv},{dk},{dv}) seq={seq_len} off={offset}: {diff_scalar}"
                        );
                    }
                }
            }
        }

        // Unaligned F16 start offset (addr % 8 == 2) exercises scalar `kv_to_f32<__half>`
        // even when `dk % 4 == 0` and `dv % 4 == 0`.
        let (n_head, n_kv, dk, dv, seq_len, offset) = (8usize, 2usize, 64usize, 64usize, 19usize, 7usize);
        let seq_total = offset + seq_len;
        let scale = 1.0 / (dk as f64).sqrt();
        let q_gpu = make((1, n_head, seq_len, dk), 0.5)?.to_device(&dev)?;
        let n_kv_elems = n_kv * seq_total * dk;
        let k_vals: Vec<f32> = (0..n_kv_elems + 1)
            .map(|i| ((i as f32) * 0.071 + 1.1).sin() * 0.5)
            .collect();
        let v_vals: Vec<f32> = (0..n_kv_elems + 1)
            .map(|i| ((i as f32) * 0.083 + 2.2).sin() * 0.5)
            .collect();
        let k_flat = Tensor::from_vec(k_vals, n_kv_elems + 1, &cpu)?.to_dtype(DType::F16)?.to_device(&dev)?;
        let v_flat = Tensor::from_vec(v_vals, n_kv_elems + 1, &cpu)?.to_dtype(DType::F16)?.to_device(&dev)?;
        let k_unaligned = k_flat.narrow(0, 1, n_kv_elems)?.reshape((1, n_kv, seq_total, dk))?;
        let v_unaligned = v_flat.narrow(0, 1, n_kv_elems)?.reshape((1, n_kv, seq_total, dv))?;
        let got_unaligned = cached_attention_cuda_flash_prefill(
            &q_gpu, &k_unaligned, &v_unaligned, None, n_head, n_kv, seq_len, offset, dk, dv, scale as f32,
        )?
        .to_device(&cpu)?;
        let mask_gpu = crate::moe::causal_mask(seq_len, offset, &dev)?;
        let ref_unaligned = SeqKvCache {
            k: k_unaligned.to_dtype(DType::F32)?,
            v: v_unaligned.to_dtype(DType::F32)?,
            k_scale: None,
            v_scale: None,
            ty: KvCacheType::F32,
            len: seq_total,
            grow_base: 0,
            split_scratch: None,
            #[cfg(feature = "vulkan")]
            vulkan_split_scratch: None,
        };
        let want_unaligned = cached_attention_gemm(
            &ref_unaligned, &q_gpu, 1, n_head, n_kv, seq_len, dk, dv, Some(&mask_gpu), scale,
        )?
        .to_device(&cpu)?;
        let diff_unaligned = max_abs_diff(&got_unaligned, &want_unaligned)?;
        assert!(diff_unaligned < 1e-4, "f16 unaligned offset diff={diff_unaligned}");

        // Non-causal masks must still fall back to `cached_attention_gemm` on F16 KV.
        let k_nc = make((1, n_kv, seq_total, dk), 1.9)?.to_device(&dev)?;
        let v_nc = make((1, n_kv, seq_total, dv), 3.1)?.to_device(&dev)?;
        let mut ref_nc = SeqKvCache::new_typed(&k_nc, &v_nc, KvCacheType::F16)?;
        ref_nc.append(&k_nc, &v_nc)?;
        let k_pre = k_nc.narrow(2, 0, offset)?;
        let v_pre = v_nc.narrow(2, 0, offset)?;
        let k_new = k_nc.narrow(2, offset, seq_len)?;
        let v_new = v_nc.narrow(2, offset, seq_len)?;
        let zero = Tensor::zeros((1, 1, seq_len, seq_total), DType::F32, &dev)?;
        let mut sw = vec![0f32; seq_len * seq_total];
        for i in 0..seq_len {
            let qi = i + offset;
            for j in 0..seq_total {
                if j > qi || qi - j >= 4 {
                    sw[i * seq_total + j] = f32::NEG_INFINITY;
                }
            }
        }
        let sliding = Tensor::from_vec(sw, (1, 1, seq_len, seq_total), &dev)?;
        for m in [None, Some(&zero), Some(&sliding)] {
            let mut c = SeqKvCache::new_typed(&k_pre, &v_pre, KvCacheType::F16)?;
            c.append(&k_pre, &v_pre)?;
            let mut kv_test: KvCache = Some(c);
            let got = cached_attention_typed(
                &mut kv_test,
                KvCacheType::F16,
                &q_gpu,
                k_new.clone(),
                v_new.clone(),
                m,
                scale,
            )?
            .to_device(&cpu)?;
            let want = cached_attention_gemm(
                &ref_nc, &q_gpu, 1, n_head, n_kv, seq_len, dk, dv, m, scale,
            )?
            .to_device(&cpu)?;
            let diff = max_abs_diff(&got, &want)?;
            assert_eq!(diff, 0.0, "f16 non-causal mask must match cached_attention_gemm bit-for-bit");
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_q8_kv_cache_type_bytes_edge_cases_and_fork() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        // Test both block-32 width (dk=64 -> 2 blocks) and odd width (dv=12 -> 1 block).
        let (b, n_kv, dk, dv) = (1usize, 2usize, 64usize, 12usize);
        let mk = |seq: usize, d: usize, val: f32| -> Result<Tensor> {
            Tensor::full(val, (b, n_kv, seq, d), &cpu)?.to_device(&dev)
        };
        let k0 = mk(4, dk, 1.5)?;
        let v0 = mk(4, dv, -0.5)?;

        let mut kv_cpu = Some(SeqKvCache::new_typed(
            &k0.to_device(&cpu)?,
            &v0.to_device(&cpu)?,
            KvCacheType::Q8,
        )?);
        let mut kv_cuda = Some(SeqKvCache::new_typed(&k0, &v0, KvCacheType::Q8)?);
        assert_eq!(kv_cuda.as_ref().unwrap().cache_type(), KvCacheType::Q8);
        assert_eq!(kv_cuda.as_ref().unwrap().k().dtype(), DType::U8);
        assert_eq!(kv_cuda.as_ref().unwrap().v().dtype(), DType::U8);
        assert_eq!(kv_cuda.as_ref().unwrap().k_scale().unwrap().dtype(), DType::F32);
        assert_eq!(kv_cuda.as_ref().unwrap().v_scale().unwrap().dtype(), DType::F32);

        // Bulk append with:
        //   row 0: all zeros
        //   row 1: block 0 mixed outliers + exact half-way rounding, block 1 with NaN/Inf/-Inf
        let mut k_bulk_vec = vec![0f32; b * n_kv * 2 * dk];
        for h in 0..n_kv {
            let r1 = (h * 2 + 1) * dk;
            for j in 0..32 {
                k_bulk_vec[r1 + j] = ((j as f32) * 0.37 - 5.5) + if j == 7 { 19.0 } else { 0.0 };
            }
            k_bulk_vec[r1 + 32] = 0.0;
            k_bulk_vec[r1 + 33] = 1.5;
            k_bulk_vec[r1 + 34] = f32::NAN;
            k_bulk_vec[r1 + 35] = -2.25;
            k_bulk_vec[r1 + 36] = f32::INFINITY;
            k_bulk_vec[r1 + 37] = f32::NEG_INFINITY;
        }
        let k_bulk_cpu = Tensor::from_vec(k_bulk_vec, (b, n_kv, 2, dk), &cpu)?;
        let v_bulk_cpu = Tensor::from_vec(
            (0..b * n_kv * 2 * dv)
                .map(|i| if i < dv { 0.0 } else { ((i as f32) * 0.29).sin() * 3.0 })
                .collect(),
            (b, n_kv, 2, dv),
            &cpu,
        )?;
        kv_cpu.as_mut().unwrap().append(&k_bulk_cpu, &v_bulk_cpu)?;
        kv_cuda.as_mut().unwrap().append(&k_bulk_cpu.to_device(&dev)?, &v_bulk_cpu.to_device(&dev)?)?;

        // Single-row append (`kv_append_q8`) with normal + zero block + all-NaN block.
        let mut k_one_vec = vec![0f32; b * n_kv * dk];
        for j in 0..32 {
            k_one_vec[j] = ((j as f32) * 0.19).cos() * 4.0;
        }
        // Leave head 0 block 1 as all zeros; fill head 1 block 0 with all NaNs.
        for j in 0..32 {
            k_one_vec[dk + j] = f32::NAN;
        }
        let k_one_cpu = Tensor::from_vec(k_one_vec, (b, n_kv, 1, dk), &cpu)?;
        let v_one_cpu = Tensor::from_vec(
            (0..b * n_kv * dv).map(|i| (i as f32) * 0.5 - 3.0).collect(),
            (b, n_kv, 1, dv),
            &cpu,
        )?;
        kv_cpu.as_mut().unwrap().append(&k_one_cpu, &v_one_cpu)?;
        kv_cuda.as_mut().unwrap().append(&k_one_cpu.to_device(&dev)?, &v_one_cpu.to_device(&dev)?)?;

        assert_eq!(kv_cuda.as_ref().unwrap().len(), 3);
        assert_eq!(kv_bytes(&kv_cuda), kv_bytes(&kv_cpu));

        // Compare raw codes and scales between CUDA and CPU byte-for-byte.
        let ck = kv_cpu.as_ref().unwrap();
        let gk = kv_cuda.as_ref().unwrap();
        let ck_codes = ck.k().narrow(2, 0, 3)?.flatten_all()?.to_vec1::<u8>()?;
        let gk_codes = gk.k().narrow(2, 0, 3)?.to_device(&cpu)?.flatten_all()?.to_vec1::<u8>()?;
        let ck_sc = ck.k_scale().unwrap().narrow(2, 0, 3)?.flatten_all()?.to_vec1::<f32>()?;
        let gk_sc = gk.k_scale().unwrap().narrow(2, 0, 3)?.to_device(&cpu)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(gk_sc, ck_sc, "CUDA vs CPU Q8 K scales differ");
        // Verify all-NaN block on head 1 row 2 encoded to scale 0.0 and codes 0.
        assert_eq!(gk_sc[(3 + 2) * 2], 0.0, "all-NaN block must have scale 0.0");
        assert!(gk_codes[(3 + 2) * dk..(3 + 2) * dk + 32].iter().all(|&x| x == 0));
        for (i, (&g, &c)) in gk_codes.iter().zip(&ck_codes).enumerate() {
            assert!(
                (g as i8 - c as i8).abs() <= 1,
                "Q8 K code[{i}] mismatch: cuda={} cpu={}",
                g as i8,
                c as i8
            );
        }
        // Check zero block, NaN, and Inf specifically produced code 0.
        for h in 0..n_kv {
            let r0 = h * 3 * dk;
            assert!(gk_codes[r0..r0 + dk].iter().all(|&x| x == 0));
            assert_eq!(gk_sc[h * 3 * 2], 0.0);
            assert_eq!(gk_sc[h * 3 * 2 + 1], 0.0);
            let r1_b1 = (h * 3 + 1) * dk + 32;
            assert_eq!(gk_codes[r1_b1 + 2], 0, "NaN must encode to 0");
            assert_eq!(gk_codes[r1_b1 + 4], 0, "+Inf must encode to 0");
            assert_eq!(gk_codes[r1_b1 + 5], 0, "-Inf must encode to 0");
        }
        let cv_codes = ck.v().narrow(2, 0, 3)?.flatten_all()?.to_vec1::<u8>()?;
        let gv_codes = gk.v().narrow(2, 0, 3)?.to_device(&cpu)?.flatten_all()?.to_vec1::<u8>()?;
        let cv_sc = ck.v_scale().unwrap().narrow(2, 0, 3)?.flatten_all()?.to_vec1::<f32>()?;
        let gv_sc = gk.v_scale().unwrap().narrow(2, 0, 3)?.to_device(&cpu)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(gv_sc, cv_sc, "CUDA vs CPU Q8 V scales differ");
        assert_eq!(gv_codes, cv_codes, "CUDA vs CPU Q8 V codes differ");

        // Verify device `f32_rows` dequantization matches CPU `f32_rows`.
        let (ck_f32, cv_f32) = ck.f32_rows()?;
        let (gk_f32, gv_f32) = gk.f32_rows()?;
        assert!(max_abs_diff(&gk_f32.to_device(&cpu)?, &ck_f32)? < 0.25);
        assert_eq!(max_abs_diff(&gv_f32.to_device(&cpu)?, &cv_f32)?, 0.0);

        // Exercise `grow()` and `fork_kv()`.
        let mut grow_vec = vec![0f32; b * n_kv * 20 * dk];
        for (i, x) in grow_vec.iter_mut().enumerate() {
            *x = ((i as f32) * 0.13).sin() * 2.0;
        }
        let k_grow = Tensor::from_vec(grow_vec, (b, n_kv, 20, dk), &cpu)?;
        let v_grow = Tensor::from_vec(
            (0..b * n_kv * 20 * dv).map(|i| ((i as f32) * 0.17).cos() * 2.0).collect(),
            (b, n_kv, 20, dv),
            &cpu,
        )?;
        kv_cpu.as_mut().unwrap().append(&k_grow, &v_grow)?;
        kv_cuda.as_mut().unwrap().append(&k_grow.to_device(&dev)?, &v_grow.to_device(&dev)?)?;
        assert_eq!(kv_cuda.as_ref().unwrap().len(), 23);

        let forked = fork_kv(&kv_cuda, 5, &dev)?;
        let forked_cpu = fork_kv(&kv_cpu, 5, &cpu)?;
        assert_eq!(forked.as_ref().unwrap().cache_type(), KvCacheType::Q8);
        assert_eq!(forked.as_ref().unwrap().k().dtype(), DType::U8);
        assert_eq!(forked.as_ref().unwrap().k_scale().unwrap().dtype(), DType::F32);
        assert_eq!(kv_bytes(&forked), kv_bytes(&forked_cpu));
        Ok(())
    }

    #[test]
    fn cpu_q8_kv_grow_rejects_mismatched_scale_without_mutating_cache() -> Result<()> {
        let cpu = Device::Cpu;
        let (b, n_kv, cap, d) = (1usize, 2usize, 8usize, 32usize);
        let nb = q8_blocks(d);
        let mut cache = SeqKvCache {
            k: Tensor::zeros((b, n_kv, cap, d), DType::U8, &cpu)?,
            v: Tensor::zeros((b, n_kv, cap, d), DType::U8, &cpu)?,
            k_scale: Some(Tensor::zeros((b, n_kv, cap, nb), DType::F32, &cpu)?),
            v_scale: Some(Tensor::zeros((b, n_kv, cap / 2, nb), DType::F32, &cpu)?),
            ty: KvCacheType::Q8,
            len: 2,
            grow_base: 0,
            #[cfg(feature = "cuda")]
            split_scratch: None,
            #[cfg(feature = "vulkan")]
            vulkan_split_scratch: None,
        };
        let err = cache.grow(cap * 2).unwrap_err();
        assert!(err.to_string().contains("v_scale"), "unexpected err: {err}");
        // All four buffers must keep their original capacities after failure.
        assert_eq!(cache.k.dims(), &[b, n_kv, cap, d]);
        assert_eq!(cache.v.dims(), &[b, n_kv, cap, d]);
        assert_eq!(cache.k_scale.as_ref().unwrap().dims(), &[b, n_kv, cap, nb]);
        assert_eq!(cache.v_scale.as_ref().unwrap().dims(), &[b, n_kv, cap / 2, nb]);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_q8_kv_rejects_mismatched_scale_capacity() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let (n_kv, code_cap, scale_cap, d) = (2usize, 16usize, 8usize, 64usize);
        let nb = q8_blocks(d);
        let mut cache = SeqKvCache {
            k: Tensor::zeros((1, n_kv, code_cap, d), DType::U8, &dev)?,
            v: Tensor::zeros((1, n_kv, code_cap, d), DType::U8, &dev)?,
            k_scale: Some(Tensor::zeros((1, n_kv, scale_cap, nb), DType::F32, &dev)?),
            v_scale: Some(Tensor::zeros((1, n_kv, scale_cap, nb), DType::F32, &dev)?),
            ty: KvCacheType::Q8,
            len: 8,
            grow_base: 0,
            split_scratch: None,
            #[cfg(feature = "vulkan")]
            vulkan_split_scratch: None,
        };
        let k1 = Tensor::zeros((1, n_kv, 1, d), DType::F32, &dev)?;
        let v1 = Tensor::zeros((1, n_kv, 1, d), DType::F32, &dev)?;
        let k2 = Tensor::zeros((1, n_kv, 2, d), DType::F32, &dev)?;
        let v2 = Tensor::zeros((1, n_kv, 2, d), DType::F32, &dev)?;
        // Single-row append must reject mismatched scale cap before launching.
        assert!(cache.append(&k1, &v1).is_err());
        // Bulk multi-row append must reject mismatched scale cap before launching.
        assert!(cache.append(&k2, &v2).is_err());
        // Device-pos single-row append must reject mismatched scale cap before launching.
        let pos_dev = dev.as_cuda_device()?.clone_htod(&[8u32])?;
        assert!(cache.append_single_row_cuda_pos(&k1, &v1, &pos_dev).is_err());
        // grow() must fail without mutating any of the four buffers.
        assert!(cache.grow(code_cap * 2).is_err());
        assert_eq!(cache.k.dims(), &[1, n_kv, code_cap, d]);
        assert_eq!(cache.v.dims(), &[1, n_kv, code_cap, d]);
        assert_eq!(cache.k_scale.as_ref().unwrap().dims(), &[1, n_kv, scale_cap, nb]);
        assert_eq!(cache.v_scale.as_ref().unwrap().dims(), &[1, n_kv, scale_cap, nb]);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn gqa_cuda_decode_q8_matches_cpu_and_dequant_reference() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let cases: &[(usize, usize, usize, usize, &[usize])] = &[
            (32, 8, 128, 128, &[16, 128, 129, 256, 513]),
            (16, 4, 192, 128, &[33, 257]),
            (8, 4, 70, 66, &[17, 300]),
        ];
        for &(n_head, n_kv, dk, dv, lens) in cases {
            let max_len = *lens.iter().max().unwrap();
            let scale = 1.0 / (dk as f64).sqrt();
            let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
                let n = shape.0 * shape.1 * shape.2 * shape.3;
                let v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.113 + seed).sin() * 0.5).collect();
                Tensor::from_vec(v, shape, &cpu)
            };
            let k_all = make((1, n_kv, max_len, dk), 1.3)?;
            let v_all = make((1, n_kv, max_len, dv), 2.7)?;
            let q_step = make((1, n_head, 1, dk), 4.1)?;
            let q_gpu = q_step.to_device(&dev)?;

            let mut kv_gpu: KvCache = None;
            let mut kv_cpu: KvCache = None;
            let mut pos = 0usize;
            for &target_len in lens {
                let need = target_len - pos;
                if need > 1 {
                    let k_bulk = k_all.narrow(2, pos, need - 1)?;
                    let v_bulk = v_all.narrow(2, pos, need - 1)?;
                    if kv_gpu.is_none() {
                        kv_gpu = Some(SeqKvCache::new_typed(
                            &k_bulk.to_device(&dev)?,
                            &v_bulk.to_device(&dev)?,
                            KvCacheType::Q8,
                        )?);
                        kv_cpu = Some(SeqKvCache::new_typed(&k_bulk, &v_bulk, KvCacheType::Q8)?);
                    }
                    kv_gpu.as_mut().unwrap().append(&k_bulk.to_device(&dev)?, &v_bulk.to_device(&dev)?)?;
                    kv_cpu.as_mut().unwrap().append(&k_bulk, &v_bulk)?;
                    pos += need - 1;
                }
                let k_one = k_all.narrow(2, pos, 1)?;
                let v_one = v_all.narrow(2, pos, 1)?;
                let got = cached_attention_typed(
                    &mut kv_gpu,
                    KvCacheType::Q8,
                    &q_gpu,
                    k_one.to_device(&dev)?,
                    v_one.to_device(&dev)?,
                    None,
                    scale,
                )?
                .to_device(&cpu)?;
                let want_cpu_q8 = cached_attention_typed(
                    &mut kv_cpu,
                    KvCacheType::Q8,
                    &q_step,
                    k_one,
                    v_one,
                    None,
                    scale,
                )?;
                let want_dequant = cached_attention_gemm(
                    kv_gpu.as_ref().unwrap(),
                    &q_gpu,
                    1,
                    n_head,
                    n_kv,
                    1,
                    dk,
                    dv,
                    None,
                    scale,
                )?
                .to_device(&cpu)?;
                pos += 1;
                assert_eq!(pos, target_len);

                let diff_deq = max_abs_diff(&got, &want_dequant)?;
                let diff_cpu = max_abs_diff(&got, &want_cpu_q8)?;
                assert!(
                    diff_deq < 1e-4,
                    "q8 decode shape=({n_head},{n_kv},{dk},{dv}) seq={target_len}: vs dequant gemm={diff_deq}"
                );
                assert!(
                    diff_cpu < 1e-3,
                    "q8 decode shape=({n_head},{n_kv},{dk},{dv}) seq={target_len}: vs cpu q8={diff_cpu}"
                );
            }

            // Also verify the device-position-indirect `gqa_decode_split_pos_q8` kernel
            // for both `n_splits == 1` and `n_splits > 1`.
            let c = kv_gpu.as_ref().unwrap();
            let cuda_dev = dev.as_cuda_device()?;
            for &seq_check in &[16usize, max_len] {
                let n_splits = if seq_check <= 128 { 1 } else { 4 };
                let (need_ml, need_v) = split_scratch_lens(1, n_head, n_splits, dv);
                let mut ml = cuda_dev.alloc_zeros::<f32>(need_ml)?;
                let mut pv = cuda_dev.alloc_zeros::<f32>(need_v)?;
                let pos_dev = cuda_dev
                    .cuda_stream()
                    .clone_htod(&[(seq_check - 1) as u32])
                    .map_err(candle_core::Error::wrap)?;
                let got_pos = cached_attention_cuda_decode_pos(
                    &q_gpu,
                    c.k(),
                    c.v(),
                    Some((c.k_scale().unwrap(), c.v_scale().unwrap())),
                    n_head,
                    n_kv,
                    &pos_dev,
                    n_splits,
                    1,
                    dk,
                    dv,
                    scale as f32,
                    &mut ml,
                    &mut pv,
                )?
                .to_device(&cpu)?;
                let ref_slice = SeqKvCache {
                    k: c.k().clone(),
                    v: c.v().clone(),
                    k_scale: c.k_scale().cloned(),
                    v_scale: c.v_scale().cloned(),
                    ty: KvCacheType::Q8,
                    len: seq_check,
                    grow_base: 0,
                    split_scratch: None,
                    #[cfg(feature = "vulkan")]
                    vulkan_split_scratch: None,
                };
                let want = cached_attention_gemm(
                    &ref_slice, &q_gpu, 1, n_head, n_kv, 1, dk, dv, None, scale,
                )?
                .to_device(&cpu)?;
                let diff = max_abs_diff(&got_pos, &want)?;
                assert!(
                    diff < 1e-4,
                    "q8 pos kernel shape=({n_head},{n_kv},{dk},{dv}) seq={seq_check} n_splits={n_splits}: max_abs_diff={diff}"
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn gqa_decode_split_pos_grouped_matches_host_and_cpu() -> Result<()> {
        use candle_core::backend::BackendDevice;
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cuda = dev.as_cuda_device()?;
        let cpu = Device::Cpu;
        let max_splits = 32usize;
        let mut ml = unsafe { cuda.alloc::<f32>(32 * max_splits * 2)? };
        let mut pv = unsafe { cuda.alloc::<f32>(32 * max_splits * 128)? };

        let configs: &[(usize, usize, usize)] = &[
            (16, 4, 64),  // rep=4 (g4)
            (16, 4, 128), // rep=4 (g4_d128)
            (32, 4, 128), // rep=8 (g8_d128)
        ];
        for &(n_head, n_kv, d) in configs {
            let scale = 1.0f32 / (d as f32).sqrt();
            let cap = 1024usize;
            let q_vec: Vec<f32> = (0..n_head * d)
                .map(|i| ((i as f32) * 0.071 + 0.3).sin() * 0.5)
                .collect();
            let k_vec: Vec<f32> = (0..n_kv * cap * d)
                .map(|i| ((i as f32) * 0.037 - 0.2).cos() * 0.4)
                .collect();
            let v_vec: Vec<f32> = (0..n_kv * cap * d)
                .map(|i| ((i as f32) * 0.053 + 0.7).sin() * 0.4)
                .collect();
            let q_cpu = Tensor::from_vec(q_vec.clone(), (1, n_head, 1, d), &cpu)?;
            let k_cpu = Tensor::from_vec(k_vec.clone(), (1, n_kv, cap, d), &cpu)?;
            let v_cpu = Tensor::from_vec(v_vec.clone(), (1, n_kv, cap, d), &cpu)?;
            let q_dev = q_cpu.to_device(&dev)?;
            let k_f32 = k_cpu.to_device(&dev)?;
            let v_f32 = v_cpu.to_device(&dev)?;
            let k_f16 = k_f32.to_dtype(DType::F16)?;
            let v_f16 = v_f32.to_dtype(DType::F16)?;

            for &seq_total in &[16usize, 128, 513, 1024] {
                let n_splits = if seq_total <= 128 {
                    1
                } else {
                    256usize.div_ceil(n_head).clamp(2, max_splits)
                };
                let g_tile = select_gqa_decode_tile(1, n_head, n_kv, seq_total);
                let pos_dev = cuda.clone_htod(&[(seq_total - 1) as u32])?;

                for (dt_label, k_dev, v_dev) in [
                    ("f32", &k_f32, &v_f32),
                    ("f16", &k_f16, &v_f16),
                ] {
                    let got_pos = cached_attention_cuda_decode_pos(
                        &q_dev,
                        k_dev,
                        v_dev,
                        None,
                        n_head,
                        n_kv,
                        &pos_dev,
                        n_splits,
                        g_tile,
                        d,
                        d,
                        scale,
                        &mut ml,
                        &mut pv,
                    )?;
                    let got_host = super::cuda::launch_gqa_decode_split(
                        cuda,
                        &q_dev,
                        k_dev,
                        v_dev,
                        1,
                        n_head,
                        n_kv,
                        super::cuda::GqaPosArg::Host(seq_total),
                        d,
                        d,
                        g_tile,
                        n_splits,
                        scale,
                        &mut ml,
                        &mut pv,
                    )?;
                    let p_vec = got_pos.flatten_all()?.to_vec1::<f32>()?;
                    let h_vec = got_host.flatten_all()?.to_vec1::<f32>()?;
                    assert_eq!(
                        p_vec.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        h_vec.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        "pos vs host mismatch ({dt_label}, n_head={n_head}, n_kv={n_kv}, d={d}, seq={seq_total}, g_tile={g_tile})"
                    );

                    // Verify against CPU reference (narrowed cache).
                    let ref_cache = SeqKvCache {
                        k: k_cpu.clone(),
                        v: v_cpu.clone(),
                        k_scale: None,
                        v_scale: None,
                        ty: KvCacheType::F32,
                        len: seq_total,
                        grow_base: 0,
                        split_scratch: None,
                        #[cfg(feature = "vulkan")]
                        vulkan_split_scratch: None,
                    };
                    let want = cached_attention_cpu_decode(
                        &q_cpu,
                        &ref_cache,
                        n_head,
                        n_kv,
                        seq_total,
                        d,
                        d,
                        scale,
                    )
                    .expect("cpu decode")?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                    let tol = if dt_label == "f16" { 5e-3 } else { 1e-4 };
                    let max_diff = p_vec
                        .iter()
                        .zip(&want)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_diff < tol,
                        "pos vs cpu mismatch ({dt_label}, n_head={n_head}, n_kv={n_kv}, d={d}, seq={seq_total}, g_tile={g_tile}): {max_diff} >= {tol}"
                    );
                }
            }
        }

        // Quick microbenchmark: g_tile=1 vs g_tile=8 pos-indirect on 32/4 d=128 F16 KV.
        let (n_head, n_kv, d, cap) = (32usize, 4usize, 128usize, 2048usize);
        let scale = 1.0f32 / (d as f32).sqrt();
        let q_dev = Tensor::randn(0f32, 0.5, (1, n_head, 1, d), &cpu)?.to_device(&dev)?;
        let k_f16 = Tensor::randn(0f32, 0.5, (1, n_kv, cap, d), &cpu)?
            .to_device(&dev)?
            .to_dtype(DType::F16)?;
        let v_f16 = Tensor::randn(0f32, 0.5, (1, n_kv, cap, d), &cpu)?
            .to_device(&dev)?
            .to_dtype(DType::F16)?;
        for &seq_total in &[1024usize, 2048] {
            let n_splits_g1 = 256usize.div_ceil(n_head).clamp(2, max_splits);
            let n_splits_g8 = select_gqa_pos_splits(n_head, n_kv, seq_total, false, max_splits);
            let pos_dev = cuda.clone_htod(&[(seq_total - 1) as u32])?;
            for _ in 0..20 {
                let _ = cached_attention_cuda_decode_pos(
                    &q_dev, &k_f16, &v_f16, None, n_head, n_kv, &pos_dev, n_splits_g1, 1, d, d,
                    scale, &mut ml, &mut pv,
                )?;
                let _ = cached_attention_cuda_decode_pos(
                    &q_dev, &k_f16, &v_f16, None, n_head, n_kv, &pos_dev, n_splits_g8, 8, d, d,
                    scale, &mut ml, &mut pv,
                )?;
            }
            cuda.synchronize()?;
            let iters = 200usize;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                let _ = cached_attention_cuda_decode_pos(
                    &q_dev, &k_f16, &v_f16, None, n_head, n_kv, &pos_dev, n_splits_g1, 1, d, d,
                    scale, &mut ml, &mut pv,
                )?;
            }
            cuda.synchronize()?;
            let g1_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                let _ = cached_attention_cuda_decode_pos(
                    &q_dev, &k_f16, &v_f16, None, n_head, n_kv, &pos_dev, n_splits_g8, 8, d, d,
                    scale, &mut ml, &mut pv,
                )?;
            }
            cuda.synchronize()?;
            let g8_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
            eprintln!(
                "[bench] gqa_decode_pos f16 (32/4 d=128 seq={seq_total}): g1(s={n_splits_g1})={g1_us:.2} us, g8(s={n_splits_g8})={g8_us:.2} us, speedup={:.2}x",
                g1_us / g8_us
            );
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn flash_attn_cuda_prefill_q8_matches_reference() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
            let n = shape.0 * shape.1 * shape.2 * shape.3;
            let v: Vec<f32> = (0..n)
                .map(|i| ((i as f32) * 0.113 + seed).sin() * 0.5)
                .collect();
            Tensor::from_vec(v, shape, &cpu)
        };

        // Cover all three head-dim buckets (d64, d128, d256), asymmetric (192, 128),
        // non-multiple odd tail (70, 66), and chunked offsets.
        let shapes: &[(usize, usize, usize, usize)] = &[
            (8, 2, 64, 64),
            (16, 4, 128, 128),
            (32, 8, 128, 128),
            (8, 2, 256, 256),
            (16, 4, 192, 128),
            (4, 4, 192, 128),
            (8, 2, 70, 66),
        ];
        let seq_lens = [2usize, 17, 64, 129, 256];
        let offsets = [0usize, 33, 256];

        for &(n_head, n_kv, dk, dv) in shapes {
            let scale = 1.0 / (dk as f64).sqrt();
            let max_total = offsets.iter().max().unwrap() + seq_lens.iter().max().unwrap();
            let k_cpu = make((1, n_kv, max_total, dk), 1.3)?;
            let v_cpu = make((1, n_kv, max_total, dv), 2.7)?;
            let k_gpu = k_cpu.to_device(&dev)?;
            let v_gpu = v_cpu.to_device(&dev)?;
            let mut full_q8 = SeqKvCache::new_typed(&k_gpu, &v_gpu, KvCacheType::Q8)?;
            full_q8.append(&k_gpu, &v_gpu)?;
            let (k_ref_gpu, v_ref_gpu) = full_q8.f32_rows()?;

            let mut mask_builder = crate::moe::CausalMask::new(&dev);
            for &offset in &offsets {
                for &seq_len in &seq_lens {
                    let seq_total = offset + seq_len;
                    let q_cpu = make((1, n_head, seq_len, dk), 0.7 + offset as f32 * 0.01)?;
                    let q_gpu = q_cpu.to_device(&dev)?;
                    let mask_gpu = mask_builder.mask(seq_len, offset)?;

                    // 1) Direct kernel launch against oversized Q8 buffer.
                    let got_direct = cached_attention_cuda_flash_prefill(
                        &q_gpu,
                        full_q8.k(),
                        full_q8.v(),
                        Some((full_q8.k_scale().unwrap(), full_q8.v_scale().unwrap())),
                        n_head,
                        n_kv,
                        seq_len,
                        offset,
                        dk,
                        dv,
                        scale as f32,
                    )?
                    .to_device(&cpu)?;
                    assert_eq!(got_direct.dims(), &[1, seq_len, n_head * dv]);

                    // 2) Full `cached_attention_typed` dispatch via Q8 `SeqKvCache`.
                    let mut kv_gpu: KvCache = None;
                    if offset > 0 {
                        let k_pre = k_cpu.narrow(2, 0, offset)?.to_device(&dev)?;
                        let v_pre = v_cpu.narrow(2, 0, offset)?.to_device(&dev)?;
                        let mut c = SeqKvCache::new_typed(&k_pre, &v_pre, KvCacheType::Q8)?;
                        c.append(&k_pre, &v_pre)?;
                        kv_gpu = Some(c);
                    }
                    let k_new = k_cpu.narrow(2, offset, seq_len)?.to_device(&dev)?;
                    let v_new = v_cpu.narrow(2, offset, seq_len)?.to_device(&dev)?;
                    let got_dispatch = cached_attention_typed(
                        &mut kv_gpu,
                        KvCacheType::Q8,
                        &q_gpu,
                        k_new,
                        v_new,
                        Some(&mask_gpu),
                        scale,
                    )?
                    .to_device(&cpu)?;
                    assert_eq!(kv_gpu.as_ref().unwrap().cache_type(), KvCacheType::Q8);
                    assert_eq!(got_dispatch.dims(), &[1, seq_len, n_head * dv]);

                    // Reference: F32 `cached_attention_gemm` over dequantized Q8 K/V.
                    let ref_cache = SeqKvCache {
                        k: k_ref_gpu.clone(),
                        v: v_ref_gpu.clone(),
                        k_scale: None,
                        v_scale: None,
                        ty: KvCacheType::F32,
                        len: seq_total,
                        grow_base: 0,
                        split_scratch: None,
                        #[cfg(feature = "vulkan")]
                        vulkan_split_scratch: None,
                    };
                    let want = cached_attention_gemm(
                        &ref_cache,
                        &q_gpu,
                        1,
                        n_head,
                        n_kv,
                        seq_len,
                        dk,
                        dv,
                        Some(&mask_gpu),
                        scale,
                    )?
                    .to_device(&cpu)?;
                    let diff_direct = max_abs_diff(&got_direct, &want)?;
                    let diff_dispatch = max_abs_diff(&got_dispatch, &want)?;
                    let uses_tc = should_use_cuda_flash_attn_tc(
                        dev.as_cuda_device()?,
                        seq_len,
                        dk,
                        dv,
                    );
                    let tol = if uses_tc { 2e-3 } else { 1e-4 };
                    assert!(
                        diff_direct < tol,
                        "q8 direct shape=({n_head},{n_kv},{dk},{dv}) seq={seq_len} off={offset}: {diff_direct} (tol={tol})"
                    );
                    assert!(
                        diff_dispatch < tol,
                        "q8 dispatch shape=({n_head},{n_kv},{dk},{dv}) seq={seq_len} off={offset}: {diff_dispatch} (tol={tol})"
                    );
                    if uses_tc {
                        let got_scalar = cached_attention_cuda_flash_scalar_prefill(
                            &q_gpu,
                            full_q8.k(),
                            full_q8.v(),
                            Some((full_q8.k_scale().unwrap(), full_q8.v_scale().unwrap())),
                            n_head,
                            n_kv,
                            seq_len,
                            offset,
                            dk,
                            dv,
                            scale as f32,
                        )?
                        .to_device(&cpu)?;
                        let diff_scalar = max_abs_diff(&got_scalar, &want)?;
                        assert!(
                            diff_scalar < 1e-4,
                            "q8 scalar shape=({n_head},{n_kv},{dk},{dv}) seq={seq_len} off={offset}: {diff_scalar}"
                        );
                    }
                }
            }
        }

        // Unaligned U8 start offset (addr % 4 == 1) exercises scalar `kv_load1_q8`
        // even when `dk % 32 == 0` and `dv % 32 == 0`.
        let (n_head, n_kv, dk, dv, seq_len, offset) = (8usize, 2usize, 64usize, 64usize, 19usize, 7usize);
        let seq_total = offset + seq_len;
        let scale = 1.0 / (dk as f64).sqrt();
        let q_gpu = make((1, n_head, seq_len, dk), 0.5)?.to_device(&dev)?;
        let k_src = make((1, n_kv, seq_total, dk), 1.9)?.to_device(&dev)?;
        let v_src = make((1, n_kv, seq_total, dv), 3.1)?.to_device(&dev)?;
        let mut src_q8 = SeqKvCache::new_typed(&k_src, &v_src, KvCacheType::Q8)?;
        src_q8.append(&k_src, &v_src)?;
        let n_kv_elems = n_kv * seq_total * dk;
        let mut k_pad = vec![0u8; 1 + n_kv_elems];
        k_pad[1..].copy_from_slice(&src_q8.k().narrow(2, 0, seq_total)?.to_device(&cpu)?.flatten_all()?.to_vec1::<u8>()?);
        let mut v_pad = vec![0u8; 1 + n_kv_elems];
        v_pad[1..].copy_from_slice(&src_q8.v().narrow(2, 0, seq_total)?.to_device(&cpu)?.flatten_all()?.to_vec1::<u8>()?);
        let k_unaligned = Tensor::from_vec(k_pad, 1 + n_kv_elems, &dev)?
            .narrow(0, 1, n_kv_elems)?
            .reshape((1, n_kv, seq_total, dk))?;
        let v_unaligned = Tensor::from_vec(v_pad, 1 + n_kv_elems, &dev)?
            .narrow(0, 1, n_kv_elems)?
            .reshape((1, n_kv, seq_total, dv))?;
        let ks_tight = src_q8.k_scale().unwrap().narrow(2, 0, seq_total)?.contiguous()?;
        let vs_tight = src_q8.v_scale().unwrap().narrow(2, 0, seq_total)?.contiguous()?;
        let got_unaligned = cached_attention_cuda_flash_prefill(
            &q_gpu,
            &k_unaligned,
            &v_unaligned,
            Some((&ks_tight, &vs_tight)),
            n_head,
            n_kv,
            seq_len,
            offset,
            dk,
            dv,
            scale as f32,
        )?
        .to_device(&cpu)?;
        let mask_gpu = crate::moe::causal_mask(seq_len, offset, &dev)?;
        let want_unaligned = cached_attention_gemm(
            &src_q8, &q_gpu, 1, n_head, n_kv, seq_len, dk, dv, Some(&mask_gpu), scale,
        )?
        .to_device(&cpu)?;
        let diff_unaligned = max_abs_diff(&got_unaligned, &want_unaligned)?;
        assert!(diff_unaligned < 1e-4, "q8 unaligned offset diff={diff_unaligned}");

        // Non-causal masks must fall back to `cached_attention_gemm` (via `kv_dequant_q8_f32`).
        let k_pre = k_src.narrow(2, 0, offset)?;
        let v_pre = v_src.narrow(2, 0, offset)?;
        let k_new = k_src.narrow(2, offset, seq_len)?;
        let v_new = v_src.narrow(2, offset, seq_len)?;
        let zero = Tensor::zeros((1, 1, seq_len, seq_total), DType::F32, &dev)?;
        let mut sw = vec![0f32; seq_len * seq_total];
        for i in 0..seq_len {
            let qi = i + offset;
            for j in 0..seq_total {
                if j > qi || qi - j >= 4 {
                    sw[i * seq_total + j] = f32::NEG_INFINITY;
                }
            }
        }
        let sliding = Tensor::from_vec(sw, (1, 1, seq_len, seq_total), &dev)?;
        for m in [None, Some(&zero), Some(&sliding)] {
            let mut c = SeqKvCache::new_typed(&k_pre, &v_pre, KvCacheType::Q8)?;
            c.append(&k_pre, &v_pre)?;
            let mut kv_test: KvCache = Some(c);
            let got = cached_attention_typed(
                &mut kv_test,
                KvCacheType::Q8,
                &q_gpu,
                k_new.clone(),
                v_new.clone(),
                m,
                scale,
            )?
            .to_device(&cpu)?;
            let want = cached_attention_gemm(
                &src_q8, &q_gpu, 1, n_head, n_kv, seq_len, dk, dv, m, scale,
            )?
            .to_device(&cpu)?;
            let diff = max_abs_diff(&got, &want)?;
            assert_eq!(diff, 0.0, "q8 non-causal mask must match cached_attention_gemm bit-for-bit");
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore]
    fn flash_attn_cuda_prefill_microbench() -> Result<()> {
        use candle_core::backend::BackendDevice;
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let cases: &[(usize, usize, usize, usize, usize, usize)] = &[
            (16, 4, 128, 128, 128, 0),
            (16, 4, 128, 128, 256, 0),
            (16, 4, 128, 128, 256, 256),
            (32, 8, 128, 128, 256, 256),
            (32, 8, 128, 128, 512, 0),
        ];
        let iters = 20;
        let warmups = 5;
        let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
            let n = shape.0 * shape.1 * shape.2 * shape.3;
            let v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.073 + seed).sin() * 0.4).collect();
            Tensor::from_vec(v, shape, &cpu)?.to_device(&dev)
        };
        eprintln!("dtype shape(nh,nkv,dk,dv) seq off | gemm_us | flash_us | speedup | max_diff");
        for &kv_ty in &[KvCacheType::F32, KvCacheType::F16] {
            let kv_dt = match kv_ty {
                KvCacheType::F32 => DType::F32,
                KvCacheType::F16 => DType::F16,
                KvCacheType::Q8 => unreachable!(),
            };
            let label = match kv_ty {
                KvCacheType::F32 => "f32",
                KvCacheType::F16 => "f16",
                KvCacheType::Q8 => unreachable!(),
            };
            for &(n_head, n_kv, dk, dv, seq_len, offset) in cases {
                let seq_total = offset + seq_len;
                let scale = 1.0 / (dk as f64).sqrt();
                let q = make((1, n_head, seq_len, dk), 0.3)?;
                let k = make((1, n_kv, seq_total, dk), 1.1)?.to_dtype(kv_dt)?;
                let v = make((1, n_kv, seq_total, dv), 2.3)?.to_dtype(kv_dt)?;
                let mask = crate::moe::causal_mask(seq_len, offset, &dev)?;
                let cache = SeqKvCache {
                    k,
                    v,
                    k_scale: None,
                    v_scale: None,
                    ty: kv_ty,
                    len: seq_total,
                    grow_base: 0,
                    split_scratch: None,
                    #[cfg(feature = "vulkan")]
                    vulkan_split_scratch: None,
                };
                let ref_cache = if kv_ty == KvCacheType::F16 {
                    SeqKvCache {
                        k: cache.k.to_dtype(DType::F32)?,
                        v: cache.v.to_dtype(DType::F32)?,
                        k_scale: None,
                        v_scale: None,
                        ty: KvCacheType::F32,
                        len: seq_total,
                        grow_base: 0,
                        split_scratch: None,
                        #[cfg(feature = "vulkan")]
                        vulkan_split_scratch: None,
                    }
                } else {
                    SeqKvCache {
                        k: cache.k.clone(),
                        v: cache.v.clone(),
                        k_scale: None,
                        v_scale: None,
                        ty: KvCacheType::F32,
                        len: seq_total,
                        grow_base: 0,
                        split_scratch: None,
                        #[cfg(feature = "vulkan")]
                        vulkan_split_scratch: None,
                    }
                };
                let out_ref = cached_attention_gemm(
                    &ref_cache, &q, 1, n_head, n_kv, seq_len, dk, dv, Some(&mask), scale,
                )?;
                let out_flash = cached_attention_cuda_flash_prefill(
                    &q, &cache.k, &cache.v, None, n_head, n_kv, seq_len, offset, dk, dv, scale as f32,
                )?;
                let diff = max_abs_diff(&out_ref.to_device(&cpu)?, &out_flash.to_device(&cpu)?)?;

                let cu_dev = dev.as_cuda_device()?;
                for _ in 0..warmups {
                    let _ = cached_attention_gemm(
                        &cache, &q, 1, n_head, n_kv, seq_len, dk, dv, Some(&mask), scale,
                    )?;
                }
                cu_dev.synchronize()?;
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = cached_attention_gemm(
                        &cache, &q, 1, n_head, n_kv, seq_len, dk, dv, Some(&mask), scale,
                    )?;
                }
                cu_dev.synchronize()?;
                let gemm_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

                for _ in 0..warmups {
                    let _ = cached_attention_cuda_flash_prefill(
                        &q, &cache.k, &cache.v, None, n_head, n_kv, seq_len, offset, dk, dv, scale as f32,
                    )?;
                }
                cu_dev.synchronize()?;
                let t1 = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = cached_attention_cuda_flash_prefill(
                        &q, &cache.k, &cache.v, None, n_head, n_kv, seq_len, offset, dk, dv, scale as f32,
                    )?;
                }
                cu_dev.synchronize()?;
                let flash_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
                eprintln!(
                    "{label:5} ({n_head:2},{n_kv:2},{dk:3},{dv:3}) {seq_len:3} {offset:3} | {gemm_us:7.1} | {flash_us:8.1} | {:6.2}x | {diff:.2e}",
                    gemm_us / flash_us
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn flash_attn_tc_cuda_prefill_matches_reference() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !cuda_device_supports_flash_attn_tc(dev.as_cuda_device()?) {
            return Ok(());
        }
        let cpu = Device::Cpu;
        let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
            let n = shape.0 * shape.1 * shape.2 * shape.3;
            let v: Vec<f32> = (0..n)
                .map(|i| ((i as f32) * 0.113 + seed).sin() * 0.5)
                .collect();
            Tensor::from_vec(v, shape, &cpu)
        };

        let shapes: &[(usize, usize, usize)] = &[
            (4, 4, 64),   // MHA d=64
            (8, 2, 64),   // GQA 4x d=64
            (16, 4, 128), // GQA 4x d=128
            (32, 4, 128), // GQA 8x d=128
            (8, 2, 256),  // GQA 4x d=256
            (4, 4, 256),  // MHA d=256
        ];
        let seq_lens = [FLASH_ATTN_TC_MIN_SEQ, FLASH_ATTN_TC_MIN_SEQ + 1, 193, 512];
        let offsets = [0usize, 33, 256];

        for &kv_ty in &[KvCacheType::F32, KvCacheType::F16, KvCacheType::Q8] {
            for &(n_head, n_kv, d) in shapes {
                let scale = 1.0 / (d as f64).sqrt();
                let max_total = offsets.iter().max().unwrap() + seq_lens.iter().max().unwrap();
                let k_cpu = make((1, n_kv, max_total, d), 1.3)?;
                let v_cpu = make((1, n_kv, max_total, d), 2.7)?;
                let k_gpu_f32 = k_cpu.to_device(&dev)?;
                let v_gpu_f32 = v_cpu.to_device(&dev)?;
                let mut full_cache = SeqKvCache::new_typed(&k_gpu_f32, &v_gpu_f32, kv_ty)?;
                full_cache.append(&k_gpu_f32, &v_gpu_f32)?;
                let (k_ref_gpu, v_ref_gpu) = full_cache.f32_rows()?;

                let mut mask_builder = crate::moe::CausalMask::new(&dev);
                for &offset in &offsets {
                    for &seq_len in &seq_lens {
                        let seq_total = offset + seq_len;
                        let q_cpu = make((1, n_head, seq_len, d), 0.7 + offset as f32 * 0.01)?;
                        let q_gpu = q_cpu.to_device(&dev)?;
                        let mask_gpu = mask_builder.mask(seq_len, offset)?;

                        // 1) Direct TC kernel launch against oversized buffer (cap > seq_total).
                        let full_scales = match (full_cache.k_scale(), full_cache.v_scale()) {
                            (Some(ks), Some(vs)) => Some((ks, vs)),
                            _ => None,
                        };
                        let got_direct = cached_attention_cuda_flash_tc_prefill(
                            &q_gpu,
                            full_cache.k(),
                            full_cache.v(),
                            full_scales,
                            n_head,
                            n_kv,
                            seq_len,
                            offset,
                            d,
                            d,
                            scale as f32,
                        )?
                        .to_device(&cpu)?;
                        assert_eq!(got_direct.dims(), &[1, seq_len, n_head * d]);

                        // 2) Full `cached_attention_typed` dispatch (hits TC path for seq_len >= FLASH_ATTN_TC_MIN_SEQ).
                        let mut kv_gpu: KvCache = None;
                        if offset > 0 {
                            let k_pre = k_cpu.narrow(2, 0, offset)?.to_device(&dev)?;
                            let v_pre = v_cpu.narrow(2, 0, offset)?.to_device(&dev)?;
                            let mut c = SeqKvCache::new_typed(&k_pre, &v_pre, kv_ty)?;
                            c.append(&k_pre, &v_pre)?;
                            kv_gpu = Some(c);
                        }
                        let k_new = k_cpu.narrow(2, offset, seq_len)?.to_device(&dev)?;
                        let v_new = v_cpu.narrow(2, offset, seq_len)?.to_device(&dev)?;
                        let got_dispatch = cached_attention_typed(
                            &mut kv_gpu,
                            kv_ty,
                            &q_gpu,
                            k_new,
                            v_new,
                            Some(&mask_gpu),
                            scale,
                        )?
                        .to_device(&cpu)?;
                        assert_eq!(got_dispatch.dims(), &[1, seq_len, n_head * d]);

                        // Reference: F32 `cached_attention_gemm` over dequantized K/V.
                        let ref_cache = SeqKvCache {
                            k: k_ref_gpu.clone(),
                            v: v_ref_gpu.clone(),
                            k_scale: None,
                            v_scale: None,
                            ty: KvCacheType::F32,
                            len: seq_total,
                            grow_base: 0,
                            split_scratch: None,
                            #[cfg(feature = "vulkan")]
                            vulkan_split_scratch: None,
                        };
                        let want = cached_attention_gemm(
                            &ref_cache,
                            &q_gpu,
                            1,
                            n_head,
                            n_kv,
                            seq_len,
                            d,
                            d,
                            Some(&mask_gpu),
                            scale,
                        )?
                        .to_device(&cpu)?;
                        let diff_direct = max_abs_diff(&got_direct, &want)?;
                        let diff_dispatch = max_abs_diff(&got_dispatch, &want)?;
                        assert!(
                            diff_direct < 2e-3,
                            "tc direct kv={kv_ty:?} shape=({n_head},{n_kv},{d}) seq={seq_len} off={offset}: {diff_direct}"
                        );
                        assert!(
                            diff_dispatch < 2e-3,
                            "tc dispatch kv={kv_ty:?} shape=({n_head},{n_kv},{d}) seq={seq_len} off={offset}: {diff_dispatch}"
                        );
                        // Direct TC and dispatched TC must match bit-for-bit.
                        assert_eq!(
                            max_abs_diff(&got_direct, &got_dispatch)?,
                            0.0,
                            "tc dispatch must match direct TC launch for kv={kv_ty:?} d={d} seq={seq_len} off={offset}"
                        );
                    }
                }
            }
        }

        // Unaligned F32, F16, and Q8 start offsets exercise scalar load fallback in `load_kv_chunk8` / `load_q8_chunk8`.
        for kv_dt in [DType::F32, DType::F16] {
            let (n_head, n_kv, d, seq_len, offset) = (8usize, 2usize, 64usize, 131usize, 19usize);
            let seq_total = offset + seq_len;
            let scale = 1.0 / (d as f64).sqrt();
            let q_gpu = make((1, n_head, seq_len, d), 0.5)?.to_device(&dev)?;
            let n_kv_elems = n_kv * seq_total * d;
            let k_vals: Vec<f32> = (0..n_kv_elems + 1)
                .map(|i| ((i as f32) * 0.071 + 1.1).sin() * 0.5)
                .collect();
            let v_vals: Vec<f32> = (0..n_kv_elems + 1)
                .map(|i| ((i as f32) * 0.083 + 2.2).sin() * 0.5)
                .collect();
            let k_flat = Tensor::from_vec(k_vals, n_kv_elems + 1, &cpu)?
                .to_dtype(kv_dt)?
                .to_device(&dev)?;
            let v_flat = Tensor::from_vec(v_vals, n_kv_elems + 1, &cpu)?
                .to_dtype(kv_dt)?
                .to_device(&dev)?;
            let k_unaligned = k_flat.narrow(0, 1, n_kv_elems)?.reshape((1, n_kv, seq_total, d))?;
            let v_unaligned = v_flat.narrow(0, 1, n_kv_elems)?.reshape((1, n_kv, seq_total, d))?;
            let got = cached_attention_cuda_flash_tc_prefill(
                &q_gpu, &k_unaligned, &v_unaligned, None, n_head, n_kv, seq_len, offset, d, d, scale as f32,
            )?
            .to_device(&cpu)?;
            let mask_gpu = crate::moe::causal_mask(seq_len, offset, &dev)?;
            let ref_cache = SeqKvCache {
                k: k_unaligned.to_dtype(DType::F32)?,
                v: v_unaligned.to_dtype(DType::F32)?,
                k_scale: None,
                v_scale: None,
                ty: KvCacheType::F32,
                len: seq_total,
                grow_base: 0,
                split_scratch: None,
                #[cfg(feature = "vulkan")]
                vulkan_split_scratch: None,
            };
            let want = cached_attention_gemm(
                &ref_cache, &q_gpu, 1, n_head, n_kv, seq_len, d, d, Some(&mask_gpu), scale,
            )?
            .to_device(&cpu)?;
            let diff = max_abs_diff(&got, &want)?;
            assert!(diff < 2e-3, "tc unaligned kv={kv_dt:?} diff={diff}");
        }
        // Unaligned Q8 offset (addr % 8 == 1) for both d=64 and d=256.
        for &d in &[64usize, 256usize] {
            let (n_head, n_kv, seq_len, offset) = (8usize, 2usize, 67usize, 19usize);
            let seq_total = offset + seq_len;
            let scale = 1.0 / (d as f64).sqrt();
            let q_gpu = make((1, n_head, seq_len, d), 0.5)?.to_device(&dev)?;
            let k_src = make((1, n_kv, seq_total, d), 1.9)?.to_device(&dev)?;
            let v_src = make((1, n_kv, seq_total, d), 3.1)?.to_device(&dev)?;
            let mut src_q8 = SeqKvCache::new_typed(&k_src, &v_src, KvCacheType::Q8)?;
            src_q8.append(&k_src, &v_src)?;
            let n_kv_elems = n_kv * seq_total * d;
            let mut k_pad = vec![0u8; 1 + n_kv_elems];
            k_pad[1..].copy_from_slice(&src_q8.k().narrow(2, 0, seq_total)?.to_device(&cpu)?.flatten_all()?.to_vec1::<u8>()?);
            let mut v_pad = vec![0u8; 1 + n_kv_elems];
            v_pad[1..].copy_from_slice(&src_q8.v().narrow(2, 0, seq_total)?.to_device(&cpu)?.flatten_all()?.to_vec1::<u8>()?);
            let k_unaligned = Tensor::from_vec(k_pad, 1 + n_kv_elems, &dev)?
                .narrow(0, 1, n_kv_elems)?
                .reshape((1, n_kv, seq_total, d))?;
            let v_unaligned = Tensor::from_vec(v_pad, 1 + n_kv_elems, &dev)?
                .narrow(0, 1, n_kv_elems)?
                .reshape((1, n_kv, seq_total, d))?;
            let ks_tight = src_q8.k_scale().unwrap().narrow(2, 0, seq_total)?.contiguous()?;
            let vs_tight = src_q8.v_scale().unwrap().narrow(2, 0, seq_total)?.contiguous()?;
            let got = cached_attention_cuda_flash_tc_prefill(
                &q_gpu,
                &k_unaligned,
                &v_unaligned,
                Some((&ks_tight, &vs_tight)),
                n_head,
                n_kv,
                seq_len,
                offset,
                d,
                d,
                scale as f32,
            )?
            .to_device(&cpu)?;
            let mask_gpu = crate::moe::causal_mask(seq_len, offset, &dev)?;
            let want = cached_attention_gemm(
                &src_q8, &q_gpu, 1, n_head, n_kv, seq_len, d, d, Some(&mask_gpu), scale,
            )?
            .to_device(&cpu)?;
            let diff = max_abs_diff(&got, &want)?;
            assert!(diff < 2e-3, "tc unaligned q8 d={d} diff={diff}");
        }

        // Dispatch fallback cases (seq_len < FLASH_ATTN_TC_MIN_SEQ, unsupported asymmetric dk != dv,
        // non-64/128/256 head dim) must route to scalar `flash_attn.cu` bitwise.
        let below_min = FLASH_ATTN_TC_MIN_SEQ - 1;
        let fallback_cases: &[(usize, usize, usize, usize, usize, usize)] = &[
            (8, 2, 64, 64, below_min, 17),
            (16, 4, 128, 128, below_min, 0),
            (8, 2, 256, 256, below_min, 9),
            (16, 4, 192, 128, below_min, 33),
            (16, 4, 128, 192, 129, 33),
            (8, 2, 96, 96, 129, 11),
        ];
        for &(n_head, n_kv, dk, dv, seq_len, offset) in fallback_cases {
            let seq_total = offset + seq_len;
            let scale = 1.0 / (dk as f64).sqrt();
            let q_gpu = make((1, n_head, seq_len, dk), 0.9)?.to_device(&dev)?;
            let k_gpu = make((1, n_kv, seq_total, dk), 1.7)?.to_device(&dev)?;
            let v_gpu = make((1, n_kv, seq_total, dv), 2.5)?.to_device(&dev)?;
            let got = cached_attention_cuda_flash_prefill(
                &q_gpu, &k_gpu, &v_gpu, None, n_head, n_kv, seq_len, offset, dk, dv, scale as f32,
            )?
            .to_device(&cpu)?;
            let want_scalar = cached_attention_cuda_flash_scalar_prefill(
                &q_gpu, &k_gpu, &v_gpu, None, n_head, n_kv, seq_len, offset, dk, dv, scale as f32,
            )?
            .to_device(&cpu)?;
            assert_eq!(
                max_abs_diff(&got, &want_scalar)?,
                0.0,
                "fallback case ({n_head},{n_kv},{dk},{dv}) seq={seq_len} off={offset} must hit scalar kernel bitwise"
            );
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn flash_attn_tc_mla_dk192_dv128_cuda_parity() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cu_dev = dev.as_cuda_device()?;
        if !cuda_device_supports_flash_attn_tc(cu_dev) {
            return Ok(());
        }
        let cpu = Device::Cpu;
        let make = |shape: (usize, usize, usize, usize), phase: f32| -> Result<Tensor> {
            let n = shape.0 * shape.1 * shape.2 * shape.3;
            let data: Vec<f32> = (0..n)
                .map(|i| ((i as f32) * 0.037 + phase).sin() * 0.6)
                .collect();
            Tensor::from_vec(data, shape, &cpu)
        };
        let (dk, dv) = (192usize, 128usize);
        let scale = 1.0 / (dk as f64).sqrt();
        let shapes: &[(usize, usize)] = &[(8, 8), (16, 4)];
        let kv_types = [KvCacheType::F32, KvCacheType::F16, KvCacheType::Q8];
        let seq_lens = [32usize, 128usize, 257usize];
        let offsets = [0usize, 64usize];

        for &(n_head, n_kv) in shapes {
            for &kv_ty in &kv_types {
                for &offset in &offsets {
                    for &seq_len in &seq_lens {
                        assert!(should_use_cuda_flash_attn_tc(cu_dev, seq_len, dk, dv));
                        let seq_total = offset + seq_len;
                        let q_gpu = make((1, n_head, seq_len, dk), 0.7 + offset as f32 * 0.01)?
                            .to_device(&dev)?;
                        let k_cpu = make((1, n_kv, seq_total, dk), 1.3 + n_head as f32 * 0.1)?;
                        let v_cpu = make((1, n_kv, seq_total, dv), 2.1 + n_kv as f32 * 0.1)?;
                        let k_gpu = k_cpu.to_device(&dev)?;
                        let v_gpu = v_cpu.to_device(&dev)?;
                        let mut full_cache = SeqKvCache::new_typed(&k_gpu, &v_gpu, kv_ty)?;
                        full_cache.append(&k_gpu, &v_gpu)?;
                        let full_scales = match (full_cache.k_scale(), full_cache.v_scale()) {
                            (Some(ks), Some(vs)) => Some((ks, vs)),
                            _ => None,
                        };
                        let got_tc = cached_attention_cuda_flash_tc_prefill(
                            &q_gpu,
                            full_cache.k(),
                            full_cache.v(),
                            full_scales,
                            n_head,
                            n_kv,
                            seq_len,
                            offset,
                            dk,
                            dv,
                            scale as f32,
                        )?
                        .to_device(&cpu)?;
                        assert_eq!(got_tc.dims(), &[1, seq_len, n_head * dv]);
                        let got_dispatch = cached_attention_cuda_flash_prefill(
                            &q_gpu,
                            full_cache.k(),
                            full_cache.v(),
                            full_scales,
                            n_head,
                            n_kv,
                            seq_len,
                            offset,
                            dk,
                            dv,
                            scale as f32,
                        )?
                        .to_device(&cpu)?;
                        assert_eq!(max_abs_diff(&got_tc, &got_dispatch)?, 0.0);
                        let want_scalar = cached_attention_cuda_flash_scalar_prefill(
                            &q_gpu,
                            full_cache.k(),
                            full_cache.v(),
                            full_scales,
                            n_head,
                            n_kv,
                            seq_len,
                            offset,
                            dk,
                            dv,
                            scale as f32,
                        )?
                        .to_device(&cpu)?;
                        let diff = max_abs_diff(&got_tc, &want_scalar)?;
                        assert!(
                            diff < 2e-3,
                            "mla tc kv={kv_ty:?} shape=({n_head},{n_kv}) seq={seq_len} off={offset}: {diff}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore]
    fn flash_attn_tc_mla_dk192_dv128_microbench() -> Result<()> {
        use candle_core::backend::BackendDevice;
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cu_dev = dev.as_cuda_device()?;
        let cpu = Device::Cpu;
        let (n_head, n_kv, dk, dv) = (32usize, 32usize, 192usize, 128usize);
        let scale = 1.0 / (dk as f64).sqrt();
        let make = |shape: (usize, usize, usize, usize), phase: f32| -> Result<Tensor> {
            let n = shape.0 * shape.1 * shape.2 * shape.3;
            let data: Vec<f32> = (0..n)
                .map(|i| ((i as f32) * 0.023 + phase).sin() * 0.5)
                .collect();
            Tensor::from_vec(data, shape, &cpu)?.to_device(&dev)
        };
        eprintln!("MLA (32,32,dk=192,dv=128) | kv   | seq  | scalar_us | tc_us     | speedup | max_diff");
        for &kv_ty in &[KvCacheType::F16, KvCacheType::F32, KvCacheType::Q8] {
            for &seq_len in &[512usize, 2048usize] {
                let offset = 0usize;
                let seq_total = offset + seq_len;
                let q = make((1, n_head, seq_len, dk), 0.3)?;
                let k = make((1, n_kv, seq_total, dk), 1.1)?;
                let v = make((1, n_kv, seq_total, dv), 2.3)?;
                let mut cache = SeqKvCache::new_typed(&k, &v, kv_ty)?;
                cache.append(&k, &v)?;
                let kv_scales = match (cache.k_scale(), cache.v_scale()) {
                    (Some(ks), Some(vs)) => Some((ks, vs)),
                    _ => None,
                };
                let out_s = cached_attention_cuda_flash_scalar_prefill(
                    &q, cache.k(), cache.v(), kv_scales, n_head, n_kv, seq_len, offset, dk, dv, scale as f32,
                )?;
                let out_t = cached_attention_cuda_flash_tc_prefill(
                    &q, cache.k(), cache.v(), kv_scales, n_head, n_kv, seq_len, offset, dk, dv, scale as f32,
                )?;
                let diff = max_abs_diff(&out_s.to_device(&cpu)?, &out_t.to_device(&cpu)?)?;
                let warmups = 5;
                let iters = if seq_len >= 2048 { 20 } else { 50 };
                for _ in 0..warmups {
                    let _ = cached_attention_cuda_flash_scalar_prefill(
                        &q, cache.k(), cache.v(), kv_scales, n_head, n_kv, seq_len, offset, dk, dv, scale as f32,
                    )?;
                }
                cu_dev.synchronize()?;
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = cached_attention_cuda_flash_scalar_prefill(
                        &q, cache.k(), cache.v(), kv_scales, n_head, n_kv, seq_len, offset, dk, dv, scale as f32,
                    )?;
                }
                cu_dev.synchronize()?;
                let scalar_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                for _ in 0..warmups {
                    let _ = cached_attention_cuda_flash_tc_prefill(
                        &q, cache.k(), cache.v(), kv_scales, n_head, n_kv, seq_len, offset, dk, dv, scale as f32,
                    )?;
                }
                cu_dev.synchronize()?;
                let t1 = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = cached_attention_cuda_flash_tc_prefill(
                        &q, cache.k(), cache.v(), kv_scales, n_head, n_kv, seq_len, offset, dk, dv, scale as f32,
                    )?;
                }
                cu_dev.synchronize()?;
                let tc_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
                eprintln!(
                    "                           | {kv_ty:?}  | {seq_len:4} | {scalar_us:9.1} | {tc_us:9.1} | {:6.2}x | {diff:.2e}",
                    scalar_us / tc_us
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore]
    fn flash_attn_tc_cuda_prefill_microbench() -> Result<()> {
        use candle_core::backend::BackendDevice;
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let cases: &[(usize, usize, usize, usize, usize)] = &[
            (16, 4, 64, 16, 0),
            (16, 4, 64, 32, 0),
            (16, 4, 64, 48, 0),
            (16, 4, 64, 64, 0),
            (16, 4, 64, 128, 0),
            (16, 4, 64, 512, 0),
            (16, 4, 128, 16, 0),
            (16, 4, 128, 32, 0),
            (16, 4, 128, 48, 0),
            (16, 4, 128, 64, 0),
            (16, 4, 128, 128, 0),
            (16, 4, 128, 256, 0),
            (16, 4, 128, 512, 0),
            (32, 8, 128, 32, 256),
            (32, 8, 128, 64, 256),
            (32, 8, 128, 512, 0),
            (32, 8, 128, 1536, 0),
            (16, 4, 256, 32, 0),
            (16, 4, 256, 64, 0),
            (16, 4, 256, 256, 0),
            (16, 4, 256, 512, 0),
        ];
        let warmups = 3;
        let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
            let n = shape.0 * shape.1 * shape.2 * shape.3;
            let v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.073 + seed).sin() * 0.4).collect();
            Tensor::from_vec(v, shape, &cpu)?.to_device(&dev)
        };
        eprintln!(
            "dtype shape(nh,nkv,d)   seq  off |   gemm_us | scalar_us |     tc_us | tc/gemm | tc/scal | max_diff"
        );
        for &kv_ty in &[KvCacheType::F32, KvCacheType::F16, KvCacheType::Q8] {
            let label = match kv_ty {
                KvCacheType::F32 => "f32",
                KvCacheType::F16 => "f16",
                KvCacheType::Q8 => "q8",
            };
            for &(n_head, n_kv, d, seq_len, offset) in cases {
                let iters = if seq_len >= 4096 { 5 } else if seq_len >= 1536 { 10 } else { 20 };
                let seq_total = offset + seq_len;
                let scale = 1.0 / (d as f64).sqrt();
                let q = make((1, n_head, seq_len, d), 0.3)?;
                let k_f32 = make((1, n_kv, seq_total, d), 1.1)?;
                let v_f32 = make((1, n_kv, seq_total, d), 2.3)?;
                let mask = crate::moe::causal_mask(seq_len, offset, &dev)?;
                let mut cache = SeqKvCache::new_typed(&k_f32, &v_f32, kv_ty)?;
                cache.append(&k_f32, &v_f32)?;
                let (k_ref, v_ref) = cache.f32_rows()?;
                let ref_cache = SeqKvCache {
                    k: k_ref,
                    v: v_ref,
                    k_scale: None,
                    v_scale: None,
                    ty: KvCacheType::F32,
                    len: seq_total,
                    grow_base: 0,
                    split_scratch: None,
                    #[cfg(feature = "vulkan")]
                    vulkan_split_scratch: None,
                };
                let kv_scales = match (cache.k_scale(), cache.v_scale()) {
                    (Some(ks), Some(vs)) => Some((ks, vs)),
                    _ => None,
                };
                let out_ref = cached_attention_gemm(
                    &ref_cache, &q, 1, n_head, n_kv, seq_len, d, d, Some(&mask), scale,
                )?;
                let out_tc = cached_attention_cuda_flash_tc_prefill(
                    &q, cache.k(), cache.v(), kv_scales, n_head, n_kv, seq_len, offset, d, d, scale as f32,
                )?;
                let diff = max_abs_diff(&out_ref.to_device(&cpu)?, &out_tc.to_device(&cpu)?)?;

                let cu_dev = dev.as_cuda_device()?;

                for _ in 0..warmups {
                    let _ = cached_attention_gemm(
                        &cache, &q, 1, n_head, n_kv, seq_len, d, d, Some(&mask), scale,
                    )?;
                }
                cu_dev.synchronize()?;
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = cached_attention_gemm(
                        &cache, &q, 1, n_head, n_kv, seq_len, d, d, Some(&mask), scale,
                    )?;
                }
                cu_dev.synchronize()?;
                let gemm_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

                for _ in 0..warmups {
                    let _ = cached_attention_cuda_flash_scalar_prefill(
                        &q, cache.k(), cache.v(), kv_scales, n_head, n_kv, seq_len, offset, d, d, scale as f32,
                    )?;
                }
                cu_dev.synchronize()?;
                let t1 = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = cached_attention_cuda_flash_scalar_prefill(
                        &q, cache.k(), cache.v(), kv_scales, n_head, n_kv, seq_len, offset, d, d, scale as f32,
                    )?;
                }
                cu_dev.synchronize()?;
                let scalar_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

                for _ in 0..warmups {
                    let _ = cached_attention_cuda_flash_tc_prefill(
                        &q, cache.k(), cache.v(), kv_scales, n_head, n_kv, seq_len, offset, d, d, scale as f32,
                    )?;
                }
                cu_dev.synchronize()?;
                let t2 = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = cached_attention_cuda_flash_tc_prefill(
                        &q, cache.k(), cache.v(), kv_scales, n_head, n_kv, seq_len, offset, d, d, scale as f32,
                    )?;
                }
                cu_dev.synchronize()?;
                let tc_us = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;

                eprintln!(
                    "{label:5} ({n_head:2},{n_kv:2},{d:3}) {seq_len:4} {offset:4} | {gemm_us:9.1} | {scalar_us:9.1} | {tc_us:9.1} | {:6.2}x | {:6.2}x | {diff:.2e}",
                    gemm_us / tc_us,
                    scalar_us / tc_us
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore]
    fn gqa_cuda_decode_grouped_microbench() -> Result<()> {
        use candle_core::backend::BackendDevice;
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cu_dev = dev.as_cuda_device()?;
        let cpu = Device::Cpu;
        let cases: &[(usize, usize, usize, usize, usize)] = &[
            (1, 32, 8, 128, 128),
            (1, 32, 8, 128, 256),
            (1, 32, 8, 128, 512),
            (1, 32, 8, 128, 1024),
            (1, 32, 8, 128, 2048),
            (1, 32, 8, 128, 4096),
            (4, 32, 8, 128, 256),
            (4, 32, 8, 128, 1024),
            (4, 32, 8, 128, 2048),
            (8, 32, 8, 128, 1024),
            (8, 32, 8, 128, 2048),
            (4, 32, 4, 128, 1024),
            (8, 32, 4, 128, 1024),
        ];
        let warmups = 10;
        let iters = 50;
        let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
            let n = shape.0 * shape.1 * shape.2 * shape.3;
            let v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.073 + seed).sin() * 0.4).collect();
            Tensor::from_vec(v, shape, &cpu)?.to_device(&dev)
        };
        eprintln!("dtype  b (nh,nkv,d)   seq | ungrp_us |  grp_us | speedup | tile splits");
        for &kv_ty in &[KvCacheType::F16, KvCacheType::F32] {
            let label = if kv_ty == KvCacheType::F16 { "f16" } else { "f32" };
            for &(b, n_head, n_kv, d, seq_total) in cases {
                let scale = 1.0 / (d as f64).sqrt();
                let q = make((b, n_head, 1, d), 0.3)?;
                let k = make((b, n_kv, seq_total, d), 1.1)?;
                let v = make((b, n_kv, seq_total, d), 2.3)?;
                let mut cache = SeqKvCache::new_typed(&k, &v, kv_ty)?;
                cache.append(&k, &v)?;

                // Baseline ungrouped (`g_tile = 1`) with previous n_splits policy.
                let total_heads = b * n_head;
                let base_splits = if seq_total <= 128 {
                    1
                } else if b == 1 {
                    256usize.div_ceil(n_head).clamp(2, 32).min(seq_total.div_ceil(64)).max(1)
                } else {
                    let target = 256usize.div_ceil(total_heads);
                    if target <= 1 {
                        if seq_total >= 1024 { seq_total.div_ceil(1024).clamp(2, 8) } else { 1 }
                    } else {
                        target.clamp(2, 32).min(seq_total.div_ceil(64)).max(1)
                    }
                };
                let (need_ml, need_v) = split_scratch_lens(b, n_head, base_splits, d);
                let mut ml = cu_dev.alloc_zeros::<f32>(need_ml)?;
                let mut pv = cu_dev.alloc_zeros::<f32>(need_v)?;
                for _ in 0..warmups {
                    let _ = launch_gqa_decode_split(
                        cu_dev, &q, cache.k(), cache.v(), b, n_head, n_kv,
                        GqaPosArg::Host(seq_total), d, d, 1, base_splits, scale as f32,
                        &mut ml, &mut pv,
                    )?;
                }
                cu_dev.synchronize()?;
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = launch_gqa_decode_split(
                        cu_dev, &q, cache.k(), cache.v(), b, n_head, n_kv,
                        GqaPosArg::Host(seq_total), d, d, 1, base_splits, scale as f32,
                        &mut ml, &mut pv,
                    )?;
                }
                cu_dev.synchronize()?;
                let ungrp_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

                let mut scratch = None;
                for _ in 0..warmups {
                    let _ = cached_attention_cuda_decode(
                        &q, cache.k(), cache.v(), None, &mut scratch,
                        b, n_head, n_kv, seq_total, d, d, scale as f32,
                    )?;
                }
                cu_dev.synchronize()?;
                let t1 = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = cached_attention_cuda_decode(
                        &q, cache.k(), cache.v(), None, &mut scratch,
                        b, n_head, n_kv, seq_total, d, d, scale as f32,
                    )?;
                }
                cu_dev.synchronize()?;
                let grp_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

                let tile = select_gqa_decode_tile(b, n_head, n_kv, seq_total);
                let grid_x = gqa_decode_grid_x(n_head, n_kv, tile);
                let total_bx = b * grid_x;
                let grp_splits = if seq_total <= 128 {
                    1
                } else if b == 1 && tile == 1 {
                    256usize.div_ceil(n_head).clamp(2, 32).min(seq_total.div_ceil(64)).max(1)
                } else {
                    let target = 256usize.div_ceil(total_bx);
                    if target <= 1 {
                        if seq_total >= 1024 { seq_total.div_ceil(1024).clamp(2, 8) } else { 1 }
                    } else {
                        target.clamp(2, 32).min(seq_total.div_ceil(64)).max(1)
                    }
                };
                eprintln!(
                    "{label:5} {b:2} ({n_head:2},{n_kv:2},{d:3}) {seq_total:4} | {ungrp_us:8.1} | {grp_us:7.1} | {:6.2}x | g={tile} s={grp_splits}",
                    ungrp_us / grp_us
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    fn vulkan_test_device() -> Option<Device> {
        let ordinal: usize = std::env::var("JOSHUA_TEST_VULKAN_GPU")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        match Device::new_vulkan(ordinal) {
            Ok(dev) => Some(dev),
            Err(e) => {
                eprintln!("skipping vulkan sdpa test: no device {ordinal} ({e})");
                None
            }
        }
    }

    #[cfg(feature = "vulkan")]
    fn det_trig_tensor(
        shape: (usize, usize, usize, usize),
        seed: f32,
        dev: &Device,
    ) -> Result<Tensor> {
        let n = shape.0 * shape.1 * shape.2 * shape.3;
        let vals: Vec<f32> = (0..n)
            .map(|i| ((i as f32) * 0.113 + seed).sin() * 0.5)
            .collect();
        Tensor::from_vec(vals, shape, &Device::Cpu)?.to_device(dev)
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_sdpa_decode_matches_gemm_short_and_split_k() -> Result<()> {
        let Some(dev) = vulkan_test_device() else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let seq_totals = [1usize, 31, 512, 513, 1024, 2048];
        // GQA ratios 1x, 4x, 8x across dk in {64, 96, 128, 256} and dv != dk (192, 128).
        let shapes: &[(usize, usize, usize, usize)] = &[
            (8, 8, 64, 64),   // 1x, dk=64
            (8, 2, 96, 96),   // 4x, dk=96
            (8, 1, 128, 128), // 8x, dk=128
            (4, 1, 256, 256), // 4x, dk=256
            (8, 2, 192, 128), // 4x, dv != dk
        ];
        let max_len = *seq_totals.iter().max().unwrap();
        for &(n_head, n_kv, dk, dv) in shapes {
            let scale = 1.0 / (dk as f64).sqrt();
            let k_all_cpu = det_trig_tensor((1, n_kv, max_len, dk), 1.3, &cpu)?;
            let v_all_cpu = det_trig_tensor((1, n_kv, max_len, dv), 2.7, &cpu)?;
            let q_cpu = det_trig_tensor((1, n_head, 1, dk), 4.1, &cpu)?;
            let q_gpu = q_cpu.to_device(&dev)?;

            let mut kv_gpu: KvCache = None;
            let mut pos = 0usize;
            for &target_len in &seq_totals {
                let need = target_len - pos;
                if need > 1 {
                    let k_bulk = k_all_cpu.narrow(2, pos, need - 1)?.to_device(&dev)?;
                    let v_bulk = v_all_cpu.narrow(2, pos, need - 1)?.to_device(&dev)?;
                    if kv_gpu.is_none() {
                        kv_gpu = Some(SeqKvCache::new(&k_bulk, &v_bulk)?);
                    }
                    kv_gpu.as_mut().unwrap().append(&k_bulk, &v_bulk)?;
                    pos += need - 1;
                }
                let k_one = k_all_cpu.narrow(2, pos, 1)?.to_device(&dev)?;
                let v_one = v_all_cpu.narrow(2, pos, 1)?.to_device(&dev)?;
                let got = cached_attention_with_mask(
                    &mut kv_gpu,
                    KvCacheType::F32,
                    &q_gpu,
                    k_one,
                    v_one,
                    AttentionMask::None,
                    scale,
                )?
                .to_device(&cpu)?;
                pos += 1;

                let expect_sdpa = candle_core::vulkan_backend::sdpa_enabled()
                    && dev.as_vulkan_device()?.limits().subgroup_arithmetic;
                if !expect_sdpa || target_len <= 512 {
                    assert!(
                        kv_gpu.as_ref().unwrap().vulkan_split_scratch.is_none(),
                        "seq_total={target_len} (expect_sdpa={expect_sdpa}) must not allocate split scratch"
                    );
                } else {
                    assert!(
                        kv_gpu.as_ref().unwrap().vulkan_split_scratch.is_some(),
                        "seq_total={target_len} must allocate split scratch"
                    );
                }

                let ref_cache = SeqKvCache {
                    k: k_all_cpu.narrow(2, 0, target_len)?.contiguous()?,
                    v: v_all_cpu.narrow(2, 0, target_len)?.contiguous()?,
                    k_scale: None,
                    v_scale: None,
                    ty: KvCacheType::F32,
                    len: target_len,
                    grow_base: 0,
                    #[cfg(feature = "cuda")]
                    split_scratch: None,
                    #[cfg(feature = "vulkan")]
                    vulkan_split_scratch: None,
                };
                let want = cached_attention_gemm(
                    &ref_cache, &q_cpu, 1, n_head, n_kv, 1, dk, dv, None, scale,
                )?;
                let diff = max_abs_diff(&got, &want)?;
                assert!(
                    diff <= 1e-4,
                    "vulkan decode shape=({n_head},{n_kv},{dk},{dv}) seq_total={target_len}: max_abs_diff={diff}"
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_sdpa_prefill_causal_with_nonzero_past_matches_gemm() -> Result<()> {
        let Some(dev) = vulkan_test_device() else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let seq_lens = [2usize, 7, 33, 64];
        let pasts = [0usize, 19, 128];
        let shapes: &[(usize, usize, usize, usize)] = &[
            (8, 2, 64, 64),
            (4, 4, 96, 96),
            (8, 1, 192, 128),
            (4, 2, 256, 256),
        ];
        for &(n_head, n_kv, dk, dv) in shapes {
            let scale = 1.0 / (dk as f64).sqrt();
            for &past in &pasts {
                for &seq_len in &seq_lens {
                    let seq_total = past + seq_len;
                    let k_all_cpu = det_trig_tensor((1, n_kv, seq_total, dk), 0.7, &cpu)?;
                    let v_all_cpu = det_trig_tensor((1, n_kv, seq_total, dv), 1.9, &cpu)?;
                    let q_cpu = det_trig_tensor((1, n_head, seq_len, dk), 3.1, &cpu)?;

                    let mut kv_gpu: KvCache = None;
                    if past > 0 {
                        let k_past = k_all_cpu.narrow(2, 0, past)?.to_device(&dev)?;
                        let v_past = v_all_cpu.narrow(2, 0, past)?.to_device(&dev)?;
                        let mut c = SeqKvCache::new(&k_past, &v_past)?;
                        c.append(&k_past, &v_past)?;
                        kv_gpu = Some(c);
                    }
                    let q_gpu = q_cpu.to_device(&dev)?;
                    let k_new = k_all_cpu.narrow(2, past, seq_len)?.to_device(&dev)?;
                    let v_new = v_all_cpu.narrow(2, past, seq_len)?.to_device(&dev)?;
                    let got = cached_attention_with_mask(
                        &mut kv_gpu,
                        KvCacheType::F32,
                        &q_gpu,
                        k_new,
                        v_new,
                        AttentionMask::Causal,
                        scale,
                    )?
                    .to_device(&cpu)?;

                    let ref_cache = SeqKvCache {
                        k: k_all_cpu,
                        v: v_all_cpu,
                        k_scale: None,
                        v_scale: None,
                        ty: KvCacheType::F32,
                        len: seq_total,
                        grow_base: 0,
                        #[cfg(feature = "cuda")]
                        split_scratch: None,
                        #[cfg(feature = "vulkan")]
                        vulkan_split_scratch: None,
                    };
                    let mask = crate::moe::causal_mask(seq_len, past, &cpu)?;
                    let want = cached_attention_gemm(
                        &ref_cache,
                        &q_cpu,
                        1,
                        n_head,
                        n_kv,
                        seq_len,
                        dk,
                        dv,
                        Some(&mask),
                        scale,
                    )?;
                    let diff = max_abs_diff(&got, &want)?;
                    assert!(
                        diff <= 1e-4,
                        "vulkan prefill shape=({n_head},{n_kv},{dk},{dv}) past={past} seq_len={seq_len}: max_abs_diff={diff}"
                    );
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_sdpa_fallback_on_explicit_mask_or_wide_head() -> Result<()> {
        let Some(dev) = vulkan_test_device() else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        // Case 1: AttentionMask::Explicit (non-causal: masks out column 0 on all rows).
        let (n_head, n_kv, dk, dv, seq_len, past) = (4usize, 2usize, 64usize, 64usize, 4usize, 4usize);
        let seq_total = past + seq_len;
        let scale = 1.0 / (dk as f64).sqrt();
        let k_all_cpu = det_trig_tensor((1, n_kv, seq_total, dk), 0.3, &cpu)?;
        let v_all_cpu = det_trig_tensor((1, n_kv, seq_total, dv), 1.1, &cpu)?;
        let q_cpu = det_trig_tensor((1, n_head, seq_len, dk), 2.3, &cpu)?;
        let mut mask_vals = vec![0f32; seq_len * seq_total];
        for r in 0..seq_len {
            mask_vals[r * seq_total] = f32::NEG_INFINITY;
        }
        let mask_cpu = Tensor::from_vec(mask_vals, (1, 1, seq_len, seq_total), &cpu)?;
        let mask_gpu = mask_cpu.to_device(&dev)?;

        let k_past = k_all_cpu.narrow(2, 0, past)?.to_device(&dev)?;
        let v_past = v_all_cpu.narrow(2, 0, past)?.to_device(&dev)?;
        let mut c = SeqKvCache::new(&k_past, &v_past)?;
        c.append(&k_past, &v_past)?;
        let mut kv_gpu: KvCache = Some(c);
        VULKAN_SDPA_DISPATCHES.with(|c| c.set(0));
        let got_exp = cached_attention_with_mask(
            &mut kv_gpu,
            KvCacheType::F32,
            &q_cpu.to_device(&dev)?,
            k_all_cpu.narrow(2, past, seq_len)?.to_device(&dev)?,
            v_all_cpu.narrow(2, past, seq_len)?.to_device(&dev)?,
            AttentionMask::Explicit(&mask_gpu),
            scale,
        )?
        .to_device(&cpu)?;
        assert_eq!(
            VULKAN_SDPA_DISPATCHES.with(|c| c.get()),
            0,
            "Explicit mask must fall back to cached_attention_gemm"
        );
        let ref_cache = SeqKvCache {
            k: k_all_cpu,
            v: v_all_cpu,
            k_scale: None,
            v_scale: None,
            ty: KvCacheType::F32,
            len: seq_total,
            grow_base: 0,
            #[cfg(feature = "cuda")]
            split_scratch: None,
            #[cfg(feature = "vulkan")]
            vulkan_split_scratch: None,
        };
        let want_exp = cached_attention_gemm(
            &ref_cache,
            &q_cpu,
            1,
            n_head,
            n_kv,
            seq_len,
            dk,
            dv,
            Some(&mask_cpu),
            scale,
        )?;
        let diff_exp = max_abs_diff(&got_exp, &want_exp)?;
        assert!(diff_exp <= 1e-4, "explicit mask fallback diff={diff_exp}");

        // Case 2: dk = 320 (exceeds 256 limit) for both decode and causal prefill.
        let (n_head, n_kv, dk, dv) = (4usize, 2usize, 320usize, 128usize);
        let scale = 1.0 / (dk as f64).sqrt();
        let k_wide = det_trig_tensor((1, n_kv, 16, dk), 0.5, &cpu)?;
        let v_wide = det_trig_tensor((1, n_kv, 16, dv), 1.5, &cpu)?;
        let q_dec = det_trig_tensor((1, n_head, 1, dk), 2.5, &cpu)?;
        let mut c = SeqKvCache::new(&k_wide.narrow(2, 0, 15)?.to_device(&dev)?, &v_wide.narrow(2, 0, 15)?.to_device(&dev)?)?;
        c.append(&k_wide.narrow(2, 0, 15)?.to_device(&dev)?, &v_wide.narrow(2, 0, 15)?.to_device(&dev)?)?;
        let mut kv_wide: KvCache = Some(c);
        VULKAN_SDPA_DISPATCHES.with(|c| c.set(0));
        let got_wide = cached_attention_with_mask(
            &mut kv_wide,
            KvCacheType::F32,
            &q_dec.to_device(&dev)?,
            k_wide.narrow(2, 15, 1)?.to_device(&dev)?,
            v_wide.narrow(2, 15, 1)?.to_device(&dev)?,
            AttentionMask::None,
            scale,
        )?
        .to_device(&cpu)?;
        assert_eq!(
            VULKAN_SDPA_DISPATCHES.with(|c| c.get()),
            0,
            "dk=320 decode must fall back to cached_attention_gemm"
        );
        let ref_wide = SeqKvCache {
            k: k_wide,
            v: v_wide,
            k_scale: None,
            v_scale: None,
            ty: KvCacheType::F32,
            len: 16,
            grow_base: 0,
            #[cfg(feature = "cuda")]
            split_scratch: None,
            #[cfg(feature = "vulkan")]
            vulkan_split_scratch: None,
        };
        let want_wide = cached_attention_gemm(
            &ref_wide, &q_dec, 1, n_head, n_kv, 1, dk, dv, None, scale,
        )?;
        let diff_wide = max_abs_diff(&got_wide, &want_wide)?;
        assert!(diff_wide <= 1e-4, "wide head decode fallback diff={diff_wide}");

        // Wide head causal prefill fallback.
        let q_pre = det_trig_tensor((1, n_head, 4, dk), 3.5, &cpu)?;
        let k_pre = det_trig_tensor((1, n_kv, 4, dk), 4.5, &cpu)?;
        let v_pre = det_trig_tensor((1, n_kv, 4, dv), 5.5, &cpu)?;
        let mut kv_wide_pre: KvCache = None;
        VULKAN_SDPA_DISPATCHES.with(|c| c.set(0));
        let got_wide_pre = cached_attention_with_mask(
            &mut kv_wide_pre,
            KvCacheType::F32,
            &q_pre.to_device(&dev)?,
            k_pre.to_device(&dev)?,
            v_pre.to_device(&dev)?,
            AttentionMask::Causal,
            scale,
        )?
        .to_device(&cpu)?;
        assert_eq!(
            VULKAN_SDPA_DISPATCHES.with(|c| c.get()),
            0,
            "dk=320 prefill must fall back to cached_attention_gemm"
        );
        let ref_wide_pre = SeqKvCache {
            k: k_pre,
            v: v_pre,
            k_scale: None,
            v_scale: None,
            ty: KvCacheType::F32,
            len: 4,
            grow_base: 0,
            #[cfg(feature = "cuda")]
            split_scratch: None,
            #[cfg(feature = "vulkan")]
            vulkan_split_scratch: None,
        };
        let mask_pre = crate::moe::causal_mask(4, 0, &cpu)?;
        let want_wide_pre = cached_attention_gemm(
            &ref_wide_pre, &q_pre, 1, n_head, n_kv, 4, dk, dv, Some(&mask_pre), scale,
        )?;
        let diff_wide_pre = max_abs_diff(&got_wide_pre, &want_wide_pre)?;
        assert!(diff_wide_pre <= 1e-4, "wide head prefill fallback diff={diff_wide_pre}");
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_f16_kv_cache_append_clamp_nan_grow_fork_and_bytes() -> Result<()> {
        let Some(dev) = vulkan_test_device() else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        // Exercise both even (64) and odd (65) head dims.
        for &d in &[64usize, 65usize] {
            let (b, n_kv) = (1usize, 2usize);
            let mut vals0 = vec![0.25f32; b * n_kv * 2 * d];
            vals0[0] = 1e6;
            vals0[1] = -1e6;
            vals0[2] = f32::INFINITY;
            vals0[3] = f32::NEG_INFINITY;
            vals0[4] = f32::NAN;
            vals0[5] = -0.333;
            let k0_cpu = Tensor::from_vec(vals0.clone(), (b, n_kv, 2, d), &cpu)?;
            let v0_cpu = det_trig_tensor((b, n_kv, 2, d), 0.9, &cpu)?;
            let k0_gpu = k0_cpu.to_device(&dev)?;
            let v0_gpu = v0_cpu.to_device(&dev)?;

            let mut kv_f16 = Some(SeqKvCache::new_typed(&k0_gpu, &v0_gpu, KvCacheType::F16)?);
            let mut kv_f32 = Some(SeqKvCache::new_typed(&k0_gpu, &v0_gpu, KvCacheType::F32)?);
            assert_eq!(kv_f16.as_ref().unwrap().cache_type(), KvCacheType::F16);
            assert_eq!(kv_f16.as_ref().unwrap().k.dtype(), DType::F16);
            assert_eq!(kv_f16.as_ref().unwrap().v.dtype(), DType::F16);

            kv_f16.as_mut().unwrap().append(&k0_gpu, &v0_gpu)?;
            kv_f32.as_mut().unwrap().append(&k0_gpu, &v0_gpu)?;
            assert_eq!(kv_bytes(&kv_f16) * 2, kv_bytes(&kv_f32), "d={d}: F16 cache must halve bytes");

            // Check clamp to ±65504 and NaN preservation on GPU F16 buffer.
            let (k_back, _) = kv_f16.as_ref().unwrap().f32_rows()?;
            let k_vals = k_back.to_device(&cpu)?.flatten_all()?.to_vec1::<f32>()?;
            assert_eq!(k_vals[0], 65504.0, "d={d}: +1e6 clamped to +65504");
            assert_eq!(k_vals[1], -65504.0, "d={d}: -1e6 clamped to -65504");
            assert_eq!(k_vals[2], 65504.0, "d={d}: +inf clamped to +65504");
            assert_eq!(k_vals[3], -65504.0, "d={d}: -inf clamped to -65504");
            assert!(k_vals[4].is_nan(), "d={d}: NaN must be preserved");
            assert!((k_vals[5] + 0.333).abs() < 1e-3, "d={d}: normal value round-trip");

            // Trigger geometric grow past initial capacity (16) and verify fork_kv.
            let k_more = det_trig_tensor((b, n_kv, 20, d), 1.5, &cpu)?;
            let v_more = det_trig_tensor((b, n_kv, 20, d), 2.5, &cpu)?;
            kv_f16.as_mut().unwrap().append(&k_more.to_device(&dev)?, &v_more.to_device(&dev)?)?;
            assert_eq!(kv_f16.as_ref().unwrap().len(), 22);

            let forked = fork_kv(&kv_f16, 10, &dev)?;
            assert_eq!(forked.as_ref().unwrap().cache_type(), KvCacheType::F16);
            assert_eq!(forked.as_ref().unwrap().len(), 10);
            let (fk, _) = forked.as_ref().unwrap().f32_rows()?;
            let fk_vals = fk.to_device(&cpu)?.flatten_all()?.to_vec1::<f32>()?;
            assert_eq!(fk_vals[0], 65504.0);
            assert!(fk_vals[4].is_nan());
        }
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_sdpa_f16_decode_and_prefill_matches_f32_ref() -> Result<()> {
        let Some(dev) = vulkan_test_device() else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let seq_totals = [1usize, 31, 512, 513, 1024];
        // Include GQA 1x/4x/8x, dv != dk, and odd dk/dv (65).
        let decode_shapes: &[(usize, usize, usize, usize)] = &[
            (8, 8, 64, 64),
            (8, 2, 96, 96),
            (8, 1, 128, 128),
            (4, 1, 256, 256),
            (8, 2, 192, 128),
            (4, 2, 65, 65),
        ];
        let max_len = *seq_totals.iter().max().unwrap();
        for &(n_head, n_kv, dk, dv) in decode_shapes {
            let scale = 1.0 / (dk as f64).sqrt();
            let k_all_cpu = det_trig_tensor((1, n_kv, max_len, dk), 1.3, &cpu)?;
            let v_all_cpu = det_trig_tensor((1, n_kv, max_len, dv), 2.7, &cpu)?;
            let q_cpu = det_trig_tensor((1, n_head, 1, dk), 4.1, &cpu)?;
            let q_gpu = q_cpu.to_device(&dev)?;

            let mut kv_gpu: KvCache = None;
            let mut pos = 0usize;
            for &target_len in &seq_totals {
                let need = target_len - pos;
                if need > 1 {
                    let k_bulk = k_all_cpu.narrow(2, pos, need - 1)?.to_device(&dev)?;
                    let v_bulk = v_all_cpu.narrow(2, pos, need - 1)?.to_device(&dev)?;
                    if kv_gpu.is_none() {
                        kv_gpu = Some(SeqKvCache::new_typed(&k_bulk, &v_bulk, KvCacheType::F16)?);
                    }
                    kv_gpu.as_mut().unwrap().append(&k_bulk, &v_bulk)?;
                    pos += need - 1;
                }
                let k_one = k_all_cpu.narrow(2, pos, 1)?.to_device(&dev)?;
                let v_one = v_all_cpu.narrow(2, pos, 1)?.to_device(&dev)?;
                VULKAN_SDPA_DISPATCHES.with(|c| c.set(0));
                let got = cached_attention_with_mask(
                    &mut kv_gpu,
                    KvCacheType::F16,
                    &q_gpu,
                    k_one,
                    v_one,
                    AttentionMask::None,
                    scale,
                )?
                .to_device(&cpu)?;
                pos += 1;

                assert_eq!(kv_gpu.as_ref().unwrap().cache_type(), KvCacheType::F16);
                let expect_sdpa = candle_core::vulkan_backend::sdpa_enabled()
                    && dev.as_vulkan_device()?.limits().subgroup_arithmetic;
                if expect_sdpa {
                    assert_eq!(
                        VULKAN_SDPA_DISPATCHES.with(|c| c.get()),
                        1,
                        "expected Vulkan F16 SDPA decode dispatch"
                    );
                }

                // 1) Exact SDPA kernel parity against CPU GEMM on the exact stored F16 KV rows.
                let (k_f32_gpu, v_f32_gpu) = kv_gpu.as_ref().unwrap().f32_rows()?;
                let exact_kv = SeqKvCache {
                    k: k_f32_gpu.to_device(&cpu)?,
                    v: v_f32_gpu.to_device(&cpu)?,
                    k_scale: None,
                    v_scale: None,
                    ty: KvCacheType::F32,
                    len: target_len,
                    grow_base: 0,
                    #[cfg(feature = "cuda")]
                    split_scratch: None,
                    #[cfg(feature = "vulkan")]
                    vulkan_split_scratch: None,
                };
                let want_exact = cached_attention_gemm(
                    &exact_kv, &q_cpu, 1, n_head, n_kv, 1, dk, dv, None, scale,
                )?;
                let diff_exact = max_abs_diff(&got, &want_exact)?;
                assert!(
                    diff_exact <= 1e-4,
                    "vulkan f16 decode kernel parity shape=({n_head},{n_kv},{dk},{dv}) seq_total={target_len}: max_abs_diff={diff_exact}"
                );

                // 2) End-to-end parity against CPU F16 cache (allows 1 F16 ULP for SPIR-V
                //    `PackHalf2x16` RTZ rounding on RADV vs IEEE RTE on CPU).
                let mut ref_kv = SeqKvCache::new_typed(
                    &k_all_cpu.narrow(2, 0, target_len)?,
                    &v_all_cpu.narrow(2, 0, target_len)?,
                    KvCacheType::F16,
                )?;
                ref_kv.append(
                    &k_all_cpu.narrow(2, 0, target_len)?,
                    &v_all_cpu.narrow(2, 0, target_len)?,
                )?;
                let want = cached_attention_gemm(
                    &ref_kv, &q_cpu, 1, n_head, n_kv, 1, dk, dv, None, scale,
                )?;
                let diff = max_abs_diff(&got, &want)?;
                assert!(
                    diff <= 5e-4,
                    "vulkan f16 decode e2e shape=({n_head},{n_kv},{dk},{dv}) seq_total={target_len}: max_abs_diff={diff}"
                );
            }
        }

        // Prefill causal parity with past == 0 and past > 0, plus non-causal explicit fallback.
        let prefill_shapes: &[(usize, usize, usize, usize)] = &[
            (8, 2, 64, 64),
            (4, 4, 96, 96),
            (8, 1, 192, 128),
            (4, 2, 256, 256),
            (4, 2, 65, 65),
        ];
        for &(n_head, n_kv, dk, dv) in prefill_shapes {
            let scale = 1.0 / (dk as f64).sqrt();
            for &past in &[0usize, 19usize] {
                for &seq_len in &[7usize, 33usize] {
                    let seq_total = past + seq_len;
                    let k_all_cpu = det_trig_tensor((1, n_kv, seq_total, dk), 0.7, &cpu)?;
                    let v_all_cpu = det_trig_tensor((1, n_kv, seq_total, dv), 1.9, &cpu)?;
                    let q_cpu = det_trig_tensor((1, n_head, seq_len, dk), 3.1, &cpu)?;

                    let mut kv_gpu: KvCache = None;
                    if past > 0 {
                        let k_past = k_all_cpu.narrow(2, 0, past)?.to_device(&dev)?;
                        let v_past = v_all_cpu.narrow(2, 0, past)?.to_device(&dev)?;
                        let mut c = SeqKvCache::new_typed(&k_past, &v_past, KvCacheType::F16)?;
                        c.append(&k_past, &v_past)?;
                        kv_gpu = Some(c);
                    }
                    VULKAN_SDPA_DISPATCHES.with(|c| c.set(0));
                    let got = cached_attention_with_mask(
                        &mut kv_gpu,
                        KvCacheType::F16,
                        &q_cpu.to_device(&dev)?,
                        k_all_cpu.narrow(2, past, seq_len)?.to_device(&dev)?,
                        v_all_cpu.narrow(2, past, seq_len)?.to_device(&dev)?,
                        AttentionMask::Causal,
                        scale,
                    )?
                    .to_device(&cpu)?;

                    if candle_core::vulkan_backend::sdpa_enabled()
                        && dev.as_vulkan_device()?.limits().supports_workgroup([256, 1, 1])
                    {
                        assert_eq!(
                            VULKAN_SDPA_DISPATCHES.with(|c| c.get()),
                            1,
                            "expected Vulkan F16 SDPA prefill dispatch"
                        );
                    }

                    let (k_f32_gpu, v_f32_gpu) = kv_gpu.as_ref().unwrap().f32_rows()?;
                    let exact_kv = SeqKvCache {
                        k: k_f32_gpu.to_device(&cpu)?,
                        v: v_f32_gpu.to_device(&cpu)?,
                        k_scale: None,
                        v_scale: None,
                        ty: KvCacheType::F32,
                        len: seq_total,
                        grow_base: 0,
                        #[cfg(feature = "cuda")]
                        split_scratch: None,
                        #[cfg(feature = "vulkan")]
                        vulkan_split_scratch: None,
                    };
                    let mask = crate::moe::causal_mask(seq_len, past, &cpu)?;
                    let want_exact = cached_attention_gemm(
                        &exact_kv,
                        &q_cpu,
                        1,
                        n_head,
                        n_kv,
                        seq_len,
                        dk,
                        dv,
                        Some(&mask),
                        scale,
                    )?;
                    let diff_exact = max_abs_diff(&got, &want_exact)?;
                    assert!(
                        diff_exact <= 1e-4,
                        "vulkan f16 prefill kernel parity shape=({n_head},{n_kv},{dk},{dv}) past={past} seq_len={seq_len}: max_abs_diff={diff_exact}"
                    );

                    let mut ref_kv = SeqKvCache::new_typed(&k_all_cpu, &v_all_cpu, KvCacheType::F16)?;
                    ref_kv.append(&k_all_cpu, &v_all_cpu)?;
                    let want = cached_attention_gemm(
                        &ref_kv,
                        &q_cpu,
                        1,
                        n_head,
                        n_kv,
                        seq_len,
                        dk,
                        dv,
                        Some(&mask),
                        scale,
                    )?;
                    let diff = max_abs_diff(&got, &want)?;
                    assert!(
                        diff <= 5e-4,
                        "vulkan f16 prefill e2e shape=({n_head},{n_kv},{dk},{dv}) past={past} seq_len={seq_len}: max_abs_diff={diff}"
                    );
                }
            }
        }

        // Explicit non-causal mask with F16 KV cache must fall back to cached_attention_gemm cleanly.
        let (n_head, n_kv, dk, dv, seq_len) = (4usize, 2usize, 64usize, 64usize, 6usize);
        let scale = 1.0 / (dk as f64).sqrt();
        let k_cpu = det_trig_tensor((1, n_kv, seq_len, dk), 0.4, &cpu)?;
        let v_cpu = det_trig_tensor((1, n_kv, seq_len, dv), 1.4, &cpu)?;
        let q_cpu = det_trig_tensor((1, n_head, seq_len, dk), 2.4, &cpu)?;
        let mut mask_vals = vec![0f32; seq_len * seq_len];
        for r in 0..seq_len {
            mask_vals[r * seq_len] = f32::NEG_INFINITY;
        }
        let mask_cpu = Tensor::from_vec(mask_vals, (1, 1, seq_len, seq_len), &cpu)?;
        let mask_gpu = mask_cpu.to_device(&dev)?;
        let mut kv_exp: KvCache = None;
        VULKAN_SDPA_DISPATCHES.with(|c| c.set(0));
        let got_exp = cached_attention_with_mask(
            &mut kv_exp,
            KvCacheType::F16,
            &q_cpu.to_device(&dev)?,
            k_cpu.to_device(&dev)?,
            v_cpu.to_device(&dev)?,
            AttentionMask::Explicit(&mask_gpu),
            scale,
        )?
        .to_device(&cpu)?;
        assert_eq!(VULKAN_SDPA_DISPATCHES.with(|c| c.get()), 0);
        let (k_f32_exp, v_f32_exp) = kv_exp.as_ref().unwrap().f32_rows()?;
        let exact_exp = SeqKvCache {
            k: k_f32_exp.to_device(&cpu)?,
            v: v_f32_exp.to_device(&cpu)?,
            k_scale: None,
            v_scale: None,
            ty: KvCacheType::F32,
            len: seq_len,
            grow_base: 0,
            #[cfg(feature = "cuda")]
            split_scratch: None,
            #[cfg(feature = "vulkan")]
            vulkan_split_scratch: None,
        };
        let want_exp_exact = cached_attention_gemm(
            &exact_exp,
            &q_cpu,
            1,
            n_head,
            n_kv,
            seq_len,
            dk,
            dv,
            Some(&mask_cpu),
            scale,
        )?;
        let diff_exp_exact = max_abs_diff(&got_exp, &want_exp_exact)?;
        assert!(diff_exp_exact <= 1e-4, "vulkan f16 explicit mask exact diff={diff_exp_exact}");

        let mut ref_exp = SeqKvCache::new_typed(&k_cpu, &v_cpu, KvCacheType::F16)?;
        ref_exp.append(&k_cpu, &v_cpu)?;
        let want_exp = cached_attention_gemm(
            &ref_exp,
            &q_cpu,
            1,
            n_head,
            n_kv,
            seq_len,
            dk,
            dv,
            Some(&mask_cpu),
            scale,
        )?;
        let diff_exp = max_abs_diff(&got_exp, &want_exp)?;
        assert!(diff_exp <= 5e-4, "vulkan f16 explicit mask e2e diff={diff_exp}");
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_q8_kv_cache_append_grow_fork_bytes_and_dequant() -> Result<()> {
        let Some(dev) = vulkan_test_device() else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        // Exercise both aligned (64, 128) and unaligned atomic (65) head dims.
        for &d in &[64usize, 65usize, 128usize] {
            let (b, n_kv) = (1usize, 2usize);
            let k0_cpu = det_trig_tensor((b, n_kv, 3, d), 0.7, &cpu)?;
            let v0_cpu = det_trig_tensor((b, n_kv, 3, d), 1.9, &cpu)?;
            let k0_gpu = k0_cpu.to_device(&dev)?;
            let v0_gpu = v0_cpu.to_device(&dev)?;

            let mut kv_gpu = Some(SeqKvCache::new_typed(&k0_gpu, &v0_gpu, KvCacheType::Q8)?);
            let mut kv_cpu = SeqKvCache::new_typed(&k0_cpu, &v0_cpu, KvCacheType::Q8)?;
            assert_eq!(kv_gpu.as_ref().unwrap().cache_type(), KvCacheType::Q8);
            assert_eq!(kv_gpu.as_ref().unwrap().k.dtype(), DType::U8);
            assert_eq!(kv_gpu.as_ref().unwrap().v.dtype(), DType::U8);

            kv_gpu.as_mut().unwrap().append(&k0_gpu, &v0_gpu)?;
            kv_cpu.append(&k0_cpu, &v0_cpu)?;
            let expected_bytes = (b * n_kv * 3 * (d + q8_blocks(d) * 4) * 2) as u64;
            assert_eq!(kv_bytes(&kv_gpu), expected_bytes, "d={d}: Q8 kv_bytes mismatch");

            // GPU dequant must match CPU encode_q8 round-trip closely.
            let (kg, vg) = kv_gpu.as_ref().unwrap().f32_rows()?;
            let (kc, vc) = kv_cpu.f32_rows()?;
            let dk_diff = max_abs_diff(&kg.to_device(&cpu)?, &kc)?;
            let dv_diff = max_abs_diff(&vg.to_device(&cpu)?, &vc)?;
            assert!(dk_diff <= 1e-4, "d={d}: Q8 key dequant diff={dk_diff}");
            assert!(dv_diff <= 1e-4, "d={d}: Q8 val dequant diff={dv_diff}");

            // Trigger geometric grow past initial capacity (16) and verify fork_kv.
            let k_more = det_trig_tensor((b, n_kv, 20, d), 2.3, &cpu)?;
            let v_more = det_trig_tensor((b, n_kv, 20, d), 3.1, &cpu)?;
            kv_gpu.as_mut().unwrap().append(&k_more.to_device(&dev)?, &v_more.to_device(&dev)?)?;
            kv_cpu.append(&k_more, &v_more)?;
            assert_eq!(kv_gpu.as_ref().unwrap().len(), 23);

            let forked = fork_kv(&kv_gpu, 11, &dev)?;
            assert_eq!(forked.as_ref().unwrap().cache_type(), KvCacheType::Q8);
            assert_eq!(forked.as_ref().unwrap().len(), 11);
            let (fk, _) = forked.as_ref().unwrap().f32_rows()?;
            let (ck, _) = kv_cpu.f32_rows()?;
            let fdiff = max_abs_diff(&fk.to_device(&cpu)?, &ck.narrow(2, 0, 11)?)?;
            assert!(fdiff <= 1e-4, "d={d}: Q8 fork dequant diff={fdiff}");
        }
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_sdpa_q8_decode_and_prefill_matches_exact_ref() -> Result<()> {
        let Some(dev) = vulkan_test_device() else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let seq_totals = [1usize, 31, 512, 513, 1024];
        let decode_shapes: &[(usize, usize, usize, usize)] = &[
            (8, 8, 64, 64),
            (8, 2, 96, 96),
            (8, 1, 128, 128),
            (4, 1, 256, 256),
            (8, 2, 192, 128),
            (4, 2, 65, 65),
        ];
        let max_len = *seq_totals.iter().max().unwrap();
        for &(n_head, n_kv, dk, dv) in decode_shapes {
            let scale = 1.0 / (dk as f64).sqrt();
            let k_all_cpu = det_trig_tensor((1, n_kv, max_len, dk), 1.3, &cpu)?;
            let v_all_cpu = det_trig_tensor((1, n_kv, max_len, dv), 2.7, &cpu)?;
            let q_cpu = det_trig_tensor((1, n_head, 1, dk), 4.1, &cpu)?;
            let q_gpu = q_cpu.to_device(&dev)?;

            let mut kv_gpu: KvCache = None;
            let mut pos = 0usize;
            for &target_len in &seq_totals {
                let need = target_len - pos;
                if need > 1 {
                    let k_bulk = k_all_cpu.narrow(2, pos, need - 1)?.to_device(&dev)?;
                    let v_bulk = v_all_cpu.narrow(2, pos, need - 1)?.to_device(&dev)?;
                    if kv_gpu.is_none() {
                        kv_gpu = Some(SeqKvCache::new_typed(&k_bulk, &v_bulk, KvCacheType::Q8)?);
                    }
                    kv_gpu.as_mut().unwrap().append(&k_bulk, &v_bulk)?;
                    pos += need - 1;
                }
                let k_one = k_all_cpu.narrow(2, pos, 1)?.to_device(&dev)?;
                let v_one = v_all_cpu.narrow(2, pos, 1)?.to_device(&dev)?;
                VULKAN_SDPA_DISPATCHES.with(|c| c.set(0));
                let got = cached_attention_with_mask(
                    &mut kv_gpu,
                    KvCacheType::Q8,
                    &q_gpu,
                    k_one,
                    v_one,
                    AttentionMask::None,
                    scale,
                )?
                .to_device(&cpu)?;
                pos += 1;

                assert_eq!(kv_gpu.as_ref().unwrap().cache_type(), KvCacheType::Q8);
                let expect_sdpa = candle_core::vulkan_backend::sdpa_enabled()
                    && dev.as_vulkan_device()?.limits().subgroup_arithmetic;
                if expect_sdpa {
                    assert_eq!(
                        VULKAN_SDPA_DISPATCHES.with(|c| c.get()),
                        1,
                        "expected Vulkan Q8 SDPA decode dispatch"
                    );
                }

                let (k_f32_gpu, v_f32_gpu) = kv_gpu.as_ref().unwrap().f32_rows()?;
                let exact_kv = SeqKvCache {
                    k: k_f32_gpu.to_device(&cpu)?,
                    v: v_f32_gpu.to_device(&cpu)?,
                    k_scale: None,
                    v_scale: None,
                    ty: KvCacheType::F32,
                    len: target_len,
                    grow_base: 0,
                    #[cfg(feature = "cuda")]
                    split_scratch: None,
                    #[cfg(feature = "vulkan")]
                    vulkan_split_scratch: None,
                };
                let want_exact = cached_attention_gemm(
                    &exact_kv, &q_cpu, 1, n_head, n_kv, 1, dk, dv, None, scale,
                )?;
                let diff_exact = max_abs_diff(&got, &want_exact)?;
                assert!(
                    diff_exact <= 1e-4,
                    "vulkan q8 decode shape=({n_head},{n_kv},{dk},{dv}) seq_total={target_len}: max_abs_diff={diff_exact}"
                );
            }
        }

        // Prefill causal with non-zero past, including 2-row (<=128), 1-row (>128), and odd (65).
        let prefill_shapes: &[(usize, usize, usize, usize)] = &[
            (8, 2, 64, 64),
            (4, 4, 96, 96),
            (8, 1, 192, 128),
            (4, 2, 256, 256),
            (4, 2, 65, 65),
        ];
        for &(n_head, n_kv, dk, dv) in prefill_shapes {
            let scale = 1.0 / (dk as f64).sqrt();
            for &past in &[0usize, 19, 128] {
                for &seq_len in &[2usize, 7, 33, 64] {
                    let seq_total = past + seq_len;
                    let k_all_cpu = det_trig_tensor((1, n_kv, seq_total, dk), 0.7, &cpu)?;
                    let v_all_cpu = det_trig_tensor((1, n_kv, seq_total, dv), 1.9, &cpu)?;
                    let q_cpu = det_trig_tensor((1, n_head, seq_len, dk), 3.1, &cpu)?;

                    let mut kv_gpu: KvCache = None;
                    if past > 0 {
                        let k_past = k_all_cpu.narrow(2, 0, past)?.to_device(&dev)?;
                        let v_past = v_all_cpu.narrow(2, 0, past)?.to_device(&dev)?;
                        let mut c = SeqKvCache::new_typed(&k_past, &v_past, KvCacheType::Q8)?;
                        c.append(&k_past, &v_past)?;
                        kv_gpu = Some(c);
                    }
                    VULKAN_SDPA_DISPATCHES.with(|c| c.set(0));
                    let got = cached_attention_with_mask(
                        &mut kv_gpu,
                        KvCacheType::Q8,
                        &q_cpu.to_device(&dev)?,
                        k_all_cpu.narrow(2, past, seq_len)?.to_device(&dev)?,
                        v_all_cpu.narrow(2, past, seq_len)?.to_device(&dev)?,
                        AttentionMask::Causal,
                        scale,
                    )?
                    .to_device(&cpu)?;

                    if candle_core::vulkan_backend::sdpa_enabled()
                        && dev.as_vulkan_device()?.limits().supports_workgroup([256, 1, 1])
                    {
                        assert_eq!(
                            VULKAN_SDPA_DISPATCHES.with(|c| c.get()),
                            1,
                            "expected Vulkan Q8 SDPA prefill dispatch"
                        );
                    }

                    let (k_f32_gpu, v_f32_gpu) = kv_gpu.as_ref().unwrap().f32_rows()?;
                    let exact_kv = SeqKvCache {
                        k: k_f32_gpu.to_device(&cpu)?,
                        v: v_f32_gpu.to_device(&cpu)?,
                        k_scale: None,
                        v_scale: None,
                        ty: KvCacheType::F32,
                        len: seq_total,
                        grow_base: 0,
                        #[cfg(feature = "cuda")]
                        split_scratch: None,
                        #[cfg(feature = "vulkan")]
                        vulkan_split_scratch: None,
                    };
                    let mask = crate::moe::causal_mask(seq_len, past, &cpu)?;
                    let want_exact = cached_attention_gemm(
                        &exact_kv,
                        &q_cpu,
                        1,
                        n_head,
                        n_kv,
                        seq_len,
                        dk,
                        dv,
                        Some(&mask),
                        scale,
                    )?;
                    let diff_exact = max_abs_diff(&got, &want_exact)?;
                    assert!(
                        diff_exact <= 1e-4,
                        "vulkan q8 prefill shape=({n_head},{n_kv},{dk},{dv}) past={past} seq_len={seq_len}: max_abs_diff={diff_exact}"
                    );
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_qk_norm_rope_kv_append_matches_separate() -> Result<()> {
        let Some(dev) = vulkan_test_device() else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let cases: &[(KvCacheType, RopeStyle, bool, bool, usize, usize)] = &[
            (KvCacheType::F32, RopeStyle::Neox, true, false, 64, 64),
            (KvCacheType::F16, RopeStyle::Neox, true, false, 64, 64),
            (KvCacheType::F32, RopeStyle::Interleaved, true, true, 64, 32),
            (KvCacheType::F16, RopeStyle::Interleaved, false, true, 128, 64),
        ];
        let (n_head, n_kv, pos) = (8usize, 2usize, 13usize);
        for &(ty, style, use_norms, gated, hd, n_rot) in cases {
            let scale = 1.0 / (hd as f64).sqrt();
            let q_stride = if gated { 2 * hd } else { hd };
            let q_in = det_trig_tensor((1, 1, n_head, q_stride), 0.3, &dev)?;
            let k_in = det_trig_tensor((1, 1, n_kv, hd), 1.1, &dev)?;
            let v_in = det_trig_tensor((1, 1, n_kv, hd), 2.2, &dev)?;
            let q_w_vec: Vec<f32> = (0..hd).map(|i| 0.8 + (i as f32) * 0.005).collect();
            let k_w_vec: Vec<f32> = (0..hd).map(|i| 1.1 - (i as f32) * 0.003).collect();
            let q_w = Tensor::from_vec(q_w_vec, hd, &dev)?;
            let k_w = Tensor::from_vec(k_w_vec, hd, &dev)?;
            let rope = Rope::new(n_rot, 10000.0, pos + 4, style, &dev)?;

            // Seed both caches with `pos` identical rows.
            let k_past = det_trig_tensor((1, n_kv, pos, hd), 3.3, &dev)?;
            let v_past = det_trig_tensor((1, n_kv, pos, hd), 4.4, &dev)?;
            let mut kv_ref = Some(SeqKvCache::new_typed(&k_past, &v_past, ty)?);
            let mut kv_got = Some(SeqKvCache::new_typed(&k_past, &v_past, ty)?);
            kv_ref.as_mut().unwrap().append(&k_past, &v_past)?;
            kv_got.as_mut().unwrap().append(&k_past, &v_past)?;

            // Reference path: narrow/transpose -> rms_norm -> rope -> cached_attention.
            let q_slice = if gated {
                q_in.narrow(3, 0, hd)?.contiguous()?
            } else {
                q_in.clone()
            };
            let mut q_ref = q_slice.transpose(1, 2)?.contiguous()?;
            let mut k_ref = k_in.transpose(1, 2)?.contiguous()?;
            let v_ref = v_in.transpose(1, 2)?.contiguous()?;
            let rms = |t: &Tensor, w: &Tensor, eps: f64| -> Result<Tensor> {
                let sq = t.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
                let inv = (sq + eps)?.recip()?.sqrt()?;
                t.broadcast_mul(&inv)?.broadcast_mul(w)
            };
            if use_norms {
                q_ref = rms(&q_ref, &q_w, 1e-5)?;
                k_ref = rms(&k_ref, &k_w, 1e-5)?;
            }
            q_ref = rope.apply_leading(&q_ref, pos)?;
            k_ref = rope.apply_leading(&k_ref, pos)?;
            let ctx_ref = cached_attention_with_mask(
                &mut kv_ref,
                ty,
                &q_ref,
                k_ref,
                v_ref,
                AttentionMask::None,
                scale,
            )?
            .to_device(&cpu)?;

            // Fused path.
            let qn_arg = use_norms.then_some((&q_w, 1e-5f32));
            let kn_arg = use_norms.then_some((&k_w, 1e-5f32));
            let ctx_got = cached_attention_vulkan_decode_qk_fused(
                &mut kv_got,
                ty,
                &q_in,
                &k_in,
                &v_in,
                qn_arg,
                kn_arg,
                &rope,
                pos,
                n_head,
                n_kv,
                hd,
                q_stride,
                scale,
            )?
            .expect("expected vulkan fused qk_norm_rope_kv_append path")
            .to_device(&cpu)?;

            let tol = if ty == KvCacheType::F16 { 5e-4 } else { 1e-4 };
            let diff = max_abs_diff(&ctx_got, &ctx_ref)?;
            assert!(
                diff <= tol,
                "vulkan qk fused ty={ty:?} style={style:?} norms={use_norms} gated={gated} hd={hd} n_rot={n_rot}: diff={diff} > {tol}"
            );
            assert_eq!(kv_got.as_ref().unwrap().len(), pos + 1);
            let (kg, vg) = kv_got.as_ref().unwrap().f32_rows()?;
            let (kr, vr) = kv_ref.as_ref().unwrap().f32_rows()?;
            let kd = max_abs_diff(&kg.to_device(&cpu)?, &kr.to_device(&cpu)?)?;
            let vd = max_abs_diff(&vg.to_device(&cpu)?, &vr.to_device(&cpu)?)?;
            assert!(kd <= tol && vd <= tol, "kv diff k={kd} v={vd} (tol={tol})");
        }
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_sdpa_f16_microbench() -> Result<()> {
        let Some(dev) = vulkan_test_device() else {
            return Ok(());
        };
        let vk = dev.as_vulkan_device()?;
        if !vk.limits().subgroup_arithmetic || !candle_core::vulkan_backend::sdpa_enabled() {
            return Ok(());
        }
        let cpu = Device::Cpu;
        let (n_head, n_kv, dk, dv, seq_total) = (32usize, 8usize, 128usize, 128usize, 2048usize);
        let scale = 1.0 / (dk as f64).sqrt();
        let k_cpu = det_trig_tensor((1, n_kv, seq_total, dk), 1.1, &cpu)?;
        let v_cpu = det_trig_tensor((1, n_kv, seq_total, dv), 2.3, &cpu)?;
        let q_cpu = det_trig_tensor((1, n_head, 1, dk), 3.7, &cpu)?;
        let q_gpu = q_cpu.to_device(&dev)?;

        let k_gpu = k_cpu.to_device(&dev)?;
        let v_gpu = v_cpu.to_device(&dev)?;
        let mut kv_f32 = SeqKvCache::new_typed(&k_gpu, &v_gpu, KvCacheType::F32)?;
        kv_f32.append(&k_gpu, &v_gpu)?;
        let mut kv_f16 = SeqKvCache::new_typed(&k_gpu, &v_gpu, KvCacheType::F16)?;
        kv_f16.append(&k_gpu, &v_gpu)?;

        let out_f32 = cached_attention_vulkan_decode(
            &q_gpu,
            &kv_f32.k,
            &kv_f32.v,
            None,
            &mut kv_f32.vulkan_split_scratch,
            n_head,
            n_kv,
            seq_total,
            dk,
            dv,
            scale as f32,
        )?
        .to_device(&cpu)?;
        let out_f16 = cached_attention_vulkan_decode(
            &q_gpu,
            &kv_f16.k,
            &kv_f16.v,
            None,
            &mut kv_f16.vulkan_split_scratch,
            n_head,
            n_kv,
            seq_total,
            dk,
            dv,
            scale as f32,
        )?
        .to_device(&cpu)?;
        let diff = max_abs_diff(&out_f32, &out_f16)?;
        assert!(diff <= 2e-3, "F16 vs F32 decode diff too high: {diff}");

        let iters = 30usize;
        for _ in 0..5 {
            let _ = cached_attention_vulkan_decode(
                &q_gpu,
                &kv_f32.k,
                &kv_f32.v,
                None,
                &mut kv_f32.vulkan_split_scratch,
                n_head,
                n_kv,
                seq_total,
                dk,
                dv,
                scale as f32,
            )?;
            let _ = cached_attention_vulkan_decode(
                &q_gpu,
                &kv_f16.k,
                &kv_f16.v,
                None,
                &mut kv_f16.vulkan_split_scratch,
                n_head,
                n_kv,
                seq_total,
                dk,
                dv,
                scale as f32,
            )?;
        }
        vk.flush()?;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let _ = cached_attention_vulkan_decode(
                &q_gpu,
                &kv_f32.k,
                &kv_f32.v,
                None,
                &mut kv_f32.vulkan_split_scratch,
                n_head,
                n_kv,
                seq_total,
                dk,
                dv,
                scale as f32,
            )?;
        }
        vk.flush()?;
        let f32_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            let _ = cached_attention_vulkan_decode(
                &q_gpu,
                &kv_f16.k,
                &kv_f16.v,
                None,
                &mut kv_f16.vulkan_split_scratch,
                n_head,
                n_kv,
                seq_total,
                dk,
                dv,
                scale as f32,
            )?;
        }
        vk.flush()?;
        let f16_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!(
            "vulkan_sdpa_decode ({}) nh={n_head} nkv={n_kv} d={dk} seq={seq_total}: f32={f32_us:.1} us f16={f16_us:.1} us ({:.2}x) max_diff={diff:.2e}",
            vk.name(),
            f32_us / f16_us
        );
        Ok(())
    }

    #[test]
    fn metal_q8_sdpa_head_dim_gates_and_smem_budget() {
        const METAL_TG_MEM_LIMIT: usize = 32 * 1024;
        for d in [32usize, 64, 96, 128, 256] {
            assert!(metal_sdpa_decode_head_dim_supported(d), "decode d={d}");
            assert!(metal_sdpa_prefill_head_dim_supported(d), "prefill d={d}");
            let smem = metal_sdpa_prefill_q8_smem_bytes(d);
            assert!(
                smem <= METAL_TG_MEM_LIMIT,
                "sdpa_prefill_q8 d={d} smem={smem} exceeds 32 KiB"
            );
        }
        // Non-multiple-of-32 prefill-only dims (72, 80): decode rejects, prefill accepts.
        for d in [72usize, 80] {
            assert!(!metal_sdpa_decode_head_dim_supported(d), "decode must reject d={d}");
            assert!(metal_sdpa_prefill_head_dim_supported(d), "prefill must accept d={d}");
            assert_eq!(q8_blocks(d), 1);
            let smem = metal_sdpa_prefill_q8_smem_bytes(d);
            assert!(smem <= METAL_TG_MEM_LIMIT, "sdpa_prefill_q8 d={d} smem={smem}");
        }
        // Unsupported dims rejected cleanly for both.
        for d in [0usize, 16, 48, 60, 192, 512] {
            assert!(!metal_sdpa_decode_head_dim_supported(d), "d={d}");
            assert!(!metal_sdpa_prefill_head_dim_supported(d), "d={d}");
        }
        // Exact peak threadgroup memory for BD=256 is 18,432 B (56.25% of 32 KiB).
        assert_eq!(metal_sdpa_prefill_q8_smem_bytes(256), 18_432);
    }

    #[test]
    fn metal_q8_sdpa_prefill_and_decode_reference_matches_cached_attention() -> Result<()> {
        // Simulates the exact indexing, Q8 block-index formula `(NB == 1 ? 0 : e)`,
        // and online softmax of `sdpa_prefill_q8` / `sdpa_vector_q8` on CPU and
        // verifies parity against `cached_attention_with_mask` (`KvCacheType::Q8`).
        let cpu = Device::Cpu;
        for &(d, seq_past, seq_new, causal) in &[
            (32usize, 0usize, 7usize, true),
            (64, 5, 11, true),
            (72, 3, 9, true),
            (80, 0, 12, false),
            (96, 4, 10, true),
            (128, 7, 15, true),
            (256, 2, 6, true),
        ] {
            let (b, n_head, n_kv) = (1, 4, 2);
            let gqa = n_head / n_kv;
            let scale = 1.0f32 / (d as f32).sqrt();
            let make = |n: usize, seed: f32| -> Vec<f32> {
                (0..n)
                    .map(|i| ((i as f32) * 0.137 + seed).sin() * 0.75)
                    .collect()
            };
            let mut cache: KvCache = None;
            if seq_past > 0 {
                let kp = Tensor::from_vec(make(b * n_kv * seq_past * d, 0.3), (b, n_kv, seq_past, d), &cpu)?;
                let vp = Tensor::from_vec(make(b * n_kv * seq_past * d, 1.1), (b, n_kv, seq_past, d), &cpu)?;
                let qp = Tensor::from_vec(make(b * n_head * seq_past * d, 2.0), (b, n_head, seq_past, d), &cpu)?;
                let _ = cached_attention_with_mask(
                    &mut cache,
                    KvCacheType::Q8,
                    &qp,
                    kp,
                    vp,
                    AttentionMask::Causal,
                    scale as f64,
                )?;
            }
            let q_vec = make(b * n_head * seq_new * d, 3.3);
            let k_new = Tensor::from_vec(make(b * n_kv * seq_new * d, 4.1), (b, n_kv, seq_new, d), &cpu)?;
            let v_new = Tensor::from_vec(make(b * n_kv * seq_new * d, 5.7), (b, n_kv, seq_new, d), &cpu)?;
            let q = Tensor::from_vec(q_vec.clone(), (b, n_head, seq_new, d), &cpu)?;
            let mask = if causal { AttentionMask::Causal } else { AttentionMask::None };
            let want = cached_attention_with_mask(
                &mut cache,
                KvCacheType::Q8,
                &q,
                k_new,
                v_new,
                mask,
                scale as f64,
            )?
            .flatten_all()?
            .to_vec1::<f32>()?;

            let c = cache.as_ref().unwrap();
            let kl = c.len;
            let cap = c.k.dim(2)?;
            let nb = q8_blocks(d);
            let k_codes = c.k.flatten_all()?.to_vec1::<u8>()?;
            let k_scales = c.k_scale.as_ref().unwrap().flatten_all()?.to_vec1::<f32>()?;
            let v_codes = c.v.flatten_all()?.to_vec1::<u8>()?;
            let v_scales = c.v_scale.as_ref().unwrap().flatten_all()?.to_vec1::<f32>()?;

            // Exact simulation of `sdpa_prefill_q8<BD>`:
            let ql_off = kl - seq_new;
            let mut got = vec![0.0f32; seq_new * n_head * d];
            let e_cnt = d.div_ceil(32);
            for h in 0..n_head {
                let kv_h = h / gqa;
                for qr in 0..seq_new {
                    let q_pos = qr + ql_off;
                    let k_end = if causal { (q_pos + 1).min(kl) } else { kl };
                    let q_off = (h * seq_new + qr) * d;
                    let mut m = f32::NEG_INFINITY;
                    let mut l = 0.0f32;
                    let mut acc = vec![0.0f32; d];
                    for k_idx in 0..k_end {
                        let row_k = (kv_h * cap + k_idx) * d;
                        let row_ks = (kv_h * cap + k_idx) * nb;
                        let mut score = 0.0f32;
                        for e in 0..e_cnt {
                            let bi = if nb == 1 { 0 } else { e };
                            let ks = k_scales[row_ks + bi];
                            for lane in 0..32 {
                                let dim = e * 32 + lane;
                                if dim < d {
                                    let kv = (k_codes[row_k + dim] as i8) as f32 * ks;
                                    score += (q_vec[q_off + dim] * scale) * kv;
                                }
                            }
                        }
                        let new_max = m.max(score);
                        let factor = if m == f32::NEG_INFINITY { 0.0 } else { (m - new_max).exp() };
                        let exp_s = (score - new_max).exp();
                        m = new_max;
                        l = l * factor + exp_s;
                        for e in 0..e_cnt {
                            let bi = if nb == 1 { 0 } else { e };
                            let vs = v_scales[row_ks + bi];
                            for lane in 0..32 {
                                let dim = e * 32 + lane;
                                if dim < d {
                                    let vv = (v_codes[row_k + dim] as i8) as f32 * vs;
                                    acc[dim] = acc[dim] * factor + exp_s * vv;
                                }
                            }
                        }
                    }
                    let inv = if l > 0.0 { 1.0 / l } else { 0.0 };
                    for dim in 0..d {
                        got[(qr * n_head + h) * d + dim] = acc[dim] * inv;
                    }
                }
            }
            let max_diff = want
                .iter()
                .zip(&got)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "Metal Q8 prefill reference mismatch for d={d} past={seq_past} new={seq_new} causal={causal}: max_diff={max_diff}"
            );
        }
        Ok(())
    }

    #[test]
    fn metal_q8_fast_math_safe_encode_handles_special_values() {
        // Mirrors `f32_to_q8_code` / `finite_abs_or_zero` in `fused_ops.metal`.
        let finite_abs_or_zero = |x: f32| -> f32 {
            let abs_bits = x.to_bits() & 0x7FFF_FFFFu32;
            if abs_bits > 0x7F80_0000u32 { 0.0 } else { f32::from_bits(abs_bits) }
        };
        let f32_to_q8_code = |x: f32, inv: f32| -> u8 {
            let scaled = x * inv;
            let abs_bits = scaled.to_bits() & 0x7FFF_FFFFu32;
            if abs_bits > 0x7F80_0000u32 {
                return 0u8;
            }
            let q = scaled.round();
            if q >= 127.0 {
                127i8 as u8
            } else if q <= -127.0 {
                (-127i8) as u8
            } else {
                (q as i32 as i8) as u8
            }
        };
        assert_eq!(finite_abs_or_zero(f32::NAN), 0.0);
        assert_eq!(finite_abs_or_zero(-3.5), 3.5);
        assert_eq!(f32_to_q8_code(f32::NAN, 1.0), 0u8);
        assert_eq!(f32_to_q8_code(f32::INFINITY, 0.0), 0u8);
        assert_eq!(f32_to_q8_code(1000.0, 1.0), 127i8 as u8);
        assert_eq!(f32_to_q8_code(-1000.0, 1.0), (-127i8) as u8);
        // Round-halfway-away-from-zero matches `encode_q8`.
        assert_eq!(f32_to_q8_code(1.5, 1.0), 2i8 as u8);
        assert_eq!(f32_to_q8_code(-1.5, 1.0), (-2i8) as u8);
    }

    #[test]
    fn cpu_apply_leading_rope_matches_split_cat_and_styles() -> Result<()> {
        let dev = Device::Cpu;
        for style in [RopeStyle::Neox, RopeStyle::Interleaved] {
            for (d, n_rot, offset, seq) in [(64usize, 32usize, 0usize, 5usize), (64, 48, 17, 9), (64, 64, 11, 4)] {
                let rope = Rope::new(n_rot, 10000.0, offset + seq + 4, style, &dev)?;
                let x = det_normal(2 * 4 * seq * d, 42 + d as u64, (2, 4, seq, d), &dev)?;
                let got = rope.apply_leading(&x, offset)?;
                let want = if n_rot >= d {
                    rope.apply(&x, offset)?
                } else {
                    let rot = rope.apply(&x.narrow(D::Minus1, 0, n_rot)?, offset)?;
                    let pass = x.narrow(D::Minus1, n_rot, d - n_rot)?.contiguous()?;
                    Tensor::cat(&[&rot, &pass], D::Minus1)?
                };
                let diff = max_abs_diff(&got, &want)?;
                assert!(diff <= 1e-5, "{style:?} d={d} n_rot={n_rot} offset={offset}: diff={diff}");
            }
        }
        Ok(())
    }

    #[test]
    fn cpu_decode_qk_fused_matches_unfused_across_kv_types_and_styles() -> Result<()> {
        let dev = Device::Cpu;
        let (n_head, n_kv, hd, prefill) = (4usize, 2usize, 64usize, 7usize);
        for ty in [KvCacheType::F32, KvCacheType::F16, KvCacheType::Q8] {
            for style in [RopeStyle::Neox, RopeStyle::Interleaved] {
                for (n_rot, with_norm, q_stride_mult) in [
                    (hd, true, 1usize),
                    (hd / 2, true, 2),
                    (hd / 2, false, 1),
                ] {
                    let rope = Rope::new(n_rot, 10000.0, prefill + 8, style, &dev)?;
                    let (_, mut kv_fused) = run_typed(
                        ty,
                        &det_normal(n_head * (prefill + 1) * hd, 1, (1, n_head, prefill + 1, hd), &dev)?,
                        &det_normal(n_kv * (prefill + 1) * hd, 2, (1, n_kv, prefill + 1, hd), &dev)?,
                        &det_normal(n_kv * (prefill + 1) * hd, 3, (1, n_kv, prefill + 1, hd), &dev)?,
                        prefill,
                    )?;
                    truncate_kv(&mut kv_fused, prefill);
                    let mut kv_ref = fork_kv(&kv_fused, prefill, &dev)?;

                    let q_raw = det_normal(
                        n_head * q_stride_mult * hd,
                        11,
                        (1, 1, n_head, q_stride_mult * hd),
                        &dev,
                    )?
                    .reshape((1, 1, n_head * q_stride_mult * hd))?;
                    let k_raw = det_normal(n_kv * hd, 12, (1, 1, n_kv, hd), &dev)?
                        .reshape((1, 1, n_kv * hd))?;
                    let v_raw = det_normal(n_kv * hd, 13, (1, 1, n_kv, hd), &dev)?
                        .reshape((1, 1, n_kv * hd))?;
                    let qw = Tensor::full(1.25f32, hd, &dev)?;
                    let kw = Tensor::full(0.85f32, hd, &dev)?;
                    let (qn, kn) = if with_norm {
                        (Some((&qw, 1e-5f32)), Some((&kw, 1e-5f32)))
                    } else {
                        (None, None)
                    };

                    let got = cached_attention_decode_qk_fused(
                        &mut kv_fused,
                        ty,
                        &q_raw,
                        &k_raw,
                        &v_raw,
                        qn,
                        kn,
                        &rope,
                        prefill,
                        n_head,
                        n_kv,
                        hd,
                        q_stride_mult * hd,
                        0.125,
                    )?
                    .expect("CPU fused qk decode must engage");

                    // Unfused reference
                    let mut q_h = q_raw
                        .reshape((1, 1, n_head, q_stride_mult * hd))?
                        .narrow(3, 0, hd)?
                        .transpose(1, 2)?
                        .contiguous()?;
                    let mut k_h = k_raw.reshape((1, 1, n_kv, hd))?.transpose(1, 2)?.contiguous()?;
                    let v_h = v_raw.reshape((1, 1, n_kv, hd))?.transpose(1, 2)?.contiguous()?;
                    if with_norm {
                        q_h = candle_nn::ops::rms_norm(&q_h.flatten(0, 2)?, &qw, 1e-5)?
                            .reshape((1, n_head, 1, hd))?;
                        k_h = candle_nn::ops::rms_norm(&k_h.flatten(0, 2)?, &kw, 1e-5)?
                            .reshape((1, n_kv, 1, hd))?;
                    }
                    let q_h = rope.apply_leading(&q_h, prefill)?;
                    let k_h = rope.apply_leading(&k_h, prefill)?;
                    let want = cached_attention_typed(&mut kv_ref, ty, &q_h, k_h, v_h, None, 0.125)?;

                    let diff = max_abs_diff(&got, &want)?;
                    assert!(
                        diff <= 1e-5,
                        "CPU qk fused mismatch ty={ty} style={style:?} n_rot={n_rot} norm={with_norm} stride={q_stride_mult}: diff={diff}"
                    );
                    assert_eq!(kv_fused.as_ref().unwrap().len(), prefill + 1);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn cpu_flash_prefill_matches_gemm_across_kv_types_masks_and_shapes() -> Result<()> {
        let dev = Device::Cpu;
        // Exercise GQA/MHA, standard head dims + MLA (dk=192, dv=128), and
        // odd sequence lengths crossing BK=64 (both single-tile <=64 and multi-tile >64).
        let shapes = [
            (4usize, 2usize, 64usize, 64usize, 17usize, 0usize),
            (4, 4, 64, 64, 17, 13),
            (8, 2, 128, 128, 65, 0),
            (8, 2, 128, 128, 65, 31),
            (4, 2, 192, 128, 131, 0),
            (4, 2, 192, 128, 33, 50),
        ];
        for (n_head, n_kv, dk, dv, seq_len, past) in shapes {
            let scale = 1.0 / (dk as f64).sqrt();
            let q = det_normal(n_head * seq_len * dk, (11 + seq_len + past) as u64, (1, n_head, seq_len, dk), &dev)?;
            let k_new = det_normal(n_kv * seq_len * dk, (23 + seq_len) as u64, (1, n_kv, seq_len, dk), &dev)?;
            let v_new = det_normal(n_kv * seq_len * dv, (37 + past) as u64, (1, n_kv, seq_len, dv), &dev)?;
            let k_past = if past > 0 {
                Some(det_normal(n_kv * past * dk, (53 + past) as u64, (1, n_kv, past, dk), &dev)?)
            } else {
                None
            };
            let v_past = if past > 0 {
                Some(det_normal(n_kv * past * dv, (71 + seq_len) as u64, (1, n_kv, past, dv), &dev)?)
            } else {
                None
            };
            let explicit_causal = crate::moe::causal_mask(seq_len, past, &dev)?;
            for ty in [KvCacheType::F32, KvCacheType::F16, KvCacheType::Q8] {
                for mode in 0..3 {
                    let mut kv_flash = None;
                    let mut kv_ref = None;
                    if let (Some(kp), Some(vp)) = (&k_past, &v_past) {
                        let mut c1 = SeqKvCache::new_typed(kp, vp, ty)?;
                        c1.append(kp, vp)?;
                        kv_flash = Some(c1);
                        let mut c2 = SeqKvCache::new_typed(kp, vp, ty)?;
                        c2.append(kp, vp)?;
                        kv_ref = Some(c2);
                    }
                    let mask = match mode {
                        0 => AttentionMask::None,
                        1 => AttentionMask::Causal,
                        _ => AttentionMask::Explicit(&explicit_causal),
                    };
                    let got = cached_attention_with_mask(
                        &mut kv_flash,
                        ty,
                        &q,
                        k_new.clone(),
                        v_new.clone(),
                        mask,
                        scale,
                    )?;
                    let c_ref = kv_ref.get_or_insert(SeqKvCache::new_typed(&k_new, &v_new, ty)?);
                    c_ref.append(&k_new, &v_new)?;
                    let ref_mask = match mode {
                        0 => None,
                        _ => Some(&explicit_causal),
                    };
                    let want = cached_attention_gemm(
                        c_ref, &q, 1, n_head, n_kv, seq_len, dk, dv, ref_mask, scale,
                    )?;
                    let diff = max_abs_diff(&got, &want)?;
                    assert!(
                        diff <= 1e-5,
                        "CPU flash prefill mismatch ty={ty} mode={mode} ({n_head}/{n_kv} dk={dk} dv={dv} s={seq_len} p={past}): diff={diff}"
                    );
                }
            }
        }
        // Verify short-context single-tile causal prefill matches CPU decode bit-for-bit on row 0.
        let (n_head, n_kv, dk, dv, seq_len) = (4usize, 2usize, 64usize, 64usize, 12usize);
        let scale = 1.0 / (dk as f64).sqrt();
        let q = det_normal(n_head * seq_len * dk, 99, (1, n_head, seq_len, dk), &dev)?;
        let k = det_normal(n_kv * seq_len * dk, 101, (1, n_kv, seq_len, dk), &dev)?;
        let v = det_normal(n_kv * seq_len * dv, 103, (1, n_kv, seq_len, dv), &dev)?;
        let mut kv_p = None;
        let prefill_out = cached_attention_with_mask(
            &mut kv_p,
            KvCacheType::F32,
            &q,
            k.clone(),
            v.clone(),
            AttentionMask::Causal,
            scale,
        )?;
        let prefill_r0 = prefill_out.narrow(1, 0, 1)?.flatten_all()?.to_vec1::<f32>()?;
        let mut kv_d = None;
        let decode_r0 = cached_attention_with_mask(
            &mut kv_d,
            KvCacheType::F32,
            &q.narrow(2, 0, 1)?,
            k.narrow(2, 0, 1)?,
            v.narrow(2, 0, 1)?,
            AttentionMask::Causal,
            scale,
        )?
        .flatten_all()?
        .to_vec1::<f32>()?;
        assert_eq!(
            prefill_r0.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            decode_r0.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "short-context CPU flash prefill row 0 must match decode bit-for-bit"
        );
        Ok(())
    }

