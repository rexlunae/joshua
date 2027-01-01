//! Kimi Delta Attention (KDA), the linear-attention layers of Kimi-Linear
//! (`kimi-linear`), Kimi K3 (`kimi-k3`) and GLM-5.3-Flash (`glm5next`;
//! llama.cpp `kimi-linear.cpp` / `kimi-k3.cpp` / `build_kda_layer`).
//!
//! Per layer: Q, K and V (separate or fused projections) each go through
//! their own causal depthwise conv (then SiLU); Q and K are L2-normalised
//! per head; a per-*channel* decay gate and a per-head write strength drive
//! the gated delta rule ([`crate::kimi_k3::kda_recurrent_head`]); the
//! output is RMS-normalised per head, gated by `sigmoid(g(x))` — a low-rank
//! `g_b(g_a(x))`, or K3's full-rank `ssm_g` — and projected back.  The
//! recurrent state is `[head_dim, head_dim]` per head plus the last
//! `d_conv - 1` conv inputs, so the layer cannot rewind to an *arbitrary*
//! prefix — but a speculative verification pass it has just run can be rolled
//! back, because it snapshots that state and replays the accepted prefix into
//! it (see [`KdaSnapshot`]).

use std::io::{Read, Seek};

use candle_core::quantized::QMatMul;
use candle_core::{Module, Result, Tensor, D};
use candle_nn::ops::{sigmoid, silu};
use candle_transformers::quantized_nn::RmsNorm;

use crate::gguf_meta::Meta;

/// The `kda.*` / `ssm.*` settings.
#[derive(Debug, Clone)]
pub(super) struct KdaConfig {
    n_head: usize,
    head_dim: usize,
    d_conv: usize,
    /// `kda.gate_lower_bound`: the decay gate is `lb · σ(exp(A_log) · a)`;
    /// without it, `−exp(A_log) · softplus(a)`.
    lower_bound: Option<f32>,
    /// The Q/K L2 norm's eps: `x / √(Σx² + eps)`.
    l2_eps: f64,
}

impl KdaConfig {
    pub(super) fn from_meta(m: &Meta<'_>, n_head: usize, l2_eps: f64) -> Result<Self> {
        let cfg = Self {
            n_head,
            l2_eps,
            head_dim: m.u32("kda.head_dim")? as usize,
            d_conv: m.u32("ssm.conv_kernel")? as usize,
            lower_bound: m
                .contains("kda.gate_lower_bound")
                .then(|| m.f32_or("kda.gate_lower_bound", 0.0)),
        };
        if cfg.head_dim == 0 || cfg.d_conv == 0 {
            candle_core::bail!(
                "{}: KDA needs a positive head dim and conv kernel",
                m.arch()
            );
        }
        Ok(cfg)
    }

    fn inner(&self) -> usize {
        self.n_head * self.head_dim
    }
}

#[derive(Clone)]
enum KdaMatrix {
    Host { data: Vec<f32>, h: usize, d: usize },
    #[cfg(feature = "cuda")]
    Cuda(Tensor), // [h, d, d] F32 contiguous on CUDA
}

impl KdaMatrix {
    fn on(&self, device: &candle_core::Device) -> Result<Self> {
        match self {
            Self::Host { data, h, d } => {
                #[cfg(feature = "cuda")]
                if device.is_cuda() {
                    let t = Tensor::from_vec(data.clone(), (*h, *d, *d), device)?;
                    return Ok(Self::Cuda(t));
                }
                let _ = device;
                Ok(Self::Host {
                    data: data.clone(),
                    h: *h,
                    d: *d,
                })
            }
            #[cfg(feature = "cuda")]
            Self::Cuda(t) => {
                let (h, d, _) = t.dims3()?;
                if device.is_cuda() && t.device().same_device(device) {
                    Ok(Self::Cuda(t.copy()?))
                } else if device.is_cuda() {
                    Ok(Self::Cuda(t.to_device(device)?))
                } else {
                    Ok(Self::Host {
                        data: t.flatten_all()?.to_vec1()?,
                        h,
                        d,
                    })
                }
            }
        }
    }

    fn bytes(&self) -> u64 {
        match self {
            Self::Host { data, .. } => (data.len() * std::mem::size_of::<f32>()) as u64,
            #[cfg(feature = "cuda")]
            Self::Cuda(t) => crate::attention::tensor_bytes(t),
        }
    }
}

/// One KDA layer's recurrent state.
#[derive(Clone)]
pub struct KdaState {
    /// The last `d_conv - 1` inputs of the Q, K and V convs, `[d_conv - 1, inner]`.
    conv: [Tensor; 3],
    /// Per head `[head_dim (key), head_dim (value)]`, head-major.
    s: KdaMatrix,
}

impl KdaState {
    /// The same state on `device` (the forward replaces these tensors rather
    /// than writing into them, so sharing them on one device is a copy).
    pub(super) fn on(&self, device: &candle_core::Device) -> candle_core::Result<Self> {
        use crate::native_session::tensor_on;
        Ok(Self {
            conv: [
                tensor_on(&self.conv[0], device)?,
                tensor_on(&self.conv[1], device)?,
                tensor_on(&self.conv[2], device)?,
            ],
            s: self.s.on(device)?,
        })
    }

    /// Bytes the state holds.
    pub(super) fn bytes(&self) -> u64 {
        self.conv.iter().map(crate::attention::tensor_bytes).sum::<u64>() + self.s.bytes()
    }
}

#[cfg(feature = "cuda")]
#[derive(Clone)]
struct KdaCudaInputs {
    q: Tensor,
    key: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    conv: [Tensor; 3],
    t: usize,
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn kda_recurrent_cuda(
    q: &Tensor,
    key: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    prev: &Tensor,
    t: usize,
    h: usize,
    d: usize,
) -> Result<(Tensor, Tensor)> {
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use candle_core::cuda_backend::{kernels, WrapErr};
    use candle_core::{CudaStorage, Storage};

    let qc = q.contiguous()?;
    let kc = key.contiguous()?;
    let vc = v.contiguous()?;
    let gc = g.contiguous()?;
    let bc = beta.contiguous()?;
    let pc = prev.contiguous()?;
    let dev = qc.device().as_cuda_device()?;
    let func = dev.get_or_load_func("kda_recurrent_f32", &kernels::GATED_DELTA)?;
    let (qs, ql) = qc.storage_and_layout();
    let (ks, kl) = kc.storage_and_layout();
    let (vs, vl) = vc.storage_and_layout();
    let (gs, gl) = gc.storage_and_layout();
    let (bs, bl) = bc.storage_and_layout();
    let (ps, pl) = pc.storage_and_layout();
    let (
        Storage::Cuda(qs),
        Storage::Cuda(ks),
        Storage::Cuda(vs),
        Storage::Cuda(gs),
        Storage::Cuda(bs),
        Storage::Cuda(ps),
    ) = (&*qs, &*ks, &*vs, &*gs, &*bs, &*ps)
    else {
        candle_core::bail!("expected CUDA f32 storage in kda_recurrent_cuda");
    };
    let qv = qs.as_cuda_slice::<f32>()?.slice(ql.start_offset()..);
    let kv = ks.as_cuda_slice::<f32>()?.slice(kl.start_offset()..);
    let vv = vs.as_cuda_slice::<f32>()?.slice(vl.start_offset()..);
    let gv = gs.as_cuda_slice::<f32>()?.slice(gl.start_offset()..);
    let bv = bs.as_cuda_slice::<f32>()?.slice(bl.start_offset()..);
    let pv = ps.as_cuda_slice::<f32>()?.slice(pl.start_offset()..);
    // SAFETY: kernel writes every element of next[0..h*d*d] and out[0..t*h*d].
    let mut next = unsafe { dev.alloc::<f32>(h * d * d)? };
    let mut out = unsafe { dev.alloc::<f32>(t * h * d)? };
    let cfg = LaunchConfig {
        grid_dim: (u32::try_from(h).map_err(candle_core::Error::wrap)?, 1, 1),
        block_dim: (d.clamp(1, 256) as u32, 1, 1),
        shared_mem_bytes: (3 * d * std::mem::size_of::<f32>()) as u32,
    };
    let mut args = func.builder();
    args.arg(&qv)
        .arg(&kv)
        .arg(&vv)
        .arg(&gv)
        .arg(&bv)
        .arg(&pv)
        .arg(&mut next)
        .arg(&mut out)
        .arg(&t)
        .arg(&h)
        .arg(&d);
    // SAFETY: all slices match [t, h, d] / [t, h] / [h, d, d]; prev and next are disjoint.
    unsafe { args.launch(cfg) }.w()?;
    let next_t = Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(next, dev.clone())),
        candle_core::Shape::from((h, d, d)),
        candle_core::op::BackpropOp::none(),
        false,
    );
    let out_t = Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
        candle_core::Shape::from((t, h, d)),
        candle_core::op::BackpropOp::none(),
        false,
    );
    Ok((next_t, out_t))
}

/// One verification pass's worth of KDA recurrence inputs: the per-token `q`,
/// `k`, `v`, decay `g` and write gate `beta` the gated delta rule consumed,
/// exactly as [`crate::kimi_k3::kda_recurrent_head_into`] read them, plus the
/// pass's *pre-conv* Q/K/V rows so the three conv tails can be rewound too.
///
/// Every field is token-major (`[t, head, head_dim]`, `[t, head]`), so the
/// accepted prefix of a pass is a contiguous slice.
#[derive(Clone, Default)]
struct KdaInputs {
    q: Vec<f32>,
    key: Vec<f32>,
    v: Vec<f32>,
    g: Vec<f32>,
    beta: Vec<f32>,
    /// The pass's pre-conv Q, K and V rows, `[t, inner]` token-major — the rows
    /// each causal conv's window was continued by.
    conv: [Vec<f32>; 3],
    /// Tokens the pass fed.
    t: usize,
}

/// A KDA layer's snapshot of its recurrent state, taken before a
/// multi-token verification pass so a rejected draft can be rolled back.
///
/// The recurrence is *running* state — there is no prefix to rewind to the way
/// an append-only KV cache has one — so a pass that feeds `k + 1` tokens would
/// otherwise leave the delta-rule matrices and the three conv tails advanced
/// past the tokens the target model rejected.
///
/// Restoring the pre-pass state alone is only right when the rollback rejects
/// *every* draft: a partial accept has to keep the tokens that survived, so the
/// snapshot also carries the pass's own recurrence inputs and [`Self::replay`]
/// re-runs the accepted prefix into the restored state, exactly as
/// `quantized_qwen`'s `RecurrentSnapshot` does for its Gated DeltaNet layers.
#[derive(Clone, Default)]
pub struct KdaSnapshot {
    /// The recurrent state as it was *before* the pass.
    pre: Option<KdaState>,
    /// The pass's recurrence inputs, token-major over its tokens.
    inputs: Option<KdaInputs>,
    /// Device-resident copy of the pass's recurrence inputs for CUDA replay.
    #[cfg(feature = "cuda")]
    cuda_inputs: Option<KdaCudaInputs>,
    /// The layer's KDA geometry.  Carried so the restore path — a static method
    /// with no handle on the weights — can replay without one.
    cfg: Option<KdaConfig>,
}

/// Copy head `hh`'s rows of a token-major `[t, h, d]` buffer into `buf`, in
/// time order: the per-head slice the recurrence consumes.
fn gather_head(src: &[f32], hh: usize, t: usize, h: usize, d: usize, buf: &mut Vec<f32>) {
    buf.clear();
    for tok in 0..t {
        let base = (tok * h + hh) * d;
        buf.extend_from_slice(&src[base..base + d]);
    }
}

impl KdaSnapshot {
    /// Roll a KDA layer's recurrent state back to `retained` tokens into the
    /// pass that produced this snapshot.
    ///
    /// A no-op for an unarmed capture (an attention layer of the same model
    /// never fills one).
    pub(super) fn replay(&self, state: &mut Option<KdaState>, retained: usize) -> Result<()> {
        let Some(pre) = &self.pre else {
            return Ok(());
        };
        *state = Some(pre.clone());
        #[cfg(feature = "cuda")]
        if let (Some(inputs), Some(cfg)) = (&self.cuda_inputs, &self.cfg) {
            let kept = retained.min(inputs.t);
            if kept == 0 {
                return Ok(());
            }
            let (h, d) = (cfg.n_head, cfg.head_dim);
            let k1 = cfg.d_conv.saturating_sub(1);
            let slot = state.as_mut().expect("just restored");
            for (c, rows) in inputs.conv.iter().enumerate() {
                let new = rows.narrow(0, 0, kept)?;
                let hist = Tensor::cat(&[&pre.conv[c], &new], 0)?;
                slot.conv[c] = hist.narrow(0, kept, k1)?.contiguous()?;
            }
            let prev_t = match &pre.s {
                KdaMatrix::Cuda(t) => t.clone(),
                KdaMatrix::Host { data, .. } => {
                    Tensor::from_vec(data.clone(), (h, d, d), inputs.q.device())?
                }
            };
            let (next_t, _) = kda_recurrent_cuda(
                &inputs.q.narrow(0, 0, kept)?,
                &inputs.key.narrow(0, 0, kept)?,
                &inputs.v.narrow(0, 0, kept)?,
                &inputs.g.narrow(0, 0, kept)?,
                &inputs.beta.narrow(0, 0, kept)?,
                &prev_t,
                kept,
                h,
                d,
            )?;
            slot.s = KdaMatrix::Cuda(next_t);
            return Ok(());
        }
        let (Some(inputs), Some(cfg)) = (&self.inputs, &self.cfg) else {
            return Ok(());
        };
        let kept = retained.min(inputs.t);
        if kept == 0 {
            return Ok(());
        }
        let (h, d) = (cfg.n_head, cfg.head_dim);
        let inner = cfg.inner();
        let slot = state.as_mut().expect("just restored");
        let k1 = cfg.d_conv.saturating_sub(1);
        for (c, rows) in inputs.conv.iter().enumerate() {
            let new = Tensor::from_vec(
                rows[..kept * inner].to_vec(),
                (kept, inner),
                pre.conv[c].device(),
            )?;
            let hist = Tensor::cat(&[&pre.conv[c], &new], 0)?; // [k - 1 + kept, inner]
            slot.conv[c] = hist.narrow(0, kept, k1)?.contiguous()?;
        }
        let host_s = match &mut slot.s {
            KdaMatrix::Host { data, .. } => data,
            #[cfg(feature = "cuda")]
            KdaMatrix::Cuda(t) => {
                let v = t.flatten_all()?.to_vec1::<f32>()?;
                slot.s = KdaMatrix::Host { data: v, h, d };
                let KdaMatrix::Host { data, .. } = &mut slot.s else { unreachable!() };
                data
            }
        };
        let (mut hq, mut hk, mut hv, mut hg, mut hb) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut out = vec![0f32; kept * d];
        let mut delta = vec![0f32; d];
        type HeadSlices<'a> = (&'a [f32], &'a [f32], &'a [f32], &'a [f32], &'a [f32]);
        for hh in 0..h {
            let (qs, ks, vs, gs, bs): HeadSlices = if kept == 1 {
                (
                    &inputs.q[hh * d..(hh + 1) * d],
                    &inputs.key[hh * d..(hh + 1) * d],
                    &inputs.v[hh * d..(hh + 1) * d],
                    &inputs.g[hh * d..(hh + 1) * d],
                    std::slice::from_ref(&inputs.beta[hh]),
                )
            } else {
                gather_head(&inputs.q, hh, kept, h, d, &mut hq);
                gather_head(&inputs.key, hh, kept, h, d, &mut hk);
                gather_head(&inputs.v, hh, kept, h, d, &mut hv);
                gather_head(&inputs.g, hh, kept, h, d, &mut hg);
                hb.clear();
                hb.extend((0..kept).map(|tok| inputs.beta[tok * h + hh]));
                (&hq, &hk, &hv, &hg, &hb)
            };
            crate::kimi_k3::kda_recurrent_head_into(
                qs,
                ks,
                vs,
                gs,
                bs,
                &mut host_s[hh * d * d..(hh + 1) * d * d],
                kept,
                d,
                d,
                &mut out,
                &mut delta,
            );
        }
        Ok(())
    }
}

/// The Q/K/V projections: separate, or one fused `attn_qkv`.
enum Qkv {
    Split([QMatMul; 3]),
    Fused(QMatMul),
}

/// The output gate's pre-activation: low-rank `g_b(g_a(x))` (Kimi-Linear,
/// GLM-5.3-Flash) or full-rank `ssm_g` (K3).
enum OutGate {
    LowRank(QMatMul, QMatMul),
    Full(QMatMul),
}

/// One KDA layer's weights.
pub(super) struct Kda {
    qkv: Qkv,
    /// Depthwise conv taps per channel, `[inner, d_conv]` (oldest first).
    conv: [Tensor; 3],
    f_a: QMatMul,
    f_b: QMatMul,
    dt_bias: Tensor,
    /// `exp(A_log)` per head (the GGUF stores `−exp(A_log)`).
    a_exp: Tensor,
    beta: QMatMul,
    gate: OutGate,
    o_norm: RmsNorm,
    o: QMatMul,
    cfg: KdaConfig,
}

impl Kda {
    pub(super) fn load<R: Read + Seek>(
        rd: &mut super::Reader<R>,
        p: &str,
        cfg: &KdaConfig,
        rms_eps: f64,
    ) -> Result<Self> {
        let inner = cfg.inner();
        let mut conv = |c: &str| -> Result<Tensor> {
            rd.f32_tensor(&format!("{p}.ssm_conv1d_{c}.weight"))?
                .reshape((inner, cfg.d_conv))
        };
        let conv = [conv("q")?, conv("k")?, conv("v")?];
        let qkv = match rd.qmatmul_if(&format!("{p}.attn_qkv.weight"))? {
            Some(w) => Qkv::Fused(w),
            None => Qkv::Split([
                rd.qmatmul(&format!("{p}.attn_q.weight"))?,
                rd.qmatmul(&format!("{p}.attn_k.weight"))?,
                rd.qmatmul(&format!("{p}.attn_v.weight"))?,
            ]),
        };
        let gate = match rd.qmatmul_if(&format!("{p}.ssm_g.weight"))? {
            Some(g) => OutGate::Full(g),
            None => OutGate::LowRank(
                rd.qmatmul(&format!("{p}.ssm_g_a.weight"))?,
                rd.qmatmul(&format!("{p}.ssm_g_b.weight"))?,
            ),
        };
        Ok(Self {
            qkv,
            conv,
            f_a: rd.qmatmul(&format!("{p}.ssm_f_a.weight"))?,
            f_b: rd.qmatmul(&format!("{p}.ssm_f_b.weight"))?,
            dt_bias: rd.f32_tensor(&format!("{p}.ssm_dt.bias"))?,
            // Kimi-Linear pads it to [1, n_head, 1, 1].
            a_exp: rd.f32_tensor(&format!("{p}.ssm_a"))?.flatten_all()?.neg()?,
            beta: rd.qmatmul(&format!("{p}.ssm_beta.weight"))?,
            gate,
            o_norm: rd.rms_norm(&format!("{p}.ssm_norm.weight"), rms_eps)?,
            o: rd.qmatmul(&format!("{p}.attn_output.weight"))?,
            cfg: cfg.clone(),
        })
    }

    /// Run the layer over `x` (`[1, t, n_embd]`), advancing `state`.
    ///
    /// When `cap` is armed — a verification pass, see
    /// [`crate::native_session::LayerStack::begin_verify`] — the state is cloned
    /// before it advances and the pass's own recurrence inputs are recorded, so
    /// [`KdaSnapshot::replay`] can roll the pass back.
    pub(super) fn forward(
        &self,
        state: &mut Option<KdaState>,
        cap: &mut Option<KdaSnapshot>,
        x: &Tensor,
    ) -> Result<Tensor> {
        let (_, t, _) = x.dims3()?;
        let (h, d, k) = (self.cfg.n_head, self.cfg.head_dim, self.cfg.d_conv);
        let inner = self.cfg.inner();
        let st = match state {
            Some(s) => s,
            None => state.insert(KdaState {
                conv: std::array::from_fn(|_| {
                    Tensor::zeros((k - 1, inner), candle_core::DType::F32, x.device())
                })
                .map(|z| z.expect("zeros")),
                s: {
                    #[cfg(feature = "cuda")]
                    if x.device().is_cuda() {
                        KdaMatrix::Cuda(Tensor::zeros(
                            (h, d, d),
                            candle_core::DType::F32,
                            x.device(),
                        )?)
                    } else {
                        KdaMatrix::Host {
                            data: vec![0f32; h * d * d],
                            h,
                            d,
                        }
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        KdaMatrix::Host {
                            data: vec![0f32; h * d * d],
                            h,
                            d,
                        }
                    }
                },
            }),
        };
        let pre = cap.as_ref().map(|_| st.clone());
        let mut conv_rows: [Vec<f32>; 3] = Default::default();
        #[cfg(feature = "cuda")]
        let mut cuda_conv_tmp: Vec<Tensor> = if cap.is_some() && x.device().is_cuda() {
            Vec::with_capacity(3)
        } else {
            Vec::new()
        };

        // Causal depthwise conv over [history ‖ new], then SiLU.
        let proj: [Tensor; 3] = match &self.qkv {
            Qkv::Split(w) => {
                #[cfg(feature = "cuda")]
                let shared = crate::cuda_fusions::shared_mmvq_qmatmuls(x, [&w[0], &w[1], &w[2]])?;
                #[cfg(not(feature = "cuda"))]
                let shared: Option<[Tensor; 3]> = None;
                match shared {
                    Some(p) => p,
                    None => [w[0].forward(x)?, w[1].forward(x)?, w[2].forward(x)?],
                }
            }
            Qkv::Fused(w) => {
                let y = w.forward(x)?;
                let part = |c: usize| y.narrow(D::Minus1, c * inner, inner);
                [part(0)?, part(1)?, part(2)?]
            }
        };
        let mut qkv = Vec::with_capacity(3);
        for (c, y) in proj.iter().enumerate() {
            let y = y.reshape((t, inner))?;
            if cap.is_some() {
                #[cfg(feature = "cuda")]
                if x.device().is_cuda() {
                    cuda_conv_tmp.push(y.contiguous()?);
                } else {
                    conv_rows[c] = y.flatten_all()?.to_vec1::<f32>()?;
                }
                #[cfg(not(feature = "cuda"))]
                {
                    conv_rows[c] = y.flatten_all()?.to_vec1::<f32>()?;
                }
            }
            let hist = Tensor::cat(&[&st.conv[c], &y], 0)?; // [k - 1 + t, inner]
            let mut out = hist
                .narrow(0, 0, t)?
                .broadcast_mul(&self.conv[c].narrow(1, 0, 1)?.t()?)?;
            for j in 1..k {
                out = (out
                    + hist
                        .narrow(0, j, t)?
                        .broadcast_mul(&self.conv[c].narrow(1, j, 1)?.t()?)?)?;
            }
            st.conv[c] = hist.narrow(0, t, k - 1)?.contiguous()?;
            qkv.push(silu(&out)?.reshape((t, h, d))?);
        }
        // L2-normalise Q and K per head (x / √(Σx² + eps)); fold the 1/√d
        // query scale in.
        let eps = self.cfg.l2_eps;
        let l2 = |x: &Tensor| x.broadcast_div(&(x.sqr()?.sum_keepdim(D::Minus1)? + eps)?.sqrt()?);
        let q = (l2(&qkv[0])? / (d as f64).sqrt())?;
        let key = l2(&qkv[1])?;
        let v = &qkv[2];

        // Per-channel decay gate (log space) and per-head write strength.
        let a = self
            .f_b
            .forward(&self.f_a.forward(x)?)?
            .reshape((t, inner))?
            .broadcast_add(&self.dt_bias)?;
        let a = a.reshape((t, h, d))?;
        let g = match self.cfg.lower_bound {
            Some(lb) => crate::kimi_k3::kda_gate(&a, &self.a_exp, lb)?,
            None => crate::moe::softplus(&a)?.broadcast_mul(&self.a_exp.neg()?.reshape((h, 1))?)?,
        };
        let beta = sigmoid(&self.beta.forward(x)?.reshape((t, h))?)?;

        #[cfg(feature = "cuda")]
        let o = if x.device().is_cuda() && d <= 2048 {
            if let (Some(pre), Some(cap)) = (pre, cap.as_mut()) {
                let c0 = cuda_conv_tmp.remove(0);
                let c1 = cuda_conv_tmp.remove(0);
                let c2 = cuda_conv_tmp.remove(0);
                *cap = KdaSnapshot {
                    pre: Some(pre),
                    inputs: None,
                    cuda_inputs: Some(KdaCudaInputs {
                        q: q.contiguous()?,
                        key: key.contiguous()?,
                        v: v.contiguous()?,
                        g: g.contiguous()?,
                        beta: beta.contiguous()?,
                        conv: [c0, c1, c2],
                        t,
                    }),
                    cfg: Some(self.cfg.clone()),
                };
            }
            let prev_t = match &st.s {
                KdaMatrix::Cuda(s_t) => s_t.clone(),
                KdaMatrix::Host { data, .. } => {
                    Tensor::from_vec(data.clone(), (h, d, d), x.device())?
                }
            };
            let (next_t, o_t) = kda_recurrent_cuda(&q, &key, v, &g, &beta, &prev_t, t, h, d)?;
            st.s = KdaMatrix::Cuda(next_t);
            o_t
        } else {
            type HeadSlices<'a> =
                (&'a [f32], &'a [f32], &'a [f32], &'a [f32], &'a [f32], &'a mut [f32]);
            let flat = |x: &Tensor| -> Result<Vec<f32>> { x.flatten_all()?.to_vec1() };
            let (q, key, v, g) = (flat(&q)?, flat(&key)?, flat(v)?, flat(&g)?);
            let beta = flat(&beta)?;
            if let (Some(pre), Some(cap)) = (pre, cap.as_mut()) {
                *cap = KdaSnapshot {
                    pre: Some(pre),
                    inputs: Some(KdaInputs {
                        q: q.clone(),
                        key: key.clone(),
                        v: v.clone(),
                        g: g.clone(),
                        beta: beta.clone(),
                        conv: std::mem::take(&mut conv_rows),
                        t,
                    }),
                    cuda_inputs: None,
                    cfg: Some(self.cfg.clone()),
                };
            }
            let host_s = match &mut st.s {
                KdaMatrix::Host { data, .. } => data,
                KdaMatrix::Cuda(s_t) => {
                    let sv = s_t.flatten_all()?.to_vec1::<f32>()?;
                    st.s = KdaMatrix::Host { data: sv, h, d };
                    let KdaMatrix::Host { data, .. } = &mut st.s else { unreachable!() };
                    data
                }
            };
            let mut o = vec![0f32; t * h * d];
            let mut delta = vec![0f32; d];
            let mut hq: Vec<f32> = Vec::new();
            let mut hk: Vec<f32> = Vec::new();
            let mut hv: Vec<f32> = Vec::new();
            let mut hg: Vec<f32> = Vec::new();
            let mut hb: Vec<f32> = Vec::new();
            let mut ho: Vec<f32> = Vec::new();
            for hh in 0..h {
                let (qs, ks, vs, gs, bs, os): HeadSlices =
                    if t == 1 {
                        (
                            &q[hh * d..(hh + 1) * d],
                            &key[hh * d..(hh + 1) * d],
                            &v[hh * d..(hh + 1) * d],
                            &g[hh * d..(hh + 1) * d],
                            std::slice::from_ref(&beta[hh]),
                            &mut o[hh * d..(hh + 1) * d],
                        )
                    } else {
                        gather_head(&q, hh, t, h, d, &mut hq);
                        gather_head(&key, hh, t, h, d, &mut hk);
                        gather_head(&v, hh, t, h, d, &mut hv);
                        gather_head(&g, hh, t, h, d, &mut hg);
                        hb.clear();
                        hb.extend((0..t).map(|tok| beta[tok * h + hh]));
                        ho.clear();
                        ho.resize(t * d, 0.0);
                        (&hq, &hk, &hv, &hg, &hb, &mut ho)
                    };
                crate::kimi_k3::kda_recurrent_head_into(
                    qs,
                    ks,
                    vs,
                    gs,
                    bs,
                    &mut host_s[hh * d * d..(hh + 1) * d * d],
                    t,
                    d,
                    d,
                    os,
                    &mut delta,
                );
                if t > 1 {
                    for tok in 0..t {
                        let base = (tok * h + hh) * d;
                        o[base..base + d].copy_from_slice(&ho[tok * d..(tok + 1) * d]);
                    }
                }
            }
            Tensor::from_vec(o, (t, h, d), x.device())?
        };
        #[cfg(not(feature = "cuda"))]
        let o = {
            type HeadSlices<'a> =
                (&'a [f32], &'a [f32], &'a [f32], &'a [f32], &'a [f32], &'a mut [f32]);
            let flat = |x: &Tensor| -> Result<Vec<f32>> { x.flatten_all()?.to_vec1() };
            let (q, key, v, g) = (flat(&q)?, flat(&key)?, flat(v)?, flat(&g)?);
            let beta = flat(&beta)?;
            if let (Some(pre), Some(cap)) = (pre, cap.as_mut()) {
                *cap = KdaSnapshot {
                    pre: Some(pre),
                    inputs: Some(KdaInputs {
                        q: q.clone(),
                        key: key.clone(),
                        v: v.clone(),
                        g: g.clone(),
                        beta: beta.clone(),
                        conv: std::mem::take(&mut conv_rows),
                        t,
                    }),
                    cfg: Some(self.cfg.clone()),
                };
            }
            let KdaMatrix::Host { data: host_s, .. } = &mut st.s;
            let mut o = vec![0f32; t * h * d];
            let mut delta = vec![0f32; d];
            let mut hq: Vec<f32> = Vec::new();
            let mut hk: Vec<f32> = Vec::new();
            let mut hv: Vec<f32> = Vec::new();
            let mut hg: Vec<f32> = Vec::new();
            let mut hb: Vec<f32> = Vec::new();
            let mut ho: Vec<f32> = Vec::new();
            for hh in 0..h {
                let (qs, ks, vs, gs, bs, os): HeadSlices =
                    if t == 1 {
                        (
                            &q[hh * d..(hh + 1) * d],
                            &key[hh * d..(hh + 1) * d],
                            &v[hh * d..(hh + 1) * d],
                            &g[hh * d..(hh + 1) * d],
                            std::slice::from_ref(&beta[hh]),
                            &mut o[hh * d..(hh + 1) * d],
                        )
                    } else {
                        gather_head(&q, hh, t, h, d, &mut hq);
                        gather_head(&key, hh, t, h, d, &mut hk);
                        gather_head(&v, hh, t, h, d, &mut hv);
                        gather_head(&g, hh, t, h, d, &mut hg);
                        hb.clear();
                        hb.extend((0..t).map(|tok| beta[tok * h + hh]));
                        ho.clear();
                        ho.resize(t * d, 0.0);
                        (&hq, &hk, &hv, &hg, &hb, &mut ho)
                    };
                crate::kimi_k3::kda_recurrent_head_into(
                    qs,
                    ks,
                    vs,
                    gs,
                    bs,
                    &mut host_s[hh * d * d..(hh + 1) * d * d],
                    t,
                    d,
                    d,
                    os,
                    &mut delta,
                );
                if t > 1 {
                    for tok in 0..t {
                        let base = (tok * h + hh) * d;
                        o[base..base + d].copy_from_slice(&ho[tok * d..(tok + 1) * d]);
                    }
                }
            }
            Tensor::from_vec(o, (t, h, d), x.device())?
        };

        // RMSNorm(o) · σ(g(x)), then the output projection.
        let gate = match &self.gate {
            OutGate::LowRank(a, b) => b.forward(&a.forward(x)?)?,
            OutGate::Full(g) => g.forward(x)?,
        }
        .reshape((t, h, d))?;
        let o = (self.o_norm.forward(&o)? * sigmoid(&gate)?)?.reshape((1, t, inner))?;
        self.o.forward(&o)
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    #[test]
    fn kda_recurrent_cuda_matches_cpu_prefill_decode_and_snapshot_replay() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let (h, d, t_pre) = (4usize, 16usize, 5usize);
        let mk = |shape: &[usize], seed: f32| -> Result<Tensor> {
            let n: usize = shape.iter().product();
            let v: Vec<f32> = (0..n)
                .map(|i| ((i as f32) * 0.173 + seed).sin() * 0.4)
                .collect();
            Tensor::from_vec(v, shape, &Device::Cpu)
        };
        let q = mk(&[t_pre, h, d], 1.0)?;
        let k = mk(&[t_pre, h, d], 2.0)?;
        let v = mk(&[t_pre, h, d], 3.0)?;
        let g = (mk(&[t_pre, h, d], 4.0)? - 0.8)?;
        let beta = (mk(&[t_pre, h], 5.0)?.abs()? * 0.5)?;
        let init = mk(&[h, d, d], 6.0)?;

        let run_cpu = |len: usize| -> Result<(Vec<f32>, Vec<f32>)> {
            let qv = q.flatten_all()?.to_vec1::<f32>()?;
            let kv = k.flatten_all()?.to_vec1::<f32>()?;
            let vv = v.flatten_all()?.to_vec1::<f32>()?;
            let gv = g.flatten_all()?.to_vec1::<f32>()?;
            let bv = beta.flatten_all()?.to_vec1::<f32>()?;
            let mut s = init.flatten_all()?.to_vec1::<f32>()?;
            let mut o = vec![0f32; len * h * d];
            let mut delta = vec![0f32; d];
            let (mut hq, mut hk, mut hv, mut hg, mut hb, mut ho) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for hh in 0..h {
                gather_head(&qv, hh, len, h, d, &mut hq);
                gather_head(&kv, hh, len, h, d, &mut hk);
                gather_head(&vv, hh, len, h, d, &mut hv);
                gather_head(&gv, hh, len, h, d, &mut hg);
                hb.clear();
                hb.extend((0..len).map(|tok| bv[tok * h + hh]));
                ho.clear();
                ho.resize(len * d, 0.0);
                crate::kimi_k3::kda_recurrent_head_into(
                    &hq, &hk, &hv, &hg, &hb, &mut s[hh * d * d..(hh + 1) * d * d], len, d, d, &mut ho, &mut delta,
                );
                for tok in 0..len {
                    let base = (tok * h + hh) * d;
                    o[base..base + d].copy_from_slice(&ho[tok * d..(tok + 1) * d]);
                }
            }
            Ok((s, o))
        };

        let (want_s5, want_o5) = run_cpu(t_pre)?;
        let (want_s3, _) = run_cpu(3)?;

        let qg = q.to_device(&dev)?;
        let kg = k.to_device(&dev)?;
        let vg = v.to_device(&dev)?;
        let gg = g.to_device(&dev)?;
        let bg = beta.to_device(&dev)?;
        let init_g = init.to_device(&dev)?;

        let (got_s5, got_o5) = kda_recurrent_cuda(&qg, &kg, &vg, &gg, &bg, &init_g, t_pre, h, d)?;
        for (label, got, want) in [
            ("state5", got_s5.flatten_all()?.to_vec1::<f32>()?, want_s5),
            ("out5", got_o5.flatten_all()?.to_vec1::<f32>()?, want_o5),
        ] {
            for (i, (&a, &b)) in got.iter().zip(&want).enumerate() {
                assert!((a - b).abs() < 1e-5, "{label}[{i}]: cuda={a} cpu={b}");
            }
        }

        let conv0: [Tensor; 3] = std::array::from_fn(|_| Tensor::zeros((2, h * d), DType::F32, &dev).unwrap());
        let conv_in: [Tensor; 3] = std::array::from_fn(|_| Tensor::zeros((t_pre, h * d), DType::F32, &dev).unwrap());
        let pre_state = KdaState {
            conv: conv0,
            s: KdaMatrix::Cuda(init_g.clone()),
        };
        let snap = KdaSnapshot {
            pre: Some(pre_state),
            inputs: None,
            cuda_inputs: Some(KdaCudaInputs {
                q: qg,
                key: kg,
                v: vg,
                g: gg,
                beta: bg,
                conv: conv_in,
                t: t_pre,
            }),
            cfg: Some(KdaConfig {
                n_head: h,
                head_dim: d,
                d_conv: 3,
                lower_bound: None,
                l2_eps: 1e-6,
            }),
        };
        let mut st = Some(KdaState {
            conv: std::array::from_fn(|_| Tensor::zeros((2, h * d), DType::F32, &dev).unwrap()),
            s: KdaMatrix::Cuda(got_s5),
        });
        snap.replay(&mut st, 3)?;
        let KdaMatrix::Cuda(ref s3_t) = st.as_ref().unwrap().s else { unreachable!() };
        for (i, (&a, &b)) in s3_t.flatten_all()?.to_vec1::<f32>()?.iter().zip(&want_s3).enumerate() {
            assert!((a - b).abs() < 1e-5, "replay3[{i}]: cuda={a} cpu={b}");
        }
        snap.replay(&mut st, 0)?;
        let KdaMatrix::Cuda(ref s0_t) = st.as_ref().unwrap().s else { unreachable!() };
        assert_eq!(
            s0_t.flatten_all()?.to_vec1::<f32>()?,
            init.flatten_all()?.to_vec1::<f32>()?,
            "zero-accept rollback must leave initial state unmutated"
        );
        // Verify Host -> Cuda -> Host round-trip through KdaState::on preserves shape and data.
        let host_init = KdaState {
            conv: std::array::from_fn(|_| Tensor::zeros((2, h * d), DType::F32, &Device::Cpu).unwrap()),
            s: KdaMatrix::Host {
                data: init.flatten_all()?.to_vec1::<f32>()?,
                h,
                d,
            },
        };
        let on_gpu = host_init.on(&dev)?;
        let KdaMatrix::Cuda(ref gpu_s) = on_gpu.s else { unreachable!() };
        assert_eq!(gpu_s.dims(), &[h, d, d]);
        let back_host = on_gpu.on(&Device::Cpu)?;
        let KdaMatrix::Host { data: ref back_v, h: bh, d: bd } = back_host.s else { unreachable!() };
        assert_eq!((bh, bd), (h, d));
        assert_eq!(back_v, &init.flatten_all()?.to_vec1::<f32>()?);
        Ok(())
    }
}
