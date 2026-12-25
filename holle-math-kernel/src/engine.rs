//! Inference engine: morphogenesis, layer scheduling, attention/GQA and the
//! Rydberg-blocked SwiGLU FFN. All numeric work is delegated to `tiers`.

use crate::amp_pool::AmpPool;
use crate::kv_cache::HolleKvCache;
use crate::cpu_caps;
use crate::liquid_tetra::{
    resolve_cluster_nodes, rmsnorm, rope_inplace, rydberg_block, rydberg_layer_scale,
    softmax_inplace, swiglu, ColumnLayout, EngineConfig, EngineError, LayerLayout, MatrixLayout,
    ModelLayout, ModelSpec, RydbergConfig, TensorRef,
};
use crate::os::{now_ns, AlignedBytes};
use crate::scalar_math::sqrt_f32;
use crate::tiers;
use alloc::vec;

/// Wrapper that lets disjoint raw pointers cross the lock-free pool boundary.
struct SyncPtr<T>(*mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}
impl<T> Copy for SyncPtr<T> {}
impl<T> Clone for SyncPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> SyncPtr<T> {
    #[inline]
    fn get(&self) -> *mut T {
        self.0
    }
}

/// Per-forward metrics returned by [`Engine::forward`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ForwardStats {
    pub seq_len: u32,
    pub layers: u32,
    /// Dense-equivalent multiply-accumulate operations of the whole pass.
    pub total_macs: u64,
    /// Base (non-apex) SwiGLU branches evaluated by Rydberg.
    pub rydberg_candidates: u64,
    /// Base branches switched off by the Rydberg mask.
    pub rydberg_blocked: u64,
    /// Tetrahedra whose apex was renormalised (non-zero dropped energy).
    pub rydberg_renorm_events: u64,
    /// Down-projection MACs actually skipped.
    pub rydberg_down_macs_saved: u64,
    /// `blocked / candidates` (0..1).
    pub rydberg_sparsity_ratio: f32,
    /// `down_macs_saved / total_macs` (0..1).
    pub rydberg_ops_saved_ratio: f32,
    /// Wall time measured inside `forward` with the monotonic OS clock.
    pub elapsed_ns: u64,
}

/// Molded inference engine. Holds one packed, 64-byte aligned weight arena.
pub struct Engine {
    pub(crate) layout: ModelLayout,
    pub(crate) storage: AlignedBytes,
    /// Offset in f32 elements from `storage` to the packed weight arena.
    /// 0 for freshly molded engines, 1024 (byte 4096) for zero-copy caches.
    pub(crate) arena_base_floats: usize,
    pub(crate) pool: AmpPool,
    pub(crate) caps: cpu_caps::CpuCaps,
    pub(crate) config: EngineConfig,
}

impl core::fmt::Debug for Engine {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Engine")
            .field("spec", &self.layout.spec)
            .field("nodes", &self.layout.nodes)
            .field("tier", &self.caps.compute_tier())
            .field("threads", &self.pool.threads())
            .field("arena_base_floats", &self.arena_base_floats)
            .field("rydberg", &self.config.rydberg)
            .finish()
    }
}

impl Engine {
    /// Receives a guest model, detects hardware at runtime, molds the liquid
    /// tetrahedral mesh and packs all tensors (Llama/Qwen/GQA agnostic).
    pub fn mold(
        spec: ModelSpec,
        weights: &[f32],
        config: EngineConfig,
    ) -> Result<Self, EngineError> {
        let mut caps = cpu_caps::detect();
        if let Some(t) = config.tier_override {
            if t > caps.compute_tier() {
                return Err(EngineError::UnsupportedTier);
            }
            caps.tier = t.as_u32();
            caps.nodes_per_cluster =
                cpu_caps::choose_cluster_nodes(t, caps.l1d_bytes, caps.l2_bytes);
        }
        let nodes = resolve_cluster_nodes(
            caps.compute_tier(),
            caps.l1d_bytes,
            caps.l2_bytes,
            config.cluster_override,
        )?;
        caps.nodes_per_cluster = nodes as u32;
        if let Some(n) = config.cluster_override {
            if n as usize != nodes {
                return Err(EngineError::InvalidConfig);
            }
        }

        let layout = ModelLayout::plan(spec, nodes)?;
        if weights.len() != layout.blob_floats {
            return Err(EngineError::WeightsSizeMismatch);
        }
        let mut storage =
            AlignedBytes::zeroed(layout.total_bytes, 64).ok_or(EngineError::AllocationFailed)?;
        layout.pack(weights, &mut storage)?;
        Self::from_parts_at(layout, caps, storage, 0, config)
    }

    /// Builds an engine from an already validated layout + arena (used by the
    /// zero-copy `.holle_tetra` cache loader; `arena_base_floats` is 0 for a
    /// fresh mold and 1024 when the arena starts after the 4096-byte header).
    pub(crate) fn from_parts_at(
        layout: ModelLayout,
        caps: cpu_caps::CpuCaps,
        storage: AlignedBytes,
        arena_base_floats: usize,
        config: EngineConfig,
    ) -> Result<Self, EngineError> {
        let requested = if config.threads == 0 {
            caps.physical_cores as usize
        } else {
            config.threads as usize
        };
        let scratch_floats = layout.out_h.max(layout.hidden);
        let pool = AmpPool::new(requested, scratch_floats);
        let mut cfg = config;
        cfg.threads = pool.threads() as u32;
        Ok(Self {
            layout,
            storage,
            arena_base_floats,
            pool,
            caps,
            config: cfg,
        })
    }

    #[inline]
    fn tensor_ptr(&self, offset_floats: usize) -> *const f32 {
        self.storage.f32_ptr(self.arena_base_floats + offset_floats)
    }

    #[inline]
    pub(crate) fn tensor_slice(&self, tref: TensorRef) -> &[f32] {
        unsafe {
            self.storage
                .f32_slice(self.arena_base_floats + tref.offset, tref.len)
        }
    }

    pub fn caps(&self) -> &cpu_caps::CpuCaps {
        &self.caps
    }

    pub fn layout(&self) -> &ModelLayout {
        &self.layout
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    pub fn threads(&self) -> usize {
        self.pool.threads()
    }

    /// Reconfigures Rydberg blocking without re-molding or reloading weights.
    /// Every participant is idle between forwards, so this is race-free.
    pub fn set_rydberg(&mut self, cfg: RydbergConfig) -> Result<(), EngineError> {
        if !cfg.base_threshold.is_finite()
            || !cfg.conservative_scale.is_finite()
            || !cfg.aggressive_scale.is_finite()
            || cfg.base_threshold < 0.0
            || cfg.conservative_scale < 0.0
            || cfg.aggressive_scale < 0.0
        {
            return Err(EngineError::InvalidConfig);
        }
        self.config.rydberg = cfg;
        Ok(())
    }

    /// Packed arena bytes (without cache header/padding), exposed for cache
    /// serialization.
    pub fn arena_bytes(&self) -> &[u8] {
        let start = self.arena_base_floats * 4;
        let end = start + self.layout.total_bytes;
        &self.storage.as_slice()[start..end]
    }

    /// Batched dense tetrahedral row matvec across all sequence positions:
    /// `y_rows[t][0..padded_rows] = W * x_rows[t] (+ bias)`.
    ///
    /// Work is partitioned across the lock-free pool at cluster granularity;
    /// every output node is written by exactly one participant, so results are
    /// bit-identical regardless of participant count.
    fn matvec_batch(&self, m: &MatrixLayout, x_rows: &[f32], seq: usize, y_rows: &mut [f32]) {
        let stride = m.padded_cols;
        let out_stride = m.padded_rows;
        debug_assert!(x_rows.len() >= seq * stride);
        debug_assert!(y_rows.len() >= seq * out_stride);
        let nodes = self.layout.nodes;
        let clusters = out_stride / nodes;
        let total = seq * clusters;
        if total == 0 {
            return;
        }
        let tier = self.caps.compute_tier();
        let data = SyncPtr(self.tensor_ptr(m.data.offset) as *mut f32);
        let bias = SyncPtr(match m.bias {
            Some(b) => self.tensor_ptr(b.offset) as *mut f32,
            None => core::ptr::null_mut(),
        });
        let xp = SyncPtr(x_rows.as_ptr() as *mut f32);
        let yp = SyncPtr(y_rows.as_mut_ptr());
        self.pool.run(total, move |_w, start, end, _scratch| {
            for g in start..end {
                let t = g / clusters;
                let c = g - t * clusters;
                let r0 = c * nodes;
                let x_t = unsafe { xp.get().add(t * stride) };
                let dst = unsafe { yp.get().add(t * out_stride + r0) };
                let w_row = unsafe { data.get().add(r0 * stride) };
                let bias_arg = if bias.get().is_null() {
                    core::ptr::null()
                } else {
                    unsafe { bias.get().add(r0) as *const f32 }
                };
                unsafe {
                    tiers::matvec_rows(tier, w_row, stride, nodes, stride, x_t, bias_arg, dst);
                }
            }
        });
    }

    /// Batched FFN down projection + bias + residual update over all tokens.
    ///
    /// `h_all` holds one SwiGLU hidden vector per token (stride `h_stride`);
    /// when `counts` is `Some`, each token uses its compacted Rydberg active
    /// column list stored at the same stride in `indices_all`. Tokens are
    /// independent, so they are distributed across participants with no
    /// cross-worker reduction and bit-identical results for any thread count.
    #[allow(clippy::too_many_arguments)]
    fn down_batch(
        &self,
        layer: &LayerLayout,
        h_all: &[f32],
        h_stride: usize,
        indices_all: &[u32],
        counts: Option<&[usize]>,
        x_all: &mut [f32],
        hidden: usize,
        seq: usize,
    ) {
        let wd: &ColumnLayout = &layer.wd;
        let out_stride = wd.out_stride;
        let padded_cols = wd.padded_cols;
        let tier = self.caps.compute_tier();
        let data = SyncPtr(self.tensor_ptr(wd.data.offset) as *mut f32);
        let bias = SyncPtr(match wd.bias {
            Some(b) => self.tensor_ptr(b.offset) as *mut f32,
            None => core::ptr::null_mut(),
        });
        let hp = SyncPtr(h_all.as_ptr() as *mut f32);
        let idx = SyncPtr(indices_all.as_ptr() as *mut u32);
        let xp = SyncPtr(x_all.as_mut_ptr());
        let counts_ptr = SyncPtr(
            counts
                .map(|c| c.as_ptr() as *mut usize)
                .unwrap_or(core::ptr::null_mut()),
        );
        let sparse = counts.is_some();
        self.pool.run(seq, move |_w, start, end, scratch| {
            let y = &mut scratch[..out_stride];
            for t in start..end {
                y.fill(0.0);
                let h_t = unsafe { hp.get().add(t * h_stride) };
                unsafe {
                    if sparse {
                        let count = *counts_ptr.get().add(t);
                        let idx_t = idx.get().add(t * h_stride);
                        tiers::down_accumulate(
                            tier,
                            data.get(),
                            out_stride,
                            h_t,
                            idx_t,
                            count,
                            y.as_mut_ptr(),
                        );
                    } else {
                        tiers::down_accumulate_range(
                            tier,
                            data.get(),
                            out_stride,
                            h_t,
                            0,
                            padded_cols,
                            y.as_mut_ptr(),
                        );
                    }
                    let x_t = xp.get().add(t * hidden);
                    let has_bias = !bias.get().is_null();
                    for o in 0..hidden {
                        let mut val = y[o];
                        if has_bias {
                            val += *bias.get().add(o);
                        }
                        *x_t.add(o) += val;
                    }
                }
            }
        });
    }

    /// Incremental single-token forward pass using a persistent KV cache.
    ///
    /// It computes only Q/K/V for `token_id`, stores K/V at `pos`, performs
    /// causal GQA attention over positions `0..=pos`, and executes the residual,
    /// FFN/SwiGLU and LM-head paths for this token.
    pub fn forward_step(
        &self,
        kv: &mut HolleKvCache,
        token_id: u32,
        pos: usize,
        logits_out: &mut [f32],
    ) -> Result<ForwardStats, EngineError> {
        let t_start = now_ns();
        let spec = self.layout.spec;
        let h = self.layout.hidden;
        let kv_width = self.layout.kv;
        let v = spec.vocab_size as usize;
        let nh = spec.num_heads as usize;
        let nkv = spec.num_kv_heads as usize;
        let d = spec.head_dim as usize;
        let inter = self.layout.intermediate;
        let layers = spec.num_layers as usize;
        let eps = spec.rms_eps;
        let theta = spec.rope_theta;

        if pos >= spec.max_seq_len as usize
            || pos >= kv.max_seq_len
            || kv.num_layers != layers
            || kv.num_kv_heads != nkv
            || kv.head_dim != d
        {
            return Err(EngineError::SequenceTooLong);
        }
        if (token_id as usize) >= v {
            return Err(EngineError::InvalidToken);
        }
        if logits_out.len() < v {
            return Err(EngineError::OutputTooSmall);
        }

        let tier = self.caps.compute_tier();
        let mut x = vec![0.0f32; h];
        let embed = self.tensor_slice(self.layout.token_embedding);
        x.copy_from_slice(&embed[token_id as usize * h..(token_id as usize + 1) * h]);

        let mut q = vec![0.0f32; h];
        let mut k_local = vec![0.0f32; kv_width];
        let mut v_local = vec![0.0f32; kv_width];
        let mut xn = vec![0.0f32; h];
        let mut gate = vec![0.0f32; self.layout.pr_i];
        let mut up = vec![0.0f32; self.layout.pr_i];
        let mut hffn = vec![0.0f32; self.layout.pr_i];
        let mut indices = vec![0u32; self.layout.pr_i];
        let mut scores = vec![0.0f32; pos + 1];
        let mut attn = vec![0.0f32; h];

        let inv_sqrt_d = 1.0 / sqrt_f32(d as f32);
        let ln_theta = if theta > 0.0 { crate::scalar_math::ln_f32(theta) } else { 0.0 };
        let half = d / 2;
        let group = nh / nkv;

        let mut candidates = 0u64;
        let mut blocked = 0u64;
        let mut renorm_events = 0u64;
        let rcfg = self.config.rydberg;
        let sparse = rcfg.enabled != 0;

        for (layer_idx, layer) in self.layout.layers.iter().enumerate() {
            let attn_norm = self.tensor_slice(layer.attn_norm);
            rmsnorm(tier, &x, attn_norm, &mut xn, eps);

            // Wq x + bias
            unsafe {
                let data = self.tensor_ptr(layer.wq.data.offset);
                let bias = match layer.wq.bias {
                    Some(b) => self.tensor_ptr(b.offset),
                    None => core::ptr::null(),
                };
                for r in 0..h {
                    let mut acc = if bias.is_null() { 0.0 } else { *bias.add(r) };
                    let row = data.add(r * layer.wq.padded_cols);
                    for c in 0..h { acc += *row.add(c) * xn[c]; }
                    q[r] = acc;
                }

                // Wk x + bias
                let data_k = self.tensor_ptr(layer.wk.data.offset);
                let bias_k = match layer.wk.bias {
                    Some(b) => self.tensor_ptr(b.offset),
                    None => core::ptr::null(),
                };
                for r in 0..kv_width {
                    let mut acc = if bias_k.is_null() { 0.0 } else { *bias_k.add(r) };
                    let row = data_k.add(r * layer.wk.padded_cols);
                    for c in 0..h { acc += *row.add(c) * xn[c]; }
                    k_local[r] = acc;
                }

                // Wv x + bias
                let data_v = self.tensor_ptr(layer.wv.data.offset);
                let bias_v = match layer.wv.bias {
                    Some(b) => self.tensor_ptr(b.offset),
                    None => core::ptr::null(),
                };
                for r in 0..kv_width {
                    let mut acc = if bias_v.is_null() { 0.0 } else { *bias_v.add(r) };
                    let row = data_v.add(r * layer.wv.padded_cols);
                    for c in 0..h { acc += *row.add(c) * xn[c]; }
                    v_local[r] = acc;
                }
            }

            // RoPE half-split at the exact position.
            for head in 0..nh {
                let base = head * d;
                for i in 0..half {
                    let inv_freq = crate::scalar_math::exp_f32(-((2.0 * i as f32) / d as f32) * ln_theta);
                    let angle = pos as f32 * inv_freq;
                    let (s, c) = crate::scalar_math::sin_cos_f32(angle);
                    let a = q[base + i];
                    let b = q[base + i + half];
                    q[base + i] = a * c - b * s;
                    q[base + i + half] = b * c + a * s;
                }
            }
            for kv_head in 0..nkv {
                let base = kv_head * d;
                for i in 0..half {
                    let inv_freq = crate::scalar_math::exp_f32(-((2.0 * i as f32) / d as f32) * ln_theta);
                    let angle = pos as f32 * inv_freq;
                    let (s, c) = crate::scalar_math::sin_cos_f32(angle);
                    let a = k_local[base + i];
                    let b = k_local[base + i + half];
                    k_local[base + i] = a * c - b * s;
                    k_local[base + i + half] = b * c + a * s;
                }
            }

            // Store K/V at this position, including prefix positions.
            for kv_head in 0..nkv {
                let base = kv_head * d;
                let dst = kv.layer_head_pos(layer_idx, kv_head, pos);
                kv.k[dst..dst + d].copy_from_slice(&k_local[base..base + d]);
                kv.v[dst..dst + d].copy_from_slice(&v_local[base..base + d]);
            }

            attn.fill(0.0);
            for head in 0..nh {
                let kv_head = head / group;
                let qoff = head * d;
                for s in 0..=pos {
                    let koff = kv.layer_head_pos(layer_idx, kv_head, s);
                    let mut dot = 0.0f32;
                    for j in 0..d {
                        dot += q[qoff + j] * kv.k[koff + j];
                    }
                    scores[s] = dot * inv_sqrt_d;
                }
                softmax_inplace(tier, &mut scores[..=pos]);
                let outoff = head * d;
                for j in 0..d {
                    let mut acc = 0.0f32;
                    for s in 0..=pos {
                        let voff = kv.layer_head_pos(layer_idx, kv_head, s);
                        acc += scores[s] * kv.v[voff + j];
                    }
                    attn[outoff + j] = acc;
                }
            }

            // Wo attn + residual.
            unsafe {
                for r in 0..h {
                    let mut acc = 0.0;
                    let row = self.tensor_ptr(layer.wo.data.offset).add(r * layer.wo.padded_cols);
                    for c in 0..h { acc += *row.add(c) * attn[c]; }
                    if let Some(b) = layer.wo.bias {
                        acc += *self.tensor_ptr(b.offset).add(r);
                    }
                    x[r] += acc;
                }
            }

            // FFN norm.
            let ffn_norm = self.tensor_slice(layer.ffn_norm);
            rmsnorm(tier, &x, ffn_norm, &mut xn, eps);

            // Gate and up projections.
            unsafe {
                for r in 0..inter {
                    let mut g = 0.0;
                    let grow = self.tensor_ptr(layer.wg.data.offset).add(r * layer.wg.padded_cols);
                    for c in 0..h { g += *grow.add(c) * xn[c]; }
                    if let Some(b) = layer.wg.bias { g += *self.tensor_ptr(b.offset).add(r); }
                    gate[r] = g;

                    let mut u = 0.0;
                    let urow = self.tensor_ptr(layer.wu.data.offset).add(r * layer.wu.padded_cols);
                    for c in 0..h { u += *urow.add(c) * xn[c]; }
                    if let Some(b) = layer.wu.bias { u += *self.tensor_ptr(b.offset).add(r); }
                    up[r] = u;
                }
            }
            swiglu(tier, &gate[..inter], &up[..inter], &mut hffn[..inter]);

            if sparse {
                let sum_sq = tiers::sum_squares(tier, &hffn[..inter]);
                let rms_h = sqrt_f32(sum_sq / inter as f32);
                let layer_scale = rydberg_layer_scale(layer_idx, layers, &rcfg);
                let thr = (rcfg.base_threshold.max(0.0) * layer_scale.max(0.0)) * rms_h;
                let (count, rs) = rydberg_block(tier, &mut hffn, inter, thr, &mut indices);
                candidates += rs.candidates as u64;
                blocked += rs.blocked as u64;
                renorm_events += rs.renorm_events as u64;

                // Sparse column-major down projection.
                let wd = &layer.wd;
                unsafe {
                    for o in 0..h {
                        let mut acc = 0.0;
                        for ci in 0..count {
                            let c = indices[ci] as usize;
                            if c >= inter { continue; }
                            acc += *self.tensor_ptr(wd.data.offset).add(c * wd.out_stride + o) * hffn[c];
                        }
                        if let Some(b) = wd.bias { acc += *self.tensor_ptr(b.offset).add(o); }
                        x[o] += acc;
                    }
                }
            } else {
                candidates += (inter - (inter + 3) / 4) as u64;
                unsafe {
                    for o in 0..h {
                        let mut acc = 0.0;
                        let wd = &layer.wd;
                        for c in 0..inter {
                            acc += *self.tensor_ptr(wd.data.offset).add(c * wd.out_stride + o) * hffn[c];
                        }
                        if let Some(b) = wd.bias { acc += *self.tensor_ptr(b.offset).add(o); }
                        x[o] += acc;
                    }
                }
            }
        }

        let final_norm = self.tensor_slice(self.layout.final_norm);
        rmsnorm(tier, &x, final_norm, &mut xn, eps);
        unsafe {
            for r in 0..v {
                let mut acc = 0.0;
                let row = self.tensor_ptr(self.layout.lm_head.data.offset).add(r * self.layout.lm_head.padded_cols);
                for c in 0..h { acc += *row.add(c) * xn[c]; }
                if let Some(b) = self.layout.lm_head.bias { acc += *self.tensor_ptr(b.offset).add(r); }
                logits_out[r] = acc;
            }
        }

        kv.seq_pos = pos + 1;
        let sparsity = if candidates > 0 { blocked as f32 / candidates as f32 } else { 0.0 };
        let per_layer = 2 * h as u64 * h as u64 + 2 * kv_width as u64 * h as u64
            + 3 * inter as u64 * h as u64;
        let total_macs = layers as u64 * per_layer + h as u64 * d as u64 * (pos as u64 + 1)
            + v as u64 * h as u64;
        let saved = blocked * h as u64;
        Ok(ForwardStats {
            seq_len: 1,
            layers: layers as u32,
            total_macs,
            rydberg_candidates: candidates,
            rydberg_blocked: blocked,
            rydberg_renorm_events: renorm_events,
            rydberg_down_macs_saved: saved,
            rydberg_sparsity_ratio: sparsity,
            rydberg_ops_saved_ratio: if total_macs > 0 { saved as f32 / total_macs as f32 } else { 0.0 },
            elapsed_ns: now_ns().saturating_sub(t_start),
        })
    }

    /// Runs a full decoder-only forward pass over `tokens` and writes logits
    /// `[tokens.len(), vocab_size]` into `logits_out`.
    pub fn forward(
        &self,
        tokens: &[u32],
        logits_out: &mut [f32],
    ) -> Result<ForwardStats, EngineError> {
        let t_start = now_ns();
        let spec = self.layout.spec;
        let seq = tokens.len();
        let h = self.layout.hidden;
        let inter = self.layout.intermediate;
        let kv = self.layout.kv;
        let v = spec.vocab_size as usize;
        let nh = spec.num_heads as usize;
        let nkv = spec.num_kv_heads as usize;
        let d = spec.head_dim as usize;
        let layers = spec.num_layers as usize;
        let eps = spec.rms_eps;
        let theta = spec.rope_theta;
        let tier = self.caps.compute_tier();

        if seq == 0 {
            return Err(EngineError::EmptyInput);
        }
        if seq > spec.max_seq_len as usize {
            return Err(EngineError::SequenceTooLong);
        }
        if logits_out.len() < seq.saturating_mul(v) {
            return Err(EngineError::OutputTooSmall);
        }
        for &tok in tokens {
            if tok as usize >= v {
                return Err(EngineError::InvalidToken);
            }
        }

        let pc_h = self.layout.pc_h;
        let pr_h = self.layout.pr_h;
        let pr_kv = self.layout.pr_kv;
        let pr_i = self.layout.pr_i;
        let pr_v = self.layout.pr_v;
        let group = nh / nkv;
        let inv_sqrt_d = 1.0 / sqrt_f32(d as f32);

        let mut x_all = vec![0.0f32; seq * h];
        let mut q_all = vec![0.0f32; seq * h];
        let mut k_all = vec![0.0f32; seq * kv];
        let mut v_all = vec![0.0f32; seq * kv];
        let mut attn_out = vec![0.0f32; seq * h];
        let mut xn_all = vec![0.0f32; seq * pc_h];
        let max_pad = pr_h.max(pr_kv).max(pr_i).max(pr_v);
        let mut mat_a = vec![0.0f32; seq * max_pad];
        let mut mat_b = vec![0.0f32; seq * pr_i];
        let mut h_all = vec![0.0f32; seq * pr_i];
        let mut active_idx_all = vec![0u32; seq * pr_i];
        let mut active_counts = vec![0usize; seq];
        let mut scores = vec![0.0f32; seq];

        // Token lookup: x_all[t] = embedding[tokens[t]].
        let embed = self.tensor_slice(self.layout.token_embedding);
        for t in 0..seq {
            let src = &embed[tokens[t] as usize * h..(tokens[t] as usize + 1) * h];
            x_all[t * h..(t + 1) * h].copy_from_slice(src);
        }

        let mut candidates = 0u64;
        let mut blocked = 0u64;
        let mut renorm_events = 0u64;
        let rcfg = self.config.rydberg;
        let sparse = rcfg.enabled != 0;

        for (layer_idx, layer) in self.layout.layers.iter().enumerate() {
            let attn_w = self.tensor_slice(layer.attn_norm);
            let ffn_w = self.tensor_slice(layer.ffn_norm);

            // --- QKV projections (batched over all tokens, optional Qwen biases) ---
            for t in 0..seq {
                let x_t = &x_all[t * h..(t + 1) * h];
                let xn_t = &mut xn_all[t * pc_h..(t + 1) * pc_h];
                rmsnorm(tier, x_t, attn_w, &mut xn_t[..h], eps);
                xn_t[h..].fill(0.0);
            }
            self.matvec_batch(&layer.wq, &xn_all, seq, &mut mat_a[..seq * pr_h]);
            for t in 0..seq {
                q_all[t * h..(t + 1) * h].copy_from_slice(&mat_a[t * pr_h..t * pr_h + h]);
            }
            self.matvec_batch(&layer.wk, &xn_all, seq, &mut mat_a[..seq * pr_kv]);
            for t in 0..seq {
                k_all[t * kv..(t + 1) * kv].copy_from_slice(&mat_a[t * pr_kv..t * pr_kv + kv]);
            }
            self.matvec_batch(&layer.wv, &xn_all, seq, &mut mat_a[..seq * pr_kv]);
            for t in 0..seq {
                v_all[t * kv..(t + 1) * kv].copy_from_slice(&mat_a[t * pr_kv..t * pr_kv + kv]);
            }

            // --- RoPE on Q (all query heads) and K (all KV heads) ---
            rope_inplace(tier, &mut q_all, seq, nh, d, theta);
            rope_inplace(tier, &mut k_all, seq, nkv, d, theta);

            // --- Causal GQA attention ---
            for t in 0..seq {
                for head in 0..nh {
                    let kv_head = head / group;
                    let q_off = t * h + head * d;
                    let score_len = t + 1;
                    for s in 0..score_len {
                        let k_off = s * kv + kv_head * d;
                        let mut dot = 0.0f32;
                        for j in 0..d {
                            dot += q_all[q_off + j] * k_all[k_off + j];
                        }
                        scores[s] = dot * inv_sqrt_d;
                    }
                    softmax_inplace(tier, &mut scores[..score_len]);
                    let out_off = t * h + head * d;
                    for j in 0..d {
                        let mut acc = 0.0f32;
                        for s in 0..score_len {
                            acc += scores[s] * v_all[s * kv + kv_head * d + j];
                        }
                        attn_out[out_off + j] = acc;
                    }
                }
            }

            // --- Output projection + residual (batched over tokens) ---
            for t in 0..seq {
                let xn_t = &mut xn_all[t * pc_h..(t + 1) * pc_h];
                xn_t[..h].copy_from_slice(&attn_out[t * h..(t + 1) * h]);
                xn_t[h..].fill(0.0);
            }
            self.matvec_batch(&layer.wo, &xn_all, seq, &mut mat_a[..seq * pr_h]);
            for t in 0..seq {
                let x_row = &mut x_all[t * h..(t + 1) * h];
                let o_row = &mat_a[t * pr_h..t * pr_h + h];
                for o in 0..h {
                    x_row[o] += o_row[o];
                }
            }

            // --- SwiGLU FFN with optional Rydberg blocking on the down projection ---
            let layer_scale = rydberg_layer_scale(layer_idx, layers, &rcfg);
            for t in 0..seq {
                let x_t = &x_all[t * h..(t + 1) * h];
                let xn_t = &mut xn_all[t * pc_h..(t + 1) * pc_h];
                rmsnorm(tier, x_t, ffn_w, &mut xn_t[..h], eps);
                xn_t[h..].fill(0.0);
            }
            self.matvec_batch(&layer.wg, &xn_all, seq, &mut mat_a[..seq * pr_i]);
            self.matvec_batch(&layer.wu, &xn_all, seq, &mut mat_b[..seq * pr_i]);

            for t in 0..seq {
                let gate_row = &mat_a[t * pr_i..(t + 1) * pr_i];
                let up_row = &mat_b[t * pr_i..(t + 1) * pr_i];
                let h_row = &mut h_all[t * pr_i..(t + 1) * pr_i];
                swiglu(tier, gate_row, up_row, h_row);
                if sparse {
                    let sum_sq = tiers::sum_squares(tier, &h_row[..inter]);
                    let rms_h = sqrt_f32(sum_sq / inter as f32);
                    let thr = (rcfg.base_threshold.max(0.0) * layer_scale.max(0.0)) * rms_h;
                    let idx_row = &mut active_idx_all[t * pr_i..(t + 1) * pr_i];
                    let (count, rs) = rydberg_block(tier, h_row, inter, thr, idx_row);
                    active_counts[t] = count;
                    candidates += rs.candidates as u64;
                    blocked += rs.blocked as u64;
                    renorm_events += rs.renorm_events as u64;
                } else {
                    // Base (non-apex) branches in real hidden channels.
                    let apex_nodes = (inter + 3) / 4;
                    candidates += (inter - apex_nodes) as u64;
                    active_counts[t] = 0;
                }
            }
            let counts_arg = if sparse {
                Some(active_counts.as_slice())
            } else {
                None
            };
            self.down_batch(
                layer,
                &h_all,
                pr_i,
                &active_idx_all,
                counts_arg,
                &mut x_all,
                h,
                seq,
            );
        }

        // --- Final RMSNorm + LM head for every position (batched) ---
        let final_w = self.tensor_slice(self.layout.final_norm);
        for t in 0..seq {
            let x_t = &x_all[t * h..(t + 1) * h];
            let xn_t = &mut xn_all[t * pc_h..(t + 1) * pc_h];
            rmsnorm(tier, x_t, final_w, &mut xn_t[..h], eps);
            xn_t[h..].fill(0.0);
        }
        self.matvec_batch(&self.layout.lm_head, &xn_all, seq, &mut mat_a[..seq * pr_v]);
        for t in 0..seq {
            logits_out[t * v..(t + 1) * v].copy_from_slice(&mat_a[t * pr_v..t * pr_v + v]);
        }

        // Dense-equivalent MAC accounting.
        let seq64 = seq as u64;
        let layers64 = layers as u64;
        let h64 = h as u64;
        let i64 = inter as u64;
        let kv64 = kv as u64;
        let v64 = v as u64;
        let d64 = d as u64;
        let per_token_layer = 2 * h64 * h64 + 2 * kv64 * h64 + 3 * i64 * h64;
        let attn_ops = h64 * d64 * seq64 * (seq64 + 1);
        let lm_ops = seq64 * v64 * h64;
        let total_macs = seq64 * layers64 * per_token_layer + attn_ops + lm_ops;
        let saved = blocked * h64;
        let sparsity = if candidates > 0 {
            blocked as f32 / candidates as f32
        } else {
            0.0
        };
        let saved_ratio = if total_macs > 0 {
            saved as f32 / total_macs as f32
        } else {
            0.0
        };

        Ok(ForwardStats {
            seq_len: seq as u32,
            layers: layers as u32,
            total_macs,
            rydberg_candidates: candidates,
            rydberg_blocked: blocked,
            rydberg_renorm_events: renorm_events,
            rydberg_down_macs_saved: saved,
            rydberg_sparsity_ratio: sparsity,
            rydberg_ops_saved_ratio: saved_ratio,
            elapsed_ns: now_ns().saturating_sub(t_start),
        })
    }
}

/// Convenience: returns the default Rydberg configuration.
pub fn default_rydberg_config() -> RydbergConfig {
    RydbergConfig::default()
}
