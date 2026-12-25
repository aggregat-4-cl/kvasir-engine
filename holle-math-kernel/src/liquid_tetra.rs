//! Liquid tetrahedral mesh, morphogenesis and Rydberg configuration.
//!
//! An output vector is grouped in 4-node tetrahedra; clusters hold 4, 8 or 16
//! nodes in a 64-byte aligned [`TetraCluster`]. [`ModelLayout::plan`] molds any
//! guest architecture (Llama-style without QKV bias, Qwen-style with QKV bias,
//! arbitrary GQA ratio) into padded, 64-byte aligned tetrahedral storage.

use crate::cpu_caps::{choose_cluster_nodes, ComputeTier};
use alloc::vec;
use alloc::vec::Vec;
use core::mem::size_of;

// The mathematical primitives live in `tiers` and are re-exported here so the
// public surface matches the liquid-tetra module contract.
pub use crate::tiers::{
    apex_renormalize, down_accumulate, matvec_rows, rmsnorm, rope_inplace, rydberg_block,
    softmax_inplace, swiglu, RydbergPassStats,
};

pub const FLAG_QKV_BIAS: u32 = 1 << 0;
pub const FLAG_FFN_BIAS: u32 = 1 << 1;
pub const FLAG_LM_HEAD_BIAS: u32 = 1 << 2;

/// Guest model description shared by Rust and C callers. All tensor shapes are
/// derived from these fields (see `include/holle_math_kernel.h` for the exact
/// flat weight-blob order).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelSpec {
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_layers: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub vocab_size: u32,
    pub max_seq_len: u32,
    pub flags: u32,
    pub rope_theta: f32,
    pub rms_eps: f32,
}

impl ModelSpec {
    /// True when QKV projection biases are present (Qwen style).
    pub const fn has_qkv_bias(&self) -> bool {
        self.flags & FLAG_QKV_BIAS != 0
    }
    /// True when FFN biases are present.
    pub const fn has_ffn_bias(&self) -> bool {
        self.flags & FLAG_FFN_BIAS != 0
    }
    /// True when the LM head has a bias.
    pub const fn has_lm_head_bias(&self) -> bool {
        self.flags & FLAG_LM_HEAD_BIAS != 0
    }
    /// Key/value projection width.
    pub const fn kv_size(&self) -> usize {
        (self.num_kv_heads as usize) * (self.head_dim as usize)
    }
    /// GQA group size (query heads sharing one KV head).
    pub const fn gqa_group(&self) -> usize {
        if self.num_kv_heads == 0 {
            0
        } else {
            (self.num_heads as usize) / (self.num_kv_heads as usize)
        }
    }
    /// Validates all shape invariants before any allocation.
    pub fn validate(&self) -> Result<(), EngineError> {
        let h = self.hidden_size as usize;
        let i = self.intermediate_size as usize;
        let l = self.num_layers as usize;
        let nh = self.num_heads as usize;
        let nkv = self.num_kv_heads as usize;
        let d = self.head_dim as usize;
        let v = self.vocab_size as usize;
        if h == 0 || i == 0 || l == 0 || nh == 0 || nkv == 0 || d == 0 || v == 0 {
            return Err(EngineError::InvalidSpec);
        }
        if nh.checked_mul(d) != Some(h) || nh % nkv != 0 {
            return Err(EngineError::InvalidSpec);
        }
        if self.max_seq_len == 0 || !(self.rope_theta > 0.0) || !(self.rms_eps > 0.0) {
            return Err(EngineError::InvalidSpec);
        }
        if self.flags & !(FLAG_QKV_BIAS | FLAG_FFN_BIAS | FLAG_LM_HEAD_BIAS) != 0 {
            return Err(EngineError::InvalidSpec);
        }
        // Keep padded sizes comfortably inside 32-bit/FFI limits.
        if h > (1 << 20) || i > (1 << 22) || v > (1 << 24) || l > 4096 {
            return Err(EngineError::InvalidSpec);
        }
        Ok(())
    }
}

/// Adaptive Rydberg blocking parameters. `base_threshold` is relative to the
/// RMS of the SwiGLU hidden vector; layer scales interpolate from
/// `conservative_scale` at the first/last layer to `aggressive_scale` in the
/// deepest middle layer.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RydbergConfig {
    /// 1 enables blocking, 0 disables it (dense baseline).
    pub enabled: u32,
    /// Relative base threshold (fraction of hidden RMS).
    pub base_threshold: f32,
    /// Scale applied to entry/exit layers (conservative).
    pub conservative_scale: f32,
    /// Scale applied to middle layers (aggressive).
    pub aggressive_scale: f32,
}

impl Default for RydbergConfig {
    fn default() -> Self {
        Self {
            enabled: 1,
            // Chosen so the default configuration stays well below the 1e-4
            // dense-equivalence budget on dense guest models. Benchmarks raise
            // this value to explore the accuracy/sparsity frontier.
            base_threshold: 0.002,
            conservative_scale: 0.25,
            aggressive_scale: 4.0,
        }
    }
}

impl RydbergConfig {
    /// Dense baseline (blocking disabled).
    pub const fn disabled() -> Self {
        Self {
            enabled: 0,
            base_threshold: 0.0,
            conservative_scale: 1.0,
            aggressive_scale: 1.0,
        }
    }

    /// Aggressive benchmark preset: still branchless, demonstrates the real
    /// Rydberg sparsity/speed trade-off on dense guest models.
    pub const fn aggressive() -> Self {
        Self {
            enabled: 1,
            base_threshold: 0.25,
            conservative_scale: 0.25,
            aggressive_scale: 4.0,
        }
    }

    /// Balanced preset: calibrated for a strict `rel_l2 < 1.5e-3` error
    /// budget against the dense baseline on the compact and large harnesses.
    /// Sits between `default` (accuracy-first) and `aggressive` (maximum
    /// sparsity); sparsity is secondary to the accuracy bound.
    pub const fn balanced() -> Self {
        Self {
            enabled: 1,
            base_threshold: 0.04,
            conservative_scale: 0.25,
            aggressive_scale: 2.0,
        }
    }
}

/// Depth-adaptive threshold scale: conservative on the first/last layers and
/// aggressive in the middle. Monotonic with distance from the model boundary.
pub fn rydberg_layer_scale(layer: usize, num_layers: usize, cfg: &RydbergConfig) -> f32 {
    if num_layers <= 1 {
        return cfg.conservative_scale;
    }
    let max_dist = (num_layers - 1) / 2;
    if max_dist == 0 {
        return cfg.conservative_scale;
    }
    let dist = layer.min(num_layers - 1 - layer);
    let t = (dist as f32 / max_dist as f32).min(1.0);
    cfg.conservative_scale + (cfg.aggressive_scale - cfg.conservative_scale) * t
}

/// Engine construction options.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngineConfig {
    pub rydberg: RydbergConfig,
    /// 0 = automatic (physical cores), otherwise explicit participant count.
    pub threads: u32,
    /// Optional test override; must not exceed the CPU-detected tier.
    pub tier_override: Option<ComputeTier>,
    /// Optional override of cluster granularity (4, 8 or 16).
    pub cluster_override: Option<u32>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            rydberg: RydbergConfig::default(),
            threads: 0,
            tier_override: None,
            cluster_override: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineError {
    InvalidSpec,
    InvalidConfig,
    UnsupportedTier,
    WeightsSizeMismatch,
    AllocationFailed,
    InvalidToken,
    EmptyInput,
    SequenceTooLong,
    OutputTooSmall,
    PoolThreadFailure,
}

impl EngineError {
    pub const fn code(self) -> i32 {
        match self {
            EngineError::InvalidSpec => -10,
            EngineError::InvalidConfig => -11,
            EngineError::UnsupportedTier => -12,
            EngineError::WeightsSizeMismatch => -13,
            EngineError::AllocationFailed => -14,
            EngineError::InvalidToken => -15,
            EngineError::EmptyInput => -16,
            EngineError::SequenceTooLong => -17,
            EngineError::OutputTooSmall => -18,
            EngineError::PoolThreadFailure => -19,
        }
    }
}

/// 64-byte aligned liquid tetrahedral cluster. It holds up to 16 f32 nodes;
/// only the first `nodes_per_cluster` (4, 8 or 16) slots are active.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TetraCluster {
    pub nodes: [f32; 16],
}

impl Default for TetraCluster {
    fn default() -> Self {
        Self { nodes: [0.0; 16] }
    }
}

const _: () = assert!(size_of::<TetraCluster>() == 64);
const _: () = assert!(core::mem::align_of::<TetraCluster>() == 64);

/// A dynamically sized vector of 64-byte aligned tetrahedral clusters.
#[derive(Clone, Debug)]
pub struct TetraBuffer {
    clusters: Vec<TetraCluster>,
    nodes_per_cluster: usize,
    padded_len: usize,
}

impl TetraBuffer {
    /// Allocates `padded_len` nodes; `padded_len` must be a multiple of
    /// `nodes_per_cluster` (4, 8 or 16).
    pub fn new(padded_len: usize, nodes_per_cluster: usize) -> Self {
        debug_assert!(matches!(nodes_per_cluster, 4 | 8 | 16));
        debug_assert!(padded_len % nodes_per_cluster == 0);
        let count = padded_len / nodes_per_cluster.max(1);
        Self {
            clusters: vec![TetraCluster::default(); count],
            nodes_per_cluster,
            padded_len: count * nodes_per_cluster,
        }
    }

    #[inline]
    pub fn padded_len(&self) -> usize {
        self.padded_len
    }

    #[inline]
    pub fn nodes_per_cluster(&self) -> usize {
        self.nodes_per_cluster
    }

    #[inline]
    pub fn cluster_count(&self) -> usize {
        self.clusters.len()
    }

    #[inline]
    pub fn clusters(&self) -> &[TetraCluster] {
        &self.clusters
    }

    #[inline]
    pub fn clusters_mut(&mut self) -> &mut [TetraCluster] {
        &mut self.clusters
    }

    #[inline]
    pub fn get(&self, index: usize) -> f32 {
        let c = index / self.nodes_per_cluster;
        let s = index % self.nodes_per_cluster;
        if c < self.clusters.len() {
            self.clusters[c].nodes[s]
        } else {
            0.0
        }
    }

    #[inline]
    pub fn set(&mut self, index: usize, value: f32) {
        let c = index / self.nodes_per_cluster;
        let s = index % self.nodes_per_cluster;
        if c < self.clusters.len() {
            self.clusters[c].nodes[s] = value;
        }
    }

    /// Copies the first `dst.len()` logical nodes into a contiguous slice.
    pub fn copy_to_contiguous(&self, dst: &mut [f32]) {
        let n = self.nodes_per_cluster;
        for (c, cluster) in self.clusters.iter().enumerate() {
            let base = c * n;
            if base >= dst.len() {
                break;
            }
            let take = (dst.len() - base).min(n);
            dst[base..base + take].copy_from_slice(&cluster.nodes[..take]);
        }
        // Any trailing destination entries beyond `padded_len` stay untouched.
    }

    /// Fills the logical vector from a contiguous source (zero-padded).
    pub fn copy_from_contiguous(&mut self, src: &[f32]) {
        let n = self.nodes_per_cluster;
        for (c, cluster) in self.clusters.iter_mut().enumerate() {
            let base = c * n;
            for k in 0..n {
                cluster.nodes[k] = if base + k < src.len() {
                    src[base + k]
                } else {
                    0.0
                };
            }
        }
    }
}

/// Offset/length descriptor of a tensor inside the single packed weight arena.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TensorRef {
    /// Offset in f32 elements from the arena base.
    pub offset: usize,
    /// Number of f32 elements (including padding).
    pub len: usize,
}

/// Descriptor for a row-major tetrahedral matrix (y = W x + b).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatrixLayout {
    pub rows: usize,
    pub cols: usize,
    pub padded_rows: usize,
    pub padded_cols: usize,
    pub data: TensorRef,
    pub bias: Option<TensorRef>,
}

/// Descriptor for the column-major FFN down matrix
/// (`data[col * out_stride + row]`, allowing sparse active-column axpy).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColumnLayout {
    pub rows: usize,
    pub cols: usize,
    /// Number of padded hidden columns (`padded_rows` of gate/up).
    pub padded_cols: usize,
    /// Stride between columns in f32 elements (multiple of 8).
    pub out_stride: usize,
    pub data: TensorRef,
    /// Optional down-projection bias, padded to `out_stride`.
    pub bias: Option<TensorRef>,
}

#[derive(Clone, Debug)]
pub struct LayerLayout {
    pub attn_norm: TensorRef,
    pub ffn_norm: TensorRef,
    pub wq: MatrixLayout,
    pub wk: MatrixLayout,
    pub wv: MatrixLayout,
    pub wo: MatrixLayout,
    pub wg: MatrixLayout,
    pub wu: MatrixLayout,
    pub wd: ColumnLayout,
}

/// Complete molded layout for a guest architecture on a given cluster size.
#[derive(Clone, Debug)]
pub struct ModelLayout {
    pub spec: ModelSpec,
    pub nodes: usize,
    /// Number of f32 elements in the caller's logical (unpadded) weight blob.
    pub blob_floats: usize,
    /// Number of f32 elements in the packed arena (including all padding and
    /// alignment gaps).
    pub total_floats: usize,
    /// Total bytes of packed storage (arena + 64-byte alignment).
    pub total_bytes: usize,
    pub token_embedding: TensorRef,
    pub final_norm: TensorRef,
    pub lm_head: MatrixLayout,
    pub layers: Vec<LayerLayout>,
    // Derived dimensions reused by the forward pass.
    pub hidden: usize,
    pub intermediate: usize,
    pub kv: usize,
    pub pc_h: usize,
    pub pr_h: usize,
    pub pr_kv: usize,
    pub pr_i: usize,
    pub pr_v: usize,
    pub out_h: usize,
}

#[inline]
fn align_up(x: usize, a: usize) -> usize {
    if a <= 1 {
        x
    } else {
        (x + a - 1) / a * a
    }
}

fn alloc_arena_tensor(len: usize, storage_cursor: &mut usize) -> TensorRef {
    // 16 f32 = 64 bytes: every tensor begins on a cache-line boundary.
    let offset = align_up(*storage_cursor, 16);
    *storage_cursor = offset + len;
    TensorRef { offset, len }
}

fn plan_matrix(
    rows: usize,
    cols: usize,
    has_bias: bool,
    nodes: usize,
    storage_cursor: &mut usize,
    blob_cursor: &mut usize,
) -> MatrixLayout {
    let row_align = nodes.max(8);
    let padded_rows = align_up(rows, row_align);
    let padded_cols = align_up(cols, 8);
    let data = alloc_arena_tensor(padded_rows * padded_cols, storage_cursor);
    *blob_cursor += rows * cols;
    let bias = if has_bias {
        let b = alloc_arena_tensor(padded_rows, storage_cursor);
        *blob_cursor += rows;
        Some(b)
    } else {
        None
    };
    MatrixLayout {
        rows,
        cols,
        padded_rows,
        padded_cols,
        data,
        bias,
    }
}

impl ModelLayout {
    /// Computes the complete tetrahedral layout for `spec` and `nodes`.
    pub fn plan(spec: ModelSpec, nodes: usize) -> Result<Self, EngineError> {
        spec.validate()?;
        if !matches!(nodes, 4 | 8 | 16) {
            return Err(EngineError::InvalidConfig);
        }
        let h = spec.hidden_size as usize;
        let i = spec.intermediate_size as usize;
        let kv = spec.kv_size();
        let v = spec.vocab_size as usize;
        let layers = spec.num_layers as usize;
        let row_align = nodes.max(8);

        let mut sc = 0usize;
        let mut bc = 0usize;

        // Global prefix: token embedding, final norm, LM head (+ optional bias).
        let token_embedding =
            alloc_arena_tensor(v.checked_mul(h).ok_or(EngineError::InvalidSpec)?, &mut sc);
        bc += v * h;
        let final_norm = alloc_arena_tensor(h, &mut sc);
        bc += h;
        let lm_head = plan_matrix(v, h, spec.has_lm_head_bias(), nodes, &mut sc, &mut bc);

        // Per-layer tensors in canonical blob order:
        // attn_norm, ffn_norm, wq, wk, wv, [bq,bk,bv], wo, wg, wu, wd, [bg,bu,bd]
        let mut layer_layouts = Vec::with_capacity(layers);
        for _ in 0..layers {
            let attn_norm = alloc_arena_tensor(h, &mut sc);
            bc += h;
            let ffn_norm = alloc_arena_tensor(h, &mut sc);
            bc += h;

            let qkv_bias = spec.has_qkv_bias();
            let wq = plan_matrix(h, h, qkv_bias, nodes, &mut sc, &mut bc);
            let wk = plan_matrix(kv, h, qkv_bias, nodes, &mut sc, &mut bc);
            let wv = plan_matrix(kv, h, qkv_bias, nodes, &mut sc, &mut bc);
            let wo = plan_matrix(h, h, false, nodes, &mut sc, &mut bc);

            let ffn_bias = spec.has_ffn_bias();
            let wg = plan_matrix(i, h, ffn_bias, nodes, &mut sc, &mut bc);
            let wu = plan_matrix(i, h, ffn_bias, nodes, &mut sc, &mut bc);

            // Column-major down projection: [H, I] in the guest blob becomes
            // I_pad columns of out_stride (multiple of 8) floats.
            let out_stride = align_up(h, 8);
            let padded_cols = align_up(i, row_align);
            let data = alloc_arena_tensor(padded_cols * out_stride, &mut sc);
            bc += h * i;
            let bias = if ffn_bias {
                let b = alloc_arena_tensor(out_stride, &mut sc);
                bc += h;
                Some(b)
            } else {
                None
            };
            let wd = ColumnLayout {
                rows: h,
                cols: i,
                padded_cols,
                out_stride,
                data,
                bias,
            };

            layer_layouts.push(LayerLayout {
                attn_norm,
                ffn_norm,
                wq,
                wk,
                wv,
                wo,
                wg,
                wu,
                wd,
            });
        }

        let total_floats = align_up(sc, 16);
        let total_bytes = total_floats
            .checked_mul(size_of::<f32>())
            .ok_or(EngineError::InvalidSpec)?;

        Ok(Self {
            spec,
            nodes,
            blob_floats: bc,
            total_floats,
            total_bytes,
            token_embedding,
            final_norm,
            lm_head,
            layers: layer_layouts,
            hidden: h,
            intermediate: i,
            kv,
            pc_h: align_up(h, 8),
            pr_h: align_up(h, row_align),
            pr_kv: align_up(kv, row_align),
            pr_i: align_up(i, row_align),
            pr_v: align_up(v, row_align),
            out_h: align_up(h, 8),
        })
    }

    /// Packs a logical guest weight blob into the padded storage arena.
    pub fn pack(
        &self,
        blob: &[f32],
        storage: &mut crate::os::AlignedBytes,
    ) -> Result<(), EngineError> {
        if blob.len() != self.blob_floats {
            return Err(EngineError::WeightsSizeMismatch);
        }
        let mut cursor = 0usize;
        unsafe {
            self.pack_prefix(blob, storage, &mut cursor)?;
            for layer in &self.layers {
                copy_tensor(
                    storage,
                    layer.attn_norm,
                    next(blob, &mut cursor, self.hidden)?,
                );
                copy_tensor(
                    storage,
                    layer.ffn_norm,
                    next(blob, &mut cursor, self.hidden)?,
                );
                pack_matrix(storage, &layer.wq, blob, &mut cursor)?;
                pack_matrix(storage, &layer.wk, blob, &mut cursor)?;
                pack_matrix(storage, &layer.wv, blob, &mut cursor)?;
                pack_matrix(storage, &layer.wo, blob, &mut cursor)?;
                pack_matrix(storage, &layer.wg, blob, &mut cursor)?;
                pack_matrix(storage, &layer.wu, blob, &mut cursor)?;
                pack_column_matrix(storage, &layer.wd, blob, &mut cursor)?;
            }
        }
        if cursor != blob.len() {
            return Err(EngineError::WeightsSizeMismatch);
        }
        Ok(())
    }

    unsafe fn pack_prefix(
        &self,
        blob: &[f32],
        storage: &mut crate::os::AlignedBytes,
        cursor: &mut usize,
    ) -> Result<(), EngineError> {
        let v = self.spec.vocab_size as usize;
        copy_tensor(
            storage,
            self.token_embedding,
            next(blob, cursor, v * self.hidden)?,
        );
        copy_tensor(storage, self.final_norm, next(blob, cursor, self.hidden)?);
        pack_matrix(storage, &self.lm_head, blob, cursor)
    }
}

fn next<'a>(blob: &'a [f32], cursor: &mut usize, len: usize) -> Result<&'a [f32], EngineError> {
    let end = cursor
        .checked_add(len)
        .ok_or(EngineError::WeightsSizeMismatch)?;
    if end > blob.len() {
        return Err(EngineError::WeightsSizeMismatch);
    }
    let s = &blob[*cursor..end];
    *cursor = end;
    Ok(s)
}

unsafe fn copy_tensor(storage: &mut crate::os::AlignedBytes, tref: TensorRef, src: &[f32]) {
    let dst = storage.f32_mut_ptr(tref.offset);
    core::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len().min(tref.len));
}

unsafe fn pack_matrix(
    storage: &mut crate::os::AlignedBytes,
    m: &MatrixLayout,
    blob: &[f32],
    cursor: &mut usize,
) -> Result<(), EngineError> {
    let base = storage.f32_mut_ptr(m.data.offset);
    for r in 0..m.rows {
        let row = next(blob, cursor, m.cols)?;
        core::ptr::copy_nonoverlapping(row.as_ptr(), base.add(r * m.padded_cols), m.cols);
    }
    if let Some(b) = m.bias {
        let bias = next(blob, cursor, m.rows)?;
        let dst = storage.f32_mut_ptr(b.offset);
        core::ptr::copy_nonoverlapping(bias.as_ptr(), dst, m.rows);
    }
    Ok(())
}

unsafe fn pack_column_matrix(
    storage: &mut crate::os::AlignedBytes,
    m: &ColumnLayout,
    blob: &[f32],
    cursor: &mut usize,
) -> Result<(), EngineError> {
    // Guest blob is row-major [rows=H, cols=I]; storage is column-major with
    // stride out_stride and padded_cols columns.
    let src = next(blob, cursor, m.rows * m.cols)?;
    let base = storage.f32_mut_ptr(m.data.offset);
    for o in 0..m.rows {
        let row = &src[o * m.cols..(o + 1) * m.cols];
        for j in 0..m.cols {
            *base.add(j * m.out_stride + o) = row[j];
        }
    }
    if let Some(b) = m.bias {
        let bias = next(blob, cursor, m.rows)?;
        let dst = storage.f32_mut_ptr(b.offset);
        core::ptr::copy_nonoverlapping(bias.as_ptr(), dst, m.rows);
    }
    Ok(())
}

/// Number of logical f32 elements expected in a guest weight blob.
pub fn weights_floats(spec: &ModelSpec) -> Result<usize, EngineError> {
    spec.validate()?;
    // Node choice does not change the logical blob size.
    Ok(ModelLayout::plan(*spec, 4)?.blob_floats)
}

/// FNV-1a 64-bit fingerprint of a spec, used by `.holle_tetra` validation.
pub fn spec_fingerprint(spec: &ModelSpec) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for v in [
        spec.hidden_size,
        spec.intermediate_size,
        spec.num_layers,
        spec.num_heads,
        spec.num_kv_heads,
        spec.head_dim,
        spec.vocab_size,
        spec.max_seq_len,
        spec.flags,
    ] {
        mix(&mut h, &v.to_le_bytes());
    }
    mix(&mut h, &spec.rope_theta.to_bits().to_le_bytes());
    mix(&mut h, &spec.rms_eps.to_bits().to_le_bytes());
    h
}

/// Chooses the granularity used for a newly molded engine, honoring an
/// explicit override and clamping to 4/8/16.
pub fn resolve_cluster_nodes(
    tier: ComputeTier,
    l1d_bytes: u32,
    l2_bytes: u32,
    override_nodes: Option<u32>,
) -> Result<usize, EngineError> {
    match override_nodes {
        Some(n) if matches!(n, 4 | 8 | 16) => Ok(n as usize),
        Some(_) => Err(EngineError::InvalidConfig),
        None => Ok(choose_cluster_nodes(tier, l1d_bytes, l2_bytes) as usize),
    }
}
