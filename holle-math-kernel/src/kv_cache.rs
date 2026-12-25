//! Incremental key/value cache for one decoder-only sequence.
//!
//! Layout: [layer][kv_head][max_seq][head_dim], aligned to 64 bytes.
//! The cache stores only the K/V tensors required by GQA attention.

use alloc::vec;
use alloc::vec::Vec;

#[repr(C, align(64))]
#[derive(Debug)]
pub struct HolleKvCache {
    pub(crate) num_layers: usize,
    pub(crate) num_kv_heads: usize,
    pub(crate) max_seq_len: usize,
    pub(crate) head_dim: usize,
    pub(crate) seq_pos: usize,
    pub(crate) k: Vec<f32>,
    pub(crate) v: Vec<f32>,
}

impl HolleKvCache {
    pub fn allocate(
        num_layers: usize,
        num_kv_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
    ) -> Option<Self> {
        let len = num_layers.checked_mul(num_kv_heads)?.checked_mul(max_seq_len)?.checked_mul(head_dim)?;
        Some(Self {
            num_layers,
            num_kv_heads,
            max_seq_len,
            head_dim,
            seq_pos: 0,
            k: vec![0.0f32; len],
            v: vec![0.0f32; len],
        })
    }

    #[inline]
    pub fn reset(&mut self) {
        self.seq_pos = 0;
        self.k.fill(0.0);
        self.v.fill(0.0);
    }

    #[inline]
    pub fn seq_pos(&self) -> usize { self.seq_pos }

    #[inline]
    pub fn layer_head_pos(&self, layer: usize, kv_head: usize, pos: usize) -> usize {
        ((layer * self.num_kv_heads + kv_head) * self.max_seq_len + pos) * self.head_dim
    }

    #[inline]
    pub fn k_slice(&self, layer: usize, kv_head: usize, pos: usize) -> &[f32] {
        let base = self.layer_head_pos(layer, kv_head, pos);
        &self.k[base..base + self.head_dim]
    }

    #[inline]
    pub fn v_slice(&self, layer: usize, kv_head: usize, pos: usize) -> &[f32] {
        let base = self.layer_head_pos(layer, kv_head, pos);
        &self.v[base..base + self.head_dim]
    }
}
