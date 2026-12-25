//! Shared fixtures for HOLLE Math Kernel integration tests: deterministic
//! weight blobs for two different guest families and a straightforward dense
//! f32 reference implementation of the documented forward semantics.
#![allow(dead_code)]

use holle_math_kernel::{ModelSpec, FLAG_FFN_BIAS, FLAG_LM_HEAD_BIAS, FLAG_QKV_BIAS};
use std::f32::consts::PI;

pub struct Rng(pub u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }
    pub fn next_u64(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// Uniform in [-1, 1).
    pub fn symmetric(&mut self) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }
}

/// Llama-style guest: no QKV bias, GQA 8 query / 2 KV heads (group 4).
pub fn llama_spec() -> ModelSpec {
    ModelSpec {
        hidden_size: 64,
        intermediate_size: 128,
        num_layers: 3,
        num_heads: 8,
        num_kv_heads: 2,
        head_dim: 8,
        vocab_size: 96,
        max_seq_len: 32,
        flags: 0,
        rope_theta: 10_000.0,
        rms_eps: 1e-5,
    }
}

/// Qwen-style guest: QKV + FFN + LM-head biases, GQA 6 query / 2 KV heads
/// (group 3), different head dimension, intermediate size and RoPE theta.
pub fn qwen_spec() -> ModelSpec {
    ModelSpec {
        hidden_size: 96,
        intermediate_size: 192,
        num_layers: 3,
        num_heads: 6,
        num_kv_heads: 2,
        head_dim: 16,
        vocab_size: 80,
        max_seq_len: 32,
        flags: FLAG_QKV_BIAS | FLAG_FFN_BIAS | FLAG_LM_HEAD_BIAS,
        rope_theta: 1_000_000.0,
        rms_eps: 1e-6,
    }
}

/// Small guest used by tier/cache/FFI tests to keep debug test time low.
pub fn compact_spec() -> ModelSpec {
    ModelSpec {
        hidden_size: 48,
        intermediate_size: 96,
        num_layers: 2,
        num_heads: 6,
        num_kv_heads: 2,
        head_dim: 8,
        vocab_size: 64,
        max_seq_len: 24,
        flags: FLAG_QKV_BIAS | FLAG_FFN_BIAS,
        rope_theta: 10_000.0,
        rms_eps: 1e-5,
    }
}

fn push_matrix(blob: &mut Vec<f32>, rng: &mut Rng, rows: usize, cols: usize, scale: f32) {
    for _ in 0..rows * cols {
        blob.push(rng.symmetric() * scale);
    }
}

fn push_bias(blob: &mut Vec<f32>, rng: &mut Rng, len: usize) {
    for _ in 0..len {
        blob.push(rng.symmetric() * 0.02);
    }
}

fn push_norm(blob: &mut Vec<f32>, rng: &mut Rng, len: usize) {
    for _ in 0..len {
        blob.push(1.0 + 0.1 * rng.symmetric());
    }
}

/// Builds a deterministic logical weight blob in the canonical order.
pub fn make_weights(spec: &ModelSpec, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let h = spec.hidden_size as usize;
    let i = spec.intermediate_size as usize;
    let kv = spec.kv_size();
    let v = spec.vocab_size as usize;
    let l = spec.num_layers as usize;
    let mut blob = Vec::new();
    // Global prefix.
    push_matrix(&mut blob, &mut rng, v, h, 0.5);
    push_norm(&mut blob, &mut rng, h);
    push_matrix(&mut blob, &mut rng, v, h, 0.5 / (h as f32).sqrt());
    if spec.has_lm_head_bias() {
        push_bias(&mut blob, &mut rng, v);
    }
    // Layers.
    for _ in 0..l {
        push_norm(&mut blob, &mut rng, h); // attn_norm
        push_norm(&mut blob, &mut rng, h); // ffn_norm

        push_matrix(&mut blob, &mut rng, h, h, 0.5 / (h as f32).sqrt());
        if spec.has_qkv_bias() {
            push_bias(&mut blob, &mut rng, h);
        }
        push_matrix(&mut blob, &mut rng, kv, h, 0.5 / (h as f32).sqrt());
        if spec.has_qkv_bias() {
            push_bias(&mut blob, &mut rng, kv);
        }
        push_matrix(&mut blob, &mut rng, kv, h, 0.5 / (h as f32).sqrt());
        if spec.has_qkv_bias() {
            push_bias(&mut blob, &mut rng, kv);
        }
        push_matrix(&mut blob, &mut rng, h, h, 0.5 / (h as f32).sqrt()); // wo

        push_matrix(&mut blob, &mut rng, i, h, 0.5 / (h as f32).sqrt()); // wg
        if spec.has_ffn_bias() {
            push_bias(&mut blob, &mut rng, i);
        }
        push_matrix(&mut blob, &mut rng, i, h, 0.5 / (h as f32).sqrt()); // wu
        if spec.has_ffn_bias() {
            push_bias(&mut blob, &mut rng, i);
        }
        push_matrix(&mut blob, &mut rng, h, i, 0.5 / (i as f32).sqrt()); // wd
        if spec.has_ffn_bias() {
            push_bias(&mut blob, &mut rng, h);
        }
    }
    blob
}

pub fn tokens(seq: usize, vocab: usize, seed: u64) -> Vec<u32> {
    let mut rng = Rng::new(seed);
    (0..seq)
        .map(|_| (rng.next_u64() % vocab as u64) as u32)
        .collect()
}

// ---------------------------------------------------------------------------
// Dense reference (straightforward f32 loops, std math)
// ---------------------------------------------------------------------------
struct Cursor<'a> {
    data: &'a [f32],
    pos: usize,
}
impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> &'a [f32] {
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        s
    }
}

fn rmsnorm_ref(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let mean = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / n as f64;
    let inv = 1.0 / (mean + eps as f64).sqrt() as f32;
    x.iter().zip(w).map(|(&a, &b)| a * inv * b).collect()
}

fn dense_linear(
    x: &[f32],
    w: &[f32],
    out_dim: usize,
    in_dim: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let mut y = vec![0.0f32; out_dim];
    for o in 0..out_dim {
        let row = &w[o * in_dim..(o + 1) * in_dim];
        let mut acc = 0.0f32;
        for i in 0..in_dim {
            acc += row[i] * x[i];
        }
        if let Some(b) = bias {
            acc += b[o];
        }
        y[o] = acc;
    }
    y
}

fn rope_ref(data: &mut [f32], seq: usize, heads: usize, d: usize, theta: f32) {
    let half = d / 2;
    for pos in 0..seq {
        for h in 0..heads {
            let base = pos * heads * d + h * d;
            for i in 0..half {
                let inv = 1.0 / theta.powf((2 * i) as f32 / d as f32);
                let angle = pos as f32 * inv;
                let (s, c) = angle.sin_cos();
                let a = data[base + i];
                let b = data[base + i + half];
                data[base + i] = a * c - b * s;
                data[base + i + half] = b * c + a * s;
            }
        }
    }
}

/// Straightforward dense reference of the transformer described in the header.
pub fn dense_forward(spec: &ModelSpec, weights: &[f32], tokens: &[u32]) -> Vec<f32> {
    let h = spec.hidden_size as usize;
    let inter = spec.intermediate_size as usize;
    let kv = spec.kv_size();
    let v = spec.vocab_size as usize;
    let layers = spec.num_layers as usize;
    let nh = spec.num_heads as usize;
    let nkv = spec.num_kv_heads as usize;
    let d = spec.head_dim as usize;
    let seq = tokens.len();
    let group = nh / nkv;
    let mut cur = Cursor {
        data: weights,
        pos: 0,
    };

    let embed = cur.take(v * h);
    let final_norm = cur.take(h);
    let lm_head = cur.take(v * h);
    let lm_bias = if spec.has_lm_head_bias() {
        Some(cur.take(v))
    } else {
        None
    };

    let mut x = vec![0.0f32; seq * h];
    for (t, &tok) in tokens.iter().enumerate() {
        let row = &embed[tok as usize * h..(tok as usize + 1) * h];
        x[t * h..(t + 1) * h].copy_from_slice(row);
    }

    for _ in 0..layers {
        let attn_norm = cur.take(h);
        let ffn_norm = cur.take(h);
        let wq = cur.take(h * h);
        let bq = if spec.has_qkv_bias() {
            Some(cur.take(h))
        } else {
            None
        };
        let wk = cur.take(kv * h);
        let bk = if spec.has_qkv_bias() {
            Some(cur.take(kv))
        } else {
            None
        };
        let wv = cur.take(kv * h);
        let bv = if spec.has_qkv_bias() {
            Some(cur.take(kv))
        } else {
            None
        };
        let wo = cur.take(h * h);
        let wg = cur.take(inter * h);
        let bg = if spec.has_ffn_bias() {
            Some(cur.take(inter))
        } else {
            None
        };
        let wu = cur.take(inter * h);
        let bu = if spec.has_ffn_bias() {
            Some(cur.take(inter))
        } else {
            None
        };
        let wd = cur.take(h * inter);
        let bd = if spec.has_ffn_bias() {
            Some(cur.take(h))
        } else {
            None
        };

        let mut q = vec![0.0f32; seq * h];
        let mut k = vec![0.0f32; seq * kv];
        let mut vv = vec![0.0f32; seq * kv];
        for t in 0..seq {
            let xn = rmsnorm_ref(&x[t * h..(t + 1) * h], attn_norm, spec.rms_eps);
            q[t * h..(t + 1) * h].copy_from_slice(&dense_linear(&xn, wq, h, h, bq));
            k[t * kv..(t + 1) * kv].copy_from_slice(&dense_linear(&xn, wk, kv, h, bk));
            vv[t * kv..(t + 1) * kv].copy_from_slice(&dense_linear(&xn, wv, kv, h, bv));
        }
        rope_ref(&mut q, seq, nh, d, spec.rope_theta);
        rope_ref(&mut k, seq, nkv, d, spec.rope_theta);

        let mut attn_out = vec![0.0f32; seq * h];
        let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();
        for t in 0..seq {
            for head in 0..nh {
                let kvh = head / group;
                let qoff = t * h + head * d;
                let mut scores = vec![0.0f32; t + 1];
                for s in 0..=t {
                    let koff = s * kv + kvh * d;
                    let mut dot = 0.0f32;
                    for j in 0..d {
                        dot += q[qoff + j] * k[koff + j];
                    }
                    scores[s] = dot * inv_sqrt_d;
                }
                let maxv = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f64;
                for s in scores.iter_mut() {
                    *s = (*s - maxv).exp();
                    sum += *s as f64;
                }
                for s in scores.iter_mut() {
                    *s = (*s as f64 / sum) as f32;
                }
                for j in 0..d {
                    let mut acc = 0.0f32;
                    for s in 0..=t {
                        acc += scores[s] * vv[s * kv + kvh * d + j];
                    }
                    attn_out[qoff + j] = acc;
                }
            }
        }
        for t in 0..seq {
            let proj = dense_linear(&attn_out[t * h..(t + 1) * h], wo, h, h, None);
            for o in 0..h {
                x[t * h + o] += proj[o];
            }
        }

        for t in 0..seq {
            let xn = rmsnorm_ref(&x[t * h..(t + 1) * h], ffn_norm, spec.rms_eps);
            let gate = dense_linear(&xn, wg, inter, h, bg);
            let up = dense_linear(&xn, wu, inter, h, bu);
            let mut hidden = vec![0.0f32; inter];
            for i in 0..inter {
                hidden[i] = (gate[i] / (1.0 + (-gate[i]).exp())) * up[i];
            }
            let down = dense_linear(&hidden, wd, h, inter, bd);
            for o in 0..h {
                x[t * h + o] += down[o];
            }
        }
    }

    assert_eq!(
        cur.pos,
        weights.len(),
        "dense reference must consume the whole blob"
    );
    let mut logits = vec![0.0f32; seq * v];
    for t in 0..seq {
        let xn = rmsnorm_ref(&x[t * h..(t + 1) * h], final_norm, spec.rms_eps);
        let row = dense_linear(&xn, lm_head, v, h, lm_bias);
        logits[t * v..(t + 1) * v].copy_from_slice(&row);
    }
    logits
}

pub fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let d = (x as f64) - (y as f64);
        num += d * d;
        den += (y as f64) * (y as f64);
    }
    if den == 0.0 {
        num.sqrt()
    } else {
        (num / den).sqrt()
    }
}

pub fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

pub fn l2_norm(a: &[f32]) -> f64 {
    a.iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt()
}

// Silence unused import warning for PI on some cfgs.
pub const _TAU: f32 = 2.0 * PI;
