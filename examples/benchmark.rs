//! Real benchmark harness for the HOLLE Math Kernel.
//!
//! Run in release with the `hosted` feature (the crate itself stays `no_std`):
//!   cargo run --release --features hosted --example benchmark
//!   cargo run --release --features hosted --example benchmark -- large
//!
//! Default model: H=128 I=256 L=4 (2.5 MiB packed, cache-resident on this host).
//! `large`: H=256 I=512 L=4 (9.5 MiB packed, exceeds L3, bandwidth-bound).
//!
//! It measures, on the current machine and without predefined numbers:
//!   * forward latency (us) with Rydberg disabled / default / tuned / aggressive,
//!   * real Rydberg Sparsity Ratio and down-projection MAC savings,
//!   * accuracy of every Rydberg preset against the dense engine output,
//!   * lock-free pool scalability (forward latency + raw parallel reduction)
//!     for 1, 2 and 4 participants.

use holle_math_kernel::{weights_floats, AmpPool, Engine, EngineConfig, ModelSpec, RydbergConfig};
use std::hint::black_box;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn symmetric(&mut self) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }
}

fn bench_spec(seq: usize, large: bool) -> ModelSpec {
    if large {
        ModelSpec {
            hidden_size: 256,
            intermediate_size: 512,
            num_layers: 4,
            num_heads: 8,
            num_kv_heads: 2,
            head_dim: 32,
            vocab_size: 512,
            max_seq_len: (seq + 8) as u32,
            flags: 0,
            rope_theta: 10_000.0,
            rms_eps: 1e-5,
        }
    } else {
        ModelSpec {
            hidden_size: 128,
            intermediate_size: 256,
            num_layers: 4,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 32,
            vocab_size: 256,
            max_seq_len: (seq + 8) as u32,
            flags: 0, // Llama-style, no biases; GQA group 2
            rope_theta: 10_000.0,
            rms_eps: 1e-5,
        }
    }
}

fn make_weights(spec: &ModelSpec, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let h = spec.hidden_size as usize;
    let i = spec.intermediate_size as usize;
    let kv = spec.kv_size();
    let v = spec.vocab_size as usize;
    let l = spec.num_layers as usize;
    let n = weights_floats(spec).unwrap();
    let mut out = Vec::with_capacity(n);
    // Global prefix (no optional biases in this model).
    for _ in 0..v * h {
        out.push(rng.symmetric() * 0.5);
    }
    for _ in 0..h {
        out.push(1.0 + 0.1 * rng.symmetric());
    }
    for _ in 0..v * h {
        out.push(rng.symmetric() * 0.5 / (h as f32).sqrt());
    }
    for _ in 0..l {
        for _ in 0..h {
            out.push(1.0 + 0.1 * rng.symmetric());
        }
        for _ in 0..h {
            out.push(1.0 + 0.1 * rng.symmetric());
        }
        for _ in 0..h * h {
            out.push(rng.symmetric() * 0.5 / (h as f32).sqrt());
        }
        for _ in 0..kv * h {
            out.push(rng.symmetric() * 0.5 / (h as f32).sqrt());
        }
        for _ in 0..kv * h {
            out.push(rng.symmetric() * 0.5 / (h as f32).sqrt());
        }
        for _ in 0..h * h {
            out.push(rng.symmetric() * 0.5 / (h as f32).sqrt());
        }
        for _ in 0..i * h {
            out.push(rng.symmetric() * 0.5 / (h as f32).sqrt());
        }
        for _ in 0..i * h {
            out.push(rng.symmetric() * 0.5 / (h as f32).sqrt());
        }
        for _ in 0..h * i {
            out.push(rng.symmetric() * 0.5 / (i as f32).sqrt());
        }
    }
    assert_eq!(out.len(), n, "weight generator must match layout");
    out
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let d = x as f64 - y as f64;
        num += d * d;
        den += (y as f64) * (y as f64);
    }
    if den == 0.0 {
        0.0
    } else {
        (num / den).sqrt()
    }
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx]
}

struct RunResult {
    median_us: f64,
    p90_us: f64,
    mean_us: f64,
    rel_err: f64,
    max_err: f32,
    sparsity: f64,
    ops_saved: f64,
    blocked: u64,
    candidates: u64,
    saved_macs: u64,
    renorm: u64,
    total_macs: u64,
}

fn measure_presets(
    engine: &mut Engine,
    tokens: &[u32],
    reps: usize,
    presets: &[(&str, RydbergConfig)],
    reference: &[f32],
) -> Vec<RunResult> {
    let v = engine.layout().spec.vocab_size as usize;
    let seq = tokens.len();
    let mut logits = vec![0.0f32; seq * v];
    // Warm every preset (and the worker pool) before timing.
    for _ in 0..3 {
        for (_, cfg) in presets {
            engine.set_rydberg(*cfg).unwrap();
            engine.forward(tokens, &mut logits).unwrap();
        }
    }
    let mut times: Vec<Vec<f64>> = vec![Vec::with_capacity(reps); presets.len()];
    // Interleave presets every repetition so slow host-load episodes affect all
    // configurations alike.
    for rep in 0..reps {
        for step in 0..presets.len() {
            let j = (step + rep) % presets.len();
            engine.set_rydberg(presets[j].1).unwrap();
            let t0 = Instant::now();
            let stats = engine.forward(tokens, &mut logits).unwrap();
            let dt = t0.elapsed().as_nanos() as f64 / 1000.0;
            times[j].push(dt);
            let _ = stats;
        }
    }
    let mut out = Vec::with_capacity(presets.len());
    for (j, (_name, cfg)) in presets.iter().enumerate() {
        engine.set_rydberg(*cfg).unwrap();
        let stats = engine.forward(tokens, &mut logits).unwrap();
        let mut sorted = times[j].clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mean_us = times[j].iter().sum::<f64>() / times[j].len() as f64;
        out.push(RunResult {
            median_us: percentile_sorted(&sorted, 0.5),
            p90_us: percentile_sorted(&sorted, 0.9),
            mean_us,
            rel_err: rel_l2(&logits, reference),
            max_err: max_abs(&logits, reference),
            sparsity: stats.rydberg_sparsity_ratio as f64,
            ops_saved: stats.rydberg_ops_saved_ratio as f64,
            blocked: stats.rydberg_blocked,
            candidates: stats.rydberg_candidates,
            saved_macs: stats.rydberg_down_macs_saved,
            renorm: stats.rydberg_renorm_events,
            total_macs: stats.total_macs,
        });
    }
    out
}

fn run_reduction(pool: &AmpPool, data: &[f32], iters: usize) -> f64 {
    pool.run(data.len(), |_w, start, end, scratch| {
        let mut acc = [0.0f32; 8];
        let slice = &data[start..end];
        for _ in 0..iters {
            let mut chunks = slice.chunks_exact(8);
            for c in &mut chunks {
                for k in 0..8 {
                    acc[k] += c[k];
                }
            }
            for &x in chunks.remainder() {
                acc[0] += x;
            }
        }
        let sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
        scratch[0] = sum;
    });
    (0..pool.threads())
        .map(|w| pool.scratch_ref(w)[0] as f64)
        .sum()
}

fn pool_scaling(logical: usize) {
    // (a) Small L1/L2-resident buffer processed many times: measures pool
    //     dispatch + parallel compute scaling without DRAM bandwidth limits.
    const SMALL_N: usize = 8192; // 32 KiB total, <= 16 KiB per worker at 2 threads
    const ITERS: usize = 1024;
    let small: Vec<f32> = (0..SMALL_N)
        .map(|i| ((i % 257) as f32) * 0.001 - 0.1)
        .collect();
    let reps = 31usize;
    println!("\n== Lock-free AmpPool scalability: repeated reduction of 32 KiB x {ITERS} (L1/L2-resident) ==");
    for threads in [1usize, 2, 4] {
        if threads > logical {
            continue;
        }
        let pool = AmpPool::new(threads, 64);
        for _ in 0..5 {
            black_box(run_reduction(&pool, &small, ITERS));
        }
        let mut times = Vec::with_capacity(reps);
        for _ in 0..reps {
            let t0 = Instant::now();
            let sum = run_reduction(&pool, &small, ITERS);
            black_box(sum);
            times.push(t0.elapsed().as_nanos() as f64);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med_ns = percentile_sorted(&times, 0.5);
        let logical_bytes = (SMALL_N * 4 * ITERS) as f64;
        let gbs = logical_bytes / med_ns; // bytes/ns == GB/s
        println!(
            "threads={threads} participants={} median={:.1} us  p90={:.1} us  logical_read={:.2} GB/s",
            pool.threads(),
            med_ns / 1000.0,
            percentile_sorted(&times, 0.9) / 1000.0,
            gbs
        );
    }

    // (b) 64 MiB streaming pass: DRAM bandwidth ceiling of this host.
    const N: usize = 16 * 1024 * 1024; // 64 MiB
    let data: Vec<f32> = (0..N).map(|i| ((i % 1024) as f32) * 0.001 - 0.5).collect();
    let reps = 31usize;
    println!("\n== Lock-free AmpPool scalability: streaming reduction of 64 MiB (memory-bound) ==");
    for threads in [1usize, 2, 4] {
        if threads > logical {
            continue;
        }
        let pool = AmpPool::new(threads, 64);
        for _ in 0..5 {
            black_box(run_reduction(&pool, &data, 1));
        }
        let mut times = Vec::with_capacity(reps);
        for _ in 0..reps {
            let t0 = Instant::now();
            let sum = run_reduction(&pool, &data, 1);
            black_box(sum);
            times.push(t0.elapsed().as_nanos() as f64);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med_ns = percentile_sorted(&times, 0.5);
        let gbs = (N * 4) as f64 / med_ns;
        println!(
            "threads={threads} participants={} median={:.1} us  p90={:.1} us  effective_bw={:.2} GB/s",
            pool.threads(),
            med_ns / 1000.0,
            percentile_sorted(&times, 0.9) / 1000.0,
            gbs
        );
    }
}

fn main() {
    let large = std::env::args().any(|a| a == "large" || a == "--large");
    let seq = 8usize;
    // 41 interleaved repetitions is the default; set KVASIR_BENCH_REPS to a
    // larger value (>=5) for a tighter median on a shared/noisy host.
    let reps = std::env::var("KVASIR_BENCH_REPS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n >= 5)
        .unwrap_or(41);
    let spec = bench_spec(seq, large);
    let weights = make_weights(&spec, 0x484f_4c4c_4501);
    let mut rng = Rng::new(0xbe9c_4001);
    let tokens: Vec<u32> = (0..seq)
        .map(|_| (rng.next_u64() % spec.vocab_size as u64) as u32)
        .collect();
    let v = spec.vocab_size as usize;

    let probe = Engine::mold(spec, &weights, EngineConfig::default()).unwrap();
    let caps = *probe.caps();
    drop(probe);
    println!("== HOLLE Math Kernel benchmark ==");
    println!(
        "cpu tier={:?} nodes/cluster={} l1d={} KiB l2={} KiB physical={} logical={}",
        caps.compute_tier(),
        caps.nodes_per_cluster,
        caps.l1d_bytes / 1024,
        caps.l2_bytes / 1024,
        caps.physical_cores,
        caps.logical_cpus
    );
    let layout =
        holle_math_kernel::ModelLayout::plan(spec, caps.nodes_per_cluster as usize).unwrap();
    println!(
        "model: H={} I={} L={} heads={} kv_heads={} head_dim={} V={} seq={} GQA_group={}",
        spec.hidden_size,
        spec.intermediate_size,
        spec.num_layers,
        spec.num_heads,
        spec.num_kv_heads,
        spec.head_dim,
        spec.vocab_size,
        seq,
        spec.gqa_group()
    );
    println!(
        "weights: {} logical f32 ({:.2} MiB) -> {} packed f32 ({:.2} MiB) in {} clusters of {} nodes (64 B each)",
        layout.blob_floats,
        layout.blob_floats as f64 * 4.0 / (1024.0 * 1024.0),
        layout.total_floats,
        layout.total_bytes as f64 / (1024.0 * 1024.0),
        layout.pr_i / layout.nodes,
        layout.nodes
    );

    let presets: [(&str, RydbergConfig); 4] = [
        ("dense", RydbergConfig::disabled()),
        ("rydberg-default", RydbergConfig::default()),
        ("rydberg-balanced", RydbergConfig::balanced()),
        ("rydberg-aggressive", RydbergConfig::aggressive()),
    ];

    for threads in [1u32, 2, 4] {
        if threads as usize > caps.logical_cpus as usize {
            continue;
        }
        println!("\n== Forward latency, participants={threads} (median of {reps} runs) ==");
        let mut engine = Engine::mold(
            spec,
            &weights,
            EngineConfig {
                threads,
                ..EngineConfig::default()
            },
        )
        .unwrap();
        assert_eq!(engine.threads(), threads as usize);
        let mut reference = vec![0.0f32; seq * v];
        engine.set_rydberg(RydbergConfig::disabled()).unwrap();
        engine.forward(&tokens, &mut reference).unwrap();

        let results = measure_presets(&mut engine, &tokens, reps, &presets, &reference);
        let dense_median = results[0].median_us;
        for (name, _cfg) in presets {
            let r = &results[presets.iter().position(|(n, _)| *n == name).unwrap()];
            let speedup = dense_median / r.median_us;
            let gflops = 2.0 * r.total_macs as f64 / (r.median_us * 1e3); // MACs*2 / ns
            println!(
                "{name:<18} median={:>9.1} us  mean={:>9.1} us  p90={:>9.1} us  speedup_vs_dense={:>5.2}x  eff_GFLOP/s={:>6.2}",
                r.median_us, r.mean_us, r.p90_us, speedup, gflops
            );
            println!(
                "{:<18} sparsity={:.4} (blocked {}/{})  ops_saved={:.4}  down_macs_saved={}  renorm_events={}  rel_l2_vs_dense={:.3e}  max_abs={:.3e}",
                "", r.sparsity, r.blocked, r.candidates, r.ops_saved,
                r.saved_macs, r.renorm, r.rel_err, r.max_err
            );
        }
    }

    pool_scaling(caps.logical_cpus as usize);
}
