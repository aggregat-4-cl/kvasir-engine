use holle_math_kernel::{AmpPool, ComputeTier, Engine, EngineConfig};
use std::sync::atomic::{AtomicUsize, Ordering};

#[test]
fn amp_pool_persistent_workers_reduce_deterministically_with_private_scratch() {
    for threads in [1usize, 2, 3, 4] {
        let pool = AmpPool::new(threads, 256);
        assert_eq!(pool.threads(), threads);
        assert!(pool.threads() <= 4);
        if std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            >= threads
        {
            assert_eq!(pool.threads(), threads, "expected {threads} participants");
        }
        // Every participant's scratch must be 64-byte aligned and independent.
        let mut ptrs = Vec::new();
        for w in 0..pool.threads() {
            let s = pool.scratch_ref(w);
            assert_eq!(s.as_ptr() as usize % 64, 0, "scratch alignment");
            assert_eq!(s.len(), 256);
            assert!(!ptrs.contains(&(s.as_ptr() as usize)));
            ptrs.push(s.as_ptr() as usize);
        }

        // Sum 1..=N with per-worker scratch + deterministic reduction.
        let n = 20_000usize;
        let calls_atomic = AtomicUsize::new(0);
        pool.run(n, |_w, start, end, scratch| {
            calls_atomic.fetch_add(1, Ordering::Relaxed);
            scratch[0] = (start..end).map(|i| i as f64).sum::<f64>() as f32;
        });
        assert_eq!(calls_atomic.load(Ordering::Relaxed), pool.threads());
        let total: f64 = (0..pool.threads())
            .map(|w| pool.scratch_ref(w)[0] as f64)
            .sum();
        let want = (0..n).map(|i| i as f64).sum::<f64>();
        assert!(
            (total - want).abs() < 1e-6 * want,
            "{threads} threads: {total} vs {want}"
        );

        // Reuse across many generations (generation counter wraps? not here, but
        // exercises persistence and wake-up ordering).
        for iter in 0..200u32 {
            pool.run(pool.threads() * 3, |w, start, end, scratch| {
                scratch[0] = (w + start + end) as f32 + iter as f32;
            });
            let got: f32 = (0..pool.threads()).map(|w| pool.scratch_ref(w)[0]).sum();
            let want: f32 = (0..pool.threads())
                .map(|w| {
                    let total = pool.threads() * 3;
                    let start = total * w / pool.threads();
                    let end = total * (w + 1) / pool.threads();
                    (w + start + end) as f32 + iter as f32
                })
                .sum();
            assert_eq!(got, want, "iteration {iter}");
        }
    }
}

#[test]
fn amp_pool_single_thread_and_empty_input() {
    let pool = AmpPool::new(0, 8); // clamped to 1
    assert_eq!(pool.threads(), 1);
    let seen = AtomicUsize::new(0);
    let used = pool.run(5, |w, s, e, scratch| {
        assert_eq!(w, 0);
        assert_eq!((s, e), (0, 5));
        scratch[0] = 42.0;
        seen.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(used, 1);
    assert_eq!(seen.load(Ordering::Relaxed), 1);
    assert_eq!(pool.run(0, |_, _, _, _| panic!("must not run")), 0);
    let _ = pool.scratch_ref(0);
}

#[test]
fn engine_threads_and_scratch_are_wired() {
    let spec = holle_math_kernel::ModelSpec {
        hidden_size: 32,
        intermediate_size: 64,
        num_layers: 1,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 8,
        vocab_size: 32,
        max_seq_len: 8,
        flags: 0,
        rope_theta: 10_000.0,
        rms_eps: 1e-5,
    };
    let weights: Vec<f32> = {
        let mut s = 0x9e3779b97f4a7c15u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u32 << 24) as f32) - 1.0
        };
        (0..holle_math_kernel::weights_floats(&spec).unwrap())
            .map(|i| {
                // Keep norms near 1 and other tensors small.
                if i < spec.hidden_size as usize * 1 {
                    1.0
                } else {
                    next() * 0.15
                }
            })
            .collect()
    };
    for threads in [1u32, 2, 4] {
        let engine = Engine::mold(
            spec,
            &weights,
            EngineConfig {
                threads,
                tier_override: Some(ComputeTier::Scalar4x),
                ..EngineConfig::default()
            },
        )
        .unwrap();
        assert_eq!(engine.threads(), threads as usize);
        let toks = [1u32, 5, 9, 2];
        let mut logits = vec![0.0f32; toks.len() * spec.vocab_size as usize];
        let stats = engine.forward(&toks, &mut logits).unwrap();
        let norm = logits.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(norm.is_finite() && norm > 0.0, "threads={threads}");
        assert!(stats.elapsed_ns > 0);
    }
}
