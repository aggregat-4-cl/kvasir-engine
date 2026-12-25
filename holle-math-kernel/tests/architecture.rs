mod common;

use common::*;
use holle_math_kernel::{
    cpu_caps, rmsnorm, rope_inplace, rydberg_block, softmax_inplace, swiglu, ComputeTier, Engine,
    EngineConfig, ModelSpec, RydbergConfig,
};

fn base_candidates(i: usize) -> u64 {
    let apex = (i + 3) / 4;
    (i - apex) as u64
}

#[test]
fn morphogenesis_llama_and_qwen_match_dense_reference() {
    let host = cpu_caps::detect();
    assert!(matches!(
        host.compute_tier(),
        ComputeTier::Avx2Fma | ComputeTier::Sse42 | ComputeTier::Scalar4x
    ));
    assert!(matches!(host.nodes_per_cluster, 4 | 8 | 16));
    assert!(host.l1d_bytes >= 1024 && host.l2_bytes >= host.l1d_bytes);
    assert!(host.physical_cores >= 1 && host.logical_cpus >= host.physical_cores);

    let models: [(&str, ModelSpec, u64); 2] = [
        ("llama", llama_spec(), 0x1111_2222_3333_4444),
        ("qwen", qwen_spec(), 0x5555_6666_7777_8888),
    ];

    for (name, spec, seed) in models {
        let weights = make_weights(&spec, seed);
        assert_eq!(
            weights.len(),
            holle_math_kernel::weights_floats(&spec).unwrap()
        );
        let engine = Engine::mold(spec, &weights, EngineConfig::default()).expect("mold");
        assert_eq!(engine.caps().compute_tier(), host.compute_tier());
        assert_eq!(
            engine.caps().nodes_per_cluster as usize,
            engine.layout().nodes
        );
        assert!(matches!(engine.layout().nodes, 4 | 8 | 16));
        assert_eq!(engine.layout().nodes % 4, 0);
        assert_eq!(
            engine.layout().layers[0].wq.bias.is_some(),
            spec.has_qkv_bias(),
            "{name} qkv bias"
        );
        assert_eq!(
            engine.layout().layers[0].wg.bias.is_some(),
            spec.has_ffn_bias(),
            "{name} ffn bias"
        );
        assert_eq!(
            engine.layout().lm_head.bias.is_some(),
            spec.has_lm_head_bias(),
            "{name} lm bias"
        );
        // Cluster-size-specific padding: every matrix is a whole number of clusters.
        let l = engine.layout();
        let n = l.nodes;
        assert_eq!(l.layers[0].wq.padded_rows % n, 0);
        assert_eq!(l.pr_i % n, 0);
        assert_eq!(l.layers[0].wd.padded_cols, l.pr_i);

        let seq = 5;
        let toks = tokens(seq, spec.vocab_size as usize, seed ^ 0xabcd);
        let dense = dense_forward(&spec, &weights, &toks);
        let v = spec.vocab_size as usize;
        let mut logits = vec![0.0f32; seq * v];
        let stats = engine.forward(&toks, &mut logits).expect("forward");

        let err = rel_l2(&logits, &dense);
        let max = max_abs(&logits, &dense);
        eprintln!(
            "[{name}] tier={:?} nodes={} gqa_group={} rel_l2={err:.3e} max_abs={max:.3e} sparsity={:.4} ops_saved={:.4}",
            engine.caps().compute_tier(),
            engine.layout().nodes,
            spec.gqa_group(),
            stats.rydberg_sparsity_ratio,
            stats.rydberg_ops_saved_ratio
        );
        assert!(
            err < 1e-4,
            "{name}: relative L2 error {err:e} >= 1e-4 (max abs {max:e})"
        );
        assert_eq!(stats.seq_len, seq as u32);
        assert_eq!(stats.layers, spec.num_layers);
        assert_eq!(
            stats.rydberg_candidates,
            seq as u64 * spec.num_layers as u64 * base_candidates(spec.intermediate_size as usize)
        );
        assert!(stats.rydberg_blocked <= stats.rydberg_candidates);
        assert!(stats.elapsed_ns > 0);
        assert_eq!(spec.gqa_group(), if name == "llama" { 4 } else { 3 });
    }
}

#[test]
fn all_three_tiers_are_numerically_equivalent_and_adapt_granularity() {
    let host = cpu_caps::detect();
    let spec = compact_spec();
    let weights = make_weights(&spec, 0x0f0f_1234_5678_9abc);
    let toks = tokens(6, spec.vocab_size as usize, 0x77);
    let dense = dense_forward(&spec, &weights, &toks);
    let v = spec.vocab_size as usize;

    let tiers = [
        ComputeTier::Scalar4x,
        ComputeTier::Sse42,
        ComputeTier::Avx2Fma,
    ];
    let mut outputs: Vec<(ComputeTier, usize, Vec<f32>)> = Vec::new();
    for tier in tiers {
        if tier > host.compute_tier() {
            eprintln!("skipping {tier:?}: not supported by host CPU");
            continue;
        }
        let cfg = EngineConfig {
            tier_override: Some(tier),
            rydberg: RydbergConfig::disabled(),
            ..EngineConfig::default()
        };
        let engine = Engine::mold(spec, &weights, cfg).expect("mold tier");
        assert_eq!(engine.caps().compute_tier(), tier);
        let nodes = engine.layout().nodes;
        // Cache-adaptive granularity: Scalar -> 4, SSE -> 8 (when cache allows),
        // AVX2 -> up to 16; every tier picks a valid tetrahedral multiple.
        assert!(matches!(nodes, 4 | 8 | 16));
        if tier == ComputeTier::Scalar4x {
            assert_eq!(nodes, 4);
        }
        let mut logits = vec![0.0f32; toks.len() * v];
        let stats = engine.forward(&toks, &mut logits).expect("forward tier");
        let err = rel_l2(&logits, &dense);
        eprintln!(
            "[tier {tier:?}] nodes={nodes} rel_l2_vs_dense={err:.3e} elapsed_ns={}",
            stats.elapsed_ns
        );
        assert!(err < 1e-4, "tier {tier:?} dense error {err:e}");
        outputs.push((tier, nodes, logits));
    }
    assert_eq!(
        outputs.len(),
        3,
        "this host should support AVX2+FMA, SSE4.2 and Scalar-4x"
    );

    for i in 0..outputs.len() {
        for j in (i + 1)..outputs.len() {
            let (ta, na, a) = &outputs[i];
            let (tb, nb, b) = &outputs[j];
            let rel = rel_l2(a, b);
            let max = max_abs(a, b);
            eprintln!(
                "[tier pair {ta:?}({na}) vs {tb:?}({nb})] rel_l2={rel:.3e} max_abs={max:.3e}"
            );
            assert!(rel < 5e-5, "tier {ta:?} vs {tb:?} relative diff {rel:e}");
            assert!(max < 2e-4, "tier {ta:?} vs {tb:?} max abs diff {max:e}");
        }
    }
    // Granularity is actually heterogeneous across tiers on this machine.
    let nodes_set: std::collections::BTreeSet<usize> = outputs.iter().map(|(_, n, _)| *n).collect();
    assert!(nodes_set.contains(&4));
    assert!(
        nodes_set.len() >= 2,
        "tiers should adapt cluster granularity: {nodes_set:?}"
    );
}

#[test]
fn rydberg_branchless_masks_and_apex_renormalisation_all_tiers() {
    let host = cpu_caps::detect();
    let tiers = [
        ComputeTier::Scalar4x,
        ComputeTier::Sse42,
        ComputeTier::Avx2Fma,
    ];
    // 16 nodes = 4 tetrahedra. Real length 15 so the last apex is padding.
    let original: Vec<f32> = vec![
        0.01, 0.50, -0.02, 0.80, // 3 blocked bases? 0.01, -0.02 blocked; 0.5 active
        -0.30, 0.04, 0.00, -0.60, // -0.30 active; 0.04, 0.0 blocked
        0.20, -0.10, 0.03, 0.40, // all three small -> all blocked
        -0.90, 0.70, 0.02, 0.30, // 0.02 blocked, others active; apex index 15 is padding
    ];
    let threshold = 0.1f32;
    let mut reference: Option<(Vec<f32>, Vec<u32>, usize)> = None;

    for tier in tiers {
        if tier > host.compute_tier() {
            continue;
        }
        let mut h = original.clone();
        let mut indices = vec![0u32; h.len()];
        let (count, stats) = rydberg_block(tier, &mut h, 15, threshold, &mut indices);
        indices.truncate(count);

        assert_eq!(
            stats.candidates, 12,
            "real base nodes among first 15 channels"
        );
        assert_eq!(stats.blocked, 7);
        assert_eq!(stats.active_count, count);
        assert_eq!(count, 16 - 7);
        assert_eq!(
            stats.renorm_events, 4,
            "every tetrahedron dropped non-zero energy"
        );

        // Base branches below threshold are exactly zero; active ones unchanged.
        for (i, &orig) in original.iter().enumerate().take(15) {
            if i % 4 == 3 {
                continue; // apex is always active and renormalised
            }
            if orig.abs() <= threshold {
                assert_eq!(h[i], 0.0, "tier {tier:?} node {i} must be masked");
                assert!(!indices.contains(&(i as u32)));
            } else {
                assert_eq!(
                    h[i], orig,
                    "tier {tier:?} active node {i} must be untouched"
                );
                assert!(indices.contains(&(i as u32)));
            }
        }
        // Apex nodes (0,4,8,12 local index 3) are always in the active list.
        for apex in [3u32, 7, 11, 15] {
            assert!(
                indices.contains(&apex),
                "apex {apex} missing from active list"
            );
        }
        // Active list is strictly increasing (compaction is order-preserving).
        assert!(indices.windows(2).all(|w| w[0] < w[1]));

        // Energy conservation per tetrahedron: apex absorbed dropped energy.
        for t in 0..4 {
            let base = t * 4;
            let orig_energy: f32 = original[base..base + 4].iter().map(|v| v * v).sum();
            let new_energy: f32 = h[base..base + 4].iter().map(|v| v * v).sum();
            assert!(
                (orig_energy - new_energy).abs() <= 2e-6 * orig_energy.max(1.0),
                "tier {tier:?} tetra {t}: energy {orig_energy} -> {new_energy}"
            );
            // Apex sign is preserved.
            assert_eq!(
                h[base + 3].is_sign_negative(),
                original[base + 3].is_sign_negative()
            );
        }

        match &reference {
            None => reference = Some((h.clone(), indices.clone(), count)),
            Some((rh, ri, rc)) => {
                assert_eq!(&indices, ri, "active lists differ across tiers");
                assert_eq!(count, *rc);
                let max = max_abs(&h, rh);
                assert!(max < 1e-6, "rydberg tiers diverge by {max:e}");
            }
        }
    }
}

#[test]
fn rydberg_threshold_scales_by_depth() {
    let cfg = RydbergConfig::default();
    // Entry and exit layers are conservative; middle layers aggressive.
    let outer_lo = holle_math_kernel::rydberg_layer_scale(0, 5, &cfg);
    let mid = holle_math_kernel::rydberg_layer_scale(2, 5, &cfg);
    let outer_hi = holle_math_kernel::rydberg_layer_scale(4, 5, &cfg);
    assert_eq!(outer_lo, cfg.conservative_scale);
    assert_eq!(outer_hi, cfg.conservative_scale);
    assert_eq!(mid, cfg.aggressive_scale);
    assert!(outer_lo < holle_math_kernel::rydberg_layer_scale(1, 5, &cfg));
    assert!(holle_math_kernel::rydberg_layer_scale(1, 5, &cfg) < mid);
    // Two-layer and single-layer models are always in the conservative regime.
    assert_eq!(
        holle_math_kernel::rydberg_layer_scale(0, 2, &cfg),
        cfg.conservative_scale
    );
    assert_eq!(
        holle_math_kernel::rydberg_layer_scale(1, 2, &cfg),
        cfg.conservative_scale
    );
    assert_eq!(
        holle_math_kernel::rydberg_layer_scale(0, 1, &cfg),
        cfg.conservative_scale
    );
}

#[test]
fn rydberg_aggressive_blocks_more_than_default_and_saves_ops() {
    let spec = compact_spec();
    let weights = make_weights(&spec, 0xdead_beef_1234_5678);
    let toks = tokens(8, spec.vocab_size as usize, 0x99);
    let v = spec.vocab_size as usize;

    let mut dense = vec![0.0f32; toks.len() * v];
    let eng_dense = Engine::mold(
        spec,
        &weights,
        EngineConfig {
            rydberg: RydbergConfig::disabled(),
            ..EngineConfig::default()
        },
    )
    .unwrap();
    let sd = eng_dense.forward(&toks, &mut dense).unwrap();
    assert_eq!(sd.rydberg_blocked, 0);
    assert_eq!(sd.rydberg_sparsity_ratio, 0.0);

    let mut default_out = vec![0.0f32; toks.len() * v];
    let eng_default = Engine::mold(spec, &weights, EngineConfig::default()).unwrap();
    let sdef = eng_default.forward(&toks, &mut default_out).unwrap();
    assert!(sdef.rydberg_candidates > 0);
    assert!(
        sdef.rydberg_blocked > 0,
        "default Rydberg should block some low-excitation branches"
    );
    assert!(rel_l2(&default_out, &dense) < 1e-4);

    let mut aggr_out = vec![0.0f32; toks.len() * v];
    let eng_aggr = Engine::mold(
        spec,
        &weights,
        EngineConfig {
            rydberg: RydbergConfig::aggressive(),
            ..EngineConfig::default()
        },
    )
    .unwrap();
    let sag = eng_aggr.forward(&toks, &mut aggr_out).unwrap();
    eprintln!(
        "rydberg default: blocked {}/{} ({:.4}), ops_saved={:.4}; aggressive: blocked {}/{} ({:.4}), ops_saved={:.4}, dense_rel_err={:.3e}",
        sdef.rydberg_blocked, sdef.rydberg_candidates, sdef.rydberg_sparsity_ratio,
        sdef.rydberg_ops_saved_ratio,
        sag.rydberg_blocked, sag.rydberg_candidates, sag.rydberg_sparsity_ratio,
        sag.rydberg_ops_saved_ratio, rel_l2(&aggr_out, &dense)
    );
    assert!(sag.rydberg_blocked > sdef.rydberg_blocked);
    assert!(sag.rydberg_sparsity_ratio > 0.05);
    assert!(sag.rydberg_ops_saved_ratio > 0.005);
    assert_eq!(
        sag.rydberg_down_macs_saved,
        sag.rydberg_blocked * spec.hidden_size as u64
    );
    assert!(sag.rydberg_renorm_events > 0);
}

#[test]
fn balanced_rydberg_respects_strict_relative_error_budget() {
    let fixtures = [
        (compact_spec(), 0x92a5_3214_eb1f_0987u64),
        (llama_spec(), 0x2314_5a67_cdef_9087u64),
        (qwen_spec(), 0x5189_42ab_67cd_ef01u64),
    ];
    for (spec, seed) in fixtures {
        let weights = make_weights(&spec, seed);
        let toks = tokens(6, spec.vocab_size as usize, seed ^ 0xbadc_0ffe);
        let mut dense = vec![0.0f32; toks.len() * spec.vocab_size as usize];
        let dense_engine = Engine::mold(
            spec,
            &weights,
            EngineConfig {
                rydberg: RydbergConfig::disabled(),
                ..EngineConfig::default()
            },
        )
        .unwrap();
        dense_engine.forward(&toks, &mut dense).unwrap();

        let mut blocked = vec![0.0f32; dense.len()];
        let engine = Engine::mold(
            spec,
            &weights,
            EngineConfig {
                rydberg: RydbergConfig::balanced(),
                ..EngineConfig::default()
            },
        )
        .unwrap();
        let stats = engine.forward(&toks, &mut blocked).unwrap();
        let error = rel_l2(&blocked, &dense);
        assert!(error < 1.5e-3, "balanced Rydberg rel_l2={error:e}");
        assert!(stats.rydberg_blocked > 0);
    }
}

#[test]
fn incremental_kv_step_matches_full_forward_last_position() {
    let spec = qwen_spec();
    let weights = make_weights(&spec, 0x51a7_e3cc_8821_f91u64);
    let toks = tokens(6, spec.vocab_size as usize, 0x1357_2468);

    let engine = Engine::mold(
        spec,
        &weights,
        EngineConfig {
            rydberg: RydbergConfig::disabled(),
            ..EngineConfig::default()
        },
    )
    .unwrap();
    let mut full = vec![0.0f32; toks.len() * spec.vocab_size as usize];
    engine.forward(&toks, &mut full).unwrap();

    let mut kv = holle_math_kernel::HolleKvCache::allocate(
        spec.num_layers as usize,
        spec.num_kv_heads as usize,
        spec.max_seq_len as usize,
        spec.head_dim as usize,
    )
    .unwrap();
    let mut last = vec![0.0f32; spec.vocab_size as usize];
    for (pos, &token) in toks.iter().enumerate() {
        engine.forward_step(&mut kv, token, pos, &mut last).unwrap();
    }

    let want = &full[(toks.len() - 1) * spec.vocab_size as usize..toks.len() * spec.vocab_size as usize];
    let err = rel_l2(&last, want);
    eprintln!("incremental kv rel_l2_vs_full_last={err:.3e}");
    assert!(err < 1.5e-3, "incremental KV rel_l2={err:e}");
    assert_eq!(kv.seq_pos(), toks.len());

    kv.reset();
    assert_eq!(kv.seq_pos(), 0);
}

#[test]
fn primitives_match_reference_across_tiers() {
    let host = cpu_caps::detect();
    let tiers = [
        ComputeTier::Scalar4x,
        ComputeTier::Sse42,
        ComputeTier::Avx2Fma,
    ];
    let x: Vec<f32> = (0..37).map(|i| ((i as f32) * 0.37).sin() + 0.2).collect();
    let w: Vec<f32> = (0..37).map(|i| 0.8 + 0.01 * i as f32).collect();
    let eps = 1e-5;

    // Reference RMSNorm.
    let mean = x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (mean + eps as f64).sqrt() as f32;
    let want_norm: Vec<f32> = x.iter().zip(&w).map(|(a, b)| a * inv * b).collect();

    let mut first: Option<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> = None;
    for tier in tiers {
        if tier > host.compute_tier() {
            continue;
        }
        let mut out = vec![0.0f32; x.len()];
        rmsnorm(tier, &x, &w, &mut out, eps);
        assert!(rel_l2(&out, &want_norm) < 5e-6);

        // Softmax.
        let mut sm = x.clone();
        softmax_inplace(tier, &mut sm);
        let sum: f32 = sm.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4);
        assert!(sm.iter().all(|v| *v > 0.0));

        // SwiGLU.
        let up: Vec<f32> = x.iter().map(|v| 0.5 - v * 0.3).collect();
        let mut sw = vec![0.0f32; x.len()];
        swiglu(tier, &x, &up, &mut sw);
        for i in 0..x.len() {
            let want = (x[i] / (1.0 + (-x[i]).exp())) * up[i];
            assert!(
                (sw[i] - want).abs() < 1e-5,
                "swiglu {tier:?} i={i} got {} want {}",
                sw[i],
                want
            );
        }

        // RoPE.
        let mut rope = vec![0.0f32; 4 * 2 * 8];
        for (i, v) in rope.iter_mut().enumerate() {
            *v = ((i as f32) * 0.13).sin();
        }
        let rope_orig = rope.clone();
        rope_inplace(tier, &mut rope, 4, 2, 8, 10_000.0);
        // Compare with reference formula on head 0, pos 1.
        let half = 4;
        for i in 0..half {
            let inv = 10_000.0f32.powf(-((2 * i) as f32) / 8.0);
            let (s, c) = (1.0 * inv).sin_cos();
            let a = rope_orig[16 + i];
            let b = rope_orig[16 + i + half];
            let want_a = a * c - b * s;
            let want_b = b * c + a * s;
            assert!(
                (rope[16 + i] - want_a).abs() < 2e-5,
                "i={i} got {} want {want_a}",
                rope[16 + i]
            );
            assert!((rope[16 + i + half] - want_b).abs() < 2e-5);
        }

        let tuple = (out, sm, sw, rope, vec![0.0f32; 0]);
        match &first {
            None => first = Some(tuple),
            Some((a, b, c, d, _)) => {
                assert!(max_abs(&tuple.0, a) < 1e-6);
                assert!(max_abs(&tuple.1, b) < 1e-6);
                assert!(max_abs(&tuple.2, c) < 1e-6);
                assert!(max_abs(&tuple.3, d) < 1e-6);
            }
        }
    }
}
