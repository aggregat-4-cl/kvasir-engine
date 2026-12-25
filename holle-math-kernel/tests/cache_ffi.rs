mod common;

use common::*;
use holle_math_kernel::ffi::*;
use holle_math_kernel::{
    encode_cache, load_cache_bytes, load_cache_file, validate_cache, CacheError, ComputeTier,
    Engine, EngineConfig, RydbergConfig, CACHE_HEADER_BYTES, CACHE_MAGIC, CACHE_PAGE_BYTES,
    CACHE_VERSION,
};

fn unique_path(tag: &str) -> std::path::PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!(
        "holle_tetra_{}_{}_{}.bin",
        tag,
        std::process::id(),
        holle_math_kernel::os::now_ns()
    ));
    p
}

#[test]
fn holle_tetra_roundtrip_is_bit_exact_and_page_aligned() {
    let spec = compact_spec();
    let weights = make_weights(&spec, 0x1234_5678_9abc_def0);
    let toks = tokens(6, spec.vocab_size as usize, 0x42);
    let v = spec.vocab_size as usize;

    let engine = Engine::mold(spec, &weights, EngineConfig::default()).expect("mold");
    let mut base_logits = vec![0.0f32; toks.len() * v];
    let base_stats = engine.forward(&toks, &mut base_logits).unwrap();

    let image = engine.encode_cache().expect("encode");
    assert_eq!(&image[0..8], CACHE_MAGIC);
    assert_eq!(image[12..16], (CACHE_HEADER_BYTES as u32).to_le_bytes());
    assert_eq!(image[16..20], (CACHE_PAGE_BYTES as u32).to_le_bytes());
    assert_eq!(image.len() % CACHE_PAGE_BYTES, 0);
    let view = validate_cache(&image).expect("validate");
    assert_eq!(view.spec, spec);
    assert_eq!(view.nodes_per_cluster, engine.layout().nodes);
    assert_eq!(view.weight_offset, CACHE_HEADER_BYTES as u64);
    assert_eq!(view.weight_bytes as usize, engine.layout().total_bytes);
    assert_eq!(
        view.spec_hash,
        holle_math_kernel::liquid_tetra::spec_fingerprint(&spec)
    );

    // Zero-copy bytes load: the engine must point directly into the tail of the
    // very same page-aligned buffer (no repacking copy).
    let mut bytes = holle_math_kernel::os::AlignedBytes::zeroed(image.len(), CACHE_PAGE_BYTES)
        .expect("aligned alloc");
    bytes.as_mut_slice().copy_from_slice(&image);
    let raw = bytes.as_ptr() as usize;
    assert_eq!(raw % CACHE_PAGE_BYTES, 0);
    let loaded = load_cache_bytes(bytes, &spec, EngineConfig::default()).expect("load bytes");
    assert_eq!(
        loaded.arena_bytes().as_ptr() as usize,
        raw + CACHE_HEADER_BYTES
    );
    assert_eq!(loaded.arena_bytes().len(), engine.layout().total_bytes);
    assert_eq!(loaded.arena_bytes(), engine.arena_bytes());
    let mut loaded_logits = vec![0.0f32; toks.len() * v];
    let loaded_stats = loaded.forward(&toks, &mut loaded_logits).unwrap();
    assert_eq!(
        loaded_logits, base_logits,
        "cache roundtrip must be bit-exact"
    );
    assert_eq!(loaded_stats.rydberg_blocked, base_stats.rydberg_blocked);
    assert_eq!(loaded_stats.total_macs, base_stats.total_macs);
    let dense = dense_forward(&spec, &weights, &toks);
    assert!(rel_l2(&loaded_logits, &dense) < 1e-4);

    // File save/load.
    let path = unique_path("roundtrip");
    engine
        .save_cache_file(path.to_str().unwrap().as_bytes())
        .expect("save");
    let meta = std::fs::metadata(&path).unwrap();
    assert_eq!(meta.len() as usize, image.len());
    let from_file = load_cache_file(
        path.to_str().unwrap().as_bytes(),
        &spec,
        EngineConfig::default(),
    )
    .expect("load file");
    assert_eq!(
        from_file.arena_bytes().as_ptr() as usize % CACHE_PAGE_BYTES,
        0
    );
    let mut file_logits = vec![0.0f32; toks.len() * v];
    from_file.forward(&toks, &mut file_logits).unwrap();
    assert_eq!(file_logits, base_logits);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn holle_tetra_detects_corruption_truncation_and_spec_mismatch() {
    let spec = compact_spec();
    let weights = make_weights(&spec, 0xfeed_face_cafe_beef);
    let engine = Engine::mold(spec, &weights, EngineConfig::default()).unwrap();
    let image = encode_cache(&engine).unwrap();
    assert_eq!(validate_cache(&image).unwrap().checksum_crc32 != 0, true);

    // 1. Payload bit flip -> checksum failure.
    let mut bad_payload = image.clone();
    let pos = CACHE_HEADER_BYTES + image.len() / 3;
    bad_payload[pos] ^= 0x01;
    assert_eq!(
        validate_cache(&bad_payload).unwrap_err(),
        CacheError::BadChecksum
    );

    // 2. Header bit flip (spec field) -> checksum failure first.
    let mut bad_header = image.clone();
    bad_header[64] ^= 0x80;
    assert_eq!(
        validate_cache(&bad_header).unwrap_err(),
        CacheError::BadChecksum
    );

    // 3. Magic.
    let mut bad_magic = image.clone();
    bad_magic[0] = b'X';
    assert_eq!(
        validate_cache(&bad_magic).unwrap_err(),
        CacheError::InvalidMagic
    );

    // 4. Version.
    let mut bad_ver = image.clone();
    bad_ver[8..12].copy_from_slice(&(CACHE_VERSION + 7).to_le_bytes());
    assert_eq!(
        validate_cache(&bad_ver).unwrap_err(),
        CacheError::UnsupportedVersion
    );

    // 5. Truncation.
    assert_eq!(
        validate_cache(&image[..100]).unwrap_err(),
        CacheError::Truncated
    );
    let mut bad_size = image.clone();
    bad_size.pop();
    assert_eq!(validate_cache(&bad_size).unwrap_err(), CacheError::BadSize);

    // 6. Spec mismatch on load (different GQA / hidden size).
    let mut other_spec = spec;
    other_spec.num_kv_heads = 3;
    let mut aligned =
        holle_math_kernel::os::AlignedBytes::zeroed(image.len(), CACHE_PAGE_BYTES).unwrap();
    aligned.as_mut_slice().copy_from_slice(&image);
    let err = load_cache_bytes(aligned, &other_spec, EngineConfig::default()).unwrap_err();
    assert_eq!(err, CacheError::SpecMismatch);

    // 7. Layout mismatch: ask for a different cluster granularity than stored.
    let mut aligned2 =
        holle_math_kernel::os::AlignedBytes::zeroed(image.len(), CACHE_PAGE_BYTES).unwrap();
    aligned2.as_mut_slice().copy_from_slice(&image);
    let other_nodes = if engine.layout().nodes == 8 { 4 } else { 8 };
    let err = load_cache_bytes(
        aligned2,
        &spec,
        EngineConfig {
            cluster_override: Some(other_nodes),
            ..EngineConfig::default()
        },
    )
    .unwrap_err();
    assert_eq!(err, CacheError::LayoutMismatch);

    // 8. NULL status / invalid FFI paths.
    let rc = unsafe {
        holle_load_tetra_cache(core::ptr::null(), core::ptr::null(), core::ptr::null_mut())
    };
    assert!(rc.is_null());
}

#[test]
fn forced_cluster_granularities_4_8_and_16_preserve_accuracy() {
    let spec = compact_spec();
    let weights = make_weights(&spec, 0x7777_1111_2222_3333);
    let toks = tokens(5, spec.vocab_size as usize, 0x31);
    let dense = dense_forward(&spec, &weights, &toks);
    let v = spec.vocab_size as usize;
    for nodes in [4u32, 8, 16] {
        let engine = Engine::mold(
            spec,
            &weights,
            EngineConfig {
                cluster_override: Some(nodes),
                ..EngineConfig::default()
            },
        )
        .unwrap();
        assert_eq!(engine.layout().nodes, nodes as usize);
        assert_eq!(engine.caps().nodes_per_cluster, nodes);
        // Every padded matrix dimension is a whole number of clusters.
        let l = engine.layout();
        for layer in &l.layers {
            for m in [
                &layer.wq, &layer.wk, &layer.wv, &layer.wo, &layer.wg, &layer.wu,
            ] {
                assert_eq!(m.padded_rows % nodes as usize, 0);
                assert_eq!(m.padded_cols % 8, 0);
                assert_eq!(m.data.offset % 16, 0, "64-byte aligned tensor");
            }
            assert_eq!(layer.wd.padded_cols % nodes as usize, 0);
            assert_eq!(layer.wd.padded_cols, l.pr_i);
        }
        assert_eq!(l.lm_head.padded_rows % nodes as usize, 0);
        let mut logits = vec![0.0f32; toks.len() * v];
        engine.forward(&toks, &mut logits).unwrap();
        let err = rel_l2(&logits, &dense);
        eprintln!("[forced nodes={nodes}] rel_l2_vs_dense={err:.3e}");
        assert!(err < 1e-4, "nodes={nodes} error {err:e}");
        // Cluster storage alignment and size: 64 bytes per 16-slot cluster.
        let mut buf = holle_math_kernel::TetraBuffer::new(l.pr_i, nodes as usize);
        assert_eq!(buf.clusters().as_ptr() as usize % 64, 0);
        assert_eq!(std::mem::size_of::<holle_math_kernel::TetraCluster>(), 64);
        buf.set(7, 1.5);
        assert_eq!(buf.get(7), 1.5);
        assert_eq!(buf.padded_len(), l.pr_i);
    }
    // Invalid override is rejected.
    let err = Engine::mold(
        spec,
        &weights,
        EngineConfig {
            cluster_override: Some(6),
            ..EngineConfig::default()
        },
    )
    .unwrap_err();
    assert_eq!(err, holle_math_kernel::EngineError::InvalidConfig);
}

#[test]
fn ffi_incremental_kv_contract_and_errors() {
    let spec = qwen_spec();
    let weights = make_weights(&spec, 0xa11c_e55e_0123_4567);
    let toks = tokens(5, spec.vocab_size as usize, 0x3210);

    let mut mold_status = 0i32;
    let handle = unsafe { holle_liquid_mold(&spec, weights.as_ptr(), &mut mold_status) };
    assert_eq!(mold_status, 0);
    assert!(!handle.is_null());

    let mut status = 0i32;
    let kv = unsafe { holle_kv_alloc(handle, spec.max_seq_len, &mut status) };
    assert_eq!(status, 0);
    assert!(!kv.is_null());

    let mut logits = vec![0.0f32; spec.vocab_size as usize];
    for (pos, &token) in toks.iter().enumerate() {
        let rc = unsafe {
            holle_forward_step(handle, kv, token, pos as u32, logits.as_mut_ptr(), core::ptr::null_mut())
        };
        assert_eq!(rc, 0);
    }

    assert_eq!(unsafe { holle_kv_reset(kv) }, 0);
    assert_eq!(unsafe { holle_kv_reset(core::ptr::null_mut()) }, -1);
    assert_eq!(unsafe { holle_forward_step(handle, kv, toks[0], spec.max_seq_len, logits.as_mut_ptr(), core::ptr::null_mut()) }, -17);
    assert_eq!(unsafe { holle_forward_step(handle, kv, spec.vocab_size, 0, logits.as_mut_ptr(), core::ptr::null_mut()) }, -15);

    unsafe {
        holle_kv_free(kv);
        holle_liquid_destroy(handle);
    }
}

#[test]
fn ffi_c_abi_contract_works_end_to_end() {
    let spec = qwen_spec();
    let weights = make_weights(&spec, 0xabcd_ef01_2345_6789);
    let toks = tokens(4, spec.vocab_size as usize, 0x2468);
    let dense = dense_forward(&spec, &weights, &toks);
    let v = spec.vocab_size as usize;

    let mut expected_floats = 0u64;
    let rc = holle_liquid_model_weights_floats(&spec, &mut expected_floats);
    assert_eq!(rc, 0);
    assert_eq!(expected_floats as usize, weights.len());

    let mut caps = holle_math_kernel::CpuCaps::default();
    assert_eq!(holle_liquid_cpu_caps(&mut caps), 0);
    assert!(matches!(
        caps.compute_tier(),
        ComputeTier::Avx2Fma | ComputeTier::Sse42 | ComputeTier::Scalar4x
    ));
    assert_eq!(holle_liquid_cache_version(), CACHE_VERSION);
    let mut ryd = RydbergConfig::disabled();
    assert_eq!(unsafe { holle_liquid_default_rydberg(&mut ryd) }, 0);
    assert_eq!(ryd, RydbergConfig::default());

    let mut status = 123;
    let handle = unsafe { holle_liquid_mold(&spec, weights.as_ptr(), &mut status) };
    assert!(!handle.is_null());
    assert_eq!(status, 0);

    let mut stats = HolleStats::default();
    assert_eq!(unsafe { holle_liquid_stats(handle, &mut stats) }, 0);
    assert_eq!(stats.cpu.compute_tier(), caps.compute_tier());
    assert!(stats.threads >= 1);
    assert_eq!(stats.rydberg_enabled, 1);

    // Toggle Rydberg aggressively through the C ABI and run.
    let aggr = RydbergConfig::aggressive();
    assert_eq!(unsafe { holle_liquid_set_rydberg(handle, &aggr) }, 0);
    let mut logits = vec![0.0f32; toks.len() * v];
    let rc = unsafe {
        holle_liquid_forward(
            handle,
            toks.as_ptr(),
            toks.len() as u32,
            logits.as_mut_ptr(),
            &mut stats,
        )
    };
    assert_eq!(rc, 0);
    assert_eq!(stats.rydberg_enabled, 1);
    assert_eq!(stats.last.seq_len, toks.len() as u32);
    assert_eq!(stats.last.layers, spec.num_layers);
    assert!(stats.last.rydberg_candidates > 0);
    assert!(stats.last.rydberg_blocked > 0);
    assert!(stats.last.rydberg_sparsity_ratio > 0.0);
    assert!(stats.last.elapsed_ns > 0);
    let aggr_rel = rel_l2(&logits, &dense);
    eprintln!(
        "[ffi aggressive] rel_l2={aggr_rel:.3e} sparsity={:.4} ops_saved={:.4} blocked={}/{}",
        stats.last.rydberg_sparsity_ratio,
        stats.last.rydberg_ops_saved_ratio,
        stats.last.rydberg_blocked,
        stats.last.rydberg_candidates
    );
    assert!(
        aggr_rel.is_finite() && aggr_rel < 0.5,
        "aggressive still tracks the dense reference loosely: {aggr_rel:e}"
    );

    // Disable Rydberg via ABI -> dense equivalence.
    let off = RydbergConfig::disabled();
    assert_eq!(unsafe { holle_liquid_set_rydberg(handle, &off) }, 0);
    logits.fill(0.0);
    let rc = unsafe {
        holle_liquid_forward(
            handle,
            toks.as_ptr(),
            toks.len() as u32,
            logits.as_mut_ptr(),
            &mut stats,
        )
    };
    assert_eq!(rc, 0);
    assert_eq!(stats.last.rydberg_blocked, 0);
    assert!(rel_l2(&logits, &dense) < 1e-4);

    // Save via ABI, destroy, load via ABI, compare bit-exact.
    let path = unique_path("ffi");
    let c_path = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
    assert_eq!(
        unsafe { holle_save_tetra_cache(handle, c_path.as_ptr()) },
        0
    );
    unsafe { holle_liquid_destroy(handle) };

    let mut status2 = 123;
    let loaded = unsafe { holle_load_tetra_cache(&spec, c_path.as_ptr(), &mut status2) };
    assert!(!loaded.is_null(), "load status {status2}");
    assert_eq!(status2, 0);
    // Match the dense Rydberg-disabled config that produced `logits`.
    assert_eq!(unsafe { holle_liquid_set_rydberg(loaded, &off) }, 0);
    let mut loaded_logits = vec![0.0f32; toks.len() * v];
    let rc = unsafe {
        holle_liquid_forward(
            loaded,
            toks.as_ptr(),
            toks.len() as u32,
            loaded_logits.as_mut_ptr(),
            core::ptr::null_mut(),
        )
    };
    assert_eq!(rc, 0);
    assert_eq!(loaded_logits, logits);
    unsafe { holle_liquid_destroy(loaded) };
    let _ = std::fs::remove_file(&path);

    // Error paths: invalid spec, invalid token, empty input, wrong weights.
    let mut bad_spec = spec;
    bad_spec.num_heads = 5; // not divisible by num_kv_heads=2, hidden mismatch
    let mut bad_status = 0;
    let bad = unsafe { holle_liquid_mold(&bad_spec, weights.as_ptr(), &mut bad_status) };
    assert!(bad.is_null());
    assert_eq!(
        bad_status,
        holle_math_kernel::EngineError::InvalidSpec.code()
    );

    let handle = unsafe { holle_liquid_mold(&spec, weights.as_ptr(), &mut status) };
    assert!(!handle.is_null());
    let mut out = vec![0.0f32; 2 * v];
    let bad_toks = [spec.vocab_size + 5];
    assert_eq!(
        unsafe {
            holle_liquid_forward(
                handle,
                bad_toks.as_ptr(),
                1,
                out.as_mut_ptr(),
                core::ptr::null_mut(),
            )
        },
        holle_math_kernel::EngineError::InvalidToken.code()
    );
    assert_eq!(
        unsafe {
            holle_liquid_forward(
                handle,
                toks.as_ptr(),
                0,
                out.as_mut_ptr(),
                core::ptr::null_mut(),
            )
        },
        -1
    );
    assert_eq!(
        unsafe {
            holle_liquid_forward(
                handle,
                toks.as_ptr(),
                2,
                out.as_mut_ptr(),
                core::ptr::null_mut(),
            )
        },
        0
    );
    let too_many = vec![0u32; spec.max_seq_len as usize + 1];
    let mut big_out = vec![0.0f32; too_many.len() * v];
    assert_eq!(
        unsafe {
            holle_liquid_forward(
                handle,
                too_many.as_ptr(),
                too_many.len() as u32,
                big_out.as_mut_ptr(),
                core::ptr::null_mut(),
            )
        },
        holle_math_kernel::EngineError::SequenceTooLong.code()
    );
    unsafe { holle_liquid_destroy(handle) };
    // Destroying NULL is a no-op.
    unsafe { holle_liquid_destroy(core::ptr::null_mut()) };
}

#[test]
fn model_spec_validation_rejects_inconsistent_shapes() {
    let base = compact_spec();
    let mut bad = base;
    bad.hidden_size += 1;
    assert!(bad.validate().is_err());
    let mut bad = base;
    bad.num_heads = 0;
    assert!(bad.validate().is_err());
    let mut bad = base;
    bad.rope_theta = 0.0;
    assert!(bad.validate().is_err());
    let mut bad = base;
    bad.flags |= 1 << 9;
    assert!(bad.validate().is_err());
    // Valid specs both pass.
    for s in [llama_spec(), qwen_spec(), compact_spec()] {
        assert!(s.validate().is_ok());
        let blob = make_weights(&s, 7);
        assert_eq!(blob.len(), holle_math_kernel::weights_floats(&s).unwrap());
    }
}
