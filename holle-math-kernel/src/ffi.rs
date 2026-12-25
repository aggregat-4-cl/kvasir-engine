//! Stable C ABI. See `include/holle_math_kernel.h` for the documented contract
//! and the canonical guest weight-blob order.

use crate::cpu_caps::{self, CpuCaps};
use crate::engine::{Engine, ForwardStats};
use crate::kv_cache::HolleKvCache;
use crate::liquid_tetra::{weights_floats, EngineConfig, EngineError, ModelSpec, RydbergConfig};
use crate::tetra_cache::{self, CACHE_VERSION};
use alloc::boxed::Box;
use core::ffi::{c_char, CStr};

/// Opaque engine handle seen by C callers.
#[repr(C)]
pub struct HolleEngine {
    pub(crate) engine: Engine,
    pub(crate) last: ForwardStats,
}

/// Aggregate stats returned by `holle_liquid_stats` / `holle_liquid_forward`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct HolleStats {
    pub cpu: CpuCaps,
    pub threads: u32,
    pub rydberg_enabled: u32,
    pub last: ForwardStats,
}

fn set_status(status: *mut i32, value: i32) {
    if !status.is_null() {
        unsafe {
            *status = value;
        }
    }
}

fn make_handle(engine: Engine) -> *mut HolleEngine {
    Box::into_raw(Box::new(HolleEngine {
        engine,
        last: ForwardStats::default(),
    }))
}

fn fill_stats(handle: &HolleEngine) -> HolleStats {
    HolleStats {
        cpu: handle.engine.caps,
        threads: handle.engine.threads() as u32,
        rydberg_enabled: handle.engine.config.rydberg.enabled,
        last: handle.last,
    }
}

/// Fills `out` with the runtime CPU capabilities (CPUID + cache geometry).
/// Returns 0 on success, negative on invalid arguments.
#[no_mangle]
pub extern "C" fn holle_liquid_cpu_caps(out: *mut CpuCaps) -> i32 {
    if out.is_null() {
        return -1;
    }
    unsafe {
        *out = cpu_caps::detect();
    }
    0
}

/// Returns the number of logical f32 weights expected for `spec`'s blob.
#[no_mangle]
pub extern "C" fn holle_liquid_model_weights_floats(
    spec: *const ModelSpec,
    out_floats: *mut u64,
) -> i32 {
    if spec.is_null() || out_floats.is_null() {
        return -1;
    }
    let s = unsafe { *spec };
    match weights_floats(&s) {
        Ok(n) => {
            unsafe {
                *out_floats = n as u64;
            }
            0
        }
        Err(e) => e.code(),
    }
}

/// Molds a guest model: detects the CPU, selects the liquid cluster size,
/// repacks the flat weight blob into the tetrahedral arena and creates the
/// lock-free worker pool. Returns NULL on error (see `status`).
///
/// # Safety
/// `spec` must point to a readable `HolleModelSpec`; `weights` must point to
/// `holle_liquid_model_weights_floats(spec)` readable f32 values.
#[no_mangle]
pub unsafe extern "C" fn holle_liquid_mold(
    spec: *const ModelSpec,
    weights: *const f32,
    status: *mut i32,
) -> *mut HolleEngine {
    holle_liquid_mold_ex(spec, weights, 0, core::ptr::null(), status)
}

/// Extended mold with explicit worker count (`threads == 0` selects the
/// CPUID-detected physical core count) and Rydberg configuration (`NULL` keeps
/// the default preset). `threads` is clamped to the logical CPUs available to
/// the process.
///
/// # Safety
/// Same pointer requirements as [`holle_liquid_mold`]; `rydberg` may be NULL.
#[no_mangle]
pub unsafe extern "C" fn holle_liquid_mold_ex(
    spec: *const ModelSpec,
    weights: *const f32,
    threads: u32,
    rydberg: *const RydbergConfig,
    status: *mut i32,
) -> *mut HolleEngine {
    if spec.is_null() || weights.is_null() {
        set_status(status, -1);
        return core::ptr::null_mut();
    }
    let s = *spec;
    let n = match weights_floats(&s) {
        Ok(n) => n,
        Err(e) => {
            set_status(status, e.code());
            return core::ptr::null_mut();
        }
    };
    let cfg = EngineConfig {
        rydberg: if rydberg.is_null() {
            RydbergConfig::default()
        } else {
            *rydberg
        },
        threads,
        ..EngineConfig::default()
    };
    let blob = core::slice::from_raw_parts(weights, n);
    match Engine::mold(s, blob, cfg) {
        Ok(engine) => {
            set_status(status, 0);
            make_handle(engine)
        }
        Err(e) => {
            set_status(status, e.code());
            core::ptr::null_mut()
        }
    }
}

/// Reconfigures Rydberg blocking at runtime (e.g. toggle for benchmarks).
/// Returns 0 on success.
#[no_mangle]
pub unsafe extern "C" fn holle_liquid_set_rydberg(
    engine: *mut HolleEngine,
    cfg: *const RydbergConfig,
) -> i32 {
    if engine.is_null() || cfg.is_null() {
        return -1;
    }
    let c = *cfg;
    match (*engine).engine.set_rydberg(c) {
        Ok(()) => 0,
        Err(e) => e.code(),
    }
}

/// Runs a forward pass. `token_ids` has `n_tokens` entries; `logits_out` must
/// have room for `n_tokens * vocab_size` f32 values. Returns 0 on success.
#[no_mangle]
pub unsafe extern "C" fn holle_liquid_forward(
    engine: *mut HolleEngine,
    token_ids: *const u32,
    n_tokens: u32,
    logits_out: *mut f32,
    stats_out: *mut HolleStats,
) -> i32 {
    if engine.is_null() || token_ids.is_null() || logits_out.is_null() || n_tokens == 0 {
        return -1;
    }
    let handle = &mut *engine;
    let seq = n_tokens as usize;
    let vocab = handle.engine.layout().spec.vocab_size as usize;
    let out_len = match seq.checked_mul(vocab) {
        Some(n) => n,
        None => return EngineError::InvalidSpec.code(),
    };
    let tokens = core::slice::from_raw_parts(token_ids, seq);
    let logits = core::slice::from_raw_parts_mut(logits_out, out_len);
    match handle.engine.forward(tokens, logits) {
        Ok(stats) => {
            handle.last = stats;
            if !stats_out.is_null() {
                *stats_out = fill_stats(handle);
            }
            0
        }
        Err(e) => e.code(),
    }
}

/// Allocates an incremental KV cache for `engine`.
#[no_mangle]
pub unsafe extern "C" fn holle_kv_alloc(
    engine: *const HolleEngine,
    max_ctx: u32,
    status: *mut i32,
) -> *mut HolleKvCache {
    if engine.is_null() || max_ctx == 0 {
        set_status(status, -1);
        return core::ptr::null_mut();
    }
    let spec = (*engine).engine.layout().spec;
    let ctx = max_ctx as usize;
    match HolleKvCache::allocate(
        spec.num_layers as usize,
        spec.num_kv_heads as usize,
        ctx,
        spec.head_dim as usize,
    ) {
        Some(kv) => {
            set_status(status, 0);
            Box::into_raw(Box::new(kv))
        }
        None => {
            set_status(status, EngineError::AllocationFailed.code());
            core::ptr::null_mut()
        }
    }
}

/// Resets the KV sequence position and zeroes K/V.
#[no_mangle]
pub unsafe extern "C" fn holle_kv_reset(kv: *mut HolleKvCache) -> i32 {
    if kv.is_null() { return -1; }
    (*kv).reset();
    0
}

/// Frees an incremental KV cache.
#[no_mangle]
pub unsafe extern "C" fn holle_kv_free(kv: *mut HolleKvCache) {
    if !kv.is_null() {
        drop(Box::from_raw(kv));
    }
}

/// Runs one autoregressive token step using the persistent KV cache.
#[no_mangle]
pub unsafe extern "C" fn holle_forward_step(
    engine: *mut HolleEngine,
    kv: *mut HolleKvCache,
    token_id: u32,
    pos: u32,
    logits_out: *mut f32,
    stats_out: *mut HolleStats,
) -> i32 {
    if engine.is_null() || kv.is_null() || logits_out.is_null() {
        return -1;
    }
    let handle = &mut *engine;
    let vocab = handle.engine.layout().spec.vocab_size as usize;
    let logits = core::slice::from_raw_parts_mut(logits_out, vocab);
    match handle.engine.forward_step(&mut *kv, token_id, pos as usize, logits) {
        Ok(stats) => {
            handle.last = stats;
            if !stats_out.is_null() {
                *stats_out = fill_stats(handle);
            }
            0
        }
        Err(e) => e.code(),
    }
}

/// Saves the molded mesh + packed arena as a `.holle_tetra` file (NUL-terminated
/// narrow path). Returns 0 on success.
#[no_mangle]
pub unsafe extern "C" fn holle_save_tetra_cache(
    engine: *const HolleEngine,
    path: *const c_char,
) -> i32 {
    if engine.is_null() || path.is_null() {
        return -1;
    }
    let path_bytes = CStr::from_ptr(path).to_bytes();
    match (*engine).engine.save_cache_file(path_bytes) {
        Ok(()) => 0,
        Err(e) => e.code(),
    }
}

/// Loads a `.holle_tetra` file zero-copy into a page-aligned buffer. `spec`
/// must match the architecture recorded in the cache. Returns NULL on error.
#[no_mangle]
pub unsafe extern "C" fn holle_load_tetra_cache(
    spec: *const ModelSpec,
    path: *const c_char,
    status: *mut i32,
) -> *mut HolleEngine {
    if spec.is_null() || path.is_null() {
        set_status(status, -1);
        return core::ptr::null_mut();
    }
    holle_load_tetra_cache_ex(spec, path, 0, core::ptr::null(), status)
}

/// Extended `.holle_tetra` cache load with explicit worker count and Rydberg
/// configuration. Returns NULL on error and writes the status code.
///
/// # Safety
/// Same pointer requirements as [`holle_load_tetra_cache`]; `rydberg` may be NULL.
#[no_mangle]
pub unsafe extern "C" fn holle_load_tetra_cache_ex(
    spec: *const ModelSpec,
    path: *const c_char,
    threads: u32,
    rydberg: *const RydbergConfig,
    status: *mut i32,
) -> *mut HolleEngine {
    if spec.is_null() || path.is_null() {
        set_status(status, -1);
        return core::ptr::null_mut();
    }
    let cfg = EngineConfig {
        rydberg: if rydberg.is_null() {
            RydbergConfig::default()
        } else {
            *rydberg
        },
        threads,
        ..EngineConfig::default()
    };
    let path_bytes = CStr::from_ptr(path).to_bytes();
    match tetra_cache::load_cache_file(path_bytes, &*spec, cfg) {
        Ok(engine) => {
            set_status(status, 0);
            make_handle(engine)
        }
        Err(e) => {
            set_status(status, e.code());
            core::ptr::null_mut()
        }
    }
}

/// Fills `out` with engine capabilities + the last forward statistics.
#[no_mangle]
pub unsafe extern "C" fn holle_liquid_stats(
    engine: *const HolleEngine,
    out: *mut HolleStats,
) -> i32 {
    if engine.is_null() || out.is_null() {
        return -1;
    }
    *out = fill_stats(&*engine);
    0
}

/// Destroys an engine handle and joins its persistent workers. NULL is a no-op.
#[no_mangle]
pub unsafe extern "C" fn holle_liquid_destroy(engine: *mut HolleEngine) {
    if !engine.is_null() {
        drop(Box::from_raw(engine));
    }
}

/// Returns the `.holle_tetra` format version implemented by this library.
#[no_mangle]
pub extern "C" fn holle_liquid_cache_version() -> u32 {
    CACHE_VERSION
}

/// Writes the default Rydberg configuration into `out`.
#[no_mangle]
pub unsafe extern "C" fn holle_liquid_default_rydberg(out: *mut RydbergConfig) -> i32 {
    if out.is_null() {
        return -1;
    }
    *out = RydbergConfig::default();
    0
}

/// Writes the strict-error-budget balanced Rydberg configuration into `out`.
#[no_mangle]
pub unsafe extern "C" fn holle_liquid_balanced_rydberg(out: *mut RydbergConfig) -> i32 {
    if out.is_null() {
        return -1;
    }
    *out = RydbergConfig::balanced();
    0
}
