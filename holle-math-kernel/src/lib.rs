//! # HOLLE Math Kernel
//!
//! HOLLE Math Kernel — KVASIR Engine.
//! Copyright (c) 2026 Aggregat 4 (Chile). SPDX-License-Identifier: Apache-2.0.
//!
//! * `#![no_std]` (+ `alloc`) in production builds, zero third-party crates.
//! * Runtime CPUID dispatch: AVX2+FMA, SSE4.2 or Scalar-4x, with real L1/L2
//!   cache detection. The library is compiled for the x86-64 baseline, so old
//!   CPUs never execute an unsupported instruction.
//! * Liquid tetrahedral mesh (`TetraCluster`, 64-byte aligned, 4/8/16 nodes)
//!   that molds itself to Llama-style or Qwen-style guest architectures.
//! * Branchless Rydberg blocking with depth-adaptive thresholds and apex
//!   renormalisation.
//! * Page-aligned `.holle_tetra` cache with CRC32 and zero-copy loading.
//! * Lock-free persistent worker pool (`amp_pool`) using atomics and per-worker
//!   64-byte aligned scratch buffers.
//! * Stable C ABI for `rattle-runtime` and Jarvis (`include/holle_math_kernel.h`).
//!
//! Host tests / the benchmark example in debug or `hosted` mode link `std`
//! only for Cargo's harness; release default builds are pure `no_std`.

#![no_std]
#![allow(clippy::missing_safety_doc)]
#![allow(clippy::too_many_arguments)]

extern crate alloc;

#[cfg(any(debug_assertions, feature = "hosted"))]
extern crate std;

pub mod amp_pool;
pub mod cpu_caps;
pub mod engine;
pub mod ffi;
pub mod liquid_tetra;
pub mod kv_cache;
pub mod os;
pub mod scalar_math;
pub mod tetra_cache;
pub mod tiers;

pub use amp_pool::AmpPool;
pub use cpu_caps::{ComputeTier, CpuCaps};
pub use engine::{default_rydberg_config, Engine, ForwardStats};
pub use kv_cache::HolleKvCache;
pub use liquid_tetra::{
    apex_renormalize, matvec_rows, rmsnorm, rope_inplace, rydberg_block, rydberg_layer_scale,
    softmax_inplace, swiglu, weights_floats, ColumnLayout, EngineConfig, EngineError, LayerLayout,
    MatrixLayout, ModelLayout, ModelSpec, RydbergConfig, RydbergPassStats, TensorRef, TetraBuffer,
    TetraCluster, FLAG_FFN_BIAS, FLAG_LM_HEAD_BIAS, FLAG_QKV_BIAS,
};
pub use tetra_cache::{
    encode_cache, load_cache_bytes, load_cache_file, validate_cache, CacheError, CacheView,
    CACHE_HEADER_BYTES, CACHE_MAGIC, CACHE_PAGE_BYTES, CACHE_VERSION,
};
