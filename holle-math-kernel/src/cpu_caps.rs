//! Runtime hardware discovery (CPUID) for the HOLLE math kernel.
//!
//! The library is compiled for the x86-64 baseline, so no AVX/AVX2/FMA
//! instruction can leak into binaries executed on older processors. Every
//! accelerated path is selected at runtime and guarded by `target_feature`.

/// Compute tier used by the hot loops.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ComputeTier {
    /// Portable 4-way unrolled scalar fallback (baseline x86-64 / other arches).
    Scalar4x = 0,
    /// SSE4.2 128-bit path.
    Sse42 = 1,
    /// AVX2 + FMA 256-bit path.
    Avx2Fma = 2,
}

impl ComputeTier {
    /// Stable C-compatible numeric identifier.
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Human readable identifier.
    pub const fn name(self) -> &'static str {
        match self {
            ComputeTier::Scalar4x => "Scalar-4x",
            ComputeTier::Sse42 => "SSE4.2",
            ComputeTier::Avx2Fma => "AVX2+FMA",
        }
    }
}

pub const FEATURE_SSE42: u32 = 1 << 0;
pub const FEATURE_AVX: u32 = 1 << 1;
pub const FEATURE_AVX2: u32 = 1 << 2;
pub const FEATURE_FMA: u32 = 1 << 3;
pub const FEATURE_OSXSAVE: u32 = 1 << 4;

/// Hardware capabilities measured once at mold time. `#[repr(C)]` so the same
/// values can be handed to C callers through `holle_liquid_cpu_caps`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuCaps {
    /// Best safe tier (0 = Scalar-4x, 1 = SSE4.2, 2 = AVX2+FMA).
    pub tier: u32,
    /// Chosen tetrahedral cluster granularity: 4, 8 or 16 nodes.
    pub nodes_per_cluster: u32,
    /// L1 data cache in bytes.
    pub l1d_bytes: u32,
    /// L2 cache in bytes.
    pub l2_bytes: u32,
    /// Physical cores available to the process (>= 1).
    pub physical_cores: u32,
    /// Logical CPUs available to the process (>= physical_cores).
    pub logical_cpus: u32,
    /// Feature bitmask (FEATURE_*).
    pub features: u32,
    /// Cache line size in bytes (64 on all supported targets).
    pub cache_line_bytes: u32,
}

impl CpuCaps {
    /// Returns the selected compute tier.
    pub const fn compute_tier(&self) -> ComputeTier {
        match self.tier {
            2 => ComputeTier::Avx2Fma,
            1 => ComputeTier::Sse42,
            _ => ComputeTier::Scalar4x,
        }
    }

    /// Returns a conservative synthetic capability set for a tier. Useful for
    /// tests, offline planning and deterministic cache selection.
    pub const fn for_tier(tier: ComputeTier) -> Self {
        let nodes = choose_cluster_nodes(tier, 32 * 1024, 256 * 1024);
        CpuCaps {
            tier: tier.as_u32(),
            nodes_per_cluster: nodes,
            l1d_bytes: 32 * 1024,
            l2_bytes: 256 * 1024,
            physical_cores: 1,
            logical_cpus: 1,
            features: match tier {
                ComputeTier::Avx2Fma => FEATURE_SSE42 | FEATURE_AVX | FEATURE_AVX2 | FEATURE_FMA,
                ComputeTier::Sse42 => FEATURE_SSE42,
                ComputeTier::Scalar4x => 0,
            },
            cache_line_bytes: 64,
        }
    }
}

/// Select the liquid tetrahedral cluster granularity (4, 8 or 16 nodes) from
/// the runtime compute tier and cache topology.
///
/// * 16 nodes = 64 bytes of f32 payload (one full cache line per cluster) is
///   preferred when L1d >= 32 KiB, L2 >= 256 KiB and AVX2+FMA is available.
/// * 8 nodes (one AVX2 register / two SSE registers) when L1d >= 16 KiB and at
///   least SSE4.2 is available.
/// * 4 nodes (one tetrahedron, 16 bytes) for tiny caches or scalar fallback.
pub const fn choose_cluster_nodes(tier: ComputeTier, l1d_bytes: u32, l2_bytes: u32) -> u32 {
    match tier {
        ComputeTier::Avx2Fma => {
            if l1d_bytes >= 32 * 1024 && l2_bytes >= 256 * 1024 {
                16
            } else if l1d_bytes >= 16 * 1024 {
                8
            } else {
                4
            }
        }
        ComputeTier::Sse42 => {
            if l1d_bytes >= 16 * 1024 && l2_bytes >= 128 * 1024 {
                8
            } else {
                4
            }
        }
        ComputeTier::Scalar4x => 4,
    }
}

/// Detect CPU features and cache geometry safely at runtime.
///
/// On x86-64 this uses CPUID leaves 0/1/4/7/0xB (or 0x1F when present) and
/// XGETBV to confirm that the OS saves YMM state. On any other architecture
/// the function returns the portable Scalar-4x profile.
pub fn detect() -> CpuCaps {
    #[cfg(target_arch = "x86_64")]
    {
        detect_x86_64()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        CpuCaps {
            tier: ComputeTier::Scalar4x.as_u32(),
            nodes_per_cluster: 4,
            l1d_bytes: 32 * 1024,
            l2_bytes: 256 * 1024,
            physical_cores: 1,
            logical_cpus: 1,
            features: 0,
            cache_line_bytes: 64,
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn detect_x86_64() -> CpuCaps {
    use core::arch::x86_64::{__cpuid, __cpuid_count};

    let max_basic = __cpuid(0).eax;
    let leaf1 = __cpuid(1);
    let ecx1 = leaf1.ecx;

    let mut features = 0u32;
    if ecx1 & (1 << 20) != 0 {
        features |= FEATURE_SSE42;
    }
    if ecx1 & (1 << 28) != 0 {
        features |= FEATURE_AVX;
    }
    if ecx1 & (1 << 12) != 0 {
        features |= FEATURE_FMA;
    }
    let osxsave = ecx1 & (1 << 27) != 0;
    if osxsave {
        features |= FEATURE_OSXSAVE;
    }

    let avx2 = if max_basic >= 7 {
        (__cpuid_count(7, 0).ebx & (1 << 5)) != 0
    } else {
        false
    };
    if avx2 {
        features |= FEATURE_AVX2;
    }

    // XCR0 bits 1 (SSE) and 2 (AVX) must both be enabled by the OS before any
    // YMM instruction is safe to execute.
    let os_avx = if osxsave && (features & FEATURE_AVX != 0) {
        let xcr0 = xgetbv0();
        (xcr0 & 0b110) == 0b110
    } else {
        false
    };

    let tier = if avx2 && (features & FEATURE_FMA != 0) && os_avx {
        ComputeTier::Avx2Fma
    } else if features & FEATURE_SSE42 != 0 {
        ComputeTier::Sse42
    } else {
        ComputeTier::Scalar4x
    };

    let (l1d, l2) = detect_caches(max_basic);
    let legacy_logical = ((leaf1.ebx >> 16) & 0xff).max(1);
    let (topo_smt, topo_core) = detect_topology(max_basic);
    // Topology leaf 0x0B/0x1F is authoritative on modern x86-64; the legacy
    // leaf-1 field is only a fallback (some hypervisors over-report it).
    let topo_logical = if topo_core > 0 {
        topo_core
    } else if topo_smt > 0 {
        topo_smt
    } else {
        legacy_logical
    };
    // Respect the process affinity / cgroup cpuset so a restricted process does
    // not over-subscribe itself with workers on CPUs it cannot run on.
    let available = available_logical_cpus().unwrap_or(0);
    let logical = if available > 0 {
        available.min(topo_logical.max(1)).max(1)
    } else {
        topo_logical.max(1)
    };
    let physical = detect_physical_cores(max_basic, logical);
    let nodes = choose_cluster_nodes(tier, l1d, l2);

    CpuCaps {
        tier: tier.as_u32(),
        nodes_per_cluster: nodes,
        l1d_bytes: l1d,
        l2_bytes: l2,
        physical_cores: physical.min(logical).max(1),
        logical_cpus: logical.max(1),
        features,
        cache_line_bytes: 64,
    }
}

/// Number of logical CPUs this process is actually allowed to run on.
/// Returns `None` when the platform query is unavailable.
#[cfg(target_os = "linux")]
fn available_logical_cpus() -> Option<u32> {
    extern "C" {
        fn sched_getaffinity(pid: i32, cpusetsize: usize, mask: *mut u8) -> i32;
    }
    // CPU_SETSIZE is 1024 bits on glibc/musl, i.e. 128 bytes.
    let mut mask = [0u8; 128];
    let rc = unsafe { sched_getaffinity(0, mask.len(), mask.as_mut_ptr()) };
    if rc != 0 {
        return None;
    }
    let count: u32 = mask.iter().map(|b| b.count_ones()).sum();
    if count == 0 {
        None
    } else {
        Some(count)
    }
}

#[cfg(target_os = "windows")]
fn available_logical_cpus() -> Option<u32> {
    extern "system" {
        fn GetActiveProcessorCount(group_number: u16) -> u32;
    }
    // ALL_PROCESSOR_GROUPS
    let count = unsafe { GetActiveProcessorCount(0xffff) };
    if count == 0 {
        None
    } else {
        Some(count)
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn available_logical_cpus() -> Option<u32> {
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "xsave")]
unsafe fn xgetbv0_inner() -> u64 {
    core::arch::x86_64::_xgetbv(0)
}

#[cfg(target_arch = "x86_64")]
fn xgetbv0() -> u64 {
    // Only reached after CPUID reports OSXSAVE; the OS has enabled XSAVE.
    unsafe { xgetbv0_inner() }
}

/// Returns (L1 data cache bytes, L2 cache bytes) from deterministic cache
/// parameters (CPUID leaf 4), with legacy leaves 0x80000005/0x80000006 and
/// sane defaults as fallbacks.
#[cfg(target_arch = "x86_64")]
fn detect_caches(max_basic: u32) -> (u32, u32) {
    use core::arch::x86_64::__cpuid_count;

    let mut l1d = 0u32;
    let mut l2 = 0u32;
    if max_basic >= 4 {
        for subleaf in 0..64u32 {
            let r = __cpuid_count(4, subleaf);
            let cache_type = r.eax & 0x1f;
            if cache_type == 0 {
                break;
            }
            let level = (r.eax >> 5) & 0x7;
            let line = (r.ebx & 0xfff) + 1;
            let partitions = ((r.ebx >> 12) & 0x3ff) + 1;
            let ways = ((r.ebx >> 22) & 0x3ff) + 1;
            let sets = r.ecx.wrapping_add(1);
            let bytes = (line as u64)
                .saturating_mul(partitions as u64)
                .saturating_mul(ways as u64)
                .saturating_mul(sets as u64);
            let bytes = bytes.min(u32::MAX as u64) as u32;
            // type 1 = data cache, type 3 = unified cache.
            if level == 1 && (cache_type == 1 || cache_type == 3) {
                l1d = l1d.max(bytes);
            } else if level == 2 && (cache_type == 3 || cache_type == 1) {
                l2 = l2.max(bytes);
            }
        }
    }

    let max_ext = core::arch::x86_64::__cpuid(0x8000_0000).eax;
    if l1d == 0 && max_ext >= 0x8000_0005 {
        let r = core::arch::x86_64::__cpuid(0x8000_0005);
        l1d = (r.ecx >> 24) * 1024;
    }
    if l2 == 0 && max_ext >= 0x8000_0006 {
        let r = core::arch::x86_64::__cpuid(0x8000_0006);
        l2 = (r.ecx >> 16) * 1024;
    }
    if l1d == 0 {
        l1d = 32 * 1024;
    }
    if l2 == 0 {
        l2 = 256 * 1024;
    }
    (l1d, l2)
}

/// Enumerates leaf 0x1F/0x0B topology, returning
/// `(threads_per_core, logical_processors_per_package)`. Zero means unavailable.
#[cfg(target_arch = "x86_64")]
fn detect_topology(max_basic: u32) -> (u32, u32) {
    use core::arch::x86_64::__cpuid_count;

    // Prefer leaf 0x1F, but only when subleaf 0 reports a valid level type;
    // some hypervisors expose the leaf number while returning data for 0x0B.
    for topo_leaf in [0x1fu32, 0x0bu32] {
        if max_basic < topo_leaf {
            continue;
        }
        let r0 = __cpuid_count(topo_leaf, 0);
        if ((r0.ecx >> 8) & 0xff) == 0 {
            continue;
        }
        let mut smt_threads = 0u32;
        let mut core_threads = 0u32;
        for subleaf in 0..4u32 {
            let r = __cpuid_count(topo_leaf, subleaf);
            let level_type = (r.ecx >> 8) & 0xff;
            if level_type == 0 {
                break;
            }
            let count = r.ebx & 0xffff;
            if level_type == 1 {
                smt_threads = count;
            } else if level_type == 2 {
                core_threads = count;
            }
        }
        if smt_threads > 0 || core_threads > 0 {
            return (smt_threads, core_threads);
        }
    }
    (0, 0)
}

/// Physical core count from leaf 0x1F/0x0B topology enumeration, with legacy
/// leaf 0x80000008 and a conservative fallback.
#[cfg(target_arch = "x86_64")]
fn detect_physical_cores(max_basic: u32, logical: u32) -> u32 {
    let (smt_threads, core_threads) = detect_topology(max_basic);
    if core_threads > 0 {
        let smt = smt_threads.max(1);
        return (core_threads / smt).max(1);
    }

    let max_ext = core::arch::x86_64::__cpuid(0x8000_0000).eax;
    if max_ext >= 0x8000_0008 {
        let r = core::arch::x86_64::__cpuid(0x8000_0008);
        let cores = (r.ecx & 0xff).max(1);
        // Only trust it when it does not exceed the logical CPU count.
        if cores <= logical {
            return cores;
        }
    }
    (logical / 2).max(1)
}
