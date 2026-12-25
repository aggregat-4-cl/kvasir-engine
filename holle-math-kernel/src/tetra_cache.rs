//! `.holle_tetra` persistence: page-aligned, checksummed, zero-copy loading.
//!
//! Layout (little-endian, x86-64):
//! ```text
//! [ 4096-byte header page ][ packed weight arena ][ zero padding to 4096 ]
//! ```
//! The header carries magic `HOLTETRA`, format version, page/header sizes,
//! cluster granularity, weight byte length, total length, an FNV-1a spec
//! fingerprint and a CRC32 over the whole file (header with the checksum field
//! zeroed + payload + padding). On load the file is read into one page-aligned
//! buffer; the engine points its tensor descriptors directly into bytes
//! `4096..` with no per-tensor copies or repacking.

use crate::cpu_caps;
use crate::engine::Engine;
use crate::liquid_tetra::{
    spec_fingerprint, weights_floats, EngineConfig, EngineError, ModelLayout, ModelSpec,
};
use crate::os::{read_file_aligned, write_file, AlignedBytes, FileError};
use alloc::vec;
use alloc::vec::Vec;

pub const CACHE_MAGIC: &[u8; 8] = b"HOLTETRA";
pub const CACHE_VERSION: u32 = 1;
pub const CACHE_HEADER_BYTES: usize = 4096;
pub const CACHE_PAGE_BYTES: usize = 4096;

const OFF_VERSION: usize = 8;
const OFF_HEADER_SIZE: usize = 12;
const OFF_PAGE_SIZE: usize = 16;
const OFF_FLAGS: usize = 20;
const OFF_CHECKSUM: usize = 24;
const OFF_NODES: usize = 28;
const OFF_WEIGHT_OFFSET: usize = 32;
const OFF_WEIGHT_BYTES: usize = 40;
const OFF_TOTAL_BYTES: usize = 48;
const OFF_SPEC_HASH: usize = 56;
const OFF_SPEC: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheError {
    InvalidMagic,
    UnsupportedVersion,
    Truncated,
    BadSize,
    InvalidHeader,
    BadChecksum,
    SpecMismatch,
    LayoutMismatch,
    AlignmentRequired,
    BadState,
    IoRead,
    IoWrite,
    Engine(EngineError),
}

impl CacheError {
    pub const fn code(self) -> i32 {
        match self {
            CacheError::InvalidMagic => -20,
            CacheError::UnsupportedVersion => -21,
            CacheError::Truncated => -22,
            CacheError::BadSize => -23,
            CacheError::InvalidHeader => -24,
            CacheError::BadChecksum => -25,
            CacheError::SpecMismatch => -26,
            CacheError::LayoutMismatch => -27,
            CacheError::AlignmentRequired => -28,
            CacheError::BadState => -31,
            CacheError::IoRead => -29,
            CacheError::IoWrite => -30,
            CacheError::Engine(e) => e.code(),
        }
    }
}

impl From<FileError> for CacheError {
    fn from(e: FileError) -> Self {
        match e {
            FileError::WriteFailed => CacheError::IoWrite,
            _ => CacheError::IoRead,
        }
    }
}

/// Validated, borrowed description of a `.holle_tetra` image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CacheView {
    pub spec: ModelSpec,
    pub nodes_per_cluster: usize,
    pub weight_offset: u64,
    pub weight_bytes: u64,
    pub total_bytes: u64,
    pub checksum_crc32: u32,
    pub spec_hash: u64,
}

fn write_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}
fn write_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}
fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}
fn read_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

const fn make_crc_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xedb8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

static CRC_TABLE: [u32; 256] = make_crc_table();

fn crc32_update(crc: u32, data: &[u8]) -> u32 {
    let mut c = !crc;
    for &b in data {
        let idx = ((c ^ b as u32) & 0xff) as usize;
        c = CRC_TABLE[idx] ^ (c >> 8);
    }
    !c
}

fn checksum(header: &[u8], tail: &[u8]) -> u32 {
    let mut hdr = [0u8; CACHE_HEADER_BYTES];
    hdr.copy_from_slice(&header[..CACHE_HEADER_BYTES]);
    hdr[OFF_CHECKSUM..OFF_CHECKSUM + 4].fill(0);
    let c = crc32_update(0, &hdr);
    crc32_update(c, tail)
}

fn align_up_usize(x: usize, a: usize) -> usize {
    (x + a - 1) / a * a
}

fn build_header(
    spec: &ModelSpec,
    nodes: usize,
    weight_bytes: usize,
    total_bytes: usize,
) -> [u8; CACHE_HEADER_BYTES] {
    let mut h = [0u8; CACHE_HEADER_BYTES];
    h[0..8].copy_from_slice(CACHE_MAGIC);
    write_u32(&mut h, OFF_VERSION, CACHE_VERSION);
    write_u32(&mut h, OFF_HEADER_SIZE, CACHE_HEADER_BYTES as u32);
    write_u32(&mut h, OFF_PAGE_SIZE, CACHE_PAGE_BYTES as u32);
    write_u32(&mut h, OFF_FLAGS, 0);
    write_u32(&mut h, OFF_CHECKSUM, 0);
    write_u32(&mut h, OFF_NODES, nodes as u32);
    write_u64(&mut h, OFF_WEIGHT_OFFSET, CACHE_HEADER_BYTES as u64);
    write_u64(&mut h, OFF_WEIGHT_BYTES, weight_bytes as u64);
    write_u64(&mut h, OFF_TOTAL_BYTES, total_bytes as u64);
    write_u64(&mut h, OFF_SPEC_HASH, spec_fingerprint(spec));
    let spec_words = [
        spec.hidden_size,
        spec.intermediate_size,
        spec.num_layers,
        spec.num_heads,
        spec.num_kv_heads,
        spec.head_dim,
        spec.vocab_size,
        spec.max_seq_len,
        spec.flags,
        spec.rope_theta.to_bits(),
        spec.rms_eps.to_bits(),
    ];
    for (i, w) in spec_words.iter().enumerate() {
        write_u32(&mut h, OFF_SPEC + i * 4, *w);
    }
    h
}

fn parse_spec(buf: &[u8]) -> ModelSpec {
    let w = |i: usize| read_u32(buf, OFF_SPEC + i * 4);
    ModelSpec {
        hidden_size: w(0),
        intermediate_size: w(1),
        num_layers: w(2),
        num_heads: w(3),
        num_kv_heads: w(4),
        head_dim: w(5),
        vocab_size: w(6),
        max_seq_len: w(7),
        flags: w(8),
        rope_theta: f32::from_bits(w(9)),
        rms_eps: f32::from_bits(w(10)),
    }
}

/// Validates structure, sizes, CRC32 and layout consistency of a cache image.
pub fn validate_cache(bytes: &[u8]) -> Result<CacheView, CacheError> {
    if bytes.len() < CACHE_HEADER_BYTES {
        return Err(CacheError::Truncated);
    }
    if &bytes[0..8] != CACHE_MAGIC {
        return Err(CacheError::InvalidMagic);
    }
    let version = read_u32(bytes, OFF_VERSION);
    if version != CACHE_VERSION {
        return Err(CacheError::UnsupportedVersion);
    }
    let header_size = read_u32(bytes, OFF_HEADER_SIZE) as usize;
    let page_size = read_u32(bytes, OFF_PAGE_SIZE) as usize;
    let flags = read_u32(bytes, OFF_FLAGS);
    if header_size != CACHE_HEADER_BYTES || page_size != CACHE_PAGE_BYTES || flags != 0 {
        return Err(CacheError::InvalidHeader);
    }
    let nodes = read_u32(bytes, OFF_NODES) as usize;
    if !matches!(nodes, 4 | 8 | 16) {
        return Err(CacheError::InvalidHeader);
    }
    let weight_offset = read_u64(bytes, OFF_WEIGHT_OFFSET);
    let weight_bytes = read_u64(bytes, OFF_WEIGHT_BYTES);
    let total_bytes = read_u64(bytes, OFF_TOTAL_BYTES);
    if weight_offset != CACHE_HEADER_BYTES as u64 {
        return Err(CacheError::InvalidHeader);
    }
    if total_bytes != bytes.len() as u64 || total_bytes % CACHE_PAGE_BYTES as u64 != 0 {
        return Err(CacheError::BadSize);
    }
    let tail_len = total_bytes.saturating_sub(CACHE_HEADER_BYTES as u64);
    if weight_bytes == 0 || weight_bytes > tail_len {
        return Err(CacheError::BadSize);
    }
    if total_bytes
        != (CACHE_HEADER_BYTES as u64)
            + align_up_usize(weight_bytes as usize, CACHE_PAGE_BYTES) as u64
    {
        return Err(CacheError::BadSize);
    }
    // Integrity first: checksum spans header (checksum zeroed) + payload + pad.
    let stored = read_u32(bytes, OFF_CHECKSUM);
    let calc = checksum(&bytes[..CACHE_HEADER_BYTES], &bytes[CACHE_HEADER_BYTES..]);
    if stored != calc {
        return Err(CacheError::BadChecksum);
    }

    let spec = parse_spec(bytes);
    spec.validate().map_err(|_| CacheError::InvalidHeader)?;
    let spec_hash = read_u64(bytes, OFF_SPEC_HASH);
    if spec_hash != spec_fingerprint(&spec) {
        return Err(CacheError::InvalidHeader);
    }
    let layout = ModelLayout::plan(spec, nodes).map_err(CacheError::Engine)?;
    if layout.total_bytes as u64 != weight_bytes
        || layout.blob_floats as u64 != weights_floats(&spec).map_err(CacheError::Engine)? as u64
    {
        return Err(CacheError::LayoutMismatch);
    }
    Ok(CacheView {
        spec,
        nodes_per_cluster: nodes,
        weight_offset,
        weight_bytes,
        total_bytes,
        checksum_crc32: stored,
        spec_hash,
    })
}

/// Serializes the molded mesh + packed arena into a page-aligned cache image.
pub fn encode_cache(engine: &Engine) -> Result<Vec<u8>, CacheError> {
    let layout = engine.layout();
    let weight_bytes = layout.total_bytes;
    let arena = engine.arena_bytes();
    if arena.len() != weight_bytes {
        return Err(CacheError::BadState);
    }
    let total_bytes = CACHE_HEADER_BYTES + align_up_usize(weight_bytes, CACHE_PAGE_BYTES);
    let header = build_header(&layout.spec, layout.nodes, weight_bytes, total_bytes);
    let mut image = vec![0u8; total_bytes];
    image[..CACHE_HEADER_BYTES].copy_from_slice(&header);
    image[CACHE_HEADER_BYTES..CACHE_HEADER_BYTES + weight_bytes].copy_from_slice(arena);
    let crc = checksum(&header, &image[CACHE_HEADER_BYTES..]);
    write_u32(&mut image, OFF_CHECKSUM, crc);
    Ok(image)
}

impl Engine {
    /// Encodes the engine's molded mesh and packed weights.
    pub fn encode_cache(&self) -> Result<Vec<u8>, CacheError> {
        encode_cache(self)
    }

    /// Writes a `.holle_tetra` cache to `path`.
    pub fn save_cache_file(&self, path: &[u8]) -> Result<(), CacheError> {
        let image = encode_cache(self)?;
        write_file(path, &image).map_err(CacheError::from)
    }
}

/// Validates `expected_spec` and builds an engine directly over the page-aligned
/// cache bytes (zero-copy: the arena starts at byte 4096 inside `bytes`).
pub fn load_cache_bytes(
    bytes: AlignedBytes,
    expected_spec: &ModelSpec,
    config: EngineConfig,
) -> Result<Engine, CacheError> {
    if bytes.alignment() < 64 {
        return Err(CacheError::AlignmentRequired);
    }
    let view = validate_cache(bytes.as_slice())?;
    if view.spec != *expected_spec {
        return Err(CacheError::SpecMismatch);
    }
    let mut caps = cpu_caps::detect();
    if let Some(t) = config.tier_override {
        if t > caps.compute_tier() {
            return Err(CacheError::Engine(EngineError::UnsupportedTier));
        }
        caps.tier = t.as_u32();
    }
    if let Some(n) = config.cluster_override {
        if n as usize != view.nodes_per_cluster {
            return Err(CacheError::LayoutMismatch);
        }
    }
    caps.nodes_per_cluster = view.nodes_per_cluster as u32;
    let layout =
        ModelLayout::plan(view.spec, view.nodes_per_cluster).map_err(CacheError::Engine)?;
    if layout.total_bytes as u64 != view.weight_bytes {
        return Err(CacheError::LayoutMismatch);
    }
    Engine::from_parts_at(layout, caps, bytes, CACHE_HEADER_BYTES / 4, config)
        .map_err(CacheError::Engine)
}

/// Reads and validates a `.holle_tetra` file into a page-aligned buffer, then
/// loads the engine zero-copy over it.
pub fn load_cache_file(
    path: &[u8],
    expected_spec: &ModelSpec,
    config: EngineConfig,
) -> Result<Engine, CacheError> {
    let bytes = read_file_aligned(path, CACHE_PAGE_BYTES).map_err(CacheError::from)?;
    load_cache_bytes(bytes, expected_spec, config)
}
