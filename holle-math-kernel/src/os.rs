//! Minimal operating-system glue that keeps the release library `#![no_std]`.
//!
//! * In standalone release builds (`not(debug_assertions)` and not `hosted`)
//!   this module supplies the `#[panic_handler]` and a 64-byte/4096-byte capable
//!   system allocator, so a C/Rattle/Jarvis caller can link the static archive
//!   without providing a Rust runtime.
//! * Debug and `hosted` builds link `std` only for Cargo's test harness and the
//!   benchmark example. The production hot paths are identical.

use alloc::alloc::{alloc_zeroed, dealloc, Layout};
use core::ptr::NonNull;

// ---------------------------------------------------------------------------
// Standalone runtime: panic handler + system allocator
// ---------------------------------------------------------------------------
#[cfg(all(not(debug_assertions), not(feature = "hosted")))]
mod standalone {
    use core::alloc::{GlobalAlloc, Layout};
    use core::ffi::c_void;

    /// Minimal personality symbol referenced by `eh_frame`/`alloc` objects in
    /// a `panic = "abort"` static archive; no unwinding is ever performed.
    #[no_mangle]
    pub extern "C" fn rust_eh_personality() {}

    #[panic_handler]
    fn holle_panic(_info: &core::panic::PanicInfo) -> ! {
        // A no_std static library cannot unwind. Abort through the platform
        // runtime; `loop` is only a defensive fallback.
        #[cfg(unix)]
        unsafe {
            extern "C" {
                fn abort() -> !;
            }
            abort();
        }
        #[cfg(windows)]
        unsafe {
            extern "system" {
                fn ExitProcess(code: u32) -> !;
            }
            ExitProcess(101);
        }
        #[cfg(not(any(unix, windows)))]
        loop {
            core::hint::spin_loop();
        }
    }

    pub struct HolleSystemAlloc;

    #[cfg(unix)]
    unsafe impl GlobalAlloc for HolleSystemAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            extern "C" {
                fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> i32;
            }
            // posix_memalign also works for small/over-aligned requests; the
            // matching free() is declared in dealloc.
            let size = layout.size().max(1);
            let align = layout.align().max(core::mem::size_of::<usize>());
            let mut ptr: *mut c_void = core::ptr::null_mut();
            if posix_memalign(&mut ptr, align, size) != 0 {
                return core::ptr::null_mut();
            }
            ptr as *mut u8
        }

        unsafe fn dealloc(&self, ptr: *mut u8, _layout: Layout) {
            extern "C" {
                fn free(ptr: *mut c_void);
            }
            free(ptr as *mut c_void);
        }
    }

    #[cfg(windows)]
    unsafe impl GlobalAlloc for HolleSystemAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            extern "C" {
                fn _aligned_malloc(size: usize, alignment: usize) -> *mut c_void;
            }
            let size = layout.size().max(1);
            let align = layout.align().max(16);
            _aligned_malloc(size, align) as *mut u8
        }

        unsafe fn dealloc(&self, ptr: *mut u8, _layout: Layout) {
            extern "C" {
                fn _aligned_free(ptr: *mut c_void);
            }
            _aligned_free(ptr as *mut c_void);
        }
    }

    #[cfg(not(any(unix, windows)))]
    unsafe impl GlobalAlloc for HolleSystemAlloc {
        unsafe fn alloc(&self, _layout: Layout) -> *mut u8 {
            core::ptr::null_mut()
        }
        unsafe fn dealloc(&self, _ptr: *mut u8, _layout: Layout) {}
    }

    #[global_allocator]
    static HOLLE_ALLOC: HolleSystemAlloc = HolleSystemAlloc;
}

// ---------------------------------------------------------------------------
// Aligned byte buffer
// ---------------------------------------------------------------------------

/// Owned, zero-initialised, explicitly aligned byte buffer used for packed
/// weights (64-byte alignment) and page-aligned `.holle_tetra` caches (4096).
#[derive(Debug)]
pub struct AlignedBytes {
    ptr: NonNull<u8>,
    len: usize,
    align: usize,
}

// The buffer owns its allocation exclusively.
unsafe impl Send for AlignedBytes {}
unsafe impl Sync for AlignedBytes {}

impl AlignedBytes {
    /// Allocate `len` zeroed bytes with the requested power-of-two alignment.
    pub fn zeroed(len: usize, align: usize) -> Option<Self> {
        let align = align.max(1);
        debug_assert!(align.is_power_of_two());
        if len == 0 {
            let ptr = NonNull::new(align as *mut u8)?;
            return Some(Self { ptr, len: 0, align });
        }
        let layout = Layout::from_size_align(len, align).ok()?;
        let raw = unsafe { alloc_zeroed(layout) };
        NonNull::new(raw).map(|ptr| Self { ptr, len, align })
    }

    /// Pointer to the first byte (always aligned to `self.alignment()`).
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    /// Mutable pointer to the first byte.
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Number of bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True when the buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Requested alignment in bytes.
    pub fn alignment(&self) -> usize {
        self.align
    }

    /// Immutable byte view.
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }

    /// Mutable byte view.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
        }
    }

    /// f32 slice starting at `offset_floats` elements from the base. The base
    /// must be at least 4-byte aligned and the range must be in bounds.
    ///
    /// # Safety
    /// `offset_floats + len` must be within `self.len() / 4` and this type's
    /// alignment must satisfy `align_of::<f32>()`.
    pub unsafe fn f32_slice(&self, offset_floats: usize, len: usize) -> &[f32] {
        let base = self.ptr.as_ptr().add(offset_floats * 4) as *const f32;
        core::slice::from_raw_parts(base, len)
    }

    /// Raw f32 pointer at `offset_floats`.
    pub fn f32_ptr(&self, offset_floats: usize) -> *const f32 {
        unsafe { self.ptr.as_ptr().add(offset_floats * 4) as *const f32 }
    }

    /// Raw mutable f32 pointer at `offset_floats`.
    pub fn f32_mut_ptr(&mut self, offset_floats: usize) -> *mut f32 {
        unsafe { self.ptr.as_ptr().add(offset_floats * 4) as *mut f32 }
    }
}

impl Drop for AlignedBytes {
    fn drop(&mut self) {
        if self.len != 0 {
            if let Ok(layout) = Layout::from_size_align(self.len, self.align) {
                unsafe { dealloc(self.ptr.as_ptr(), layout) };
            }
        }
    }
}

// ---------------------------------------------------------------------------
// C stdio file helpers (no_std, work on Linux/glibc and Windows/MinGW)
// ---------------------------------------------------------------------------
extern "C" {
    fn fopen(
        filename: *const core::ffi::c_char,
        mode: *const core::ffi::c_char,
    ) -> *mut core::ffi::c_void;
    fn fread(
        ptr: *mut core::ffi::c_void,
        size: usize,
        nmemb: usize,
        stream: *mut core::ffi::c_void,
    ) -> usize;
    fn fwrite(
        ptr: *const core::ffi::c_void,
        size: usize,
        nmemb: usize,
        stream: *mut core::ffi::c_void,
    ) -> usize;
    fn fclose(stream: *mut core::ffi::c_void) -> core::ffi::c_int;
    fn fseek(
        stream: *mut core::ffi::c_void,
        offset: core::ffi::c_long,
        whence: core::ffi::c_int,
    ) -> core::ffi::c_int;
    fn ftell(stream: *mut core::ffi::c_void) -> core::ffi::c_long;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileError {
    BadPath,
    OpenFailed,
    SeekFailed,
    ReadFailed,
    WriteFailed,
    TooLarge,
    OutOfMemory,
}

fn c_path(path: &[u8], out: &mut alloc::vec::Vec<u8>) -> Result<(), FileError> {
    if path.is_empty() || path.contains(&0) {
        return Err(FileError::BadPath);
    }
    out.clear();
    out.extend_from_slice(path);
    out.push(0);
    Ok(())
}

/// Read an entire file into a page-aligned buffer.
pub fn read_file_aligned(path: &[u8], align: usize) -> Result<AlignedBytes, FileError> {
    let mut cpath = alloc::vec::Vec::new();
    c_path(path, &mut cpath)?;
    unsafe {
        let f = fopen(
            cpath.as_ptr() as *const core::ffi::c_char,
            b"rb\0".as_ptr() as *const core::ffi::c_char,
        );
        if f.is_null() {
            return Err(FileError::OpenFailed);
        }
        if fseek(f, 0, 2) != 0 {
            fclose(f);
            return Err(FileError::SeekFailed);
        }
        let end = ftell(f);
        if end < 0 {
            fclose(f);
            return Err(FileError::SeekFailed);
        }
        if fseek(f, 0, 0) != 0 {
            fclose(f);
            return Err(FileError::SeekFailed);
        }
        let size = end as usize;
        let mut buf = AlignedBytes::zeroed(size, align).ok_or(FileError::OutOfMemory)?;
        if size > 0 {
            let got = fread(buf.as_mut_ptr() as *mut core::ffi::c_void, 1, size, f);
            if got != size {
                fclose(f);
                return Err(FileError::ReadFailed);
            }
        }
        fclose(f);
        Ok(buf)
    }
}

/// Write all bytes of `data` to `path` (truncating an existing file).
pub fn write_file(path: &[u8], data: &[u8]) -> Result<(), FileError> {
    let mut cpath = alloc::vec::Vec::new();
    c_path(path, &mut cpath)?;
    unsafe {
        let f = fopen(
            cpath.as_ptr() as *const core::ffi::c_char,
            b"wb\0".as_ptr() as *const core::ffi::c_char,
        );
        if f.is_null() {
            return Err(FileError::OpenFailed);
        }
        let wrote = fwrite(data.as_ptr() as *const core::ffi::c_void, 1, data.len(), f);
        let close_ok = fclose(f) == 0;
        if wrote != data.len() || !close_ok {
            return Err(FileError::WriteFailed);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Monotonic nanosecond clock for stats
// ---------------------------------------------------------------------------
#[cfg(target_os = "linux")]
pub fn now_ns() -> u64 {
    #[repr(C)]
    struct Timespec {
        tv_sec: i64,
        tv_nsec: i64,
    }
    extern "C" {
        fn clock_gettime(clk_id: i32, tp: *mut Timespec) -> i32;
    }
    let mut ts = Timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    let rc = unsafe {
        clock_gettime(1 /* CLOCK_MONOTONIC */, &mut ts)
    };
    if rc != 0 {
        return 0;
    }
    (ts.tv_sec as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(ts.tv_nsec as u64)
}

#[cfg(target_os = "windows")]
pub fn now_ns() -> u64 {
    extern "system" {
        fn QueryPerformanceCounter(lp: *mut i64) -> i32;
        fn QueryPerformanceFrequency(lp: *mut i64) -> i32;
    }
    let mut counter = 0i64;
    let mut freq = 0i64;
    unsafe {
        if QueryPerformanceCounter(&mut counter) == 0
            || QueryPerformanceFrequency(&mut freq) == 0
            || freq <= 0
        {
            return 0;
        }
    }
    ((counter as u128).saturating_mul(1_000_000_000u128) / (freq as u128)) as u64
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
pub fn now_ns() -> u64 {
    0
}
