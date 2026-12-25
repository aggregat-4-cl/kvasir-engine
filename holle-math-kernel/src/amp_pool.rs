//! Lock-free multikernel-style worker pool (`amp_pool`).
//!
//! * Persistent OS workers are created once (pthreads on Linux, `CreateThread`
//!   on Windows). The caller participates as worker 0, so `threads` includes it.
//! * No `Mutex`/`RwLock` is touched in the hot loop. Work is published with a
//!   release-store generation counter and a compact atomic `done` barrier.
//! * Every participant owns a private 64-byte aligned scratch buffer, allocated
//!   independently (no false sharing) and exposed as `&mut [f32]` to the job.
//! * Workers spin briefly for low latency and then sleep on a futex
//!   (Linux) / `WaitOnAddress` (Windows), so an idle engine does not burn CPU.

use crate::os::AlignedBytes;
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::cell::UnsafeCell;
use core::ffi::c_void;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicUsize, Ordering};

const MAX_THREADS: usize = 64;
const SPIN_BEFORE_SLEEP: u32 = 2_000;

type Tramp = unsafe fn(*const (), usize, usize, usize, *mut f32, usize);

#[derive(Clone, Copy)]
struct JobDesc {
    tramp: Tramp,
    ctx: *const (),
    total: usize,
}

#[repr(align(64))]
struct Shared {
    generation: AtomicU32,
    done: AtomicU32,
    stop: AtomicBool,
    threads: AtomicUsize,
    scratch_len: AtomicUsize,
    scratch_ptrs: [AtomicPtr<f32>; MAX_THREADS],
    job: UnsafeCell<JobDesc>,
}

// Job publication is synchronized by generation (Release/Acquire) and the done
// barrier guarantees no worker reads `job` while it is being rewritten.
unsafe impl Sync for Shared {}

struct WorkerArg {
    shared: *const Shared,
    worker_id: usize,
}

struct ThreadHandle(platform::Handle);

impl Drop for ThreadHandle {
    fn drop(&mut self) {
        platform::join(self.0);
    }
}

/// Persistent lock-free worker pool.
pub struct AmpPool {
    shared: Box<Shared>,
    handles: Vec<ThreadHandle>,
    threads: usize,
    scratch_len: usize,
    _scratch: Vec<AlignedBytes>,
}

impl AmpPool {
    /// Creates a pool with `requested_threads` total participants (including
    /// the caller) and private `scratch_floats` f32 scratch per participant.
    /// Requested counts are clamped to `[1, 64]`; if the OS refuses a worker
    /// the pool degrades gracefully to the workers that could be created.
    pub fn new(requested_threads: usize, scratch_floats: usize) -> Self {
        let requested = requested_threads.clamp(1, MAX_THREADS);
        let scratch_len = scratch_floats.max(1);

        let mut scratch = Vec::with_capacity(requested);
        for _ in 0..requested {
            scratch.push(AlignedBytes::zeroed(scratch_len * 4, 64).expect("scratch allocation"));
        }
        let mut ptrs = [core::ptr::null_mut::<f32>(); MAX_THREADS];
        for (i, buf) in scratch.iter_mut().enumerate() {
            ptrs[i] = buf.as_mut_ptr() as *mut f32;
        }

        let shared = Box::new(Shared {
            generation: AtomicU32::new(0),
            done: AtomicU32::new(0),
            stop: AtomicBool::new(false),
            threads: AtomicUsize::new(requested),
            scratch_len: AtomicUsize::new(scratch_len),
            scratch_ptrs: core::array::from_fn(|_| AtomicPtr::new(core::ptr::null_mut())),
            job: UnsafeCell::new(JobDesc {
                tramp: noop_tramp,
                ctx: core::ptr::null(),
                total: 0,
            }),
        });
        for i in 0..requested {
            shared.scratch_ptrs[i].store(ptrs[i], Ordering::Relaxed);
        }

        let mut handles = Vec::new();
        for worker_id in 1..requested {
            let arg = Box::into_raw(Box::new(WorkerArg {
                shared: &*shared as *const Shared,
                worker_id,
            }));
            match platform::spawn(arg) {
                Some(handle) => handles.push(ThreadHandle(handle)),
                None => {
                    // Reclaim the argument; workers that already started keep
                    // running with worker ids 1..handles.len().
                    unsafe {
                        drop(Box::from_raw(arg));
                    }
                    break;
                }
            }
        }

        let workers = handles.len();
        let threads = workers + 1;
        shared.threads.store(threads, Ordering::Relaxed);
        Self {
            shared,
            handles,
            threads,
            scratch_len,
            _scratch: scratch,
        }
    }

    /// Total participants, including the caller thread.
    #[inline]
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Number of background OS workers (excluding the caller).
    #[inline]
    pub fn background_workers(&self) -> usize {
        self.handles.len()
    }

    /// Scratch length in f32 elements per participant.
    #[inline]
    pub fn scratch_len(&self) -> usize {
        self.scratch_len
    }

    /// Borrows a participant's private scratch after `run` has returned (all
    /// workers are idle). Panics if `worker >= threads()`.
    #[inline]
    pub fn scratch_ref(&self, worker: usize) -> &[f32] {
        assert!(worker < self.threads, "worker id out of range");
        let ptr = self.shared.scratch_ptrs[worker].load(Ordering::Relaxed);
        unsafe { core::slice::from_raw_parts(ptr, self.scratch_len) }
    }

    /// Runs `f(worker_id, start, end, scratch)` over `total` items split into
    /// contiguous chunks across all participants, returning the participant
    /// count used. The closure may be called with `start == end` for idle
    /// participants (useful to zero their private scratch).
    pub fn run<F>(&self, total: usize, f: F) -> usize
    where
        F: Fn(usize, usize, usize, &mut [f32]) + Sync,
    {
        if total == 0 {
            return 0;
        }
        let threads = self.threads;
        if threads <= 1 {
            let ptr = self.shared.scratch_ptrs[0].load(Ordering::Relaxed);
            let scratch = unsafe { core::slice::from_raw_parts_mut(ptr, self.scratch_len) };
            f(0, 0, total, scratch);
            return 1;
        }

        // Publish the job while all workers are parked on the previous
        // generation (guaranteed by the done barrier of the prior run).
        unsafe {
            *self.shared.job.get() = JobDesc {
                tramp: trampoline::<F>,
                ctx: &f as *const F as *const (),
                total,
            };
        }
        self.shared.done.store(0, Ordering::Relaxed);
        self.shared.threads.store(threads, Ordering::Relaxed);
        // Release pairs with workers' Acquire load of `generation`.
        self.shared.generation.fetch_add(1, Ordering::Release);
        platform::wake_all(&self.shared.generation);

        // Caller executes chunk 0 in parallel with its persistent workers.
        let scratch0 = self.shared.scratch_ptrs[0].load(Ordering::Relaxed);
        unsafe {
            run_chunk::<F>(
                &f as *const F as *const (),
                0,
                threads,
                total,
                scratch0,
                self.scratch_len,
            );
        }

        // Lightweight atomic barrier: wait until every background worker
        // finished its chunk. The last worker wakes the caller through the
        // platform parking primitive (futex / WaitOnAddress), so an
        // oversubscribed caller never burns a core spinning against its own
        // workers.
        let workers = self.handles.len() as u32;
        loop {
            let done = self.shared.done.load(Ordering::Acquire);
            if done >= workers {
                break;
            }
            platform::wait_for_done(&self.shared.done, done);
        }
        threads
    }
}

impl Drop for AmpPool {
    fn drop(&mut self) {
        if self.handles.is_empty() {
            return;
        }
        // Publish stop as a new generation, wake everyone, then join.
        self.shared.stop.store(true, Ordering::SeqCst);
        self.shared.generation.fetch_add(1, Ordering::Release);
        platform::wake_all(&self.shared.generation);
        // ThreadHandle::drop joins each worker.
        self.handles.clear();
    }
}

#[inline]
unsafe fn run_chunk<F>(
    ctx: *const (),
    worker_id: usize,
    threads: usize,
    total: usize,
    scratch: *mut f32,
    scratch_len: usize,
) where
    F: Fn(usize, usize, usize, &mut [f32]) + Sync,
{
    let f = &*(ctx as *const F);
    let start = total * worker_id / threads;
    let end = total * (worker_id + 1) / threads;
    let slice = core::slice::from_raw_parts_mut(scratch, scratch_len);
    f(worker_id, start, end, slice);
}

unsafe fn trampoline<F>(
    ctx: *const (),
    worker_id: usize,
    threads: usize,
    total: usize,
    scratch: *mut f32,
    scratch_len: usize,
) where
    F: Fn(usize, usize, usize, &mut [f32]) + Sync,
{
    run_chunk::<F>(ctx, worker_id, threads, total, scratch, scratch_len);
}

unsafe fn noop_tramp(_: *const (), _: usize, _: usize, _: usize, _: *mut f32, _: usize) {}

fn worker_main(arg: *mut c_void) {
    let arg = unsafe { Box::from_raw(arg as *mut WorkerArg) };
    let shared = unsafe { &*arg.shared };
    let worker_id = arg.worker_id;
    let mut seen: u32 = 0;
    loop {
        let mut generation = shared.generation.load(Ordering::Acquire);
        let mut spins = 0u32;
        while generation == seen {
            if spins < SPIN_BEFORE_SLEEP {
                core::hint::spin_loop();
                spins += 1;
            } else {
                platform::wait_for_generation(&shared.generation, seen);
            }
            generation = shared.generation.load(Ordering::Acquire);
        }
        seen = generation;
        if shared.stop.load(Ordering::Acquire) {
            break;
        }
        let job = unsafe { *shared.job.get() };
        let threads = shared.threads.load(Ordering::Relaxed);
        let scratch_len = shared.scratch_len.load(Ordering::Relaxed);
        let scratch = shared.scratch_ptrs[worker_id].load(Ordering::Relaxed);
        unsafe {
            (job.tramp)(job.ctx, worker_id, threads, job.total, scratch, scratch_len);
        }
        // Release pairs with the caller's Acquire load in run().
        let prev = shared.done.fetch_add(1, Ordering::Release);
        if prev + 1 == threads as u32 - 1 {
            platform::wake_done(&shared.done);
        }
    }
}

// ---------------------------------------------------------------------------
// Platform layer: persistent threads and parking primitives
// ---------------------------------------------------------------------------
#[cfg(target_os = "linux")]
mod platform {
    use super::*;
    use core::ffi::c_void;

    pub type Handle = usize; // pthread_t on glibc x86-64

    extern "C" {
        fn pthread_create(
            thread: *mut usize,
            attr: *const c_void,
            start_routine: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
            arg: *mut c_void,
        ) -> i32;
        fn pthread_join(thread: usize, retval: *mut *mut c_void) -> i32;
        fn syscall(num: core::ffi::c_long, ...) -> core::ffi::c_long;
    }

    unsafe extern "C" fn entry(arg: *mut c_void) -> *mut c_void {
        super::worker_main(arg);
        core::ptr::null_mut()
    }

    pub fn spawn(arg: *mut WorkerArg) -> Option<Handle> {
        let mut handle: Handle = 0;
        let rc =
            unsafe { pthread_create(&mut handle, core::ptr::null(), entry, arg as *mut c_void) };
        if rc == 0 {
            Some(handle)
        } else {
            None
        }
    }

    pub fn join(handle: Handle) {
        unsafe {
            pthread_join(handle, core::ptr::null_mut());
        }
    }

    // Linux futex on x86-64: SYS_futex = 202, FUTEX_WAIT_PRIVATE = 128,
    // FUTEX_WAKE_PRIVATE = 129. Shared word is the 32-bit generation counter.
    #[cfg(target_arch = "x86_64")]
    const SYS_FUTEX: core::ffi::c_long = 202;
    #[cfg(target_arch = "x86_64")]
    const FUTEX_WAIT_PRIVATE: usize = 128;
    #[cfg(target_arch = "x86_64")]
    const FUTEX_WAKE_PRIVATE: usize = 129;

    pub fn wait_for_generation(gen: &AtomicU32, expected: u32) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let _ = syscall(
                SYS_FUTEX,
                gen as *const AtomicU32 as usize,
                FUTEX_WAIT_PRIVATE,
                expected as usize,
                0usize,
                0usize,
                0usize,
            );
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (gen, expected);
            core::hint::spin_loop();
        }
    }

    pub fn wake_all(gen: &AtomicU32) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            // The kernel interprets `val` as a signed 32-bit int. Passing
            // usize::MAX would become -1 and wake at most one waiter, leaving
            // the other participants parked; i32::MAX wakes every waiter.
            let _ = syscall(
                SYS_FUTEX,
                gen as *const AtomicU32 as usize,
                FUTEX_WAKE_PRIVATE,
                i32::MAX as usize,
                0usize,
                0usize,
                0usize,
            );
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = gen;
        }
    }

    pub fn wait_for_done(done: &AtomicU32, expected: u32) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let _ = syscall(
                SYS_FUTEX,
                done as *const AtomicU32 as usize,
                FUTEX_WAIT_PRIVATE,
                expected as usize,
                0usize,
                0usize,
                0usize,
            );
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (done, expected);
            core::hint::spin_loop();
        }
    }

    pub fn wake_done(done: &AtomicU32) {
        wake_all(done);
    }
}

#[cfg(target_os = "windows")]
mod platform {
    use super::*;
    use core::ffi::c_void;

    pub type Handle = *mut c_void;

    extern "system" {
        fn CreateThread(
            security: *mut c_void,
            stack_size: usize,
            start: unsafe extern "system" fn(*mut c_void) -> u32,
            param: *mut c_void,
            flags: u32,
            thread_id: *mut u32,
        ) -> *mut c_void;
        fn WaitForSingleObject(handle: *mut c_void, milliseconds: u32) -> u32;
        fn CloseHandle(handle: *mut c_void) -> i32;
        fn WaitOnAddress(
            address: *const c_void,
            compare: *const c_void,
            size: usize,
            milliseconds: u32,
        ) -> i32;
        fn WakeByAddressAll(address: *mut c_void);
    }

    unsafe extern "system" fn entry(arg: *mut c_void) -> u32 {
        super::worker_main(arg);
        0
    }

    pub fn spawn(arg: *mut WorkerArg) -> Option<Handle> {
        let mut tid: u32 = 0;
        let handle = unsafe {
            CreateThread(
                core::ptr::null_mut(),
                0,
                entry,
                arg as *mut c_void,
                0,
                &mut tid,
            )
        };
        if handle.is_null() {
            None
        } else {
            Some(handle)
        }
    }

    pub fn join(handle: Handle) {
        unsafe {
            WaitForSingleObject(handle, 0xffff_ffff);
            CloseHandle(handle);
        }
    }

    pub fn wait_for_generation(gen: &AtomicU32, expected: u32) {
        // WaitOnAddress is available from Windows 8; timeout protects against
        // any spurious/missed wake-up.
        unsafe {
            WaitOnAddress(
                gen as *const AtomicU32 as *const c_void,
                &expected as *const u32 as *const c_void,
                4,
                50,
            );
        }
    }

    pub fn wake_all(gen: &AtomicU32) {
        unsafe {
            WakeByAddressAll(gen as *const AtomicU32 as *mut c_void);
        }
    }

    pub fn wait_for_done(done: &AtomicU32, expected: u32) {
        unsafe {
            WaitOnAddress(
                done as *const AtomicU32 as *const c_void,
                &expected as *const u32 as *const c_void,
                4,
                50,
            );
        }
    }

    pub fn wake_done(done: &AtomicU32) {
        unsafe {
            WakeByAddressAll(done as *const AtomicU32 as *mut c_void);
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
mod platform {
    use super::*;
    use core::ffi::c_void;

    #[derive(Clone, Copy)]
    pub struct Handle;

    pub fn spawn(_arg: *mut WorkerArg) -> Option<Handle> {
        None
    }
    pub fn join(_handle: Handle) {}
    pub fn wait_for_generation(_gen: &AtomicU32, _expected: u32) {
        core::hint::spin_loop();
    }
    pub fn wake_all(_gen: &AtomicU32) {}
    pub fn wait_for_done(_done: &AtomicU32, _expected: u32) {
        core::hint::spin_loop();
    }
    pub fn wake_done(_done: &AtomicU32) {}
}
