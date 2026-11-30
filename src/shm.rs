//! Constants shared by every process of the same program on a machine, as
//! Stockfish shares its network: a value is kept once in memory that every
//! varifish process with the same value maps, so that several engines at
//! once, as in a match, read one copy of their network through the
//! processor's caches instead of one each.
//!
//! On Linux the value lives in a memfd. The first process to need it creates
//! and fills it, under a lock file, and every process holding it serves it to
//! the next ones through a Unix socket in a folder of its own, passing the
//! memfd's descriptor, so that nothing is left in shared memory once the last
//! process holding it exits. Elsewhere, or if anything fails, each process
//! keeps its own copy, as varifish always did.
//!
//! A translation into Rust, modified for varifish in 2026, of Stockfish's
//! `shm.h` and `shm_unix.h`: Stockfish, a UCI chess playing engine derived
//! from Glaurung 2.1, Copyright (C) 2004-2026 The Stockfish developers (see
//! AUTHORS), under the GNU General Public License, version 3 or later.
//! Stockfish's Windows backend is not translated: Windows, as macOS, keeps a
//! copy per process.

use std::ops::Deref;
use std::ptr::NonNull;

use crate::memory::LargePageBox;
#[cfg(target_os = "linux")]
use crate::misc::hash_bytes;

/// Where a shared constant lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocationStatus {
    LocalMemory,
    SharedMemory,
}

impl AllocationStatus {
    /// As Stockfish reports a network replica's memory.
    pub fn describe(self) -> &'static str {
        match self {
            AllocationStatus::LocalMemory => "Local memory.",
            AllocationStatus::SharedMemory => "Shared memory.",
        }
    }
}

/// What holds the value: kept, never read, as the value is read through
/// SystemWideShared's pointer.
enum Backing<T: 'static> {
    #[cfg(target_os = "linux")]
    Shared(#[allow(dead_code)] unix::SharedMemory<T>),
    Local(#[allow(dead_code)] LargePageBox<T>),
}

/// A value deduplicated across the processes of this program on the machine,
/// for its single user, read only once made.
pub struct SystemWideShared<T: 'static> {
    ptr: NonNull<T>,
    backing: Backing<T>,
}

// SAFETY: the value is only read, through &T, by every thread and process.
unsafe impl<T: Sync> Send for SystemWideShared<T> {}
// SAFETY: as above
unsafe impl<T: Sync> Sync for SystemWideShared<T> {}

impl<T: Sync + 'static> SystemWideShared<T> {
    /// Shares `value`, addressed by its bytes, the program's path and
    /// `discriminator`, or keeps it in this process if it cannot be shared.
    ///
    /// The value must be plain data: no pointers, nothing to drop, and its
    /// padding, if any, the same in every copy with the same contents, as
    /// zeroed allocations filled field by field have.
    pub fn new(value: LargePageBox<T>, discriminator: usize) -> SystemWideShared<T> {
        const {
            assert!(!std::mem::needs_drop::<T>());
            assert!(size_of::<T>() > 0);
        }
        #[cfg(target_os = "linux")]
        {
            let name = Self::name(&value, discriminator);
            if let Some(shared) = unix::create_shared::<T>(&name, &value) {
                return SystemWideShared {
                    ptr: NonNull::from(shared.get()),
                    backing: Backing::Shared(shared),
                };
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = discriminator;
        SystemWideShared {
            ptr: NonNull::from(&*value),
            backing: Backing::Local(value),
        }
    }

    /// The value's name: its contents' hash, the program's and the
    /// discriminator's, hashed again to fit any system's limits.
    #[cfg(target_os = "linux")]
    fn name(value: &T, discriminator: usize) -> String {
        // SAFETY: the value is plain data of size_of::<T>() bytes.
        let bytes =
            unsafe { std::slice::from_raw_parts((value as *const T).cast::<u8>(), size_of::<T>()) };
        let content_hash = hash_bytes(bytes);
        let executable = std::env::current_exe()
            .map(|path| path.into_os_string().into_encoded_bytes())
            .unwrap_or_default();
        let executable_hash = hash_bytes(&executable);
        let name = format!("Local\\vf_{content_hash}${executable_hash}${discriminator}");
        format!("/vf_{:016x}", hash_bytes(name.as_bytes()))
    }

    pub fn status(&self) -> AllocationStatus {
        match self.backing {
            #[cfg(target_os = "linux")]
            Backing::Shared(_) => AllocationStatus::SharedMemory,
            Backing::Local(_) => AllocationStatus::LocalMemory,
        }
    }
}

impl<T> Deref for SystemWideShared<T> {
    type Target = T;

    #[inline(always)]
    fn deref(&self) -> &T {
        // SAFETY: the backing holds the value, mapped or allocated, as long
        // as self lives.
        unsafe { self.ptr.as_ref() }
    }
}

#[cfg(target_os = "linux")]
mod unix {
    use std::ffi::{c_char, c_int, c_long, c_uint, c_void};
    use std::fs::{self, File, OpenOptions};
    use std::io;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::{Path, PathBuf};
    use std::ptr::{self, NonNull};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Mutex, Once, OnceLock};
    use std::thread::JoinHandle;
    use std::time::Duration;

    use crate::misc::hash_bytes;

    const PROT_NONE: c_int = 0;
    const PROT_READ: c_int = 1;
    const PROT_WRITE: c_int = 2;
    const MAP_SHARED: c_int = 0x01;
    const MAP_PRIVATE: c_int = 0x02;
    const MAP_FIXED: c_int = 0x10;
    const MAP_ANONYMOUS: c_int = 0x20;
    const MAP_FAILED: *mut c_void = !0 as *mut c_void;
    const MADV_HUGEPAGE: c_int = 14;
    const MADV_COLLAPSE: c_int = 25;
    const MFD_CLOEXEC: c_uint = 1;
    const LOCK_EX: c_int = 2;
    const LOCK_UN: c_int = 8;
    const O_CLOEXEC: c_int = 0o2_000_000;
    const POLLIN: i16 = 1;
    const SOL_SOCKET: c_int = 1;
    const SCM_RIGHTS: c_int = 1;
    const MSG_NOSIGNAL: c_int = 0x4000;
    const MSG_CONTROL_CLOEXEC: c_int = 0x4000_0000;
    const EINTR: i32 = 4;

    #[repr(C)]
    struct Iovec {
        iov_base: *mut c_void,
        iov_len: usize,
    }

    #[repr(C)]
    struct Msghdr {
        msg_name: *mut c_void,
        msg_namelen: u32,
        msg_iov: *mut Iovec,
        msg_iovlen: usize,
        msg_control: *mut c_void,
        msg_controllen: usize,
        msg_flags: c_int,
    }

    #[repr(C)]
    struct ControlHeader {
        len: usize,
        level: c_int,
        kind: c_int,
    }

    #[repr(C)]
    struct Pollfd {
        fd: c_int,
        events: i16,
        revents: i16,
    }

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: c_long,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> c_int;
        fn madvise(addr: *mut c_void, length: usize, advice: c_int) -> c_int;
        fn memfd_create(name: *const c_char, flags: c_uint) -> c_int;
        fn ftruncate(fd: c_int, length: c_long) -> c_int;
        fn flock(fd: c_int, operation: c_int) -> c_int;
        fn getuid() -> c_uint;
        fn pipe2(fds: *mut c_int, flags: c_int) -> c_int;
        fn poll(fds: *mut Pollfd, nfds: u64, timeout: c_int) -> c_int;
        fn sendmsg(fd: c_int, msg: *const Msghdr, flags: c_int) -> isize;
        fn recvmsg(fd: c_int, msg: *mut Msghdr, flags: c_int) -> isize;
        fn atexit(callback: extern "C" fn()) -> c_int;
    }

    const fn control_align(len: usize) -> usize {
        (len + size_of::<usize>() - 1) & !(size_of::<usize>() - 1)
    }

    /// The control message's space for one descriptor, and its length
    const CONTROL_SPACE: usize =
        control_align(size_of::<ControlHeader>()) + control_align(size_of::<c_int>());
    const CONTROL_LEN: usize = control_align(size_of::<ControlHeader>()) + size_of::<c_int>();
    const CONTROL_DATA: usize = control_align(size_of::<ControlHeader>());

    /// A control message buffer aligned as its header
    #[repr(C, align(8))]
    struct ControlBuffer([u8; CONTROL_SPACE]);

    fn last_errno() -> i32 {
        io::Error::last_os_error().raw_os_error().unwrap_or(0)
    }

    /// `size` bytes of `fd` mapped shared at an address aligned to 2 MB, as
    /// Stockfish's mmap_huge_aligned maps them, so that huge pages can back
    /// them where the system allows it for shared memory.
    fn map_shared(fd: RawFd, size: usize) -> Option<NonNull<u8>> {
        const ALIGNMENT: usize = 2 * 1024 * 1024;
        const PAGE_SIZE: usize = 4096;
        if size >= ALIGNMENT {
            let mapping_size = size.next_multiple_of(PAGE_SIZE);
            let reservation_size = mapping_size + ALIGNMENT;
            // SAFETY: a new anonymous reservation, which aliases nothing.
            let reservation = unsafe {
                mmap(
                    ptr::null_mut(),
                    reservation_size,
                    PROT_NONE,
                    MAP_PRIVATE | MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if reservation != MAP_FAILED {
                let base = reservation.cast::<u8>();
                let prefix = base.align_offset(ALIGNMENT);
                // SAFETY: the aligned part lies inside the reservation, which
                // MAP_FIXED replaces there; the rest is unmapped.
                unsafe {
                    let aligned = base.add(prefix);
                    let mapped = mmap(
                        aligned.cast(),
                        size,
                        PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_FIXED,
                        fd,
                        0,
                    );
                    if mapped != MAP_FAILED {
                        let suffix = reservation_size - prefix - mapping_size;
                        if prefix > 0 {
                            munmap(base.cast(), prefix);
                        }
                        if suffix > 0 {
                            munmap(aligned.add(mapping_size).cast(), suffix);
                        }
                        return NonNull::new(mapped.cast());
                    }
                    munmap(reservation, reservation_size);
                }
            }
        }
        // SAFETY: a new shared mapping of the descriptor's bytes.
        let mapped = unsafe {
            mmap(
                ptr::null_mut(),
                size,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                fd,
                0,
            )
        };
        if mapped == MAP_FAILED {
            None
        } else {
            NonNull::new(mapped.cast())
        }
    }

    /// The sockets this process serves on, removed when it exits normally.
    struct Registry;

    static SOCKET_PATHS: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());
    static REGISTER_ATEXIT: Once = Once::new();

    impl Registry {
        fn register(path: PathBuf) {
            REGISTER_ATEXIT.call_once(|| {
                // SAFETY: a function with C linkage and no arguments.
                unsafe { atexit(Registry::cleanup_at_exit) };
            });
            SOCKET_PATHS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(path);
        }

        fn unlink(path: &Path) {
            let mut paths = SOCKET_PATHS.lock().unwrap_or_else(|e| e.into_inner());
            let _ = fs::remove_file(path);
            paths.retain(|p| p != path);
        }

        // An abnormal exit (Ctrl-C, say) leaves the .sock files, which the
        // next process removes when it finds no one serving on them.
        extern "C" fn cleanup_at_exit() {
            if let Ok(paths) = SOCKET_PATHS.try_lock() {
                for path in paths.iter() {
                    let _ = fs::remove_file(path);
                }
            }
        }
    }

    /// Each of a process's servers takes an endpoint of its own, as a process
    /// may hold the same segment more than once.
    fn next_socket_id() -> u64 {
        static SEQUENCE: AtomicU64 = AtomicU64::new(0);
        SEQUENCE.fetch_add(1, Ordering::Relaxed)
    }

    /// /tmp/varifish-UID, private to its user
    fn temp_root() -> Option<&'static Path> {
        static ROOT: OnceLock<Option<PathBuf>> = OnceLock::new();
        ROOT.get_or_init(|| {
            // SAFETY: getuid cannot fail.
            let uid = unsafe { getuid() };
            let proposed = PathBuf::from(format!("/tmp/varifish-{uid}"));
            match fs::DirBuilder::new().mode(0o700).create(&proposed) {
                Ok(()) => Some(proposed),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                    // It must be our own private folder.
                    let metadata = fs::symlink_metadata(&proposed).ok()?;
                    (metadata.is_dir()
                        && metadata.uid() == uid
                        && metadata.permissions().mode() & 0o7777 == 0o700)
                        .then_some(proposed)
                }
                Err(_) => None,
            }
        })
        .as_deref()
    }

    /// An exclusive flock() on a file, held while it lives: the process
    /// holding it alone creates the segment, and the others wait for it.
    struct InitLock(File);

    impl InitLock {
        fn wait_for(path: &Path) -> Option<InitLock> {
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(path)
                .ok()?;
            // Blocks here while another process initializes.
            // SAFETY: the descriptor is open.
            while unsafe { flock(file.as_raw_fd(), LOCK_EX) } == -1 {
                if last_errno() != EINTR {
                    return None;
                }
            }
            Some(InitLock(file))
        }
    }

    impl Drop for InitLock {
        fn drop(&mut self) {
            // SAFETY: the descriptor is open.
            unsafe { flock(self.0.as_raw_fd(), LOCK_UN) };
        }
    }

    pub struct SharedMemory<T> {
        mapped: NonNull<T>,
        /// The folder of the segment's .sock files: one per segment
        shared_dir: PathBuf,
        /// Where this process serves the segment
        socket_path: PathBuf,
        server: Option<JoinHandle<()>>,
        /// Closed to tell the server to stop
        shutdown: Option<OwnedFd>,
    }

    impl<T> SharedMemory<T> {
        fn new(name: &str, root: &Path) -> SharedMemory<T> {
            let shared_dir = root.join(format!("vfshm_{:016}", hash_bytes(name.as_bytes())));
            let socket_path =
                shared_dir.join(format!("{}.{}.sock", std::process::id(), next_socket_id()));
            SharedMemory {
                mapped: NonNull::dangling(),
                shared_dir,
                socket_path,
                server: None,
                shutdown: None,
            }
        }

        pub fn get(&self) -> &T {
            // SAFETY: open mapped the value, which lives as long as self.
            unsafe { self.mapped.as_ref() }
        }

        /// The peers' sockets in the segment's folder
        fn peer_sockets(&self) -> Vec<PathBuf> {
            let Ok(entries) = fs::read_dir(&self.shared_dir) else {
                return Vec::new();
            };
            entries
                .filter_map(|entry| entry.ok().map(|entry| entry.path()))
                .filter(|path| path.extension().is_some_and(|e| e == "sock"))
                .collect()
        }

        /// The memfd a peer serves on `their_path`, if it answers in a
        /// second; a socket no one serves on is removed.
        fn try_receive_memfd(their_path: &Path) -> Option<OwnedFd> {
            let stream = match UnixStream::connect(their_path) {
                Ok(stream) => stream,
                Err(e) => {
                    if matches!(
                        e.kind(),
                        io::ErrorKind::ConnectionRefused | io::ErrorKind::NotFound
                    ) {
                        // A dead peer's socket
                        let _ = fs::remove_file(their_path);
                    }
                    return None;
                }
            };
            let timeout = Some(Duration::from_secs(1));
            stream.set_read_timeout(timeout).ok()?;
            stream.set_write_timeout(timeout).ok()?;

            let mut buf = [0u8; 1];
            let mut iov = Iovec {
                iov_base: buf.as_mut_ptr().cast(),
                iov_len: 1,
            };
            let mut control = ControlBuffer([0; CONTROL_SPACE]);
            let mut msg = Msghdr {
                msg_name: ptr::null_mut(),
                msg_namelen: 0,
                msg_iov: &mut iov,
                msg_iovlen: 1,
                msg_control: control.0.as_mut_ptr().cast(),
                msg_controllen: CONTROL_SPACE,
                msg_flags: 0,
            };
            let received = loop {
                // SAFETY: msg points at live buffers of the lengths given.
                let n = unsafe { recvmsg(stream.as_raw_fd(), &mut msg, MSG_CONTROL_CLOEXEC) };
                if n >= 0 || last_errno() != EINTR {
                    break n;
                }
            };
            if received <= 0 || msg.msg_controllen < CONTROL_LEN {
                return None;
            }
            // SAFETY: the buffer holds a whole control header, aligned.
            let header = unsafe { &*control.0.as_ptr().cast::<ControlHeader>() };
            if header.level != SOL_SOCKET || header.kind != SCM_RIGHTS {
                return None;
            }
            let mut fd: c_int = -1;
            // SAFETY: the data follows the header, inside the buffer.
            unsafe {
                ptr::copy_nonoverlapping(
                    control.0.as_ptr().add(CONTROL_DATA),
                    (&mut fd as *mut c_int).cast(),
                    size_of::<c_int>(),
                );
            }
            // SAFETY: the kernel gave this process the descriptor.
            (fd >= 0).then(|| unsafe { OwnedFd::from_raw_fd(fd) })
        }

        /// The server: hands `memfd` to every peer that connects, until
        /// `shutdown`'s other end is closed.
        fn serve(memfd: OwnedFd, shutdown: OwnedFd, listener: UnixListener) {
            let mut fds = [
                Pollfd {
                    fd: listener.as_raw_fd(),
                    events: POLLIN,
                    revents: 0,
                },
                Pollfd {
                    fd: shutdown.as_raw_fd(),
                    events: POLLIN,
                    revents: 0,
                },
            ];
            loop {
                // SAFETY: fds holds two live pollfd structures.
                let ret = unsafe { poll(fds.as_mut_ptr(), 2, -1) };
                if ret < 0 {
                    if last_errno() == EINTR {
                        continue;
                    }
                    break;
                }
                if fds[1].revents != 0 {
                    break; // shutdown asked by the value that holds this mapping
                }
                if fds[0].revents & POLLIN == 0 {
                    continue;
                }
                // Another varifish asks for the segment.
                let Ok((client, _)) = listener.accept() else {
                    continue;
                };
                let mut buf = [0u8; 1];
                let mut iov = Iovec {
                    iov_base: buf.as_mut_ptr().cast(),
                    iov_len: 1,
                };
                let mut control = ControlBuffer([0; CONTROL_SPACE]);
                // SAFETY: the buffer holds a whole control header and the descriptor
                // after it, aligned.
                unsafe {
                    let header = control.0.as_mut_ptr().cast::<ControlHeader>();
                    (*header).len = CONTROL_LEN;
                    (*header).level = SOL_SOCKET;
                    (*header).kind = SCM_RIGHTS;
                    let raw = memfd.as_raw_fd();
                    ptr::copy_nonoverlapping(
                        (&raw as *const c_int).cast::<u8>(),
                        control.0.as_mut_ptr().add(CONTROL_DATA),
                        size_of::<c_int>(),
                    );
                }
                let msg = Msghdr {
                    msg_name: ptr::null_mut(),
                    msg_namelen: 0,
                    msg_iov: &mut iov,
                    msg_iovlen: 1,
                    msg_control: control.0.as_mut_ptr().cast(),
                    msg_controllen: CONTROL_SPACE,
                    msg_flags: 0,
                };
                // The descriptor may arrive under another number, but it
                // names the same file, whose mapping shares physical memory.
                loop {
                    // SAFETY: msg points at live buffers of the lengths given.
                    let n = unsafe { sendmsg(client.as_raw_fd(), &msg, MSG_NOSIGNAL) };
                    if n >= 0 || last_errno() != EINTR {
                        break;
                    }
                }
            }
        }

        fn open(&mut self, initial_value: &T) -> bool {
            // A socket's path has at most 107 bytes.
            if self.socket_path.as_os_str().len() >= 108 {
                return false;
            }
            match fs::DirBuilder::new().mode(0o700).create(&self.shared_dir) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
                Err(_) => return false,
            }

            let Some(_init_lock) = InitLock::wait_for(&self.shared_dir.join("init_lock")) else {
                return false;
            };

            // The memfd from a peer, if one serves it
            let size = size_of::<T>();
            let memfd = self
                .peer_sockets()
                .iter()
                .filter_map(|path| Self::try_receive_memfd(path))
                .find(|fd| {
                    // A segment of the wrong size is someone else's.
                    // SAFETY: the descriptor is open; the File borrows it.
                    let file =
                        std::mem::ManuallyDrop::new(unsafe { File::from_raw_fd(fd.as_raw_fd()) });
                    file.metadata().is_ok_and(|m| m.len() == size as u64)
                });

            let creator = memfd.is_none();
            let memfd = match memfd {
                Some(fd) => fd,
                None => {
                    // No peer, or only dead ones: create it.
                    // SAFETY: a valid C string
                    let fd = unsafe { memfd_create(c"replicated_data".as_ptr(), MFD_CLOEXEC) };
                    if fd < 0 {
                        return false;
                    }
                    // SAFETY: a new descriptor of ours
                    let fd = unsafe { OwnedFd::from_raw_fd(fd) };
                    // SAFETY: the descriptor is open.
                    if unsafe { ftruncate(fd.as_raw_fd(), size as c_long) } != 0 {
                        return false;
                    }
                    fd
                }
            };

            let Some(mapped) = map_shared(memfd.as_raw_fd(), size) else {
                return false;
            };
            // SAFETY: the mapping's own range
            unsafe { madvise(mapped.as_ptr().cast(), size, MADV_HUGEPAGE) };

            if creator {
                // The creator fills it.
                // SAFETY: the mapping holds size bytes, and the value is
                // plain data of that size.
                unsafe {
                    ptr::copy_nonoverlapping(
                        (initial_value as *const T).cast::<u8>(),
                        mapped.as_ptr(),
                        size,
                    );
                    madvise(mapped.as_ptr().cast(), size, MADV_COLLAPSE);
                }
            }
            self.mapped = mapped.cast();

            let mut pipe = [-1 as c_int; 2];
            // SAFETY: pipe has room for two descriptors.
            if unsafe { pipe2(pipe.as_mut_ptr(), O_CLOEXEC) } != 0 {
                return false;
            }
            // SAFETY: two new descriptors of ours
            let (shutdown_receiver, shutdown) =
                unsafe { (OwnedFd::from_raw_fd(pipe[0]), OwnedFd::from_raw_fd(pipe[1])) };
            self.shutdown = Some(shutdown);

            Registry::register(self.socket_path.clone());
            let _ = fs::remove_file(&self.socket_path);
            let Ok(listener) = UnixListener::bind(&self.socket_path) else {
                return false;
            };

            // The init lock stays held until a socket serves the segment.
            let spawned = std::thread::Builder::new()
                .name("varifish-shm".to_string())
                .stack_size(64 * 1024)
                .spawn(move || Self::serve(memfd, shutdown_receiver, listener));
            match spawned {
                Ok(handle) => {
                    self.server = Some(handle);
                    true
                }
                Err(_) => false,
            }
        }
    }

    impl<T> Drop for SharedMemory<T> {
        fn drop(&mut self) {
            Registry::unlink(&self.socket_path);
            self.shutdown = None;
            if let Some(server) = self.server.take() {
                let _ = server.join();
            }
            if self.mapped != NonNull::dangling() {
                // SAFETY: open mapped this many bytes here, no longer read.
                unsafe { munmap(self.mapped.as_ptr().cast(), size_of::<T>()) };
            }
        }
    }

    /// The segment named `name`, holding `initial_value` if this process
    /// creates it, or None if it cannot be shared.
    pub fn create_shared<T>(name: &str, initial_value: &T) -> Option<SharedMemory<T>> {
        let root = temp_root()?;
        let mut shm = SharedMemory::new(name, root);
        shm.open(initial_value).then_some(shm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_with_the_same_contents_share_one_copy() {
        // Contents no other process has, as this test writes to them.
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        // SAFETY: zero bytes are a valid array of integers.
        let mut first = unsafe { LargePageBox::<[u64; 600_000]>::zeroed() };
        let mut second = unsafe { LargePageBox::<[u64; 600_000]>::zeroed() };
        for value in [&mut first, &mut second] {
            value[0] = 7;
            value[1] = u64::from(std::process::id());
            value[2] = nanos;
            value[599_999] = 0x5eed;
        }
        let a = SystemWideShared::new(first, 0);
        let b = SystemWideShared::new(second, 0);
        assert_eq!(a[0], 7);
        assert_eq!(b[599_999], 0x5eed);
        if cfg!(target_os = "linux") {
            assert_eq!(a.status(), AllocationStatus::SharedMemory);
            assert_eq!(b.status(), AllocationStatus::SharedMemory);
            // One copy, mapped twice: a write through one shows in the other.
            // SAFETY: a test's own mapping, read by no one else meanwhile.
            unsafe { (a.ptr.as_ptr() as *mut u64).write(8) };
            assert_eq!(b[0], 8);
        } else {
            assert_eq!(a.status(), AllocationStatus::LocalMemory);
        }
    }

    #[test]
    fn values_with_other_contents_do_not() {
        // SAFETY: zero bytes are a valid array of integers.
        let mut first = unsafe { LargePageBox::<[u64; 1000]>::zeroed() };
        first[0] = 1;
        let mut second = unsafe { LargePageBox::<[u64; 1000]>::zeroed() };
        second[0] = 2;
        let a = SystemWideShared::new(first, 0);
        let b = SystemWideShared::new(second, 0);
        assert_eq!((a[0], b[0]), (1, 2));
    }
}
