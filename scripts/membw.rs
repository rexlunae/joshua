//! Read-bandwidth probe for kleya: how fast can N threads stream memory, and
//! does the page backing (anonymous 4K, anonymous THP, file mmap) matter?
//!
//! Build: rustc --edition 2021 -C opt-level=3 -C target-cpu=native membw.rs -o membw
//! Run:   ./membw [GiB=4] [file-to-mmap ...]
//! No dependencies; Linux only. Reads only, never writes the files.
use std::sync::{Arc, Barrier};
use std::time::Instant;

extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
    fn munmap(addr: *mut u8, len: usize) -> i32;
    fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
}
const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const MAP_PRIVATE: i32 = 2;
const MAP_SHARED: i32 = 1;
const MAP_ANON: i32 = 0x20;
const MADV_WILLNEED: i32 = 3;
const MADV_HUGEPAGE: i32 = 14;
const MADV_NOHUGEPAGE: i32 = 15;

struct Buf(*const u8, usize);
unsafe impl Send for Buf {}
unsafe impl Sync for Buf {}
impl Drop for Buf {
    // Every Buf owns its mapping; unmap it so sweeps don't pile up RSS.
    fn drop(&mut self) {
        unsafe { munmap(self.0 as *mut u8, self.1) };
    }
}

fn pin(cpu: usize) {
    let mut mask = [0u64; 16];
    mask[cpu / 64] |= 1 << (cpu % 64);
    unsafe { sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr()) };
}

#[inline(never)]
fn sum(p: *const u8, len: usize) -> u64 {
    // 8 independent lanes so the compiler emits wide loads; adds are cheap.
    let s = unsafe { std::slice::from_raw_parts(p as *const [u64; 8], len / 64) };
    let mut acc = [0u64; 8];
    for c in s {
        for i in 0..8 {
            acc[i] = acc[i].wrapping_add(c[i]);
        }
    }
    acc.iter().fold(0, |a, b| a ^ b)
}

/// GB/s for `threads` threads, each streaming its own contiguous slice.
fn run(buf: &Arc<Buf>, threads: usize, pinned: bool, passes: usize) -> f64 {
    let barrier = Arc::new(Barrier::new(threads + 1));
    let slice = (buf.1 / threads) & !4095;
    let mut hs = Vec::new();
    for t in 0..threads {
        let (b, bar) = (buf.clone(), barrier.clone());
        hs.push(std::thread::spawn(move || {
            if pinned {
                pin(t);
            }
            let p = unsafe { b.0.add(t * slice) };
            sum(p, slice); // warm TLB / fault in
            bar.wait();
            let mut x = 0;
            for _ in 0..passes {
                x ^= sum(p, slice);
            }
            bar.wait();
            std::hint::black_box(x);
        }));
    }
    barrier.wait();
    let t0 = Instant::now();
    barrier.wait();
    let dt = t0.elapsed().as_secs_f64();
    for h in hs {
        h.join().unwrap();
    }
    (slice * threads * passes) as f64 / dt / 1e9
}

fn smaps_field(addr: usize, field: &str) -> String {
    let s = std::fs::read_to_string("/proc/self/smaps").unwrap_or_default();
    let mut inside = false;
    for line in s.lines() {
        if let Some((range, _)) = line.split_once(' ') {
            if let Some((lo, hi)) = range.split_once('-') {
                if let (Ok(lo), Ok(hi)) = (usize::from_str_radix(lo, 16), usize::from_str_radix(hi, 16)) {
                    inside = lo <= addr && addr < hi;
                    continue;
                }
            }
        }
        if inside && line.starts_with(field) {
            return line[field.len()..].trim().to_string();
        }
    }
    "?".into()
}

fn sweep(name: &str, buf: Arc<Buf>) {
    let a = buf.0 as usize;
    println!(
        "\n== {name}: {:.1} GiB | AnonHugePages {} | FilePmdMapped {} | THPeligible {}",
        buf.1 as f64 / (1u64 << 30) as f64,
        smaps_field(a, "AnonHugePages:"),
        smaps_field(a, "FilePmdMapped:"),
        smaps_field(a, "THPeligible:")
    );
    let ncpu = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let mut ts: Vec<usize> = [1, 2, 4, 8, 12, 16, 24, 32].into_iter().filter(|&t| t <= ncpu).collect();
    if !ts.contains(&ncpu) {
        ts.push(ncpu);
    }
    for t in ts {
        let free = run(&buf, t, false, 3);
        let pinned = run(&buf, t, true, 3);
        println!("threads {t:>2}: {free:6.1} GB/s unpinned | {pinned:6.1} GB/s pinned to cpu 0..{}", t - 1);
    }
}

fn anon(len: usize, advice: i32) -> Arc<Buf> {
    unsafe {
        let p = mmap(std::ptr::null_mut(), len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        assert!(p as isize != -1, "anonymous mmap failed");
        madvise(p, len, advice);
        for i in (0..len).step_by(4096) {
            *p.add(i) = (i >> 12) as u8; // fault every page in
        }
        Arc::new(Buf(p, len))
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let gib: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(4);
    let len = gib << 30;
    for f in ["/sys/kernel/mm/transparent_hugepage/enabled", "/sys/kernel/mm/transparent_hugepage/defrag"] {
        println!("{f}: {}", std::fs::read_to_string(f).unwrap_or_default().trim());
    }
    sweep("anonymous, 4 KiB pages (MADV_NOHUGEPAGE)", anon(len, MADV_NOHUGEPAGE));
    sweep("anonymous, transparent huge pages (MADV_HUGEPAGE)", anon(len, MADV_HUGEPAGE));
    for path in &args[2..] {
        use std::os::unix::io::AsRawFd;
        let f = std::fs::File::open(path).expect("open file");
        let flen = (f.metadata().unwrap().len() as usize).min(len) & !4095;
        let p = unsafe { mmap(std::ptr::null_mut(), flen, PROT_READ, MAP_SHARED, f.as_raw_fd(), 0) };
        assert!(p as isize != -1, "file mmap failed");
        unsafe {
            madvise(p, flen, MADV_HUGEPAGE); // what joshua's default does
            madvise(p, flen, MADV_WILLNEED);
        }
        let buf = Arc::new(Buf(p, flen));
        sum(buf.0, buf.1); // page it in before timing
        sweep(&format!("file mmap (MADV_HUGEPAGE, as joshua maps models): {path}"), buf);
    }
}
