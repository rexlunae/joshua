//! On-disk caches for the Vulkan backend.
//!
//! Two artefacts are persisted, both keyed by a fingerprint of the physical
//! device (name, vendor, driver version, `pipelineCacheUUID`) so a blob is
//! never reused across drivers or GPU models:
//!
//! * **SPIR-V** — the words `glsl_to_spirv` / `wgsl_to_spirv` produce for one
//!   kernel, keyed by the kernel name plus a SHA-256 of the exact shader
//!   source.  Without it every process re-parses, validates and emits every
//!   kernel through `naga` before the first dispatch; with it the first
//!   dispatch after a warm start is just a `create_shader_module`.  A changed
//!   source changes the hash, so a stale blob can never be picked up.
//! * **`VkPipelineCache`** — the driver's own compiled-pipeline blob.  Reading
//!   it back at `create_pipeline_cache` time is what saves the driver's
//!   backend compiler (RADV/ANV compile on first dispatch), which is the
//!   larger half of a cold start.
//!
//! Caching is best effort by construction: every filesystem error is a miss,
//! never an inference error.  `JOSHUA_VULKAN_CACHE=0` disables both layers and
//! `JOSHUA_VULKAN_CACHE_DIR` relocates them (default
//! `$XDG_CACHE_HOME/joshua/vulkan`, else `$HOME/.cache/joshua/vulkan`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Largest SPIR-V module accepted from disk (a kernel is a few KiB).
const MAX_SPV_BYTES: u64 = 16 << 20;
/// Largest `VkPipelineCache` blob accepted from disk.
const MAX_PIPELINE_BYTES: u64 = 256 << 20;
/// `0x07230203`, the first word of every SPIR-V module.
const SPIRV_MAGIC: u32 = 0x0723_0203;
/// `VK_PIPELINE_CACHE_HEADER_VERSION_ONE`.
const PIPELINE_CACHE_HEADER_VERSION_ONE: u32 = 1;

static SPV_HITS: AtomicUsize = AtomicUsize::new(0);
static SPV_MISSES: AtomicUsize = AtomicUsize::new(0);

/// Counters for the SPIR-V layer, for tests and `JOSHUA_VULKAN_TRACE`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    /// Kernels whose SPIR-V came from disk.
    pub hits: usize,
    /// Kernels that had to be compiled.
    pub misses: usize,
}

/// Current [`CacheStats`].
pub fn stats() -> CacheStats {
    CacheStats {
        hits: SPV_HITS.load(Ordering::Relaxed),
        misses: SPV_MISSES.load(Ordering::Relaxed),
    }
}

/// Serialises every test that reads the process-global hit/miss counters, so
/// an assertion on a delta cannot observe another test's traffic.
#[cfg(test)]
pub(crate) fn test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

/// The on-disk caches of one physical device.  `dir` is `None` when caching
/// is disabled or no cache directory could be determined.
#[derive(Clone, Debug)]
pub struct Cache {
    dir: Option<PathBuf>,
}

impl Cache {
    /// The cache for a device, from its `VkPhysicalDeviceProperties`.  `uuid`
    /// is `pipelineCacheUUID`.
    pub fn new(
        name: &str,
        vendor_id: u32,
        driver_version: u32,
        api_version: u32,
        uuid: &[u8],
    ) -> Self {
        if !enabled() {
            return Cache { dir: None };
        }
        let Some(base) = base_dir() else {
            return Cache { dir: None };
        };
        let ns = format!(
            "{}-{vendor_id:04x}-{driver_version:08x}-{api_version:08x}-{}",
            slug(name),
            hex(uuid)
        );
        Cache {
            dir: Some(base.join(ns)),
        }
    }

    /// A cache rooted at an explicit directory (tests, and any caller that
    /// wants to bypass the environment).
    pub fn at(dir: impl Into<PathBuf>) -> Self {
        Cache {
            dir: Some(dir.into()),
        }
    }

    /// Whether anything is persisted at all.
    pub fn is_enabled(&self) -> bool {
        self.dir.is_some()
    }

    fn path(&self, name: &str) -> Option<PathBuf> {
        Some(self.dir.as_ref()?.join(name))
    }

    /// The `.spv` file holding `source`'s module for kernel `key`, or `None`
    /// when caching is off.
    pub fn spv_path(&self, key: &str, source: &str) -> Option<PathBuf> {
        let digest = sha256(source.as_bytes());
        self.path(&format!(
            "{}-{}-{}.spv",
            slug(key),
            source.len(),
            hex(&digest[..16])
        ))
    }

    /// Load the SPIR-V for `key` compiled from `source`, or `None` on a miss
    /// (disabled, absent, unreadable, or not a plausible module).
    pub fn load_spv(&self, key: &str, source: &str) -> Option<Vec<u32>> {
        let path = self.spv_path(key, source)?;
        match read_bounded(&path, MAX_SPV_BYTES).and_then(|b| parse_spirv(&b)) {
            Some(words) => {
                SPV_HITS.fetch_add(1, Ordering::Relaxed);
                Some(words)
            }
            None => {
                SPV_MISSES.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    /// Persist the SPIR-V for `key` compiled from `source`.  A failed write is
    /// silently ignored: the module is still in memory and in use.
    pub fn store_spv(&self, key: &str, source: &str, words: &[u32]) {
        if words.len() < 5 || words[0] != SPIRV_MAGIC {
            return;
        }
        let Some(path) = self.spv_path(key, source) else {
            return;
        };
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        write_atomic(&path, &bytes);
    }

    fn pipeline_path(&self) -> Option<PathBuf> {
        self.path("pipeline-cache.bin")
    }

    /// The driver's pipeline-cache blob saved by a previous process, if any.
    pub fn load_pipeline(&self) -> Option<Vec<u8>> {
        const MIN_HEADER_SIZE: usize = 32; // sizeof(VkPipelineCacheHeaderVersionOne)
        let path = self.pipeline_path()?;
        let data = read_bounded(&path, MAX_PIPELINE_BYTES)?;
        if data.len() < MIN_HEADER_SIZE {
            return None;
        }
        // `VkPipelineCacheHeaderVersionOne` starts with `headerSize` (bytes 0..4)
        // followed by `headerVersion` (bytes 4..8).
        let header_size = u32::from_le_bytes(data.get(0..4)?.try_into().ok()?) as usize;
        let version = u32::from_le_bytes(data.get(4..8)?.try_into().ok()?);
        (header_size >= MIN_HEADER_SIZE
            && header_size <= data.len()
            && version == PIPELINE_CACHE_HEADER_VERSION_ONE)
            .then_some(data)
    }

    /// Save the driver's pipeline-cache blob for the next process.
    pub fn store_pipeline(&self, data: &[u8]) {
        if data.len() < 32 {
            return;
        }
        if let Some(path) = self.pipeline_path() {
            write_atomic(&path, data);
        }
    }
}

/// `JOSHUA_VULKAN_CACHE` handling: caching is on unless explicitly off.
fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("JOSHUA_VULKAN_CACHE") {
        Ok(s) => !(s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off")),
        Err(_) => true,
    })
}

/// `JOSHUA_VULKAN_CACHE_DIR`, else the platform's user cache directory.
fn base_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("JOSHUA_VULKAN_CACHE_DIR") {
        if !dir.is_empty() {
            return Some(PathBuf::from(dir));
        }
    }
    if let Ok(dir) = std::env::var("XDG_CACHE_HOME") {
        if !dir.is_empty() {
            return Some(PathBuf::from(dir).join("joshua").join("vulkan"));
        }
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))?;
    Some(
        PathBuf::from(home)
            .join(".cache")
            .join("joshua")
            .join("vulkan"),
    )
}

fn read_bounded(path: &Path, max: u64) -> Option<Vec<u8>> {
    let len = std::fs::metadata(path).ok()?.len();
    if len == 0 || len > max {
        return None;
    }
    std::fs::read(path).ok()
}

/// Write `bytes` to `path` via a temporary file in the same directory, so a
/// crash (or a concurrent process) never leaves a half-written module to be
/// read back.
fn write_atomic(path: &Path, bytes: &[u8]) {
    use std::io::Write;
    let Some(dir) = path.parent() else { return };
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return;
    };
    let tmp = dir.join(format!(".{name}.{}-{seq}.tmp", std::process::id()));
    let ok = std::fs::File::create(&tmp)
        .and_then(|mut f| f.write_all(bytes).and_then(|()| f.sync_all()))
        .is_ok();
    if !ok || std::fs::rename(&tmp, path).is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

/// A little-endian `u32` module, validated the way the driver would: the magic
/// word, then every instruction's word count bounds-checked.
fn parse_spirv(bytes: &[u8]) -> Option<Vec<u32>> {
    if bytes.len() < 20 || bytes.len() % 4 != 0 {
        return None;
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if words[0] != SPIRV_MAGIC {
        return None;
    }
    let mut cursor = 5; // The header is five words.
    while cursor < words.len() {
        let count = (words[cursor] >> 16) as usize;
        if count == 0 || cursor + count > words.len() {
            return None;
        }
        cursor += count;
    }
    (cursor == words.len()).then_some(words)
}

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// A filesystem-safe, length-bounded form of a kernel name or device name.
fn slug(s: &str) -> String {
    s.chars()
        .take(64)
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// SHA-256, so a cache file is identified by its exact source and a change to
/// any byte of a kernel (or of its `#define WG` prelude) is a different file.
/// Standalone because the backend deliberately has no hashing dependency.
fn sha256(msg: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut data = msg.to_vec();
    data.push(0x80);
    while data.len() % 64 != 56 {
        data.push(0);
    }
    data.extend_from_slice(&(msg.len() as u64).wrapping_mul(8).to_be_bytes());
    for chunk in data.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, v) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(v);
        }
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal but structurally valid module: five-word header + `OpNop`
    /// (opcode 0, one word — the count is in the high half of the first word).
    fn module() -> Vec<u32> {
        vec![SPIRV_MAGIC, 0x0001_0000, 0, 1, 0, 0x0001_0000]
    }

    fn temp_dir(tag: &str) -> PathBuf {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("joshua-vk-cache-{tag}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn sha256_matches_known_vectors() {
        // FIPS 180-4 worked examples.
        assert_eq!(
            hex(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex(&sha256(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn spirv_round_trips_and_source_change_misses() {
        let _g = test_lock();
        let dir = temp_dir("spv");
        let cache = Cache::at(&dir);
        let src = "#version 450\nvoid main() {}\n";
        assert!(cache.load_spv("k", src).is_none(), "cold cache must miss");
        cache.store_spv("k", src, &module());
        assert_eq!(cache.load_spv("k", src), Some(module()));
        // One changed byte of source is a different file.
        assert!(cache
            .load_spv("k", "#version 450\nvoid main() { }\n")
            .is_none());
        // A different kernel name is a different file.
        assert!(cache.load_spv("other", src).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_or_truncated_spirv_is_ignored() {
        let _g = test_lock();
        let dir = temp_dir("corrupt");
        let cache = Cache::at(&dir);
        let src = "k";
        let path = cache.spv_path("kernel", src).unwrap();

        std::fs::write(&path, [0xde, 0xad, 0xbe, 0xef, 0, 0, 0, 0, 0, 0, 0, 0]).unwrap();
        assert!(cache.load_spv("kernel", src).is_none(), "bad magic");

        // Right magic, but an instruction that runs off the end.
        let mut bytes = Vec::new();
        for w in [SPIRV_MAGIC, 0x0001_0000, 0, 1, 0, 0x0007_0001u32] {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        std::fs::write(&path, &bytes).unwrap();
        assert!(
            cache.load_spv("kernel", src).is_none(),
            "over-long instruction"
        );

        // Right magic, a trailing partial word.
        let mut bytes = Vec::new();
        for w in module() {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        bytes.push(0);
        std::fs::write(&path, &bytes).unwrap();
        assert!(cache.load_spv("kernel", src).is_none(), "not word aligned");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pipeline_cache_round_trips() {
        let dir = temp_dir("pipe");
        let cache = Cache::at(&dir);
        assert!(cache.load_pipeline().is_none());
        // Valid VkPipelineCacheHeaderVersionOne layout: headerSize=32, version=1,
        // 24 remaining header bytes, plus payload.
        let mut blob = 32u32.to_le_bytes().to_vec();
        blob.extend_from_slice(&PIPELINE_CACHE_HEADER_VERSION_ONE.to_le_bytes());
        blob.extend_from_slice(&[7u8; 32]);
        cache.store_pipeline(&blob);
        assert_eq!(cache.load_pipeline(), Some(blob));

        // Wrong headerVersion is rejected.
        let mut bad_ver = 32u32.to_le_bytes().to_vec();
        bad_ver.extend_from_slice(&9u32.to_le_bytes());
        bad_ver.extend_from_slice(&[7u8; 32]);
        cache.store_pipeline(&bad_ver);
        assert!(cache.load_pipeline().is_none());

        // headerSize exceeding blob length is rejected.
        let mut big_hdr = 64u32.to_le_bytes().to_vec();
        big_hdr.extend_from_slice(&PIPELINE_CACHE_HEADER_VERSION_ONE.to_le_bytes());
        big_hdr.extend_from_slice(&[7u8; 32]);
        cache.store_pipeline(&big_hdr);
        assert!(cache.load_pipeline().is_none());

        // headerSize smaller than VkPipelineCacheHeaderVersionOne (32) is rejected.
        let mut small_hdr = 16u32.to_le_bytes().to_vec();
        small_hdr.extend_from_slice(&PIPELINE_CACHE_HEADER_VERSION_ONE.to_le_bytes());
        small_hdr.extend_from_slice(&[7u8; 32]);
        cache.store_pipeline(&small_hdr);
        assert!(cache.load_pipeline().is_none());

        // Old inverted layout (version first, size/payload second) is rejected.
        let mut inverted = PIPELINE_CACHE_HEADER_VERSION_ONE.to_le_bytes().to_vec();
        inverted.extend_from_slice(&[7u8; 36]);
        cache.store_pipeline(&inverted);
        assert!(cache.load_pipeline().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stats_count_hits_and_misses() {
        let _g = test_lock();
        let before = stats();
        let dir = temp_dir("stats");
        let cache = Cache::at(&dir);
        cache.store_spv("k", "s", &module());
        let _ = cache.load_spv("k", "s");
        let _ = cache.load_spv("k", "other");
        let after = stats();
        assert_eq!(after.hits - before.hits, 1);
        assert_eq!(after.misses - before.misses, 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn device_names_are_slugged_and_bounded() {
        let ns = slug("AMD Radeon 780M (RADV PHOENIX)");
        assert!(!ns.contains(' '));
        assert!(!ns.contains('('));
        assert!(ns.starts_with("AMD_Radeon_780M__RADV_PHOENIX_"));
        assert!(slug(&"x".repeat(500)).len() <= 64);
    }
}
