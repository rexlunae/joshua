//! The parallel expert reader (`joshua::expert_read`) changes only how
//! routed-expert pages reach RAM, so DeepSeek V4 decode must give
//! bit-identical logits with it on (`JOSHUA_EXPERT_READ=pread`, the default)
//! and off (`madvise`).  The setting is read once per process, so the test
//! runs each side in a child process of this test binary.

#![cfg(target_os = "linux")]

mod common;

use std::path::Path;
use std::sync::Arc;

const CHILD_OUT: &str = "JOSHUA_EXPERT_READ_PARITY_OUT";
const CHILD_MODEL: &str = "JOSHUA_EXPERT_READ_PARITY_MODEL";

/// Load the fixture mapped *with* its file handle (the reader needs one),
/// drop the file from the page cache so the experts start non-resident, then
/// prefill nine tokens (enough to start the layer-ahead read-ahead) and
/// decode the rest one at a time.  Returns every
/// step's logits.
fn run(model: &Path) -> Vec<f32> {
    let file = Arc::new(std::fs::File::open(model).unwrap());
    // SAFETY: the fixture is not modified while mapped.
    let mmap = Arc::new(unsafe { memmap2::Mmap::map(file.as_ref()) }.unwrap());
    let content = {
        let mut cur = std::io::Cursor::new(&mmap[..]);
        joshua::gguf_ext::read_header(&mut cur)
            .unwrap()
            .to_candle_content()
            .unwrap()
    };
    let mut cur = std::io::Cursor::new(&mmap[..]);
    let mut m = joshua::model::QuantizedModel::from_gguf_mmap(
        content,
        &mut cur,
        &candle_core::Device::Cpu,
        Some(Arc::clone(&mmap)),
        Some(Arc::clone(&file)),
        0,
    )
    .unwrap();
    {
        use std::os::unix::io::AsRawFd;
        // SAFETY: an advisory syscall on an open descriptor.
        unsafe {
            libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
        }
    }
    let tokens = [1u32, 4, 2, 7, 5, 3, 8, 6, 2, 9, 1, 7, 3, 5];
    let prefill = 9;
    let mut out = common::logits(&mut m, &tokens[..prefill], 0);
    for (i, &t) in tokens.iter().enumerate().skip(prefill) {
        out.extend(common::logits(&mut m, &[t], i));
    }
    out
}

/// Child side: run and write the logits' bit patterns plus whether the
/// reader saw any decode expert (read or found resident).
#[test]
#[ignore = "run by expert_read_on_and_off_decode_bit_identically"]
fn expert_read_parity_child() {
    let (Ok(out), Ok(model)) = (std::env::var(CHILD_OUT), std::env::var(CHILD_MODEL)) else {
        return;
    };
    let logits = run(Path::new(&model));
    let engaged = joshua::expert_read::global()
        .map(|r| {
            let s = r.stats();
            s.demand_chunks + s.skipped_bytes > 0
        })
        .unwrap_or(false);
    let mut text = format!("{engaged}\n");
    for x in logits {
        text.push_str(&format!("{:08x}\n", x.to_bits()));
    }
    std::fs::write(out, text).unwrap();
}

fn child(model: &Path, mode: &str, out: &Path) -> (bool, Vec<String>) {
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "expert_read_parity_child", "--ignored", "--test-threads=1"])
        .env("JOSHUA_EXPERT_READ", mode)
        .env(CHILD_OUT, out)
        .env(CHILD_MODEL, model)
        .status()
        .unwrap();
    assert!(status.success(), "child ({mode}) failed: {status}");
    let text = std::fs::read_to_string(out).unwrap();
    let mut lines = text.lines();
    let engaged = lines.next().unwrap() == "true";
    (engaged, lines.map(str::to_owned).collect())
}

#[test]
fn expert_read_on_and_off_decode_bit_identically() {
    let dir = common::model_dir("deepseek4-expert-read");
    let model = dir.join("model.gguf");
    common::write_tiny_deepseek4_gguf(&model);

    let (on_engaged, on) = child(&model, "pread", &dir.join("on.txt"));
    let (off_engaged, off) = child(&model, "madvise", &dir.join("off.txt"));
    assert!(on_engaged, "the reader never saw a decode expert");
    assert!(!off_engaged, "JOSHUA_EXPERT_READ=madvise still used the reader");
    assert!(!on.is_empty());
    assert_eq!(on.len(), off.len());
    for (i, (a, b)) in on.iter().zip(&off).enumerate() {
        assert_eq!(a, b, "logit {i} differs: reader {a} vs hints {b}");
    }

    std::fs::remove_dir_all(&dir).ok();
}
