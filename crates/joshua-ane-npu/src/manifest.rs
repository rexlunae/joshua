//! `.anec.json` sidecar manifest parsing, path resolution, and strict validation.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use half::f16;
use serde::{Deserialize, Serialize};

fn default_scalar_dtype() -> ScalarDtype {
    ScalarDtype::U32
}

fn default_logits_dtype() -> LogitsDtype {
    LogitsDtype::F16
}

/// Scalar element type for token and position input channels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ScalarDtype {
    U32,
    I32,
    F16,
    F32,
}

impl ScalarDtype {
    pub const fn byte_size(self) -> usize {
        match self {
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::F16 => 2,
        }
    }

    /// Encode a single non-negative integer scalar into little-endian bytes.
    pub fn encode_u32(self, value: u32, out: &mut [u8]) -> Result<usize, String> {
        let size = self.byte_size();
        if out.len() < size {
            return Err(format!(
                "buffer too small for {self:?} scalar (need {size}, got {})",
                out.len()
            ));
        }
        match self {
            Self::U32 => out[..4].copy_from_slice(&value.to_le_bytes()),
            Self::I32 => {
                let v = i32::try_from(value)
                    .map_err(|_| format!("value {value} overflows i32 input channel"))?;
                out[..4].copy_from_slice(&v.to_le_bytes());
            }
            Self::F16 => {
                out[..2].copy_from_slice(&f16::from_f32(value as f32).to_le_bytes());
            }
            Self::F32 => {
                out[..4].copy_from_slice(&(value as f32).to_le_bytes());
            }
        }
        Ok(size)
    }
}

/// Element type for the logits output channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum LogitsDtype {
    F16,
    F32,
}

impl LogitsDtype {
    pub const fn byte_size(self) -> usize {
        match self {
            Self::F16 => 2,
            Self::F32 => 4,
        }
    }

    /// Decode `vocab_size` logits from little-endian bytes into `out`.
    pub fn decode_into(self, raw: &[u8], out: &mut [f32]) -> Result<(), String> {
        let required = out
            .len()
            .checked_mul(self.byte_size())
            .ok_or_else(|| "logits byte size overflow".to_string())?;
        if raw.len() < required {
            return Err(format!(
                "logits buffer too small (need {required} bytes, got {})",
                raw.len()
            ));
        }
        match self {
            Self::F16 => {
                for (i, dst) in out.iter_mut().enumerate() {
                    let at = i * 2;
                    *dst = f16::from_le_bytes([raw[at], raw[at + 1]]).to_f32();
                }
            }
            Self::F32 => {
                for (i, dst) in out.iter_mut().enumerate() {
                    let at = i * 4;
                    *dst = f32::from_le_bytes([raw[at], raw[at + 1], raw[at + 2], raw[at + 3]]);
                }
            }
        }
        Ok(())
    }
}

/// One stateful feedback edge copied from output `dst_idx` back to input `src_idx`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
pub struct KvStatePair {
    pub src_idx: u32,
    pub dst_idx: u32,
}

/// Parsed `.anec.json` sidecar manifest.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AneManifest {
    pub version: u32,
    pub anec_path: PathBuf,
    #[serde(default)]
    pub dev_id: i32,
    #[serde(default)]
    pub tile_shift: Option<u32>,
    pub vocab_size: u32,
    pub max_ctx: u32,
    pub token_input_idx: u32,
    #[serde(default = "default_scalar_dtype")]
    pub token_dtype: ScalarDtype,
    #[serde(default)]
    pub pos_input_idx: Option<u32>,
    #[serde(default = "default_scalar_dtype")]
    pub pos_dtype: ScalarDtype,
    pub logits_output_idx: u32,
    #[serde(default = "default_logits_dtype")]
    pub logits_dtype: LogitsDtype,
    #[serde(default)]
    pub kv_state_pairs: Vec<KvStatePair>,
}

/// Validated manifest paired with its resolved `.anec` artifact path.
#[derive(Debug, Clone)]
pub struct ResolvedManifest {
    pub manifest: AneManifest,
    pub anec_path: PathBuf,
}

/// Validated full-channel byte sizes returned by `libane`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChannelSizes {
    pub token_src: usize,
    pub pos_src: Option<usize>,
    pub logits_dst: usize,
    pub kv_bytes: Vec<usize>,
}

/// Resolve manifest path: use `model_path` verbatim if it ends with `.anec.json`,
/// otherwise append `.anec.json` to the full path string.
pub fn resolve_manifest_path(model_path: &Path) -> PathBuf {
    let is_manifest = model_path
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.ends_with(".anec.json"));
    if is_manifest {
        model_path.to_path_buf()
    } else {
        let mut os = model_path.as_os_str().to_os_string();
        os.push(".anec.json");
        PathBuf::from(os)
    }
}

/// Load, parse, resolve, and statically validate the `.anec.json` manifest for `model_path`.
pub fn load_manifest(model_path: &Path) -> Result<ResolvedManifest, String> {
    let manifest_path = resolve_manifest_path(model_path);
    let text = fs::read_to_string(&manifest_path)
        .map_err(|e| format!("failed to read manifest {manifest_path:?}: {e}"))?;
    let manifest: AneManifest = serde_json::from_str(&text)
        .map_err(|e| format!("invalid manifest JSON in {manifest_path:?}: {e}"))?;
    resolve_and_validate(&manifest_path, manifest)
}

fn resolve_and_validate(
    manifest_path: &Path,
    manifest: AneManifest,
) -> Result<ResolvedManifest, String> {
    if manifest.version != 1 {
        return Err(format!(
            "unsupported manifest version {} (expected 1)",
            manifest.version
        ));
    }
    if manifest.anec_path.as_os_str().is_empty() {
        return Err("manifest anec_path must not be empty".to_string());
    }
    if manifest.dev_id < 0 {
        return Err(format!(
            "manifest dev_id must be non-negative (got {})",
            manifest.dev_id
        ));
    }
    if manifest.vocab_size == 0 {
        return Err("manifest vocab_size must be > 0".to_string());
    }
    if manifest.max_ctx == 0 {
        return Err("manifest max_ctx must be > 0".to_string());
    }
    if manifest.pos_input_idx == Some(manifest.token_input_idx) {
        return Err(format!(
            "token_input_idx and pos_input_idx collide on channel {}",
            manifest.token_input_idx
        ));
    }

    let mut seen_src = HashSet::new();
    seen_src.insert(manifest.token_input_idx);
    if let Some(pos_idx) = manifest.pos_input_idx {
        seen_src.insert(pos_idx);
    }
    for pair in &manifest.kv_state_pairs {
        if !seen_src.insert(pair.src_idx) {
            return Err(format!(
                "kv_state_pairs src_idx {} collides with another input channel",
                pair.src_idx
            ));
        }
    }

    let anec_path = if manifest.anec_path.is_relative() {
        match manifest_path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.join(&manifest.anec_path),
            _ => manifest.anec_path.clone(),
        }
    } else {
        manifest.anec_path.clone()
    };

    Ok(ResolvedManifest {
        manifest,
        anec_path,
    })
}

impl AneManifest {
    /// Strictly validate every required input, output, and KV-state channel size
    /// reported by `libane`.
    pub fn validate_channel_sizes(
        &self,
        mut src_size: impl FnMut(u32) -> u64,
        mut dst_size: impl FnMut(u32) -> u64,
    ) -> Result<ChannelSizes, String> {
        let token_src_u64 = src_size(self.token_input_idx);
        let token_src = usize::try_from(token_src_u64)
            .map_err(|_| "token_input_idx size overflows usize".to_string())?;
        let token_need = self.token_dtype.byte_size();
        if token_src < token_need {
            return Err(format!(
                "token input channel {} is too small (need >= {token_need} bytes, got {token_src})",
                self.token_input_idx
            ));
        }

        let pos_src = if let Some(pos_idx) = self.pos_input_idx {
            let sz_u64 = src_size(pos_idx);
            let sz = usize::try_from(sz_u64)
                .map_err(|_| "pos_input_idx size overflows usize".to_string())?;
            let need = self.pos_dtype.byte_size();
            if sz < need {
                return Err(format!(
                    "pos input channel {pos_idx} is too small (need >= {need} bytes, got {sz})"
                ));
            }
            Some(sz)
        } else {
            None
        };

        let logits_need = (self.vocab_size as usize)
            .checked_mul(self.logits_dtype.byte_size())
            .ok_or_else(|| "required logits byte size overflows usize".to_string())?;
        let logits_dst = usize::try_from(dst_size(self.logits_output_idx))
            .map_err(|_| "logits_output_idx size overflows usize".to_string())?;
        if logits_dst < logits_need {
            return Err(format!(
                "logits output channel {} is too small (need >= {logits_need} bytes, got {logits_dst})",
                self.logits_output_idx
            ));
        }

        let mut kv_bytes = Vec::with_capacity(self.kv_state_pairs.len());
        for pair in &self.kv_state_pairs {
            let s_u64 = src_size(pair.src_idx);
            let d_u64 = dst_size(pair.dst_idx);
            if s_u64 == 0 || d_u64 == 0 || s_u64 != d_u64 {
                return Err(format!(
                    "kv_state_pairs ({} <- {}) size mismatch or zero (src={s_u64}, dst={d_u64})",
                    pair.src_idx, pair.dst_idx
                ));
            }
            let sz = usize::try_from(s_u64)
                .map_err(|_| "kv_state_pairs size overflows usize".to_string())?;
            kv_bytes.push(sz);
        }

        Ok(ChannelSizes {
            token_src,
            pos_src,
            logits_dst,
            kv_bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_manifest() -> AneManifest {
        AneManifest {
            version: 1,
            anec_path: PathBuf::from("model.anec"),
            dev_id: 0,
            tile_shift: None,
            vocab_size: 16,
            max_ctx: 64,
            token_input_idx: 0,
            token_dtype: ScalarDtype::U32,
            pos_input_idx: Some(1),
            pos_dtype: ScalarDtype::U32,
            logits_output_idx: 0,
            logits_dtype: LogitsDtype::F16,
            kv_state_pairs: vec![KvStatePair {
                src_idx: 2,
                dst_idx: 1,
            }],
        }
    }

    #[test]
    fn resolve_manifest_path_rules() {
        assert_eq!(
            resolve_manifest_path(Path::new("/tmp/model.gguf")),
            PathBuf::from("/tmp/model.gguf.anec.json")
        );
        assert_eq!(
            resolve_manifest_path(Path::new("/tmp/custom.anec.json")),
            PathBuf::from("/tmp/custom.anec.json")
        );
    }

    #[test]
    fn relative_anec_path_resolves_against_manifest_parent() {
        let resolved = resolve_and_validate(
            Path::new("/models/llm/model.gguf.anec.json"),
            sample_manifest(),
        )
        .unwrap();
        assert_eq!(resolved.anec_path, PathBuf::from("/models/llm/model.anec"));
    }

    #[test]
    fn rejects_invalid_manifest_invariants() {
        let mut m = sample_manifest();
        m.version = 2;
        assert!(resolve_and_validate(Path::new("m.anec.json"), m).is_err());

        let mut m = sample_manifest();
        m.pos_input_idx = Some(m.token_input_idx);
        assert!(resolve_and_validate(Path::new("m.anec.json"), m).is_err());

        let mut m = sample_manifest();
        m.kv_state_pairs.push(KvStatePair {
            src_idx: 2,
            dst_idx: 3,
        });
        assert!(resolve_and_validate(Path::new("m.anec.json"), m).is_err());

        let mut m = sample_manifest();
        m.kv_state_pairs[0].src_idx = 1;
        assert!(resolve_and_validate(Path::new("m.anec.json"), m).is_err());
    }

    #[test]
    fn validates_channel_sizes_and_scalar_encoding() {
        let m = sample_manifest();
        let sizes = m
            .validate_channel_sizes(
                |idx| match idx {
                    0 | 1 => 4,
                    2 => 16,
                    _ => 0,
                },
                |idx| match idx {
                    0 => 32,
                    1 => 16,
                    _ => 0,
                },
            )
            .unwrap();
        assert_eq!(sizes.kv_bytes, vec![16]);

        // Mismatched KV pair fails.
        assert!(m
            .validate_channel_sizes(|_| 16, |idx| if idx == 0 { 32 } else { 8 })
            .is_err());

        // Zero KV pair fails.
        assert!(m
            .validate_channel_sizes(
                |idx| if idx == 2 { 0 } else { 4 },
                |idx| if idx == 0 { 32 } else { 0 }
            )
            .is_err());

        // i32 overflow rejected.
        let mut buf = [0u8; 4];
        assert!(ScalarDtype::I32.encode_u32(u32::MAX, &mut buf).is_err());
        assert_eq!(ScalarDtype::F16.encode_u32(5, &mut buf).unwrap(), 2);
        assert_eq!(f16::from_le_bytes([buf[0], buf[1]]).to_f32(), 5.0);
    }
}
