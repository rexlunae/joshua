//! GGUF header/metadata extraction and inline chat-message media helpers
//! for [`super::Engine`].

use std::io::Cursor;

use candle_core::quantized::gguf_file;
use tokenizers::Tokenizer;

use crate::error::{JoshuaError, Result};
use crate::model::Architecture;
use crate::template::ChatTemplate;
use crate::types::ChatMessage;

// ─── Media helpers ────────────────────────────────────────────────────────────

/// Whether any message carries an attached image.
pub(super) fn has_media(messages: &[ChatMessage]) -> bool {
    messages
        .iter()
        .any(|message| message.images.as_ref().is_some_and(|images| !images.is_empty()))
}

/// Insert one media marker per attached image into the owning message's
/// content (marker order == image order), following llama.cpp's `mtmd` prompt
/// convention, without decoding the image bytes.
pub(super) fn mark_message_media(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    let mut marked = messages.to_vec();
    for msg in &mut marked {
        let Some(attached) = msg.images.take() else {
            continue;
        };
        let mut markers = String::new();
        for _ in &attached {
            markers.push_str(crate::npu::MEDIA_MARKER);
            markers.push('\n');
        }
        msg.content = format!("{markers}{}", msg.content);
    }
    marked
}

/// Resolve message-attached images to raw bytes and inject one media marker
/// per image into the owning message's content (marker order == byte order),
/// following llama.cpp's `mtmd` prompt convention.
pub(super) fn resolve_message_media(messages: &[ChatMessage]) -> Result<(Vec<ChatMessage>, Vec<Vec<u8>>)> {
    let marked = mark_message_media(messages);
    let mut images = Vec::new();
    for msg in messages {
        let Some(attached) = &msg.images else {
            continue;
        };
        for source in attached {
            images.push(load_image_bytes(source)?);
        }
    }
    Ok((marked, images))
}


/// Maximum size of a decoded inline image, as a defence-in-depth cap on
/// top of the HTTP body limit.  16 MiB comfortably covers any real photo.
const MAX_IMAGE_BYTES: usize = 16 * 1024 * 1024;

/// Decode image bytes from a base64 `data:` URL.
///
/// Only `data:` URLs are accepted.  Filesystem paths are deliberately **not**
/// read: the image field of a chat message is attacker-controlled over the
/// HTTP API, so honouring a path there would let an unauthenticated client
/// make the server open arbitrary local files (information disclosure, plus
/// denial of service via `/dev/zero`, FIFOs, or huge files).  Remote URLs are
/// not fetched either (SSRF); callers must inline the image as a data URL,
/// which is exactly what OpenAI-compatible vision clients already send.
fn load_image_bytes(source: &str) -> Result<Vec<u8>> {
    let Some(rest) = source.strip_prefix("data:") else {
        return Err(JoshuaError::InvalidRequest(
            "image sources must be inline base64 `data:` URLs; \
             filesystem paths and remote URLs are not accepted"
                .to_string(),
        ));
    };
    let b64 = rest.split_once("base64,").map(|(_, b)| b).ok_or_else(|| {
        JoshuaError::InvalidRequest("only base64 data: URLs are supported".to_string())
    })?;
    use base64::Engine as _;
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(b64.trim())
        .map_err(|e| JoshuaError::InvalidRequest(format!("invalid base64 image data: {e}")))?;
    if bytes.len() > MAX_IMAGE_BYTES {
        return Err(JoshuaError::InvalidRequest(format!(
            "image is {} bytes, exceeding the {MAX_IMAGE_BYTES}-byte limit",
            bytes.len()
        )));
    }
    Ok(bytes)
}

/// Read a token ID from GGUF metadata and decode it to its string form.
pub(super) fn token_str_from_metadata(
    gguf: &gguf_file::Content,
    key: &str,
    tokenizer: &Tokenizer,
) -> Option<String> {
    let id = match gguf.metadata.get(key)? {
        gguf_file::Value::U32(id) => *id,
        gguf_file::Value::I32(id) => *id as u32,
        gguf_file::Value::U64(id) => *id as u32,
        _ => return None,
    };
    tokenizer.id_to_token(id)
}

/// Parse the GGUF header tolerantly (raw dtype ids) and project it onto
/// candle's `Content`, dropping tensors whose dtype candle cannot name.
/// Those tensors are decoded by Joshua's own loaders via the raw header.
pub(crate) fn read_gguf_header(mmap: &[u8]) -> Result<gguf_file::Content> {
    let header = crate::gguf_ext::read_header(&mut Cursor::new(mmap))?;
    // Joshua's own loaders read tensors by their raw GGUF dtype id (the
    // i-quants, MXFP4, Q1_0, I32, …).  Candle's stock loaders only ever see
    // the projected `Content`, which serves the `raw_block` formats through
    // its external-tensor hook but nothing else, so any other
    // unsupported-dtype tensor would surface much later as a misleading
    // "cannot find tensor" for a required weight — or, worse, be silently
    // treated as absent by a loader probing an optional tensor, changing the
    // model without an error.  Refuse the load with the precise cause
    // instead.  (An undetectable architecture is left alone: the load
    // already fails with an accurate architecture error downstream.)
    if let Ok(arch) = Architecture::detect(&header.metadata) {
        if !arch.is_native() {
            let mut unsupported = header.unsupported_tensors();
            unsupported.retain(|(_, d)| !crate::raw_block::is_raw_block(*d));
            if !unsupported.is_empty() {
                let names = unsupported
                    .iter()
                    .map(|(n, d)| format!("`{n}` (GGUF dtype id {d})"))
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(crate::JoshuaError::ModelLoad(format!(
                    "GGUF header: model architecture '{}' contains {} tensor(s) in a GGUF \
                     dtype the engine cannot decode: {}. Only Joshua's native loaders read \
                     these dtypes; re-quantize this model to a supported format (F16, Q8_0, \
                     the K-quants, the i-quants, …) or use a loader that decodes them.",
                    arch.display_name(),
                    unsupported.len(),
                    names
                )));
            }
        }
    }
    header.to_candle_content()
}

/// Sanitize a model-supplied `general.name` into a safe display identifier.
///
/// The GGUF metadata is fully controlled by whoever ships the model file, and
/// `Engine::model_name` is echoed into operator logs and OpenAI-compatible API
/// responses (`model` field).  This strips control characters (newlines, ANSI
/// escapes, NUL, ...), collapses and trims whitespace, and caps the length so
/// the value cannot inject log lines, escape sequences, or unbounded strings.
/// Returns `None` when nothing usable remains — the caller falls back to the
/// file stem.
pub(super) fn sanitize_model_name(raw: &str) -> Option<String> {
    const MAX_BYTES: usize = 128;
    let mut out = String::with_capacity(raw.len().min(MAX_BYTES));
    let mut seen_non_space = false;
    let mut pending_space = false;
    for c in raw.chars() {
        if out.len() >= MAX_BYTES {
            break;
        }
        if c.is_control() {
            continue;
        }
        if c.is_whitespace() {
            pending_space = seen_non_space;
            continue;
        }
        if pending_space {
            out.push(' ');
            pending_space = false;
        }
        out.push(c);
        seen_non_space = true;
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

/// The model-level tool-call format (see [`Engine::tool_call_format`]).
/// Request handling refines it against the template that rendered the actual
/// messages and request variables.
pub(super) fn tool_call_format(
    parser: Option<crate::tools::ToolCallFormat>,
    template: Option<&ChatTemplate>,
    arch: Option<crate::model::Architecture>,
) -> crate::tools::ToolCallFormat {
    use crate::tools::ToolCallFormat;
    let taught = match template {
        // The operator's choice needs no look at the template.
        _ if parser.is_some() => None,
        Some(template) => template.tool_call_format(),
        None => Some(ToolCallFormat::Generic),
    };
    ToolCallFormat::select(parser, taught, arch)
}

/// Extract the model's chat template from GGUF metadata, if present.
///
/// llama.cpp's converters store the HuggingFace chat template verbatim under
/// `tokenizer.chat_template`.  BOS/EOS strings are resolved from their token
/// IDs so the template can interpolate them.
pub(super) fn extract_chat_template(gguf: &gguf_file::Content, tokenizer: &Tokenizer) -> Option<ChatTemplate> {
    let source = gguf
        .metadata
        .get("tokenizer.chat_template")?
        .to_string()
        .ok()?
        .clone();
    if source.trim().is_empty() {
        return None;
    }
    let bos =
        token_str_from_metadata(gguf, "tokenizer.ggml.bos_token_id", tokenizer).unwrap_or_default();
    let eos =
        token_str_from_metadata(gguf, "tokenizer.ggml.eos_token_id", tokenizer).unwrap_or_default();
    Some(
        ChatTemplate::new(source, bos, eos)
            .with_special_tokens(crate::template::special_token_strings(tokenizer)),
    )
}

/// The model's reasoning markup (see [`crate::reasoning::ReasoningFormat`])
/// and, for a tag pair, the tags' token ids.
pub(super) fn detect_reasoning(
    template: Option<&str>,
    tokenizer: &Tokenizer,
) -> (
    crate::reasoning::ReasoningFormat,
    Option<(Vec<u32>, Vec<u32>)>,
) {
    use crate::reasoning::ReasoningFormat;
    let format = ReasoningFormat::detect(template, &|t| tokenizer.token_to_id(t).is_some());
    let tags = match &format {
        ReasoningFormat::Tags { start, end } => {
            let encode = |s: &str| {
                tokenizer
                    .encode(s, false)
                    .ok()
                    .map(|e| e.get_ids().to_vec())
                    .filter(|ids| !ids.is_empty())
            };
            encode(start).zip(encode(end))
        }
        _ => None,
    };
    (format, tags)
}

/// Derive EOS token IDs from GGUF metadata and well-known special token strings.
pub(super) fn extract_eos_ids(gguf: &gguf_file::Content, tokenizer: &Tokenizer) -> Vec<u32> {
    let mut ids: Vec<u32> = Vec::new();

    // Primary: explicit EOS from GGUF metadata.
    let eos_key = "tokenizer.ggml.eos_token_id";
    match gguf.metadata.get(eos_key) {
        Some(gguf_file::Value::U32(id)) => ids.push(*id),
        Some(gguf_file::Value::I32(id)) => ids.push(*id as u32),
        Some(gguf_file::Value::U64(id)) => ids.push(*id as u32),
        _ => {}
    }

    // Fallback: common EOS token strings for popular model families.
    for token_str in &[
        "</s>",
        "<|endoftext|>",
        "<|im_end|>",
        "<end_of_turn>",
        "<eos>",
        "<|eot_id|>",
        "<|end|>",
    ] {
        if let Some(id) = tokenizer.token_to_id(token_str) {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
    }

    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_model_name_keeps_plain_names() {
        assert_eq!(
            sanitize_model_name("DeepSeek-V4-Flash"),
            Some("DeepSeek-V4-Flash".into())
        );
        assert_eq!(
            sanitize_model_name("  Llama 3.1  8B  "),
            Some("Llama 3.1 8B".into())
        );
    }

    #[test]
    fn sanitize_model_name_strips_control_chars_and_newlines() {
        // Newline + ANSI ESC injection must not survive into logs/API; the
        // ESC byte is stripped (the trailing `[31m` is inert text without it).
        assert_eq!(
            sanitize_model_name("evil\n[2Jname"),
            Some("evil[2Jname".into())
        );
        assert_eq!(sanitize_model_name("a\u{1b}[31mb"), Some("a[31mb".into()));
        assert_eq!(sanitize_model_name("\u{0}"), None);
        assert_eq!(sanitize_model_name("   "), None);
    }

    #[test]
    fn sanitize_model_name_caps_length() {
        let long = "x".repeat(1000);
        assert_eq!(sanitize_model_name(&long), Some("x".repeat(128)));
    }

    #[test]
    fn image_sources_must_be_data_urls() {
        // A valid base64 data URL decodes.
        let ok = load_image_bytes("data:image/png;base64,AQID").expect("data url");
        assert_eq!(ok, vec![1, 2, 3]);

        // Filesystem paths are refused without any read attempt — a real
        // local file (this source tree) must not be opened.
        let err = load_image_bytes("/etc/passwd").unwrap_err();
        assert!(matches!(err, JoshuaError::InvalidRequest(_)));
        assert!(err.to_string().contains("data:"), "got: {err}");
        assert!(load_image_bytes("src/engine.rs").is_err());

        // Remote URLs are not fetched (no SSRF).
        assert!(load_image_bytes("http://169.254.169.254/").is_err());
        assert!(load_image_bytes("https://example.com/x.png").is_err());
    }
}
