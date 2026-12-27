//! API error type and wire-format error-envelope builders shared across the
//! HTTP API surfaces (OpenAI, Anthropic, Ollama, llama-server, Responses).

use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde_json::{json, Value};

use crate::error::JoshuaError;
use crate::types::ErrorResponse;

/// Internal helper that maps [`JoshuaError`] to HTTP responses.
pub struct ApiError {
    status: StatusCode,
    body: ErrorResponse,
}

impl ApiError {
    pub(crate) fn new(status: StatusCode, msg: impl Into<String>, error_type: &str) -> Self {
        Self {
            status,
            body: ErrorResponse::new(msg, error_type),
        }
    }

    pub(crate) fn bad_request(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            body: ErrorResponse::invalid_request(msg),
        }
    }

    /// `404` for a model this server cannot serve, saying why (see
    /// [`ErrorResponse::model_not_found`]).
    pub(crate) fn model_not_found(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            body: ErrorResponse::model_not_found(msg),
        }
    }

    /// `404` for an id that names no model (see
    /// [`ErrorResponse::unknown_model`]).
    pub(crate) fn unknown_model(id: &str) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            body: ErrorResponse::unknown_model(id),
        }
    }

    /// Internal failure: the detail is logged server-side, and the client
    /// receives only a generic message (no internal strings / panic text).
    pub(crate) fn internal(msg: impl Into<String>) -> Self {
        tracing::error!("internal error serving request: {}", msg.into());
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            body: ErrorResponse::server_error("internal error"),
        }
    }

    pub(crate) fn status(&self) -> StatusCode {
        self.status
    }

    pub(crate) fn message(&self) -> &str {
        &self.body.error.message
    }
}

impl From<JoshuaError> for ApiError {
    fn from(err: JoshuaError) -> Self {
        match &err {
            // Client errors carry a caller-actionable message and are safe
            // to echo verbatim.
            JoshuaError::InvalidRequest(_) => Self {
                status: StatusCode::BAD_REQUEST,
                body: ErrorResponse::invalid_request(err.to_string()),
            },
            JoshuaError::PromptTooLong(_, _) => Self {
                status: StatusCode::BAD_REQUEST,
                body: ErrorResponse::context_length_exceeded(err.to_string()),
            },
            JoshuaError::Overloaded(_) => Self {
                status: StatusCode::SERVICE_UNAVAILABLE,
                body: ErrorResponse::new(err.to_string(), "overloaded"),
            },
            // Everything else may embed internal detail (tokenizer/candle
            // messages, io errors). Log it server-side; return a generic body.
            _ => {
                tracing::error!("internal error serving request: {err}");
                Self {
                    status: StatusCode::INTERNAL_SERVER_ERROR,
                    body: ErrorResponse::server_error("internal error"),
                }
            }
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(self.body)).into_response()
    }
}

/// Sanitize a [`JoshuaError::ModelLoad`] message before emitting it on a
/// streaming response so SLLM runner details and absolute host filesystem
/// paths are never exposed over HTTP while GGUF/tensor/device diagnostics
/// stay actionable.
fn sanitize_model_load_detail(detail: &str) -> String {
    if detail.contains("SLLM") {
        return "SLLM model failed to load".to_string();
    }
    let mut out = String::with_capacity(detail.len());
    for (idx, token) in detail.split_whitespace().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        let trimmed = token.trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | '(' | ')' | ',' | ';' | ':'));
        let is_win_abs = trimmed.len() >= 3
            && trimmed.as_bytes()[0].is_ascii_alphabetic()
            && trimmed.as_bytes()[1] == b':'
            && matches!(trimmed.as_bytes()[2], b'\\' | b'/');
        if trimmed.starts_with('/') || trimmed.starts_with("~/") || is_win_abs {
            out.push_str("<path>");
        } else {
            out.push_str(token);
        }
    }
    out
}

/// Error `(code/type, message)` emitted on OpenAI Chat Completions and
/// Responses streaming endpoints when a blocking generation fails after SSE
/// headers were sent.
///
/// Model-load failures carry sanitized GGUF/device diagnostics (never user
/// prompts, SLLM runner paths, or absolute host paths) and get their own
/// machine code `model_load_failed` so clients can distinguish them from
/// generic runtime failures.
pub(crate) fn stream_error_parts(err: &JoshuaError) -> (&'static str, String) {
    match err {
        JoshuaError::ModelLoad(detail) => (
            "model_load_failed",
            format!("model load failed: {}", sanitize_model_load_detail(detail)),
        ),
        JoshuaError::Overloaded(detail) => ("overloaded", detail.clone()),
        _ => ("server_error", "generation failed".to_string()),
    }
}

/// Error `(type, message)` emitted on Anthropic Messages streaming endpoints,
/// using Anthropic's wire error types (`overloaded_error`, `api_error`, and
/// `model_load_failed` for local load diagnostics).
pub(crate) fn anthropic_stream_error_parts(err: &JoshuaError) -> (&'static str, String) {
    match err {
        JoshuaError::ModelLoad(detail) => (
            "model_load_failed",
            format!("model load failed: {}", sanitize_model_load_detail(detail)),
        ),
        JoshuaError::Overloaded(detail) => ("overloaded_error", detail.clone()),
        _ => ("api_error", "generation failed".to_string()),
    }
}

/// OpenAI in-stream error payload: `{"error":{"message":...,"type":...}}`.
pub(crate) fn openai_error_value(message: &str, error_type: &str) -> Value {
    json!({
        "error": {
            "message": message,
            "type": error_type,
        }
    })
}

/// llama-server in-stream error payload:
/// `{"error":{"code":...,"message":...,"type":...}}`.
pub(crate) fn llama_error_value(code: u16, message: &str, error_type: &str) -> Value {
    json!({
        "error": {
            "code": code,
            "message": message,
            "type": error_type,
        }
    })
}

/// Ollama error payload: `{"error":"<message>"}`.
pub(crate) fn ollama_error_value(message: &str) -> Value {
    json!({ "error": message })
}

/// Anthropic's error `type` string for an HTTP status code.
pub(crate) fn anthropic_error_type(status: StatusCode) -> &'static str {
    match status {
        StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY => "invalid_request_error",
        StatusCode::UNAUTHORIZED => "authentication_error",
        StatusCode::FORBIDDEN => "permission_error",
        StatusCode::NOT_FOUND => "not_found_error",
        StatusCode::PAYLOAD_TOO_LARGE => "request_too_large",
        StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
        StatusCode::SERVICE_UNAVAILABLE => "overloaded_error",
        _ => "api_error",
    }
}

/// Anthropic error payload:
/// `{"type":"error","error":{"type":...,"message":...}}`.
pub(crate) fn anthropic_error_value(error_type: &str, message: &str) -> Value {
    json!({
        "type": "error",
        "error": {
            "type": error_type,
            "message": message,
        },
    })
}

/// Anthropic's HTTP error envelope for a request refused before its stream
/// starts: `{"type":"error","error":{"type":...,"message":...}}`.  Other
/// OpenAI-shaped HTTP errors on the Messages route are left unchanged.
pub(crate) fn anthropic_error_response(error: ApiError) -> Response {
    let status = error.status();
    let body = anthropic_error_value(anthropic_error_type(status), error.message());
    (status, Json(body)).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_error_parts_distinguishes_model_load_failures_and_redacts_paths() {
        let load_err = JoshuaError::ModelLoad(
            "model init failed: qwen4exp: missing `output_hc_down.weight`".into(),
        );
        let (code, msg) = stream_error_parts(&load_err);
        assert_eq!(code, "model_load_failed");
        assert!(msg.contains("output_hc_down.weight"), "{msg}");

        let path_err = JoshuaError::ModelLoad(
            "missing split GGUF part 2 of 2: \"/home/alice/models/m-00002.gguf\"".into(),
        );
        let (code, msg) = stream_error_parts(&path_err);
        assert_eq!(code, "model_load_failed");
        assert!(!msg.contains("/home/alice"), "{msg}");
        assert!(msg.contains("<path>"), "{msg}");

        let sllm_err = JoshuaError::ModelLoad(
            "cannot start SLLM runner /opt/private/sllm-runner: Permission denied".into(),
        );
        let (code, msg) = stream_error_parts(&sllm_err);
        assert_eq!(code, "model_load_failed");
        assert!(!msg.contains("/opt/private/sllm-runner"), "{msg}");
        assert_eq!(msg, "model load failed: SLLM model failed to load");

        let overloaded = JoshuaError::Overloaded("busy".into());
        assert_eq!(
            stream_error_parts(&overloaded),
            ("overloaded", "busy".to_string())
        );
        assert_eq!(
            anthropic_stream_error_parts(&overloaded),
            ("overloaded_error", "busy".to_string())
        );

        let generic = JoshuaError::Inference("internal".into());
        assert_eq!(
            stream_error_parts(&generic),
            ("server_error", "generation failed".to_string())
        );
        assert_eq!(
            anthropic_stream_error_parts(&generic),
            ("api_error", "generation failed".to_string())
        );
    }
}
