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

/// Error `(code/type, message)` emitted on a streaming endpoint when a
/// blocking generation fails after SSE headers were sent.
///
/// Model-load failures carry actionable GGUF/device diagnostics (never user
/// prompts or credentials) and get their own machine code `model_load_failed`
/// so clients can distinguish them from generic runtime failures.
pub(crate) fn stream_error_parts(err: &JoshuaError) -> (&'static str, String) {
    match err {
        JoshuaError::ModelLoad(detail) => ("model_load_failed", format!("model load failed: {detail}")),
        JoshuaError::Overloaded(detail) => ("overloaded", detail.clone()),
        _ => ("server_error", "generation failed".to_string()),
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
    fn stream_error_parts_distinguishes_model_load_failures() {
        let load_err = JoshuaError::ModelLoad("missing output_hc_down.weight".into());
        let (code, msg) = stream_error_parts(&load_err);
        assert_eq!(code, "model_load_failed");
        assert!(msg.contains("missing output_hc_down.weight"), "{msg}");

        let overloaded = JoshuaError::Overloaded("busy".into());
        assert_eq!(
            stream_error_parts(&overloaded),
            ("overloaded", "busy".to_string())
        );

        let generic = JoshuaError::Inference("internal".into());
        assert_eq!(
            stream_error_parts(&generic),
            ("server_error", "generation failed".to_string())
        );
    }
}
