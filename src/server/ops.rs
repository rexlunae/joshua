//! Operational counters, CORS/API-key middleware, and admin/diagnostics
//! HTTP handlers (`/health`, `/ping`, `/version`, `/status`, `/metrics*`,
//! `/props`, `/slots`, `/tokenize`, `/detokenize`, `/load`, `/v1/worker/info`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use axum::{
    extract::{Request, State},
    http::{header, HeaderValue, StatusCode},
    middleware::Next,
    response::{IntoResponse, Response},
    Json,
};
use serde_json::json;
use tower_http::cors::{AllowOrigin, Any, CorsLayer};

use crate::coordinator::{JobModel, ModelSlots, WorkerCapabilities, WorkerInfo, WORKER_PROTOCOL_VERSION};
use crate::model_info::device_label;
use crate::sampling::SamplingProfile;
use crate::types::{ChatCompletionRequest, ErrorResponse, GenerationOptions, UsageInfo};

use super::models::{select_model, LoadedModel};
use super::request::{json_model_name, sampling_defaults};
use super::{ApiError, AppState};

/// Process-lifetime counters exposed by `/status` and `/metrics`.
///
/// The counters are advisory: they are updated with relaxed atomics on the
/// request path, where a lost update under extreme concurrency is less
/// important than keeping the hot path free of locks.
pub struct ServerMetrics {
    started: Instant,
    http_requests: AtomicU64,
    http_errors: AtomicU64,
    prompt_tokens: AtomicU64,
    completion_tokens: AtomicU64,
    embed_tokens: AtomicU64,
    streamed_requests: AtomicU64,
}

impl Default for ServerMetrics {
    fn default() -> Self {
        Self {
            started: Instant::now(),
            http_requests: AtomicU64::new(0),
            http_errors: AtomicU64::new(0),
            prompt_tokens: AtomicU64::new(0),
            completion_tokens: AtomicU64::new(0),
            embed_tokens: AtomicU64::new(0),
            streamed_requests: AtomicU64::new(0),
        }
    }
}

impl ServerMetrics {
    /// Count a streaming response (shared by the OpenAI and Ollama routes).
    pub(crate) fn record_stream(&self) {
        self.streamed_requests.fetch_add(1, Ordering::Relaxed);
    }

    fn record_http(&self, status: StatusCode) {
        self.http_requests.fetch_add(1, Ordering::Relaxed);
        if status.is_client_error() || status.is_server_error() {
            self.http_errors.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn record_generation(&self, usage: &UsageInfo) {
        self.prompt_tokens
            .fetch_add(usage.prompt_tokens as u64, Ordering::Relaxed);
        self.completion_tokens
            .fetch_add(usage.completion_tokens as u64, Ordering::Relaxed);
    }

    pub(crate) fn record_embed_tokens(&self, tokens: u64) {
        self.embed_tokens.fetch_add(tokens, Ordering::Relaxed);
    }

    fn snapshot(&self) -> serde_json::Value {
        json!({
            "uptime_seconds": self.started.elapsed().as_secs(),
            "http_requests_total": self.http_requests.load(Ordering::Relaxed),
            "http_errors_total": self.http_errors.load(Ordering::Relaxed),
            "prompt_tokens_total": self.prompt_tokens.load(Ordering::Relaxed),
            "completion_tokens_total": self.completion_tokens.load(Ordering::Relaxed),
            "embedding_tokens_total": self.embed_tokens.load(Ordering::Relaxed),
            "streaming_requests_total": self.streamed_requests.load(Ordering::Relaxed),
        })
    }

    pub(crate) fn prometheus(&self, in_flight: usize, max_concurrency: usize, models: usize) -> String {
        let mut out = String::new();
        let uptime = self.started.elapsed().as_secs();
        out.push_str("# HELP joshua_uptime_seconds Seconds since the server started.\n");
        out.push_str("# TYPE joshua_uptime_seconds gauge\n");
        out.push_str(&format!("joshua_uptime_seconds {uptime}\n"));
        out.push_str("# HELP joshua_http_requests_total HTTP requests received.\n");
        out.push_str("# TYPE joshua_http_requests_total counter\n");
        out.push_str(&format!(
            "joshua_http_requests_total {}\n",
            self.http_requests.load(Ordering::Relaxed)
        ));
        out.push_str("# HELP joshua_http_errors_total HTTP requests answered 4xx/5xx.\n");
        out.push_str("# TYPE joshua_http_errors_total counter\n");
        out.push_str(&format!(
            "joshua_http_errors_total {}\n",
            self.http_errors.load(Ordering::Relaxed)
        ));
        out.push_str("# HELP joshua_prompt_tokens_total Prompt tokens processed.\n");
        out.push_str("# TYPE joshua_prompt_tokens_total counter\n");
        out.push_str(&format!(
            "joshua_prompt_tokens_total {}\n",
            self.prompt_tokens.load(Ordering::Relaxed)
        ));
        out.push_str("# HELP joshua_completion_tokens_total Tokens generated.\n");
        out.push_str("# TYPE joshua_completion_tokens_total counter\n");
        out.push_str(&format!(
            "joshua_completion_tokens_total {}\n",
            self.completion_tokens.load(Ordering::Relaxed)
        ));
        out.push_str("# HELP joshua_embedding_tokens_total Tokens embedded.\n");
        out.push_str("# TYPE joshua_embedding_tokens_total counter\n");
        out.push_str(&format!(
            "joshua_embedding_tokens_total {}\n",
            self.embed_tokens.load(Ordering::Relaxed)
        ));
        out.push_str("# HELP joshua_streaming_requests_total Requests served over SSE.\n");
        out.push_str("# TYPE joshua_streaming_requests_total counter\n");
        out.push_str(&format!(
            "joshua_streaming_requests_total {}\n",
            self.streamed_requests.load(Ordering::Relaxed)
        ));
        out.push_str("# HELP joshua_in_flight_requests Requests holding a generation permit.\n");
        out.push_str("# TYPE joshua_in_flight_requests gauge\n");
        out.push_str(&format!("joshua_in_flight_requests {in_flight}\n"));
        out.push_str("# HELP joshua_max_concurrency Configured admission cap.\n");
        out.push_str("# TYPE joshua_max_concurrency gauge\n");
        out.push_str(&format!("joshua_max_concurrency {max_concurrency}\n"));
        out.push_str("# HELP joshua_models_loaded Models currently loaded.\n");
        out.push_str("# TYPE joshua_models_loaded gauge\n");
        out.push_str(&format!("joshua_models_loaded {models}\n"));
        out
    }
}


pub(crate) fn cors_layer(origins: &[String]) -> CorsLayer {
    if origins.is_empty() {
        // Historical behaviour: a localhost development server is callable
        // from any browser origin.  Deployments should set --cors-origin.
        return CorsLayer::permissive();
    }
    let origins: Vec<HeaderValue> = origins
        .iter()
        .filter_map(|origin| origin.trim().parse().ok())
        .collect();
    CorsLayer::new()
        .allow_origin(AllowOrigin::list(origins))
        .allow_methods(Any)
        .allow_headers(Any)
}

/// Count every response, including ones rejected by auth.
pub(crate) async fn count_requests(
    State(state): State<AppState>,
    req: Request,
    next: Next,
) -> Response {
    let response = next.run(req).await;
    state.metrics.record_http(response.status());
    response
}

/// Reject `/v1` requests that lack the configured bearer API key.
///
/// Without a configured key, accept public requests but discard internal cache
/// scopes. Comparison is constant-time so the key can't be recovered byte-by-byte
/// through response timing.
pub(crate) async fn require_api_key(State(state): State<AppState>, mut req: Request, next: Next) -> Response {
    if let Some(configured) = &state.api_key {
        if let Err(rejection) = check_api_key(configured, req.headers()) {
            let body = ErrorResponse::new(rejection.message(), rejection.kind());
            return (rejection.status(), Json(body)).into_response();
        }
    } else {
        req.headers_mut().remove(crate::affinity::CACHE_SCOPE_HEADER);
    }
    next.run(req).await
}

/// The API key a request presents: `Authorization: Bearer <key>` (the
/// scheme matched case-insensitively, as HTTP auth schemes are) or
/// Anthropic's `x-api-key: <key>`.
pub(crate) fn presented_api_key(headers: &axum::http::HeaderMap) -> Option<&str> {
    let bearer = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| {
            let (scheme, key) = v.split_once(' ')?;
            scheme.eq_ignore_ascii_case("bearer").then_some(key.trim_start())
        });
    bearer.or_else(|| headers.get("x-api-key").and_then(|v| v.to_str().ok()))
}

/// Why [`check_api_key`] refused a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ApiKeyRejection {
    /// The key is missing or matches none of the configured keys.
    Invalid,
    /// The configured value holds no non-empty key.
    Misconfigured,
}

impl ApiKeyRejection {
    pub(crate) fn status(self) -> StatusCode {
        match self {
            Self::Invalid => StatusCode::UNAUTHORIZED,
            Self::Misconfigured => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    pub(crate) fn kind(self) -> &'static str {
        match self {
            Self::Invalid => "invalid_request_error",
            Self::Misconfigured => "server_error",
        }
    }

    pub(crate) fn message(self) -> &'static str {
        match self {
            Self::Invalid => {
                "invalid or missing API key — pass the key as \
                 'Authorization: Bearer <key>' or 'x-api-key: <key>'"
            }
            Self::Misconfigured => "server misconfigured: --api-key contains no non-empty keys",
        }
    }
}

/// Check a request's key against a configured `--api-key` value, shared by
/// `joshua serve` and `joshua route` so both accept the same headers and
/// the same configuration.
///
/// A comma-separated configuration supports key rotation: any listed key is
/// accepted.  Empty entries are ignored so a trailing comma or a stray space
/// does not accidentally accept an empty key.  A value that contains no
/// non-empty key is a configuration error: every request is refused rather
/// than authentication silently disabled.
pub(crate) fn check_api_key(
    configured: &str,
    headers: &axum::http::HeaderMap,
) -> Result<(), ApiKeyRejection> {
    let mut keys = configured
        .split(',')
        .map(str::trim)
        .filter(|candidate| !candidate.is_empty())
        .peekable();
    if keys.peek().is_none() {
        return Err(ApiKeyRejection::Misconfigured);
    }
    let presented = presented_api_key(headers).ok_or(ApiKeyRejection::Invalid)?;
    // Compare against every key (no short-circuit), so timing does not
    // reveal which configured key, if any, matched.
    let matched = keys.fold(false, |hit, candidate| {
        api_keys_match(presented.as_bytes(), candidate.as_bytes()) | hit
    });
    matched.then_some(()).ok_or(ApiKeyRejection::Invalid)
}

/// Key equality that leaks nothing about the configured key through timing.
///
/// Both keys are hashed first, so the comparison always runs over two
/// fixed-size digests regardless of either key's length or contents; the
/// digests are then compared with a branch-free fold.  Timing can therefore
/// only reveal information about SHA-256 digests, which is useless without
/// inverting the hash.
pub(crate) fn api_keys_match(provided: &[u8], expected: &[u8]) -> bool {
    use sha2::{Digest, Sha256};

    let provided = Sha256::digest(provided);
    let expected = Sha256::digest(expected);
    provided
        .iter()
        .zip(expected.iter())
        .fold(0u8, |acc, (x, y)| acc | (x ^ y))
        == 0
}


/// `GET /health` — liveness plus a compact model/load summary.
pub(crate) async fn health(State(state): State<AppState>) -> Json<serde_json::Value> {
    let models = state.models.list();
    let in_flight: usize = models.iter().map(|m| m.engine.in_flight()).sum();
    let max_concurrency: usize = models.iter().map(|m| m.engine.max_concurrency()).sum();
    Json(json!({
        "status": "ok",
        "version": env!("CARGO_PKG_VERSION"),
        "uptime_seconds": state.metrics.started.elapsed().as_secs(),
        "models": models.len(),
        "in_flight": in_flight,
        "max_concurrency": max_concurrency,
    }))
}

/// `GET`/`POST /ping` — vLLM's liveness probe: 200 with no body.
pub(crate) async fn ping() -> StatusCode {
    StatusCode::OK
}

/// `GET /version` — vLLM's `{"version": ...}`.
pub(crate) async fn version() -> Json<serde_json::Value> {
    Json(json!({ "version": env!("CARGO_PKG_VERSION") }))
}

/// `GET /status` — model inventory and live load.
pub(crate) async fn server_status(State(state): State<AppState>) -> Json<serde_json::Value> {
    let models = state.models.list();
    let model_values: Vec<serde_json::Value> = models
        .iter()
        .map(|m| {
            json!({
                "id": m.id,
                "n_ctx": m.engine.n_ctx(),
                "backend": device_label(m.engine.device()),
                "in_flight": m.engine.in_flight(),
                "max_concurrency": m.engine.max_concurrency(),
                "embeddings": m.engine.supports_embeddings(),
                "remote": m.engine.remote_only(),
                "workers": m.workers.iter().map(|w| w.to_string()).collect::<Vec<_>>(),
                "stages": m.stages,
                "created": m.created,
                "has_chat_template": m.engine.has_chat_template(),
            })
        })
        .collect();
    let in_flight: usize = models.iter().map(|m| m.engine.in_flight()).sum();
    let max_concurrency: usize = models.iter().map(|m| m.engine.max_concurrency()).sum();
    Json(json!({
        "object": "joshua.status",
        "version": env!("CARGO_PKG_VERSION"),
        "models": model_values,
        "in_flight": in_flight,
        "max_concurrency": max_concurrency,
        "metrics": state.metrics.snapshot(),
    }))
}

/// `GET /metrics/json` — JSON counters, with per-model prefix-cache
/// figures.
pub(crate) async fn metrics_json(State(state): State<AppState>) -> Json<serde_json::Value> {
    let mut metrics = state.metrics.snapshot();
    metrics["prefix_cache"] = serde_json::Value::Array(
        state
            .models
            .list()
            .iter()
            .map(|model| {
                let cache = model.engine.prefix_cache_stats();
                let (warm_sessions, warm_state_bytes) = model.engine.warm_cache_stats();
                json!({
                    "model": model.id,
                    "reuses": model.engine.kv_reuse_count(),
                    "rewinds": model.engine.kv_edit_reuse_count(),
                    "tokens_reused": model.engine.kv_tokens_reused(),
                    "snapshot_entries": cache.entries,
                    "snapshot_bytes": cache.bytes,
                    "snapshot_budget": cache.budget,
                    "snapshot_evictions": cache.evicted,
                    "snapshot_expirations": cache.expired,
                    "warm_sessions": warm_sessions,
                    "warm_state_bytes": warm_state_bytes,
                })
            })
            .collect(),
    );
    Json(metrics)
}

/// `GET /metrics` (also `/metrics/prometheus`) — Prometheus text
/// exposition format, as vLLM and llama-server serve it.
pub(crate) async fn metrics_prometheus(State(state): State<AppState>) -> Response {
    let models = state.models.list();
    let in_flight: usize = models.iter().map(|m| m.engine.in_flight()).sum();
    let max_concurrency: usize = models.iter().map(|m| m.engine.max_concurrency()).sum();
    (
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4")],
        state
            .metrics
            .prometheus(in_flight, max_concurrency, models.len()),
    )
        .into_response()
}

/// `GET /props` — llama.cpp-compatible server properties.  The first
/// model's: its path, the chat template it was loaded with, and the
/// settings a llama.cpp-native request runs with when it sets nothing,
/// under llama-server's names (in `default_generation_settings.params`, and
/// the common ones at its top level as older llama-server builds report
/// them).
pub(crate) async fn props(State(state): State<AppState>) -> Result<Json<serde_json::Value>, ApiError> {
    let models = state.models.list();
    let Some(first) = models.first() else {
        return Err(ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "no model is loaded",
            "model_not_loaded",
        ));
    };
    let defaults = GenerationOptions::with_defaults(&sampling_defaults(
        &first.engine,
        SamplingProfile::LlamaCpp,
    ));
    let params = crate::llama_server::generation_settings(&defaults);
    let total_slots: usize = models.iter().map(|m| m.engine.max_concurrency()).sum();
    let mut settings = json!({
        "id": 0,
        "id_task": -1,
        "n_ctx": first.engine.n_ctx(),
        "speculative": false,
        "is_processing": first.engine.in_flight() > 0,
        "params": params,
    });
    for key in ["n_predict", "temperature", "top_p", "top_k", "min_p", "repeat_penalty"] {
        settings[key] = params[key].clone();
    }
    Ok(Json(json!({
        "model_path": first.engine.model_path(),
        "model_name": first.id,
        "n_ctx": first.engine.n_ctx(),
        "chat_template": first.engine.chat_template_source(),
        "total_slots": total_slots,
        "default_generation_settings": settings,
        "build_info": format!("joshua {}", env!("CARGO_PKG_VERSION")),
    })))
}

/// `GET /slots` — one lightweight slot record per loaded model.
pub(crate) async fn slots(State(state): State<AppState>) -> Json<serde_json::Value> {
    let slots: Vec<serde_json::Value> = state
        .models
        .list()
        .into_iter()
        .enumerate()
        .map(|(id, model)| {
            json!({
                "id": id,
                "model": model.id,
                "n_ctx": model.engine.n_ctx(),
                "in_flight": model.engine.in_flight(),
                "max_concurrency": model.engine.max_concurrency(),
                "state": if model.engine.in_flight() == 0 { "idle" } else { "busy" },
            })
        })
        .collect();
    Json(serde_json::Value::Array(slots))
}

/// `POST /tokenize` (also `/v1/tokenize` and `/api/tokens`) — count a
/// prompt with the loaded tokenizer.  Body: `{"model": "...", "prompt":
/// "..."}` or llama.cpp's `{"content": "..."}`; `add_special_tokens`
/// (llama.cpp's `add_special`) defaults to true.  vLLM's chat form,
/// `{"messages": [...]}` with `tools` and `add_generation_prompt`, counts
/// the prompt the chat template renders.  llama.cpp's `with_pieces: true`
/// gives each token as `{"id", "piece"}`, the piece as text, or as its bytes
/// when it is not whole UTF-8; vLLM's `return_token_strs: true` adds
/// `token_strs`, each token's vocabulary entry.  `max_model_len` is the
/// context window, as vLLM reports it.
pub(crate) async fn tokenize(
    State(state): State<AppState>,
    Json(mut body): Json<serde_json::Value>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let (_, engine) = select_model(&state, json_model_name(&body)).await?;
    let flag = |name: &str| body.get(name).and_then(|v| v.as_bool());
    let with_pieces = flag("with_pieces").unwrap_or(false);
    let token_strs = flag("return_token_strs").unwrap_or(false);
    let ids = if body.get("messages").is_some() {
        if let Some(fields) = body.as_object_mut() {
            fields.entry("model").or_insert_with(|| json!(""));
        }
        let req: ChatCompletionRequest = serde_json::from_value(body)
            .map_err(|e| ApiError::bad_request(e.to_string()))?;
        let options = req
            .to_generation_options_with(&engine.sampling_defaults(SamplingProfile::OpenAi))
            .map_err(ApiError::bad_request)?;
        let tools = req.offered_tools();
        let engine = Arc::clone(&engine);
        tokio::task::spawn_blocking(move || {
            engine.tokenize_chat(&req.messages, tools.as_deref(), &options)
        })
        .await
    } else {
        let prompt = body
            .get("prompt")
            .or_else(|| body.get("content"))
            .and_then(|v| v.as_str())
            .ok_or_else(|| ApiError::bad_request("missing 'prompt', 'content' or 'messages'"))?
            .to_string();
        let add_special = body
            .get("add_special_tokens")
            .or_else(|| body.get("add_special"))
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let engine = Arc::clone(&engine);
        tokio::task::spawn_blocking(move || engine.tokenize(&prompt, add_special)).await
    }
    .map_err(|e| ApiError::internal(e.to_string()))?
    .map_err(ApiError::from)?;
    let count = ids.len();
    let (tokens, strs) = tokio::task::spawn_blocking({
        let engine = Arc::clone(&engine);
        move || -> crate::Result<_> {
            let strs = token_strs.then(|| engine.token_strings(&ids));
            let tokens = if with_pieces {
                json!(crate::llama_server::pieces(&engine, &ids)?)
            } else {
                json!(ids)
            };
            Ok((tokens, strs))
        }
    })
    .await
    .map_err(|e| ApiError::internal(e.to_string()))?
    .map_err(ApiError::from)?;
    let mut out = json!({
        "tokens": tokens,
        "count": count,
        "max_model_len": engine.n_ctx(),
    });
    if let Some(strs) = strs {
        out["token_strs"] = json!(strs);
    }
    Ok(Json(out))
}

/// `POST /detokenize` (and `/v1/detokenize`) — turn token ids back into text.
///
/// vLLM and llama.cpp both expose this next to tokenize, and OpenAI-compatible
/// tooling uses it to reconstruct a prompt from ids.  Body:
/// `{"model": "...", "tokens": [1, 2, 3], "skip_special_tokens": true}`.
/// `skip_special_tokens` defaults to **true**, matching vLLM (which drops
/// BOS/EOS unless asked otherwise); llama.cpp's `/detokenize` only takes
/// `tokens`, and this body is a superset of that.  The text is returned as
/// both `prompt` (vLLM) and `content` (llama.cpp), so either client finds it.
pub(crate) async fn detokenize(
    State(state): State<AppState>,
    Json(body): Json<serde_json::Value>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let (_, engine) = select_model(&state, json_model_name(&body)).await?;
    let tokens = body
        .get("tokens")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ApiError::bad_request("missing 'tokens' array"))?;
    let mut ids = Vec::with_capacity(tokens.len());
    for (i, t) in tokens.iter().enumerate() {
        let id = t
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| {
                ApiError::bad_request(&format!("token at index {i} is not a non-negative integer"))
            })?;
        ids.push(id);
    }
    let skip_special = body
        .get("skip_special_tokens")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let text = engine
        .detokenize(&ids, skip_special)
        .map_err(ApiError::from)?;
    Ok(Json(json!({ "prompt": text, "content": text })))
}

/// `GET /load` — vLLM's server-load metrics.
///
/// vLLM reports the queue depth and the running/waiting request counts so a
/// client or a load balancer can pick a replica.  joshua admits per engine and
/// has no prefill queue of its own, so `waiting` is the requests this server
/// has accepted but not yet admitted (the admission cap's backlog) and
/// `running` is the in-flight count.
pub(crate) async fn server_load(State(state): State<AppState>) -> Json<serde_json::Value> {
    let models = state.models.list();
    let running: usize = models.iter().map(|m| m.engine.in_flight()).sum();
    let capacity: usize = models.iter().map(|m| m.engine.max_concurrency()).sum();
    // Anything already counted as in-flight is running; the remainder of the
    // configured concurrency is free.  joshua rejects over-capacity requests
    // rather than queueing them unboundedly, so the backlog is the difference
    // between what has been accepted and what is admitted, which the engine
    // tracks as `in_flight` against `max_concurrency`.
    let waiting = 0usize;
    Json(json!({
        // vLLM's own field: the requests the server is working on.
        "server_load": running + waiting,
        "running": running,
        "waiting": waiting,
        "capacity": capacity,
        "free": capacity.saturating_sub(running),
        "models": models.len(),
    }))
}

/// `GET /v1/worker/info` — what a `joshua route` coordinator needs to admit
/// requests here: protocol version, model identity, context limit, backend,
/// and the admission cap with the current in-flight count.
///
/// With several models loaded, `model`, `n_ctx` and `backend` describe the
/// first, `models` gives each one's own admission figures (each engine
/// admits its own requests), and the worker-wide figures are their sums.
pub(crate) async fn worker_info(State(state): State<AppState>) -> Result<Json<WorkerInfo>, ApiError> {
    let models = state.models.list();
    let first = models.first();
    if first.is_none() && state.whisper.is_none() {
        return Err(ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "no model is loaded; load one with POST /v1/models/load",
            "model_not_loaded",
        ));
    }
    let engines = || models.iter().map(|m| &m.engine);
    let created = state
        .manager
        .as_ref()
        .map(|manager| crate::ollama_pull::adapter_models(&manager.model_dir))
        .unwrap_or_default();
    Ok(Json(WorkerInfo {
        transcription_job: state.whisper.as_ref().map(|whisper| JobModel {
            model: whisper.model_name().to_string(), owner: whisper.job_owner.clone(),
            backend: device_label(whisper.device()).to_string(), input_format: "wav".to_string(),
            revision: None, max_inputs: 1, max_input_bytes: crate::job_admission::AUDIO_BYTES,
            max_output_bytes: 2 << 20,
        }),
        transcription_in_flight: state.whisper.as_ref().map_or(0, |whisper| {
            1usize.saturating_sub(whisper.admission.available_permits())
        }),
        embedding_jobs: models.iter().filter(|model| model.engine.supports_embeddings())
            .map(|model| model.embedding_job.clone()).collect(),
        cards: models
            .iter()
            .map(LoadedModel::info)
            .chain(state.whisper_info())
            .map(|model| json!(model.card()))
            .collect(),
        protocol_version: WORKER_PROTOCOL_VERSION,
        cache_epochs: models
            .iter()
            .map(|model| (model.id.clone(), model.engine.cache_epoch().to_owned()))
            .collect(),
        cache_residency: models
            .iter()
            .map(|model| {
                (
                    model.id.clone(),
                    model.engine.cache_residency(128 / models.len().max(1)),
                )
            })
            .collect(),
        model: first.map(|model| model.id.clone()).unwrap_or_else(|| state.whisper.as_ref().unwrap().model_name().to_string()),
        // Each LoRA adapter is a model of its own name (vLLM's
        // adapter-named models), admitted on its base engine's slots.
        models: models
                .iter()
                .flat_map(|m| {
                    let slots = |id: String, embeddings, alias_of| ModelSlots {
                        id,
                        alias_of,
                        n_ctx: Some(m.engine.n_ctx()),
                        max_concurrency: m.engine.max_concurrency(),
                        in_flight: m.engine.in_flight(),
                        embeddings,
                    };
                    // Loaded adapters, and the adapter models Ollama's
                    // create made on this model, which load on first use.
                    let loaded: Vec<String> = m.engine.lora_adapters().into_iter().map(|a| a.name).collect();
                    let created = created
                        .iter()
                        .filter(|c| c.base == m.id && !loaded.contains(&c.name))
                        .map(|c| c.name.clone())
                        .collect::<Vec<_>>();
                    std::iter::once(slots(m.id.clone(), m.engine.supports_embeddings(), None)).chain(
                        loaded
                            .into_iter()
                            .chain(created)
                            .map(move |name| slots(name, false, Some(m.id.clone()))),
                    )
                })
                .collect(),
        n_ctx: first.map_or(0, |model| model.engine.n_ctx()),
        backend: first.map(|model| device_label(model.engine.device()))
            .unwrap_or_else(|| device_label(state.whisper.as_ref().unwrap().device())).to_string(),
        max_concurrency: engines().map(|e| e.max_concurrency()).sum::<usize>().max(1),
        in_flight: engines().map(|e| e.in_flight()).sum(),
        capabilities: WorkerCapabilities {
            chat: first.is_some(),
            completions: first.is_some(),
            embeddings: engines().any(|e| e.supports_embeddings()),
            transcriptions: state.whisper.is_some(),
            streaming: first.is_some(),
            tools: first.is_some_and(|model| !model.engine.is_sllm()),
        },
    }))
}

