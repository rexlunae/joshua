//! OpenAI-compatible HTTP API server for Joshua.
//!
//! Implements the following endpoints:
//! - `GET  /health`                   — liveness check with a load summary
//! - `GET  /status`                   — model inventory and counters
//! - `GET  /metrics`                  — Prometheus text (`/metrics/json` for JSON)
//! - `GET  /props`                    — llama.cpp-compatible server properties
//! - `GET  /slots`                    — lightweight per-model slot records
//! - `GET  /load`                     — vLLM-compatible server-load metrics
//! - `POST /v1/messages/count_tokens`  — Anthropic token count without running the model
//! - `POST /tokenize`                 — tokenize with the loaded model
//!   (also `/v1/tokenize`, and `/api/tokens` for Ollama clients)
//! - `POST /detokenize`               — ids back to text (llama.cpp; also
//!   `/v1/detokenize` for vLLM)
//! - `GET  /v1/models`                — list the models, with their limits
//!   (also `/models`; `GET /v1/models/{id}` for one, see
//!   [`crate::model_info`])
//! - `POST /v1/chat/completions`      — chat completion (stream or non-stream)
//! - `POST /v1/messages`              — Anthropic Messages API
//! - `POST /v1/completions`           — legacy text completion
//! - `POST /v1/embeddings`            — dense text embeddings
//! - `POST /v1/audio/transcriptions`  — Whisper speech-to-text (when a
//!   whisper model is configured); `/v1/audio/translations` gives English
//! - `GET  /ping`, `GET /version`      — vLLM's liveness probe and version
//! - `GET  /v1/worker/info`           — worker identity and live load for a
//!   `joshua route` coordinator (see [`crate::coordinator`])
//! - `POST /v1/models/load`           — load a model from the controller's
//!   model directory, locally or onto its workers (when enabled)
//! - `POST /v1/models/unload`         — unload a model (when enabled)
//! - `/api/*`                         — the Ollama API (see [`crate::ollama`])
//!
//! With `--model-dir` the directory is the model store: every model in it is
//! listed, and a request selects one by naming its id — [`select_model`] loads
//! it on first use, so a client need not call `POST /v1/models/load`.  An
//! explicit load is still how a file the directory does not list (added after
//! startup) is served, and how a model is pinned to a chosen id.
//!
//! Chat and text completions stop decoding, and embeddings stop between
//! input texts, when the HTTP request is dropped (the client, or a
//! coordinator proxying for it, disconnected), so a cancelled request
//! releases its concurrency permit promptly. Transcription admission waits
//! asynchronously; dropped requests cancel WAV ingest and Whisper decoding.
//! Candle mel/encoder calls are non-preemptible, with cancellation checks on
//! either side. The blocking job owns its permit until it actually exits.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use axum::{
    extract::{Extension, State},
    http::{HeaderMap, StatusCode},
    middleware,
    response::{IntoResponse, Response},
    routing::{delete, get, post},
    Json, Router,
};
use serde_json::json;
use tokio::net::TcpListener;
use uuid::Uuid;

use crate::anthropic::{self, MessagesRequest};
use crate::coordinator::JOB_OWNER_HEADER;
use crate::engine::{Engine, RawPrompt};
use crate::error::JoshuaError;
use crate::model_info::{GgufFacts, ModelInfo, Placement};
use crate::reasoning::ReasoningOutput;
use crate::sampling::SamplingProfile;
use crate::types::{
    unix_time, AssistantMessage, ChatChoice, ChatCompletionChunk, ChatCompletionRequest,
    ChatCompletionResponse, ChatMessage, DeltaContent, EmbeddingData, EmbeddingRequest,
    EmbeddingResponse, EmbeddingVector, FunctionCallResult, GenerationOptions, Tool, ToolCall,
    UsageInfo,
};
use crate::whisper::WhisperEngine;

mod error;
mod models;
mod ops;
mod request;
mod streaming;

pub use error::ApiError;
pub(crate) use error::{
    anthropic_error_response, anthropic_error_value, anthropic_stream_error_parts,
    llama_error_value, ollama_error_value, openai_error_value, stream_error_parts,
};
pub(crate) use models::{
    inventory, is_sllm_manifest, is_sllm_model, names_a_model, select_generation, select_model,
    unload, Selected,
};
use models::{list_models, load_model, retrieve_model, unload_model};
pub use models::{LoadModelRequest, LoadedModel, ModelManager, ModelRegistry, UnloadModelRequest};
pub use ops::ServerMetrics;
#[cfg(test)]
use ops::{api_keys_match, ApiKeyRejection};
pub(crate) use ops::{check_api_key, presented_api_key};
use ops::{
    cors_layer, count_requests, detokenize, health, metrics_json, metrics_prometheus, ping, props,
    require_api_key, server_load, server_status, slots, tokenize, version, worker_info,
};
pub(crate) use request::{
    complete_chat_blocking, finalize_generation_options, prepare_generation_options,
    resolve_tool_call_format, response_model_name, sampling_defaults, validate_sllm_chat,
};
#[cfg(test)]
use streaming::ChatOutput;
pub(crate) use streaming::{
    chat_answer, ndjson_response, sse_named_response, sse_response, stream_chat_output,
    take_answer_logprobs, CancelOnDrop, ChatAnswer, ChatPiece, ANTHROPIC_CALL_IDS, OPENAI_CALL_IDS,
};

/// Shared application state.
pub struct ServerState {
    /// Loaded chat/embedding models.
    pub models: ModelRegistry,
    /// Enables `/v1/models/load` and `/v1/models/unload` when set.
    pub manager: Option<ModelManager>,
    /// Optional Whisper model for `/v1/audio/transcriptions`.
    pub whisper: Option<Arc<WhisperEngine>>,
    /// When set, every `/v1` request must carry this key as
    /// `Authorization: Bearer <key>` or `x-api-key: <key>`.  A
    /// comma-separated list accepts any of the listed keys, which makes
    /// rotation possible without a restart.  Empty entries are ignored; a
    /// value with no non-empty keys rejects every request as a configuration
    /// error.  `/health` stays open for probes.
    pub api_key: Option<String>,
    /// Exact origins allowed by CORS.  Empty keeps the historical
    /// permissive policy for localhost development; set one or more
    /// origins (or `JOSHUA_CORS_ORIGINS`) in a deployment.
    pub cors_origins: Vec<String>,
    /// How chat answers report reasoning when a request names no
    /// `reasoning_format` (`--reasoning-format`).
    pub reasoning_format: ReasoningOutput,
    /// Ops counters.
    pub metrics: Arc<ServerMetrics>,
    /// Responses kept for `/v1/responses` (`previous_response_id`, `GET`).
    pub responses: Arc<crate::responses::ResponseStore>,
    /// Serve vLLM's `/v1/load_lora_adapter` and `/v1/unload_lora_adapter`
    /// (`--allow-runtime-lora`, vLLM's `VLLM_ALLOW_RUNTIME_LORA_UPDATING`).
    /// They read any file the server can, so they are off by default.
    pub allow_runtime_lora: bool,
}

/// Shared application state handle.
pub type AppState = Arc<ServerState>;

impl ServerState {
    /// State serving `engine` alone, without model management.
    pub fn new(engine: Arc<Engine>) -> Self {
        Self {
            models: ModelRegistry::with_model(engine),
            manager: None,
            whisper: None,
            api_key: None,
            cors_origins: Vec::new(),
            reasoning_format: ReasoningOutput::default(),
            metrics: Arc::new(ServerMetrics::default()),
            responses: Default::default(),
            allow_runtime_lora: false,
        }
    }

    /// Every model this server can serve: the loaded ones, then (with
    /// `--model-dir`) the directory's files that are not loaded
    /// ([`ModelManager::unloaded`]), described from their headers alone,
    /// less the GGUFs that are not models on their own (adapters,
    /// projectors).  This is the inventory `/v1/models` and Ollama's
    /// `/api/tags` list.  It reads every such file's header, so handlers
    /// build it off the async runtime ([`inventory`]).
    pub fn inventory(&self) -> Vec<ModelInfo> {
        let loaded = self.models.list();
        let mut out: Vec<ModelInfo> = loaded.iter().map(LoadedModel::info).collect();
        if let Some(manager) = &self.manager {
            out.extend(
                manager
                    .unloaded(&loaded)
                    .iter()
                    .map(|(id, file)| ModelInfo::of_file(id, file, manager))
                    .filter(|model| {
                        model.path.as_deref().is_some_and(|path| {
                            if is_sllm_manifest(path) {
                                true
                            } else {
                                model.facts.as_ref().is_some_and(GgufFacts::is_model)
                            }
                        })
                    }),
            );
        }
        // Each LoRA adapter is a model of its own name whose `parent` is its
        // base, as vLLM lists them: those loaded, then the adapter models
        // Ollama's create made that are not.  A model's id wins over an
        // adapter's name.
        let mut adapters: Vec<ModelInfo> = loaded
            .iter()
            .flat_map(|m| {
                let base = m.info();
                m.engine
                    .lora_adapters()
                    .into_iter()
                    .map(move |a| ModelInfo {
                        id: a.name,
                        path: Some(a.path),
                        parent: Some(base.id.clone()),
                        ..base.clone()
                    })
            })
            .collect();
        if let Some(manager) = &self.manager {
            for created in crate::ollama_pull::adapter_models(&manager.model_dir) {
                if adapters.iter().any(|a| a.id == created.name) {
                    continue;
                }
                let base = out
                    .iter()
                    .find(|m| m.id == created.base)
                    .cloned()
                    .unwrap_or_else(|| ModelInfo::new(created.base.clone(), 0));
                adapters.push(ModelInfo {
                    id: created.name,
                    loaded: false,
                    path: Some(created.path),
                    parent: Some(created.base),
                    ..base
                });
            }
        }
        adapters.retain(|a| !out.iter().any(|m| m.id == a.id));
        out.extend(adapters);
        out
    }

    /// The adapter model Ollama's create made as `name` (see
    /// [`crate::ollama_pull::AdapterModel`]), with a model directory.
    pub(crate) fn adapter_model(&self, name: &str) -> Option<crate::ollama_pull::AdapterModel> {
        crate::ollama_pull::adapter_model(&self.manager.as_ref()?.model_dir, name)
    }

    /// The model directory's files that are not loaded, under the ids the
    /// inventory lists them by ([`ModelManager::unloaded`]).  Reads the
    /// directory only, never a header.
    pub(crate) fn unloaded(&self) -> Vec<(String, PathBuf)> {
        self.manager
            .as_ref()
            .map(|manager| manager.unloaded(&self.models.list()))
            .unwrap_or_default()
    }

    /// The model a request names, by id (see [`ModelRegistry::resolve`]).
    /// The id of a model-directory file that is not loaded is a `404`,
    /// never answered by the one model that is.  That is checked against
    /// the directory alone ([`Self::unloaded`]), so a request never waits
    /// on a header read.
    pub fn resolve(&self, requested: &str) -> Result<(String, Arc<Engine>), ApiError> {
        self.models.resolve(requested, |name| {
            self.unloaded().iter().any(|(id, _)| id == name)
        })
    }

    /// The Whisper model's entry, when one is configured.
    pub(crate) fn whisper_info(&self) -> Option<ModelInfo> {
        self.whisper.as_ref().map(|whisper| ModelInfo {
            placement: Some(Placement::on(whisper.device())),
            ..ModelInfo::new(whisper.model_name(), unix_time())
        })
    }
}

// ─── Router ───────────────────────────────────────────────────────────────────

/// A group of routes [`create_router_with`] can mount, by the API it
/// belongs to.  A program that serves Joshua's API to other tools can mount
/// the compatible APIs and leave model management out.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum ApiFamily {
    /// OpenAI: `/v1/models`, `/v1/chat/completions`, `/v1/completions`,
    /// `/v1/embeddings`, `/v1/responses` (and llama-server's unprefixed
    /// copies of the chat and responses routes).
    OpenAi,
    /// Anthropic: `/v1/messages` and `/v1/messages/count_tokens`.
    Anthropic,
    /// Ollama: `/api/chat`, `/api/generate`, `/api/embed(dings)`,
    /// `/api/tags`, `/api/ps`, `/api/show`, `/api/version`, `/api/tokens`.
    Ollama,
    /// llama.cpp's server: `/completion`, `/infill`, `/embedding`,
    /// `/apply-template`, `/tokenize`, `/detokenize`, `/props`, `/slots`,
    /// `/load`.
    LlamaCpp,
    /// Reranking and scoring (vLLM, Jina, Cohere): `/v1/rerank`, `/v2/rerank`,
    /// `/v1/score` and their aliases.
    Rerank,
    /// Whisper transcription: `/v1/audio/transcriptions` and `translations`.
    Audio,
    /// Operations: `/status`, `/metrics*` and the coordinator's worker info.
    Ops,
    /// Model management: `/v1/models/load`, `/v1/models/unload`, and
    /// Ollama's `/api/pull`, `/api/create`, `/api/copy`, `/api/delete` and
    /// blob upload.
    Management,
    /// Server-wide LoRA adapters: `/lora-adapters`, vLLM's
    /// `/v1/load_lora_adapter` and `/v1/unload_lora_adapter`.
    Lora,
}

impl ApiFamily {
    pub const ALL: [Self; 9] = [
        Self::OpenAi,
        Self::Anthropic,
        Self::Ollama,
        Self::LlamaCpp,
        Self::Rerank,
        Self::Audio,
        Self::Ops,
        Self::Management,
        Self::Lora,
    ];
}

/// Build the Axum router with all API routes mounted.
pub fn create_router(state: AppState) -> Router {
    create_router_with(state, &ApiFamily::ALL)
}

/// Build the Axum router with the routes of `families` mounted.  The
/// liveness routes (`/health`, `/v1/health`, `/ping`, `/version` and Ollama's
/// `/` heartbeat) are always mounted; every other route is mounted with the
/// same layers (API key, admission, MessagePack, CORS) as in
/// [`create_router`].
pub fn create_router_with(state: AppState, families: &[ApiFamily]) -> Router {
    let has = |family: ApiFamily| families.contains(&family);
    let mut admitted = Router::new();
    if has(ApiFamily::OpenAi) {
        admitted = admitted
            .route("/v1/models", get(list_models))
            .route("/models", get(list_models))
            .route("/v1/models/{*id}", get(retrieve_model))
            .route("/v1/chat/completions", post(chat_completions))
            // llama-server also serves its OpenAI routes without the `/v1`.
            .route("/chat/completions", post(chat_completions))
            .route("/v1/responses", post(crate::responses::create))
            .route("/responses", post(crate::responses::create))
            .route(
                "/v1/responses/{id}",
                get(crate::responses::retrieve).delete(crate::responses::delete),
            )
            .route(
                "/v1/responses/{id}/input_items",
                get(crate::responses::input_items),
            )
            .route("/v1/responses/{id}/cancel", post(crate::responses::cancel))
            .route("/v1/completions", post(crate::completions::completions))
            .route("/v1/embeddings", post(embeddings));
    }
    if has(ApiFamily::Anthropic) {
        admitted = admitted
            .route("/v1/messages", post(messages))
            .route("/v1/messages/count_tokens", post(messages_count_tokens));
    }
    if has(ApiFamily::LlamaCpp) {
        admitted = admitted
            .route("/completion", post(crate::llama_server::completion))
            .route("/completions", post(crate::llama_server::completion))
            .route("/infill", post(crate::llama_server::infill))
            .route("/embedding", post(crate::llama_server::embedding))
            .route("/embeddings", post(crate::llama_server::embedding))
            .route("/apply-template", post(crate::llama_server::apply_template))
            .route("/props", get(props))
            .route("/slots", get(slots));
    }
    if has(ApiFamily::Rerank) {
        admitted = admitted
            .route("/v1/rerank", post(crate::rerank::rerank))
            .route("/rerank", post(crate::rerank::rerank))
            .route("/v2/rerank", post(crate::rerank::rerank))
            .route("/reranking", post(crate::rerank::rerank))
            .route("/v1/reranking", post(crate::rerank::rerank))
            .route("/v1/score", post(crate::rerank::score))
            .route("/score", post(crate::rerank::score));
    }
    if has(ApiFamily::Audio) {
        admitted = admitted
            .route("/v1/audio/transcriptions", post(transcriptions))
            .route("/v1/audio/translations", post(translations));
    }
    if has(ApiFamily::Ops) {
        // Ops endpoints sit behind the API key when one is configured:
        // they expose model names and load figures, which are not useful to
        // an unauthenticated caller.  `/health` below stays open for probes.
        admitted = admitted
            .route(crate::coordinator::WORKER_INFO_PATH, get(worker_info))
            .route("/status", get(server_status))
            .route("/metrics", get(metrics_prometheus))
            .route("/metrics/prometheus", get(metrics_prometheus))
            .route("/metrics/json", get(metrics_json));
    }
    let mut unadmitted = Router::new();
    if has(ApiFamily::LlamaCpp) {
        unadmitted = unadmitted
            .route("/tokenize", post(tokenize))
            .route("/v1/tokenize", post(tokenize))
            .route("/detokenize", post(detokenize))
            .route("/v1/detokenize", post(detokenize))
            .route("/load", get(server_load));
    }
    if has(ApiFamily::Ollama) {
        unadmitted = unadmitted.route("/api/tokens", post(tokenize));
    }
    let api = admitted
        // MessagePack request bodies (src/msgpack.rs) are decoded inside
        // job admission and the API-key check, so a refused request is
        // never read.
        .layer(middleware::from_fn(crate::msgpack::decode_request))
        .layer(middleware::from_fn_with_state(
            crate::job_admission::Admission::default(),
            crate::job_admission::admit,
        ))
        .merge(unadmitted)
        .layer(middleware::from_fn(crate::msgpack::decode_request))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            require_api_key,
        ));
    // Model management stays same-origin: without CORS headers a browser
    // will not send these JSON requests from another site's page, even to
    // a localhost server with no API key.
    let mut manage = Router::new();
    if has(ApiFamily::Management) {
        manage = manage
            .route("/v1/models/load", post(load_model))
            .route("/v1/models/unload", post(unload_model))
            .route("/api/delete", delete(crate::ollama::delete))
            .route("/api/copy", post(crate::ollama::copy))
            .route("/api/create", post(crate::ollama::create))
            .route("/api/pull", post(crate::ollama_pull::pull))
            .route(
                "/api/blobs/{digest}",
                axum::routing::head(crate::ollama_pull::blob_exists)
                    .post(crate::ollama_pull::upload_blob)
                    .layer(axum::extract::DefaultBodyLimit::disable()),
            );
    }
    if has(ApiFamily::Ollama) {
        manage = manage
            .route("/api/version", get(crate::ollama::version))
            .route("/api/tags", get(crate::ollama::tags))
            .route("/api/ps", get(crate::ollama::ps))
            .route("/api/show", post(crate::ollama::show))
            .route("/api/chat", post(crate::ollama::chat))
            .route("/api/generate", post(crate::ollama::generate))
            .route("/api/embed", post(crate::ollama::embed))
            .route("/api/embeddings", post(crate::ollama::embeddings));
    }
    let manage = manage
        .layer(middleware::from_fn(crate::msgpack::decode_request))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            require_api_key,
        ))
        // Ollama's clients read `{"error": "<message>"}`, for every error
        // these routes give (a key refused above them included).
        .layer(middleware::from_fn(crate::ollama::error_shape));
    // Setting the server-wide LoRA scales changes what every other client's
    // requests run, so it stays same-origin like model management (but
    // keeps llama-server's error shape).
    let mut lora = Router::new();
    if has(ApiFamily::Lora) {
        lora = lora
            .route(
                "/lora-adapters",
                get(crate::lora_api::list).post(crate::lora_api::set),
            )
            .route("/v1/load_lora_adapter", post(crate::lora_api::vllm_load))
            .route(
                "/v1/unload_lora_adapter",
                post(crate::lora_api::vllm_unload),
            );
    }
    let lora = lora
        .layer(middleware::from_fn(crate::msgpack::decode_request))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            require_api_key,
        ));
    let cors = cors_layer(&state.cors_origins);
    Router::new()
        .route("/health", get(health))
        .route("/v1/health", get(health))
        // vLLM's (and SageMaker's) liveness probe and version.
        .route("/ping", get(ping).post(ping))
        .route("/version", get(version))
        // Ollama's heartbeat: its CLI sends `HEAD /` before every command.
        .route("/", get(crate::ollama::heartbeat))
        .merge(api)
        .layer(cors)
        .merge(manage)
        .merge(lora)
        // MessagePack responses, negotiated for every route (src/msgpack.rs);
        // the routes themselves speak JSON.
        .layer(middleware::from_fn(crate::msgpack::negotiate))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            count_requests,
        ))
        .with_state(state)
}

/// Start the server on `addr` (e.g. `"0.0.0.0:8080"`) with just a chat
/// engine.  Use [`serve_with_state`] to also mount a Whisper model.
pub async fn serve(engine: Arc<Engine>, addr: &str) -> std::io::Result<()> {
    serve_with_state(Arc::new(ServerState::new(engine)), addr).await
}

/// Start the server with a fully configured [`ServerState`].
pub async fn serve_with_state(state: AppState, addr: &str) -> std::io::Result<()> {
    let app = create_router(state);
    let listener = TcpListener::bind(addr).await?;
    tracing::info!("Joshua server listening on http://{}", addr);
    axum::serve(listener, app).await
}

/// Start the server over HTTPS (the `tls` cargo feature).
///
/// `cert` and `key` are paths to a PEM-encoded certificate chain and
/// PKCS#8/RSA/SEC1 private key.  TLS is terminated in-process by rustls —
/// no reverse proxy needed.
#[cfg(feature = "tls")]
pub async fn serve_with_state_tls(
    state: AppState,
    addr: &str,
    cert: &std::path::Path,
    key: &std::path::Path,
) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind};

    // axum-server is built without a default crypto provider; install ring
    // process-wide.  Err means a provider is already installed — fine.
    let _ = rustls::crypto::ring::default_provider().install_default();

    let addr: std::net::SocketAddr = addr
        .parse()
        .map_err(|e| Error::new(ErrorKind::InvalidInput, format!("invalid address: {e}")))?;
    let config = axum_server::tls_rustls::RustlsConfig::from_pem_file(cert, key).await?;
    let app = create_router(state);
    tracing::info!("Joshua server listening on https://{}", addr);
    axum_server::bind_rustls(addr, config)
        .serve(app.into_make_service())
        .await
}

/// Embed `prompts` off the async runtime, stopping once the requester is
/// gone, and count the prompt tokens in the metrics.  `lease` (an admitted
/// job's) is held until the work ends.
pub(crate) async fn embed_prompts(
    state: &AppState,
    engine: &Arc<Engine>,
    prompts: Vec<RawPrompt>,
    lease: Option<Arc<crate::job_admission::JobLease>>,
) -> Result<(Vec<Vec<f32>>, u32), ApiError> {
    let cancel = CancelOnDrop::new();
    let (vectors, prompt_tokens) = tokio::task::spawn_blocking({
        let engine = Arc::clone(engine);
        let flag = cancel.flag();
        move || {
            let _lease = lease;
            engine.embed_prompts_cancellable(&prompts, &flag)
        }
    })
    .await
    .map_err(|e| ApiError::internal(e.to_string()))?
    .map_err(ApiError::from)?;
    state.metrics.record_embed_tokens(prompt_tokens as u64);
    Ok((vectors, prompt_tokens))
}

/// `POST /v1/chat/completions` — OpenAI chat completions.
async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ChatCompletionRequest>,
) -> Result<Response, ApiError> {
    let selected = select_generation(&state, &req.model).await?;
    let stream = req.stream.unwrap_or(false);
    let defaults = sampling_defaults(&selected.engine, SamplingProfile::OpenAi);
    let mut options = req
        .to_generation_options_with(&defaults)
        .map_err(ApiError::bad_request)?;
    let engine = Arc::clone(&selected.engine);
    selected.apply(&mut options);
    prepare_generation_options(&engine, &mut options)?;
    if engine.is_sllm() {
        validate_sllm_chat(&req.messages, req.tools.as_deref())?;
        engine
            .validate_generation_request(&req.messages, req.tools.as_deref(), &options)
            .map_err(ApiError::from)?;
    }
    // Answer a request the model cannot serve before a stream starts.
    finalize_generation_options(
        &engine,
        &mut options,
        None,
        Some(&headers),
        true,
        req.prompt_cache_key.as_deref(),
        true,
    )?;
    let model = selected.model;
    let reasoning_output = req
        .reasoning_output(state.reasoning_format)
        .map_err(ApiError::bad_request)?;
    let prompt_logprobs = req.prompt_logprob_count().map_err(ApiError::bad_request)?;
    let messages = req.messages.clone();
    let tools = req.offered_tools();
    // vLLM's `echo`: repeat the assistant message being continued.
    let echo = (req.echo == Some(true))
        .then(|| messages.last().filter(|m| m.role == "assistant"))
        .flatten()
        .map(|m| m.content.clone());

    let wants_logprobs = options.logprobs.is_some();
    if stream {
        // ── Streaming path ────────────────────────────────────────────────────
        // Answer a prompt the window cannot hold as a client error before
        // the stream starts, not as a generic in-stream server error.
        if !engine.is_sllm() {
            engine
                .check_chat_prompt(&messages, tools.as_deref(), &options)
                .map_err(ApiError::from)?;
        }
        if wants_logprobs {
            options.logprob_sink = Some(Default::default());
        }
        let id = format!("chatcmpl-{}", Uuid::new_v4().simple());
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<String>();
        let cancel = CancelOnDrop::new();
        let flag = cancel.flag();
        state.metrics.record_stream();

        // Inference runs on a blocking thread and reports text through the
        // engine's per-token callback.  The SSE body is returned immediately;
        // hyper pulls chunks as the channel fills.
        tokio::task::spawn_blocking({
            let engine = Arc::clone(&engine);
            let model = model.clone();
            let id = id.clone();
            let tools = tools.clone();
            let metrics = Arc::clone(&state.metrics);
            move || {
                stream_chat_completion(
                    &engine,
                    &model,
                    &id,
                    &messages,
                    tools.as_deref(),
                    &options,
                    ChatStreamOutput {
                        reasoning: reasoning_output,
                        echo,
                    },
                    &flag,
                    tx,
                    &metrics,
                );
            }
        });

        return Ok(sse_response(rx, cancel));
    }

    // ── Non-streaming path ────────────────────────────────────────────────────
    // vLLM's `prompt_logprobs`: the rendered prompt, scored as it is
    // completed.
    options.prompt_logprobs = prompt_logprobs;
    let (tool_call_format, completion) =
        complete_chat_blocking(&state, &engine, messages, tools.clone(), options).await?;

    let answer = chat_answer(
        &engine,
        &completion,
        reasoning_output.splits(false),
        tools.as_deref(),
        tool_call_format,
        OPENAI_CALL_IDS,
    );
    let reasoning = answer
        .reasoning
        .filter(|_| reasoning_output != ReasoningOutput::Hidden);
    let finish_reason = completion
        .stop_type
        .chat_finish_reason(!answer.calls.is_empty());
    let (mut content, tool_calls) = if answer.calls.is_empty() {
        (Some(answer.content), None)
    } else {
        let calls: Vec<ToolCall> = answer
            .calls
            .into_iter()
            .map(|c| ToolCall {
                id: c.id.unwrap_or_default(),
                call_type: "function".to_string(),
                function: FunctionCallResult {
                    name: c.name,
                    arguments: c.arguments,
                },
            })
            .collect();
        let prose = Some(answer.prose).filter(|p| !p.is_empty());
        (prose, Some(calls))
    };
    // vLLM's `echo` goes in front of the content once the calls are out of
    // it, as the stream sends it first.
    if let Some(prefix) = &echo {
        content = Some(format!("{prefix}{}", content.unwrap_or_default()));
    }

    let id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let mut response = ChatCompletionResponse::new(
        id,
        model,
        vec![ChatChoice {
            index: 0,
            message: AssistantMessage {
                role: "assistant".to_string(),
                content,
                reasoning_content: reasoning.clone(),
                reasoning,
                tool_calls,
            },
            finish_reason: finish_reason.to_string(),
            logprobs: wants_logprobs.then(|| {
                crate::logprobs::chat(
                    &engine,
                    &completion.logprobs,
                    reasoning_output.splits(false),
                )
            }),
        }],
        completion.usage.clone(),
    );
    response.timings = Some(completion.timings);
    response.prompt_logprobs = (!completion.prompt_logprobs.is_empty())
        .then(|| crate::logprobs::prompt(&engine, &completion.prompt_logprobs));
    Ok(Json(response).into_response())
}

/// Writes OpenAI streaming chunks to the SSE channel.
struct ChatStreamEmitter<'e> {
    id: String,
    model: String,
    tx: tokio::sync::mpsc::UnboundedSender<String>,
    role_sent: bool,
    /// Where the decode loop leaves the tokens' log-probabilities, when the
    /// request asked, and whether the reasoning is split off (its tokens are
    /// then left out).  Each answer chunk carries those of the text
    /// released with it; the last chunk carries the rest.
    logprobs: Option<(&'e Engine, crate::types::LogprobSink, bool)>,
}

impl<'e> ChatStreamEmitter<'e> {
    fn new(id: String, model: String, tx: tokio::sync::mpsc::UnboundedSender<String>) -> Self {
        Self {
            id,
            model,
            tx,
            role_sent: false,
            logprobs: None,
        }
    }

    fn text(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let delta = DeltaContent {
            role: self.take_role(),
            content: Some(text.to_string()),
            ..Default::default()
        };
        let logprobs = self.take_logprobs();
        self.send(delta, logprobs, None, None, None);
    }

    /// The log-probabilities released so far, as a chunk carries them.
    fn take_logprobs(&self) -> Option<serde_json::Value> {
        let (engine, sink, split) = self.logprobs.as_ref()?;
        take_answer_logprobs(engine, sink, *split)
    }

    /// Reasoning text, under both llama.cpp's and vLLM's field names.
    fn reasoning(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let delta = DeltaContent {
            role: self.take_role(),
            reasoning_content: Some(text.to_string()),
            reasoning: Some(text.to_string()),
            ..Default::default()
        };
        self.send(delta, None, None, None, None);
    }

    /// A call's first chunk carries its id, type and name (OpenAI's and
    /// vLLM's shape); its arguments follow in [`Self::tool_args`] chunks.
    fn tool_start(&mut self, index: usize, id: &str, name: &str) {
        let delta = DeltaContent {
            role: self.take_role(),
            tool_calls: Some(json!([{
                "index": index,
                "id": id,
                "type": "function",
                "function": {"name": name, "arguments": ""},
            }])),
            ..Default::default()
        };
        self.send(delta, None, None, None, None);
    }

    /// More of call `index`'s arguments.
    fn tool_args(&mut self, index: usize, delta: &str) {
        let delta = DeltaContent {
            tool_calls: Some(json!([{
                "index": index,
                "function": {"arguments": delta},
            }])),
            ..Default::default()
        };
        self.send(delta, None, None, None, None);
    }

    /// Send one piece of the shared post-processing's output; reasoning
    /// only when `show_reasoning`.
    fn piece(&mut self, piece: ChatPiece<'_>, show_reasoning: bool) {
        match piece {
            ChatPiece::Reasoning(text) if show_reasoning => self.reasoning(text),
            ChatPiece::Reasoning(_) => {}
            ChatPiece::Text(text) => self.text(text),
            ChatPiece::CallStart { index, id, name } => self.tool_start(index, id, name),
            ChatPiece::CallArgs { index, delta } => self.tool_args(index, delta),
        }
    }

    fn finish(&mut self, reason: &str, usage: &UsageInfo, timings: &crate::types::Timings) {
        let logprobs = self.take_logprobs();
        self.send(
            DeltaContent::default(),
            logprobs,
            Some(reason.to_string()),
            Some(usage),
            Some(timings),
        );
        let _ = self.tx.send("[DONE]".to_string());
    }

    fn error_typed(&mut self, error_type: &str, message: &str) {
        let payload = openai_error_value(message, error_type);
        let _ = self.tx.send(payload.to_string());
        let _ = self.tx.send("[DONE]".to_string());
    }

    fn take_role(&mut self) -> Option<String> {
        if self.role_sent {
            None
        } else {
            self.role_sent = true;
            Some("assistant".to_string())
        }
    }

    fn send(
        &self,
        delta: DeltaContent,
        logprobs: Option<serde_json::Value>,
        finish_reason: Option<String>,
        usage: Option<&UsageInfo>,
        timings: Option<&crate::types::Timings>,
    ) {
        let chunk =
            ChatCompletionChunk::new(self.id.clone(), self.model.clone(), delta, finish_reason);
        let mut value = serde_json::to_value(&chunk).unwrap_or_default();
        if let Some(logprobs) = logprobs {
            value["choices"][0]["logprobs"] = logprobs;
        }
        if let Some(usage) = usage {
            value["usage"] = serde_json::to_value(usage).unwrap_or_default();
        }
        if let Some(timings) = timings {
            // llama-server puts its timings on the final chunk.
            value["timings"] = serde_json::to_value(timings).unwrap_or_default();
        }
        let _ = self.tx.send(value.to_string());
    }
}

/// How a streamed chat response reports reasoning and echoes the prefill.
struct ChatStreamOutput {
    reasoning: ReasoningOutput,
    /// The continued assistant message to repeat first (vLLM's `echo`).
    echo: Option<String>,
}

/// Run one streaming chat completion on the blocking pool.
#[allow(clippy::too_many_arguments)]
fn stream_chat_completion(
    engine: &Engine,
    model: &str,
    id: &str,
    messages: &[ChatMessage],
    tools: Option<&[Tool]>,
    options: &GenerationOptions,
    output: ChatStreamOutput,
    cancel: &AtomicBool,
    tx: tokio::sync::mpsc::UnboundedSender<String>,
    metrics: &ServerMetrics,
) {
    let mut emitter = ChatStreamEmitter::new(id.to_string(), model.to_string(), tx);
    let split = output.reasoning.splits(true);
    emitter.logprobs = options
        .logprob_sink
        .clone()
        .map(|sink| (engine, sink, split));
    let show_reasoning = output.reasoning != ReasoningOutput::Hidden;
    if let Some(prefix) = &output.echo {
        emitter.text(prefix);
    }
    let result = stream_chat_output(
        engine,
        messages,
        tools,
        options,
        cancel,
        output.reasoning.splits(true),
        OPENAI_CALL_IDS,
        &mut |piece| emitter.piece(piece, show_reasoning),
    );

    match result {
        Ok((completion, calls)) => {
            metrics.record_generation(&completion.usage);
            emitter.finish(
                completion.stop_type.chat_finish_reason(!calls.is_empty()),
                &completion.usage,
                &completion.timings,
            );
        }
        Err(error) => {
            tracing::error!("streaming completion failed: {error}");
            let (error_type, message) = stream_error_parts(&error);
            emitter.error_typed(error_type, &message);
        }
    }
}

/// `POST /v1/messages` — Anthropic Messages API.
/// `POST /v1/messages/count_tokens` — Anthropic's token-count endpoint.
///
/// Accepts the same body as `/v1/messages` and reports the input token count
/// without running the model, so a client can budget a context before sending.
/// The count is the engine's own chat-token accounting (`count_chat_tokens`),
/// which is the same figure the request would consume as its prompt.
async fn messages_count_tokens(
    State(state): State<AppState>,
    Json(req): Json<MessagesRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let (_, engine) = select_model(&state, &req.model).await?;
    if engine.is_sllm() {
        return Err(ApiError::bad_request(
            "SLLM checkpoints do not expose tokenization",
        ));
    }
    let defaults = sampling_defaults(&engine, SamplingProfile::OpenAi);
    let (messages, tools, options) =
        anthropic::to_chat_request(&req, &defaults).map_err(ApiError::bad_request)?;
    let count = engine
        .count_chat_tokens(&messages, tools.as_deref(), &options)
        .map_err(ApiError::from)?;
    Ok(Json(json!({ "input_tokens": count })))
}

async fn messages(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<MessagesRequest>,
) -> Result<Response, ApiError> {
    let (resolved_model, engine) = select_model(&state, &req.model).await?;
    // Anthropic's defaults are the neutral OpenAI-family ones.
    let defaults = sampling_defaults(&engine, SamplingProfile::OpenAi);
    let (messages, tools, mut options) =
        anthropic::to_chat_request(&req, &defaults).map_err(ApiError::bad_request)?;
    prepare_generation_options(&engine, &mut options)?;
    if engine.is_sllm() {
        validate_sllm_chat(&messages, tools.as_deref())?;
        engine
            .validate_generation_request(&messages, tools.as_deref(), &options)
            .map_err(ApiError::from)?;
    }
    finalize_generation_options(
        &engine,
        &mut options,
        None,
        Some(&headers),
        true,
        None,
        false,
    )?;
    let tools_disabled = matches!(
        req.tool_choice
            .as_ref()
            .and_then(|choice| choice.get("type"))
            .and_then(|kind| kind.as_str()),
        Some("none")
    );
    let tools = if tools_disabled { None } else { tools };
    let model = response_model_name(&req.model, resolved_model);

    if req.stream.unwrap_or(false) {
        let id = format!("msg_{}", Uuid::new_v4().simple());
        if engine.is_sllm() {
            let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<(&'static str, String)>();
            let cancel = CancelOnDrop::new();
            let flag = cancel.flag();
            let metrics = Arc::clone(&state.metrics);
            tokio::task::spawn_blocking({
                let engine = Arc::clone(&engine);
                let model = model.clone();
                move || {
                    let mut emitter = AnthropicStreamEmitter::new(id, model, tx);
                    match engine
                        .complete_chat_cancellable_detailed(&messages, None, &options, &flag)
                    {
                        Ok(completion) => {
                            metrics.record_generation(&completion.usage);
                            emitter.message_start(completion.usage.prompt_tokens);
                            emitter.text(&completion.text);
                            emitter.finish(false, &completion);
                        }
                        Err(error) => {
                            tracing::error!("streaming SLLM Anthropic message failed: {error}");
                            let (error_type, message) = anthropic_stream_error_parts(&error);
                            emitter.error_typed(error_type, &message);
                        }
                    }
                }
            });
            return Ok(sse_named_response(rx, cancel));
        }
        let input_tokens = match engine.check_chat_prompt(&messages, tools.as_deref(), &options) {
            Ok(tokens) => tokens,
            Err(error) => return Ok(anthropic_error_response(ApiError::from(error))),
        };
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<(&'static str, String)>();
        let cancel = CancelOnDrop::new();
        let flag = cancel.flag();
        state.metrics.record_stream();
        tokio::task::spawn_blocking({
            let engine = Arc::clone(&engine);
            let model = model.clone();
            let id = id.clone();
            let tools = tools.clone();
            let metrics = Arc::clone(&state.metrics);
            move || {
                stream_messages(
                    &engine,
                    &model,
                    &id,
                    &messages,
                    tools.as_deref(),
                    &options,
                    &flag,
                    tx,
                    &metrics,
                    input_tokens,
                );
            }
        });
        // Anthropic's clients take the same keep-alive comments.
        return Ok(sse_named_response(rx, cancel));
    }

    let (tool_call_format, completion) =
        complete_chat_blocking(&state, &engine, messages, tools.clone(), options).await?;

    let answer = chat_answer(
        &engine,
        &completion,
        true,
        tools.as_deref(),
        tool_call_format,
        ANTHROPIC_CALL_IDS,
    );
    let id = format!("msg_{}", Uuid::new_v4().simple());
    let response = anthropic::response(
        id,
        model,
        &answer.prose,
        answer.reasoning.as_deref(),
        &answer.calls,
        &completion,
    );
    Ok(Json(response).into_response())
}

/// Writes Anthropic streaming events to the SSE channel.
///
/// Content blocks open and close as the output streams, in llama-server's
/// order: a `thinking` block for the model's reasoning, then a `text` block
/// for prose and one `tool_use` block per call, whose input arrives as
/// `input_json_delta`s while the model writes it.  Prose after a call opens
/// a new `text` block.
struct AnthropicStreamEmitter {
    id: String,
    model: String,
    tx: tokio::sync::mpsc::UnboundedSender<(&'static str, String)>,
    /// The open content block's index and kind.
    open: Option<(usize, AnthropicBlock)>,
    /// Whether a `text` or `tool_use` block has opened: reasoning after the
    /// answer has begun is not sent.
    answered: bool,
    next_index: usize,
}

/// The kind of an open Anthropic content block.
enum AnthropicBlock {
    Thinking,
    Text,
    /// Tool call `call`'s `tool_use` block.  Its arguments stream as they
    /// arrive once they start a JSON value (`streaming`); arguments the
    /// model wrote as plain text are `held` and sent as one JSON string when
    /// the block closes, like the non-streaming `tool_use.input`.
    Tool {
        call: usize,
        streaming: bool,
        held: Option<String>,
    },
}

impl AnthropicStreamEmitter {
    fn new(
        id: String,
        model: String,
        tx: tokio::sync::mpsc::UnboundedSender<(&'static str, String)>,
    ) -> Self {
        Self {
            id,
            model,
            tx,
            open: None,
            answered: false,
            next_index: 0,
        }
    }

    fn send(&self, event: &'static str, data: serde_json::Value) {
        let _ = self.tx.send((event, data.to_string()));
    }

    fn message_start(&mut self, input_tokens: u32) {
        self.send(
            "message_start",
            json!({
                "type": "message_start",
                "message": {
                    "id": self.id,
                    "type": "message",
                    "role": "assistant",
                    "model": self.model,
                    "content": [],
                    "stop_reason": null,
                    "stop_sequence": null,
                    "usage": {"input_tokens": input_tokens, "output_tokens": 0},
                }
            }),
        );
    }

    /// Open a content block, closing the one before it.
    fn open_block(&mut self, kind: AnthropicBlock, content_block: serde_json::Value) -> usize {
        self.close_block();
        let index = self.next_index;
        self.next_index += 1;
        self.send(
            "content_block_start",
            json!({
                "type": "content_block_start",
                "index": index,
                "content_block": content_block,
            }),
        );
        self.open = Some((index, kind));
        index
    }

    /// Close the open content block: a `thinking` block ends with an empty
    /// `signature_delta` (llama-server's extended thinking stream), and a
    /// `tool_use` block with arguments held as text sends them now.
    fn close_block(&mut self) {
        let Some((index, kind)) = self.open.take() else {
            return;
        };
        match kind {
            AnthropicBlock::Thinking => {
                self.delta(index, json!({"type": "signature_delta", "signature": ""}))
            }
            AnthropicBlock::Tool {
                held: Some(held), ..
            } => self.delta(
                index,
                json!({
                    "type": "input_json_delta",
                    "partial_json": anthropic::tool_arguments_json(&held),
                }),
            ),
            _ => {}
        }
        self.send(
            "content_block_stop",
            json!({"type": "content_block_stop", "index": index}),
        );
    }

    fn delta(&self, index: usize, delta: serde_json::Value) {
        self.send(
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": index,
                "delta": delta,
            }),
        );
    }

    /// Reasoning text, in a `thinking` block.
    fn thinking(&mut self, text: &str) {
        if text.is_empty() || self.answered {
            return;
        }
        let index = match self.open {
            Some((index, AnthropicBlock::Thinking)) => index,
            _ => self.open_block(
                AnthropicBlock::Thinking,
                json!({"type": "thinking", "thinking": ""}),
            ),
        };
        self.delta(index, json!({"type": "thinking_delta", "thinking": text}));
    }

    fn text(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let index = match self.open {
            Some((index, AnthropicBlock::Text)) => index,
            _ => {
                self.answered = true;
                self.open_block(AnthropicBlock::Text, json!({"type": "text", "text": ""}))
            }
        };
        self.delta(index, json!({"type": "text_delta", "text": text}));
    }

    fn tool_start(&mut self, index: usize, id: &str, name: &str) {
        self.answered = true;
        self.open_block(
            AnthropicBlock::Tool {
                call: index,
                streaming: false,
                held: None,
            },
            json!({"type": "tool_use", "id": id, "name": name, "input": {}}),
        );
    }

    fn tool_args(&mut self, index: usize, delta: &str) {
        let block = match &mut self.open {
            Some((
                block,
                AnthropicBlock::Tool {
                    call,
                    streaming,
                    held,
                },
            )) if *call == index => {
                if !*streaming && held.is_none() {
                    if delta.trim_start().starts_with(['{', '[']) {
                        *streaming = true;
                    } else {
                        *held = Some(String::new());
                    }
                }
                if let Some(held) = held {
                    held.push_str(delta);
                    return;
                }
                *block
            }
            _ => {
                tracing::debug!("arguments for tool call {index} after its block closed");
                return;
            }
        };
        self.delta(
            block,
            json!({"type": "input_json_delta", "partial_json": delta}),
        );
    }

    /// Send one piece of the shared post-processing's output.
    fn piece(&mut self, piece: ChatPiece<'_>) {
        match piece {
            ChatPiece::Reasoning(text) => self.thinking(text),
            ChatPiece::Text(text) => self.text(text),
            ChatPiece::CallStart { index, id, name } => self.tool_start(index, id, name),
            ChatPiece::CallArgs { index, delta } => self.tool_args(index, delta),
        }
    }

    fn finish(&mut self, has_calls: bool, completion: &crate::engine::Completion) {
        self.close_block();
        let stop_reason = anthropic::stop_reason(completion.stop_type, has_calls);
        let usage = anthropic::MessagesUsage::from_completion(completion);
        self.send(
            "message_delta",
            json!({
                "type": "message_delta",
                "delta": {
                    "stop_reason": stop_reason,
                    "stop_sequence": completion.stop_sequence,
                },
                // The final counts, including the prompt tokens read from
                // cache (Anthropic's SDKs take the latest value of each).
                "usage": usage,
            }),
        );
        self.send("message_stop", json!({"type": "message_stop"}));
    }

    fn error_typed(&mut self, error_type: &str, message: &str) {
        self.send("error", anthropic_error_value(error_type, message));
    }
}

/// Run one streaming Anthropic message on the blocking pool.
fn stream_messages(
    engine: &Engine,
    model: &str,
    id: &str,
    messages: &[ChatMessage],
    tools: Option<&[Tool]>,
    options: &GenerationOptions,
    cancel: &AtomicBool,
    tx: tokio::sync::mpsc::UnboundedSender<(&'static str, String)>,
    metrics: &ServerMetrics,
    input_tokens: u32,
) {
    let mut emitter = AnthropicStreamEmitter::new(id.to_string(), model.to_string(), tx);
    emitter.message_start(input_tokens);
    let result = stream_chat_output(
        engine,
        messages,
        tools,
        options,
        cancel,
        true,
        ANTHROPIC_CALL_IDS,
        &mut |piece| emitter.piece(piece),
    );
    match result {
        Ok((completion, calls)) => {
            metrics.record_generation(&completion.usage);
            emitter.finish(!calls.is_empty(), &completion);
        }
        Err(error) => {
            tracing::error!("streaming Anthropic message failed: {error}");
            let (error_type, message) = anthropic_stream_error_parts(&error);
            emitter.error_typed(error_type, &message);
        }
    }
}

/// `POST /v1/embeddings` — dense text embeddings.
async fn embeddings(
    State(state): State<AppState>,
    Extension(lease): Extension<Arc<crate::job_admission::JobLease>>,
    headers: HeaderMap,
    Json(req): Json<EmbeddingRequest>,
) -> Result<Response, ApiError> {
    let (model, engine) = select_model(&state, &req.model).await?;
    if let Some(owner) = headers.get(JOB_OWNER_HEADER) {
        let matches = state.models.list().iter().any(|loaded| {
            Arc::ptr_eq(&loaded.engine, &engine)
                && owner.as_bytes() == loaded.embedding_job.owner.as_bytes()
        });
        if !matches {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "job model ownership changed",
                "job_owner_changed",
            ));
        }
    }
    if req.normalize == Some(false) {
        return Err(ApiError::bad_request(
            "embeddings are always L2-normalized; `normalize: false` is not supported",
        ));
    }
    if req.dimensions == Some(0) {
        return Err(ApiError::bad_request("`dimensions` must be at least 1"));
    }
    let format = req.encoding_format.as_deref();
    EmbeddingVector::encode(Vec::new(), format).map_err(ApiError::bad_request)?;
    let special = req.add_special_tokens.unwrap_or(true);
    let prompts: Vec<RawPrompt> = crate::completions::prompts_in(
        "input",
        Some(&req.input),
        crate::completions::PromptForms::OpenAi,
    )
    .map_err(ApiError::bad_request)?
    .into_iter()
    .map(|prompt| prompt.raw(special))
    .collect();
    check_embedding_inputs(prompts.len())?;
    if headers.contains_key(JOB_OWNER_HEADER) && prompts.len() > 32 {
        return Err(ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "too many inputs in embedding subbatch",
            "job_input_limit",
        ));
    }

    let (vectors, prompt_tokens) = embed_prompts(&state, &engine, prompts, Some(lease)).await?;

    let data = vectors
        .into_iter()
        .enumerate()
        .map(|(i, vector)| {
            let vector = match req.dimensions {
                Some(dimensions) => shorten(vector, dimensions)?,
                None => vector,
            };
            Ok(EmbeddingData {
                object: "embedding".to_string(),
                embedding: EmbeddingVector::encode(vector, format)
                    .map_err(ApiError::bad_request)?,
                index: i as u32,
            })
        })
        .collect::<Result<_, ApiError>>()?;

    let response = EmbeddingResponse {
        object: "list".to_string(),
        data,
        model,
        usage: UsageInfo {
            prompt_tokens,
            completion_tokens: 0,
            total_tokens: prompt_tokens,
            ..Default::default()
        },
    };
    let limit = if headers.contains_key(JOB_OWNER_HEADER) {
        2 << 20
    } else {
        EMBEDDING_RESPONSE_LIMIT
    };
    embedding_response(&response, limit)
}

/// `vector`'s first `dimensions` values, L2-normalized again: OpenAI's
/// `dimensions`, which a Matryoshka-trained model's vectors keep their
/// meaning under.
fn shorten(mut vector: Vec<f32>, dimensions: usize) -> Result<Vec<f32>, ApiError> {
    if dimensions > vector.len() {
        return Err(ApiError::bad_request(&format!(
            "`dimensions` is {dimensions}, but this model's embeddings have {}",
            vector.len()
        )));
    }
    vector.truncate(dimensions);
    let norm = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 0.0 {
        vector.iter_mut().for_each(|v| *v /= norm);
    }
    Ok(vector)
}

/// Most inputs one embedding request may carry.
const EMBEDDING_INPUT_LIMIT: usize = 2048;
/// Largest embedding response, in bytes.
pub(crate) const EMBEDDING_RESPONSE_LIMIT: usize = 8 << 20;

/// Refuse an embedding request with more than [`EMBEDDING_INPUT_LIMIT`]
/// inputs.
pub(crate) fn check_embedding_inputs(count: usize) -> Result<(), ApiError> {
    if count > EMBEDDING_INPUT_LIMIT {
        return Err(ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "too many embedding inputs",
            "job_input_limit",
        ));
    }
    Ok(())
}

/// An embedding response serialized within `limit` bytes, or refused.
pub(crate) fn embedding_response(
    value: &impl serde::Serialize,
    limit: usize,
) -> Result<Response, ApiError> {
    crate::job_admission::json_response(value, limit).map_err(|_| {
        ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "embedding response exceeds job buffer limit",
            "job_response_limit",
        )
    })
}

/// `POST /v1/audio/transcriptions` — OpenAI-compatible Whisper STT.
///
/// Multipart form fields: `file` (required, WAV), `language` (optional
/// two-letter code; detected from the first 30 s when absent),
/// `response_format` (`json` default, or `text`), and
/// `model` (accepted and ignored — the loaded whisper model is used).
async fn transcriptions(
    State(state): State<AppState>,
    Extension(lease): Extension<Arc<crate::job_admission::JobLease>>,
    headers: HeaderMap,
    multipart: axum::extract::Multipart,
) -> Result<Response, ApiError> {
    speech_to_text(state, lease, headers, multipart, false).await
}

/// `POST /v1/audio/translations` — OpenAI-compatible Whisper translation:
/// the speech as English text.  The same form as [`transcriptions`]; a
/// `language` names the spoken language, which is otherwise detected
/// (OpenAI's form takes none).
async fn translations(
    State(state): State<AppState>,
    Extension(lease): Extension<Arc<crate::job_admission::JobLease>>,
    headers: HeaderMap,
    multipart: axum::extract::Multipart,
) -> Result<Response, ApiError> {
    speech_to_text(state, lease, headers, multipart, true).await
}

/// A Whisper job: the upload transcribed, or with `translate` translated
/// to English.
async fn speech_to_text(
    state: AppState,
    lease: Arc<crate::job_admission::JobLease>,
    headers: HeaderMap,
    mut multipart: axum::extract::Multipart,
    translate: bool,
) -> Result<Response, ApiError> {
    let Some(whisper) = state.whisper.clone() else {
        return Err(ApiError::bad_request(
            "no whisper model is loaded — start the server with --whisper-model",
        ));
    };
    if headers
        .get(JOB_OWNER_HEADER)
        .is_some_and(|owner| owner.as_bytes() != whisper.job_owner.as_bytes())
    {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "job model ownership changed",
            "job_owner_changed",
        ));
    }

    let mut file: Option<axum::body::Bytes> = None;
    let mut language: Option<String> = None;
    let mut response_format = "json".to_string();
    while let Some(field) = multipart.next_field().await.map_err(|e| {
        ApiError::new(
            e.status(),
            format!("invalid multipart body: {e}"),
            "invalid_request_error",
        )
    })? {
        match field.name().unwrap_or_default() {
            "file" => {
                let bytes = field.bytes().await.map_err(|e| {
                    ApiError::new(
                        e.status(),
                        format!("file upload failed: {e}"),
                        "invalid_request_error",
                    )
                })?;
                file = Some(bytes);
            }
            "language" => {
                language = Some(field.text().await.map_err(|e| {
                    ApiError::new(
                        e.status(),
                        format!("invalid language field: {e}"),
                        "invalid_request_error",
                    )
                })?);
            }
            "response_format" => {
                response_format = field.text().await.map_err(|e| {
                    ApiError::new(
                        e.status(),
                        format!("invalid response_format field: {e}"),
                        "invalid_request_error",
                    )
                })?;
            }
            // `model`, `prompt`, `temperature`, … accepted and ignored.
            _ => {
                field.bytes().await.map_err(|e| {
                    ApiError::new(
                        e.status(),
                        format!("invalid multipart field: {e}"),
                        "invalid_request_error",
                    )
                })?;
            }
        }
    }
    let file = file.ok_or_else(|| ApiError::bad_request("missing required field 'file'"))?;

    let transcription = run_transcription_job(whisper.admission.clone(), move |cancel| {
        let _lease = lease;
        whisper.transcribe_wav_cancellable(&file, language.as_deref(), translate, cancel)
    })
    .await?;

    if response_format == "text" {
        if transcription.text.len() > 2 << 20 {
            return Err(ApiError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "transcription response exceeds job buffer limit",
                "job_response_limit",
            ));
        }
        return Ok(transcription.text.into_response());
    }
    crate::job_admission::json_response(
        &json!({
            "text": transcription.text,
            "duration": transcription.duration,
            "language": transcription.language,
        }),
        2 << 20,
    )
    .map_err(|_| {
        ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "transcription response exceeds job buffer limit",
            "job_response_limit",
        )
    })
}

async fn run_transcription_job<T, F>(
    admission: Arc<tokio::sync::Semaphore>,
    job: F,
) -> Result<T, ApiError>
where
    T: Send + 'static,
    F: FnOnce(&AtomicBool) -> crate::error::Result<T> + Send + 'static,
{
    let cancel = CancelOnDrop::new();
    let permit = admission
        .acquire_owned()
        .await
        .map_err(|e| ApiError::internal(e.to_string()))?;
    let flag = cancel.flag();
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        if flag.load(Ordering::Relaxed) {
            return Err(JoshuaError::Cancelled);
        }
        job(&flag)
    })
    .await
    .map_err(|e| ApiError::internal(e.to_string()))?
    .map_err(ApiError::from)
}

#[cfg(test)]
mod transcription_cancellation_tests {
    use super::*;
    use std::sync::Mutex;
    use tokio::sync::{oneshot, Semaphore};
    use tokio::time::{timeout, Duration};

    struct Payload(Option<oneshot::Sender<()>>);

    impl Drop for Payload {
        fn drop(&mut self) {
            if let Some(sender) = self.0.take() {
                let _ = sender.send(());
            }
        }
    }

    #[tokio::test]
    async fn transcription_cancelled_while_waiting_drops_payload_without_running() {
        let admission = Arc::new(Semaphore::new(1));
        let holder = admission.clone().acquire_owned().await.unwrap();
        let ran = Arc::new(AtomicBool::new(false));
        let job_ran = ran.clone();
        let (dropped_tx, dropped_rx) = oneshot::channel();
        let payload = Payload(Some(dropped_tx));
        let mut request = Box::pin(run_transcription_job(admission.clone(), move |_| {
            let _payload = payload;
            job_ran.store(true, Ordering::Relaxed);
            Ok(())
        }));
        assert!(futures_util::poll!(request.as_mut()).is_pending());
        drop(request);
        timeout(Duration::from_secs(2), dropped_rx)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(admission.available_permits(), 0);
        assert!(!ran.load(Ordering::Relaxed));
        drop(holder);
        assert_eq!(admission.available_permits(), 1);
    }

    #[tokio::test]
    async fn transcription_drop_cancels_active_job_but_keeps_permit_until_exit() {
        let admission = Arc::new(Semaphore::new(1));
        let (started_tx, started_rx) = oneshot::channel();
        let (cancelled_tx, cancelled_rx) = oneshot::channel();
        let (finish_tx, finish_rx) = std::sync::mpsc::channel();
        let (dropped_tx, dropped_rx) = oneshot::channel();
        let payload = Payload(Some(dropped_tx));
        let request = tokio::spawn(run_transcription_job(admission.clone(), move |cancel| {
            let _payload = payload;
            started_tx.send(()).unwrap();
            while !cancel.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(1));
            }
            cancelled_tx.send(()).unwrap();
            finish_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            Err::<(), _>(JoshuaError::Cancelled)
        }));
        timeout(Duration::from_secs(2), started_rx)
            .await
            .unwrap()
            .unwrap();
        request.abort();
        assert!(matches!(request.await, Err(error) if error.is_cancelled()));
        timeout(Duration::from_secs(2), cancelled_rx)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(admission.available_permits(), 0);
        finish_tx.send(()).unwrap();
        timeout(Duration::from_secs(2), dropped_rx)
            .await
            .unwrap()
            .unwrap();
        assert!(run_transcription_job(admission, |_| Ok(())).await.is_ok());
    }

    #[test]
    fn transcription_cancelled_in_blocking_queue_never_starts() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        runtime.block_on(async {
            let (started_tx, started_rx) = oneshot::channel();
            let (finish_tx, finish_rx) = std::sync::mpsc::channel();
            let blocker = tokio::task::spawn_blocking(move || {
                started_tx.send(()).unwrap();
                finish_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            });
            started_rx.await.unwrap();
            let admission = Arc::new(Semaphore::new(1));
            let ran = Arc::new(AtomicBool::new(false));
            let job_ran = ran.clone();
            let (dropped_tx, dropped_rx) = oneshot::channel();
            let payload = Payload(Some(dropped_tx));
            let mut request = Box::pin(run_transcription_job(admission.clone(), move |_| {
                let _payload = payload;
                job_ran.store(true, Ordering::Relaxed);
                Ok(())
            }));
            assert!(futures_util::poll!(request.as_mut()).is_pending());
            assert_eq!(admission.available_permits(), 0);
            drop(request);
            assert_eq!(admission.available_permits(), 0);
            finish_tx.send(()).unwrap();
            blocker.await.unwrap();
            timeout(Duration::from_secs(2), dropped_rx)
                .await
                .unwrap()
                .unwrap();
            let _permit = timeout(Duration::from_secs(2), admission.acquire())
                .await
                .unwrap()
                .unwrap();
            assert!(!ran.load(Ordering::Relaxed));
        });
    }

    #[tokio::test]
    async fn transcription_success_error_and_panic_release_permit_and_payload() {
        let admission = Arc::new(Semaphore::new(1));
        for outcome in 0..3 {
            let (dropped_tx, dropped_rx) = oneshot::channel();
            let payload = Payload(Some(dropped_tx));
            let result = run_transcription_job(admission.clone(), move |_| {
                let _payload = payload;
                match outcome {
                    0 => Ok("complete"),
                    1 => Err(JoshuaError::InvalidRequest("invalid WAV".into())),
                    _ => panic!("simulate decoder panic"),
                }
            })
            .await;
            match outcome {
                0 => assert_eq!(result.ok(), Some("complete")),
                1 => assert_eq!(result.unwrap_err().status(), StatusCode::BAD_REQUEST),
                _ => assert_eq!(
                    result.unwrap_err().status(),
                    StatusCode::INTERNAL_SERVER_ERROR
                ),
            }
            dropped_rx.await.unwrap();
            assert_eq!(admission.available_permits(), 1);
        }
    }

    #[tokio::test]
    async fn transcription_http_disconnect_cancels_blocking_job() {
        use tokio::io::AsyncWriteExt;

        let admission = Arc::new(Semaphore::new(1));
        let (started_tx, started_rx) = oneshot::channel();
        let started = Arc::new(Mutex::new(Some(started_tx)));
        let (cancelled_tx, cancelled_rx) = oneshot::channel();
        let cancelled = Arc::new(Mutex::new(Some(cancelled_tx)));
        let (dropped_tx, dropped_rx) = oneshot::channel();
        let payload = Arc::new(Mutex::new(Some(Payload(Some(dropped_tx)))));
        let app = Router::new().route(
            "/transcription",
            post({
                let admission = admission.clone();
                move || {
                    let admission = admission.clone();
                    let started = started.clone();
                    let cancelled = cancelled.clone();
                    let payload = payload.clone();
                    async move {
                        run_transcription_job(admission, move |cancel| {
                            let _payload = payload.lock().unwrap().take().unwrap();
                            started.lock().unwrap().take().unwrap().send(()).unwrap();
                            let deadline = std::time::Instant::now() + Duration::from_secs(2);
                            while !cancel.load(Ordering::Relaxed) {
                                assert!(
                                    std::time::Instant::now() < deadline,
                                    "HTTP disconnect did not cancel job"
                                );
                                std::thread::sleep(Duration::from_millis(1));
                            }
                            cancelled.lock().unwrap().take().unwrap().send(()).unwrap();
                            Err::<String, _>(JoshuaError::Cancelled)
                        })
                        .await
                    }
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let mut client = tokio::net::TcpStream::connect(address).await.unwrap();
        client
            .write_all(
                b"POST /transcription HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n",
            )
            .await
            .unwrap();
        timeout(Duration::from_secs(2), started_rx)
            .await
            .unwrap()
            .unwrap();
        drop(client);
        timeout(Duration::from_secs(3), cancelled_rx)
            .await
            .unwrap()
            .unwrap();
        timeout(Duration::from_secs(3), dropped_rx)
            .await
            .unwrap()
            .unwrap();
        let _permit = timeout(Duration::from_secs(2), admission.acquire())
            .await
            .unwrap()
            .unwrap();
        server.abort();
    }
}

#[cfg(test)]
mod tests {
    use super::{
        api_keys_match, names_a_model, ModelManager, ModelRegistry, ServerMetrics, ServerState,
    };
    use crate::EngineOptions;
    use std::sync::Arc;

    #[test]
    fn api_keys_match_accepts_only_the_exact_key() {
        assert!(api_keys_match(b"sekret", b"sekret"));
        assert!(!api_keys_match(b"Sekret", b"sekret"));
        assert!(!api_keys_match(b"sek", b"sekret"));
        assert!(!api_keys_match(b"sekretsekret", b"sekret"));
        assert!(!api_keys_match(b"", b"sekret"));
    }

    #[test]
    fn api_keys_match_handles_an_empty_expected_key() {
        assert!(api_keys_match(b"", b""));
        assert!(!api_keys_match(b"a", b""));
    }

    #[tokio::test]
    async fn an_unloaded_sllm_descriptor_reserves_its_model_name() {
        let dir = std::env::current_dir()
            .unwrap()
            .join(format!(".joshua-sllm-name-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("model.bin"), b"checkpoint").unwrap();
        std::fs::write(
            dir.join("tree.sllm.json"),
            r#"{"format":"sllm","version":1,"kind":"neural","checkpoint":"model.bin"}"#,
        )
        .unwrap();
        let state = Arc::new(ServerState {
            models: ModelRegistry::default(),
            manager: Some(ModelManager {
                model_dir: dir.clone(),
                engine_options: Arc::new(|_| EngineOptions::default()),
                npu_backend: None,
                max_concurrency: None,
                max_output_tokens: None,
                allow_private_pull: false,
                #[cfg(feature = "distributed")]
                workers: Vec::new(),
                #[cfg(feature = "distributed")]
                cluster_key: None,
            }),
            whisper: None,
            api_key: None,
            cors_origins: Vec::new(),
            metrics: Arc::new(ServerMetrics::default()),
            reasoning_format: Default::default(),
            responses: Default::default(),
            allow_runtime_lora: false,
        });

        assert!(matches!(names_a_model(&state, "tree").await, Ok(true)));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn load_model_rejects_standalone_mtp_sidecar_gguf() {
        fn write_str(buf: &mut Vec<u8>, s: &str) {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }
        // Minimal valid GGUF v3 file representing a standalone MTP draft head:
        // general.type = "model", qwen4exp.block_count = 49, but only a
        // blk.48.nextn tensor and no blk.0.* base blocks.
        let mut gguf = Vec::new();
        gguf.extend_from_slice(b"GGUF");
        gguf.extend_from_slice(&3u32.to_le_bytes()); // version
        gguf.extend_from_slice(&1u64.to_le_bytes()); // tensor_count
        gguf.extend_from_slice(&3u64.to_le_bytes()); // kv_count
                                                     // KV 1: general.architecture = "qwen4exp" (type 8 = string)
        write_str(&mut gguf, "general.architecture");
        gguf.extend_from_slice(&8u32.to_le_bytes());
        write_str(&mut gguf, "qwen4exp");
        // KV 2: general.type = "model"
        write_str(&mut gguf, "general.type");
        gguf.extend_from_slice(&8u32.to_le_bytes());
        write_str(&mut gguf, "model");
        // KV 3: qwen4exp.block_count = 49 (type 4 = u32)
        write_str(&mut gguf, "qwen4exp.block_count");
        gguf.extend_from_slice(&4u32.to_le_bytes());
        gguf.extend_from_slice(&49u32.to_le_bytes());
        // Tensor 1: blk.48.nextn.eh_proj.weight (1D [4], F32=0, offset=0)
        write_str(&mut gguf, "blk.48.nextn.eh_proj.weight");
        gguf.extend_from_slice(&1u32.to_le_bytes());
        gguf.extend_from_slice(&4u64.to_le_bytes());
        gguf.extend_from_slice(&0u32.to_le_bytes());
        gguf.extend_from_slice(&0u64.to_le_bytes());
        // Pad to 32-byte alignment + 16 bytes of tensor payload.
        while gguf.len() % 32 != 0 {
            gguf.push(0);
        }
        gguf.extend_from_slice(&[0u8; 16]);

        let dir = std::env::current_dir()
            .unwrap()
            .join(format!(".joshua-mtp-load-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("mtp-draft.gguf"), &gguf).unwrap();

        let state = Arc::new(ServerState {
            models: ModelRegistry::default(),
            manager: Some(ModelManager {
                model_dir: dir.clone(),
                engine_options: Arc::new(|_| EngineOptions::default()),
                npu_backend: None,
                max_concurrency: None,
                max_output_tokens: None,
                allow_private_pull: false,
                #[cfg(feature = "distributed")]
                workers: Vec::new(),
                #[cfg(feature = "distributed")]
                cluster_key: None,
            }),
            whisper: None,
            api_key: None,
            cors_origins: Vec::new(),
            metrics: Arc::new(ServerMetrics::default()),
            reasoning_format: Default::default(),
            responses: Default::default(),
            allow_runtime_lora: false,
        });

        let err = super::models::load_model(
            axum::extract::State(Arc::clone(&state)),
            axum::Json(super::LoadModelRequest {
                model: "mtp-draft.gguf".to_string(),
                ..Default::default()
            }),
        )
        .await
        .expect_err("MTP draft sidecar must be rejected by POST /v1/models/load");
        assert_eq!(err.status(), axum::http::StatusCode::BAD_REQUEST);
        assert!(err.message().contains("MTP"), "{}", err.message());
        assert!(state.models.list().is_empty());

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn check_api_key_takes_either_header_and_any_rotated_key() {
        use super::{check_api_key, ApiKeyRejection};
        use axum::http::{header, HeaderMap};
        let with = |name: header::HeaderName, value: &str| {
            let mut headers = HeaderMap::new();
            headers.insert(name, value.parse().unwrap());
            headers
        };
        let x_api_key = header::HeaderName::from_static("x-api-key");
        for configured in ["old,new", " new ,", "new"] {
            assert_eq!(
                check_api_key(configured, &with(header::AUTHORIZATION, "Bearer new")),
                Ok(())
            );
            assert_eq!(
                check_api_key(configured, &with(header::AUTHORIZATION, "bearer new")),
                Ok(())
            );
            assert_eq!(
                check_api_key(configured, &with(x_api_key.clone(), "new")),
                Ok(())
            );
            assert_eq!(
                check_api_key(configured, &with(header::AUTHORIZATION, "Bearer wrong")),
                Err(ApiKeyRejection::Invalid)
            );
            assert_eq!(
                check_api_key(configured, &with(header::AUTHORIZATION, "Basic new")),
                Err(ApiKeyRejection::Invalid)
            );
            assert_eq!(
                check_api_key(configured, &HeaderMap::new()),
                Err(ApiKeyRejection::Invalid)
            );
        }
        assert_eq!(check_api_key("old,new", &with(x_api_key, "old")), Ok(()));
        assert_eq!(
            check_api_key(" , ", &with(header::AUTHORIZATION, "Bearer ")),
            Err(ApiKeyRejection::Misconfigured)
        );
    }

    use super::{
        AnthropicStreamEmitter, ChatOutput, ChatPiece, ChatStreamEmitter, UsageInfo,
        ANTHROPIC_CALL_IDS, OPENAI_CALL_IDS,
    };
    use crate::engine::{Completion, StopType};
    use crate::reasoning::Split;
    use crate::tools::{ParsedToolCall, ToolCallFormat};
    use serde_json::Value;

    /// Feed `pieces` of answer text (or of reasoning, for pieces starting
    /// `reasoning:`) through the shared chat post-processing in `format`
    /// with tools offered, into `emit`.  Returns the calls it read.
    fn feed(
        format: ToolCallFormat,
        id_prefix: &'static str,
        pieces: &[&str],
        emit: &mut dyn FnMut(ChatPiece<'_>),
    ) -> Vec<ParsedToolCall> {
        let mut output = ChatOutput::new(format, Some(&[]), id_prefix);
        for piece in pieces {
            let split = match piece.strip_prefix("reasoning:") {
                Some(reasoning) => Split {
                    reasoning: reasoning.to_string(),
                    ..Default::default()
                },
                None => Split {
                    content: piece.to_string(),
                    ..Default::default()
                },
            };
            output.push(&split, emit);
        }
        output.finish(emit)
    }

    fn openai_chunks(format: ToolCallFormat, pieces: &[&str], stop_type: StopType) -> Vec<Value> {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut emitter = ChatStreamEmitter::new("chatcmpl-1".into(), "m".into(), tx);
        let calls = feed(format, OPENAI_CALL_IDS, pieces, &mut |piece| {
            emitter.piece(piece, true)
        });
        emitter.finish(
            stop_type.chat_finish_reason(!calls.is_empty()),
            &UsageInfo::default(),
            &Default::default(),
        );
        drop(emitter);
        let mut chunks = Vec::new();
        while let Ok(data) = rx.try_recv() {
            if data != "[DONE]" {
                chunks.push(serde_json::from_str(&data).unwrap());
            }
        }
        chunks
    }

    /// The content and per-call `(id, name, arguments)` a client rebuilds
    /// from OpenAI stream chunks.
    fn openai_rebuild(chunks: &[Value]) -> (String, Vec<(String, String, String)>) {
        let mut content = String::new();
        let mut calls: Vec<(String, String, String)> = Vec::new();
        for chunk in chunks {
            let delta = &chunk["choices"][0]["delta"];
            if let Some(text) = delta["content"].as_str() {
                content.push_str(text);
            }
            for call in delta["tool_calls"].as_array().into_iter().flatten() {
                let index = call["index"].as_u64().unwrap() as usize;
                if index == calls.len() {
                    assert_eq!(call["type"], "function");
                    calls.push((
                        call["id"].as_str().unwrap().to_string(),
                        call["function"]["name"].as_str().unwrap().to_string(),
                        String::new(),
                    ));
                } else {
                    assert!(call.get("id").is_none(), "only the first chunk has the id");
                }
                calls[index]
                    .2
                    .push_str(call["function"]["arguments"].as_str().unwrap());
            }
        }
        (content, calls)
    }

    fn finish_reason(chunks: &[Value]) -> &str {
        chunks.last().unwrap()["choices"][0]["finish_reason"]
            .as_str()
            .unwrap()
    }

    /// Tool calls stream as OpenAI deltas while the model writes them: the
    /// call's id, type and name once, then its arguments in pieces, with no
    /// markup in the content.
    #[test]
    fn openai_stream_sends_tool_call_deltas_as_they_are_generated() {
        let pieces = [
            "Let me look.",
            "<tool_call>\n{\"name\": \"get_",
            "weather\", \"arguments\": {\"ci",
            "ty\": \"Par",
            "is\"}}\n</tool_call>",
        ];
        let chunks = openai_chunks(ToolCallFormat::Generic, &pieces, StopType::Eos);
        let (content, calls) = openai_rebuild(&chunks);
        assert_eq!(content, "Let me look.");
        assert_eq!(calls.len(), 1);
        assert!(calls[0].0.starts_with("call_"));
        assert_eq!(calls[0].1, "get_weather");
        let args: Value = serde_json::from_str(&calls[0].2).unwrap();
        assert_eq!(args, serde_json::json!({"city": "Paris"}));
        // The arguments arrive over several chunks, before the call closes.
        let arg_chunks = chunks
            .iter()
            .filter(|c| c["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"] != "")
            .count();
        assert!(arg_chunks >= 3, "{chunks:?}");
        assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
        assert_eq!(finish_reason(&chunks), "tool_calls");
        for chunk in &chunks {
            let text = chunk["choices"][0]["delta"]["content"]
                .as_str()
                .unwrap_or("");
            assert!(!text.contains('<'), "markup leaked: {text}");
        }
    }

    /// A call cut off by the token cap is still streamed as far as it got,
    /// but the response ends with `length`, not `tool_calls`.
    #[test]
    fn openai_stream_reports_length_for_a_cut_off_call() {
        let pieces = ["<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Pa"];
        let chunks = openai_chunks(ToolCallFormat::Generic, &pieces, StopType::Limit);
        let (_, calls) = openai_rebuild(&chunks);
        assert_eq!(calls.len(), 1);
        assert_eq!(finish_reason(&chunks), "length");
    }

    /// A model's own call ids (Kimi's `functions.name:index`) are reported
    /// as the call ids, since its template expects them back.
    #[test]
    fn openai_stream_keeps_the_model_call_ids() {
        let text = "<|tool_calls_section_begin|><|tool_call_begin|>functions.f:0\
                    <|tool_call_argument_begin|>{\"a\": 1}<|tool_call_end|>\
                    <|tool_call_begin|>functions.g:1<|tool_call_argument_begin|>{}<|tool_call_end|>\
                    <|tool_calls_section_end|>";
        let chunks = openai_chunks(ToolCallFormat::KimiK2, &[text], StopType::Eos);
        let (content, calls) = openai_rebuild(&chunks);
        assert_eq!(content, "");
        assert_eq!(calls.len(), 2);
        assert_eq!(
            (calls[0].0.as_str(), calls[0].1.as_str()),
            ("functions.f:0", "f")
        );
        assert_eq!(
            (calls[1].0.as_str(), calls[1].1.as_str()),
            ("functions.g:1", "g")
        );
    }

    /// Mistral's templates take back only 9-alphanumeric call ids, so those
    /// are the ids minted for a Mistral model's calls, streamed or not.
    #[test]
    fn mistral_calls_get_ids_their_template_accepts() {
        let text = "[TOOL_CALLS][{\"name\": \"f\", \"arguments\": {}}, {\"name\": \"g\", \"arguments\": {}}]";
        let chunks = openai_chunks(ToolCallFormat::Mistral, &[text], StopType::Eos);
        let (_, calls) = openai_rebuild(&chunks);
        assert_eq!(calls.len(), 2);
        for (id, _, _) in &calls {
            assert_eq!(id.len(), 9, "{id}");
            assert!(id.chars().all(|c| c.is_ascii_alphanumeric()), "{id}");
        }
        assert_ne!(calls[0].0, calls[1].0);
        // The calls the stream returns carry the ids it sent.
        let mut sent = Vec::new();
        let returned = feed(
            ToolCallFormat::Mistral,
            ANTHROPIC_CALL_IDS,
            &[text],
            &mut |piece| {
                if let ChatPiece::CallStart { id, .. } = piece {
                    sent.push(id.to_string());
                }
            },
        );
        let returned: Vec<String> = returned.into_iter().map(|c| c.id.unwrap()).collect();
        assert_eq!(returned, sent);
        assert!(sent.iter().all(|id| id.len() == 9));
    }

    #[test]
    fn openai_stream_without_tool_markup_is_plain_content() {
        let chunks = openai_chunks(
            ToolCallFormat::Generic,
            &["Hello", ", world"],
            StopType::Eos,
        );
        let (content, calls) = openai_rebuild(&chunks);
        assert_eq!(content, "Hello, world");
        assert!(calls.is_empty());
        assert_eq!(finish_reason(&chunks), "stop");
    }

    /// No whitespace-only content arrives between two calls.
    #[test]
    fn openai_stream_sends_no_whitespace_between_calls() {
        let pieces = [
            "Let me check both.\n",
            "<tool_call>\n{\"name\": \"a\", \"arguments\": {}}\n</tool_call>",
            "\n",
            "<tool_call>\n{\"name\": \"b\", \"arguments\": {}}\n</tool_call>",
            "\n",
        ];
        let chunks = openai_chunks(ToolCallFormat::Generic, &pieces, StopType::Eos);
        let contents: Vec<&str> = chunks
            .iter()
            .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
            .collect();
        assert_eq!(contents, ["Let me check both.\n"]);
        assert_eq!(openai_rebuild(&chunks).1.len(), 2);
    }

    fn anthropic_events(format: ToolCallFormat, pieces: &[&str]) -> Vec<(String, Value)> {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<(&'static str, String)>();
        let mut emitter = AnthropicStreamEmitter::new("msg_1".into(), "m".into(), tx);
        emitter.message_start(3);
        let calls = feed(format, ANTHROPIC_CALL_IDS, pieces, &mut |piece| {
            emitter.piece(piece)
        });
        emitter.finish(!calls.is_empty(), &Completion::for_tests("", StopType::Eos));
        drop(emitter);
        let mut events = Vec::new();
        while let Ok((event, data)) = rx.try_recv() {
            events.push((event.to_string(), serde_json::from_str(&data).unwrap()));
        }
        events
    }

    /// The content blocks a client rebuilds from Anthropic stream events:
    /// `(type, text or name, input JSON text)`.  Checks that every block
    /// starts, takes deltas and stops in order.
    fn anthropic_rebuild(events: &[(String, Value)]) -> Vec<(String, String, String)> {
        let mut blocks: Vec<(String, String, String)> = Vec::new();
        let mut open = None;
        for (event, data) in events {
            assert_eq!(event.as_str(), data["type"].as_str().unwrap());
            match event.as_str() {
                "content_block_start" => {
                    assert_eq!(open, None, "a block opened inside another");
                    let index = data["index"].as_u64().unwrap() as usize;
                    assert_eq!(index, blocks.len());
                    let block = &data["content_block"];
                    let kind = block["type"].as_str().unwrap().to_string();
                    let name = block["name"].as_str().unwrap_or("").to_string();
                    if kind == "tool_use" {
                        assert!(block["id"].as_str().is_some_and(|id| !id.is_empty()));
                        assert_eq!(block["input"], serde_json::json!({}));
                    }
                    blocks.push((kind, name, String::new()));
                    open = Some(index);
                }
                "content_block_delta" => {
                    let index = data["index"].as_u64().unwrap() as usize;
                    assert_eq!(open, Some(index));
                    let delta = &data["delta"];
                    match delta["type"].as_str().unwrap() {
                        "text_delta" => blocks[index].1.push_str(delta["text"].as_str().unwrap()),
                        "thinking_delta" => blocks[index]
                            .1
                            .push_str(delta["thinking"].as_str().unwrap()),
                        "signature_delta" => assert_eq!(blocks[index].0, "thinking"),
                        "input_json_delta" => blocks[index]
                            .2
                            .push_str(delta["partial_json"].as_str().unwrap()),
                        other => panic!("unexpected delta {other}"),
                    }
                }
                "content_block_stop" => {
                    assert_eq!(open, data["index"].as_u64().map(|i| i as usize));
                    open = None;
                }
                _ => {}
            }
        }
        assert_eq!(open, None, "a block was left open");
        blocks
    }

    /// Anthropic streaming: a thinking block, a text block, then a
    /// `tool_use` block whose input arrives as `input_json_delta`s, then
    /// `stop_reason: tool_use`.
    #[test]
    fn anthropic_stream_sends_tool_use_blocks_as_they_are_generated() {
        let pieces = [
            "reasoning:Add them.",
            "Checking.",
            "<tool_call>\n<function=add>\n<parameter=a>\n2\n</parameter>\n",
            "<parameter=b>\n3\n</parameter>\n</function>\n</tool_call>",
        ];
        let events = anthropic_events(ToolCallFormat::Generic, &pieces);
        let blocks = anthropic_rebuild(&events);
        assert_eq!(blocks.len(), 3);
        assert_eq!(
            (blocks[0].0.as_str(), blocks[0].1.as_str()),
            ("thinking", "Add them.")
        );
        assert_eq!(
            (blocks[1].0.as_str(), blocks[1].1.as_str()),
            ("text", "Checking.")
        );
        assert_eq!(
            (blocks[2].0.as_str(), blocks[2].1.as_str()),
            ("tool_use", "add")
        );
        let (_, start) = events
            .iter()
            .find(|(_, data)| data["content_block"]["type"] == "tool_use")
            .unwrap();
        assert!(start["content_block"]["id"]
            .as_str()
            .unwrap()
            .starts_with("toolu_"));
        let input: Value = serde_json::from_str(&blocks[2].2)
            .unwrap_or_else(|e| panic!("{e}: {} in {events:?}", blocks[2].2));
        assert_eq!(input, serde_json::json!({"a": 2, "b": 3}));
        let input_deltas = events
            .iter()
            .filter(|(_, data)| data["delta"]["type"] == "input_json_delta")
            .count();
        assert!(input_deltas >= 2, "{events:?}");
        let (_, message_delta) = events.iter().find(|(e, _)| e == "message_delta").unwrap();
        assert_eq!(message_delta["delta"]["stop_reason"], "tool_use");
        assert_eq!(events.last().unwrap().0, "message_stop");
    }

    /// Prose after a call opens a new text block; arguments the model
    /// wrote as plain text arrive as one JSON string, as the non-streaming
    /// `tool_use.input` reports them.
    #[test]
    fn anthropic_stream_text_after_a_call_and_plain_text_arguments() {
        let text = "<|tool_calls_section_begin|><|tool_call_begin|>functions.f:0\
                    <|tool_call_argument_begin|>not json<|tool_call_end|><|tool_calls_section_end|> Done.";
        let blocks = anthropic_rebuild(&anthropic_events(ToolCallFormat::KimiK2, &[text]));
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].0, "tool_use");
        assert_eq!(
            serde_json::from_str::<Value>(&blocks[0].2).unwrap(),
            "not json"
        );
        assert_eq!(
            (blocks[1].0.as_str(), blocks[1].1.as_str()),
            ("text", " Done.")
        );
    }

    /// Two calls in a row open no text block between them.
    #[test]
    fn anthropic_stream_opens_no_whitespace_block_between_calls() {
        let pieces = [
            "Let me check both.\n<tool_call>\n{\"name\": \"a\", \"arguments\": {}}\n</tool_call>\n",
            "<tool_call>\n{\"name\": \"b\", \"arguments\": {}}\n</tool_call>",
        ];
        let blocks = anthropic_rebuild(&anthropic_events(ToolCallFormat::Generic, &pieces));
        let kinds: Vec<&str> = blocks.iter().map(|b| b.0.as_str()).collect();
        assert_eq!(kinds, ["text", "tool_use", "tool_use"]);
    }

    #[test]
    fn anthropic_stream_emitter_reports_overloaded_error_and_redacts_sllm_paths() {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut emitter = AnthropicStreamEmitter::new("msg_1".into(), "m".into(), tx);
        let (error_type, message) = super::anthropic_stream_error_parts(
            &crate::JoshuaError::Overloaded("server busy".into()),
        );
        emitter.error_typed(error_type, &message);
        let (event, payload) = rx.try_recv().unwrap();
        assert_eq!(event, "error");
        let body: Value = serde_json::from_str(&payload).unwrap();
        assert_eq!(body["type"], "error");
        assert_eq!(body["error"]["type"], "overloaded_error");
        assert_eq!(body["error"]["message"], "server busy");

        let (error_type, message) =
            super::anthropic_stream_error_parts(&crate::JoshuaError::ModelLoad(
                "cannot start SLLM runner /opt/secret/runner: permission denied".into(),
            ));
        emitter.error_typed(error_type, &message);
        let (event, payload) = rx.try_recv().unwrap();
        assert_eq!(event, "error");
        let body: Value = serde_json::from_str(&payload).unwrap();
        assert_eq!(body["error"]["type"], "model_load_failed");
        assert!(!body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("/opt/secret"));
    }

    #[test]
    fn prometheus_exports_embedding_usage() {
        let metrics = super::ServerMetrics::default();
        metrics.record_embed_tokens(7);
        let text = metrics.prometheus(0, 0, 0);
        assert!(
            text.contains("joshua_embedding_tokens_total 7"),
            "missing embedding counter:\n{text}"
        );
    }

    #[cfg(feature = "distributed")]
    #[test]
    fn workers_stay_claimed_from_load_until_unload_completes() {
        let registry = super::ModelRegistry::default();
        let a: std::net::SocketAddr = "127.0.0.1:7001".parse().unwrap();
        let b: std::net::SocketAddr = "127.0.0.1:7002".parse().unwrap();
        // A load in progress holds its workers against an overlapping load.
        let claim = registry.claim_workers(&[a, b]).unwrap();
        assert!(registry.claim_workers(&[b]).is_err());
        // A failed load releases them.
        drop(claim);
        // A loaded model keeps them until its unload releases them.
        registry.claim_workers(&[a, b]).unwrap().keep();
        assert!(registry.claim_workers(&[a]).is_err());
        registry.release_workers(&[a, b]);
        registry.claim_workers(&[a, b]).unwrap();
    }
}
