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

use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use axum::{
    extract::{Extension, Request, State},
    http::{header, HeaderMap, HeaderValue, StatusCode},
    middleware::{self, Next},
    response::{
        sse::{Event, Sse},
        IntoResponse, Response,
    },
    routing::{delete, get, post},
    Json, Router,
};
use futures_util::stream;
use serde_json::json;
use tokio::net::TcpListener;
use tower_http::cors::{AllowOrigin, Any, CorsLayer};
use uuid::Uuid;

use crate::anthropic::{self, MessagesRequest};
use crate::coordinator::{JobModel, ModelSlots, WorkerCapabilities, WorkerInfo, JOB_OWNER_HEADER, WORKER_PROTOCOL_VERSION};
use crate::engine::{Completion, Engine, EngineOptions, RawPrompt};
use crate::error::JoshuaError;
use crate::model_info::{device_label, GgufFacts, ModelInfo, ModelLimits, Placement};
use crate::reasoning::{ReasoningOutput, Split};
use crate::sampling::SamplingProfile;
use crate::whisper::WhisperEngine;
use crate::tools::{ParsedToolCall, ToolCallFormat, ToolCallStream, ToolEvent};
use crate::types::{
    unix_time, AssistantMessage, ChatChoice, ChatCompletionChunk, ChatCompletionRequest,
    ChatCompletionResponse, ChatMessage, DeltaContent, EmbeddingData, EmbeddingRequest,
    EmbeddingResponse, EmbeddingVector, ErrorResponse, FunctionCallResult, GenerationOptions, ModelCard,
    ModelListResponse, Tool, ToolCall, UsageInfo,
};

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

    fn prometheus(&self, in_flight: usize, max_concurrency: usize, models: usize) -> String {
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
                m.engine.lora_adapters().into_iter().map(move |a| ModelInfo {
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
    fn whisper_info(&self) -> Option<ModelInfo> {
        self.whisper.as_ref().map(|whisper| ModelInfo {
            placement: Some(Placement::on(whisper.device())),
            ..ModelInfo::new(whisper.model_name(), unix_time())
        })
    }
}

pub(crate) fn is_sllm_manifest(path: &Path) -> bool {
    crate::engine::is_sllm_path(path)
}

fn validate_sllm_files(root: &Path, manifest: &Path) -> Result<(), String> {
    crate::sllm::validate_model_files(root, manifest)
}

fn model_stem(file: &Path) -> String {
    if crate::engine::is_sllm_path(file) {
        return file
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("model.sllm.json")
            .strip_suffix(".sllm.json")
            .unwrap_or("model")
            .to_string();
    }
    file.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_string()
}

pub(crate) fn sampling_defaults(
    engine: &Engine,
    profile: SamplingProfile,
) -> crate::sampling::SamplingDefaults {
    engine.sampling_defaults(profile)
}

pub(crate) fn prepare_generation_options(
    engine: &Engine,
    options: &mut GenerationOptions,
) -> Result<(), ApiError> {
    if engine.is_sllm() {
        if options.top_p != 1.0
            || options.top_k != 0
            || options.min_p != 0.0
            || options.repetition_penalty != 1.0
            || options.typical_p != 1.0
            || options.repeat_last_n != 64
            || options.presence_penalty != 0.0
            || options.frequency_penalty != 0.0
            || options.mirostat != 0
            || options.mirostat_tau != 5.0
            || options.mirostat_eta != 0.1
            || options.xtc_probability != 0.0
            || options.xtc_threshold != 0.1
            || !options.stop_sequences.is_empty()
            || options.constraint.is_some()
            || options.logprobs.is_some()
            || options.prompt_logprobs.is_some()
            || options.logprob_sink.is_some()
            || !options.logit_bias.is_empty()
            || options.allowed_token_ids.is_some()
            || !options.bad_words.is_empty()
            || options.truncate_prompt_tokens.is_some()
            || options.lora.is_some()
            || options.adapters.is_some()
            || options.chat_template.is_some()
            || !options.chat_template_kwargs.is_empty()
            || options.continue_final_message.is_some()
            || !options.add_generation_prompt
            || options.reasoning_budget.is_some()
            || options.reasoning_budget_message.is_some()
            || options
                .context_window
                .is_some_and(|window| window != engine.n_ctx())
        {
            return Err(ApiError::bad_request(
                "SLLM does not support token-level sampling, prompt, context or template controls",
            ));
        }
        options.max_tokens = options.max_tokens.min(engine.max_output_tokens());
    }
    Ok(())
}

pub(crate) fn validate_sllm_chat(
    messages: &[ChatMessage],
    tools: Option<&[Tool]>,
) -> Result<(), ApiError> {
    if tools.is_some_and(|tools| !tools.is_empty()) {
        return Err(ApiError::bad_request(
            "SLLM models do not support tools or tool calls",
        ));
    }
    if messages.iter().any(|message| {
        !matches!(
            message.role.as_str(),
            "system" | "developer" | "user" | "assistant"
        ) || message
            .images
            .as_ref()
            .is_some_and(|images| !images.is_empty())
            || message.name.is_some()
            || message.tool_calls.as_ref().is_some_and(|calls| {
                !calls.is_null() && !calls.as_array().is_some_and(Vec::is_empty)
            })
            || message.tool_call_id.is_some()
            || message.reasoning_content.is_some()
    }) {
        return Err(ApiError::bad_request(
            "SLLM supports only system, developer, user and assistant text messages",
        ));
    }
    Ok(())
}

fn discover_model_files(dir: &Path) -> Vec<PathBuf> {
    fn collect_sllm(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
        if depth > 2 {
            return;
        }
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            if kind.is_symlink() || entry.file_name().to_string_lossy().starts_with('.') {
                continue;
            }
            let path = entry.path();
            if kind.is_dir() {
                collect_sllm(&path, depth + 1, out);
            } else if kind.is_file() && crate::engine::is_sllm_path(&path) {
                out.push(path);
            }
        }
    }
    let mut files = crate::model_info::discover_gguf(dir);
    collect_sllm(dir, 0, &mut files);
    files.sort();
    files
}

/// [`ServerState::inventory`], built off the async runtime: a file in the
/// model directory is described by reading its header.
pub(crate) async fn inventory(state: &AppState) -> Result<Vec<ModelInfo>, ApiError> {
    let state = Arc::clone(state);
    tokio::task::spawn_blocking(move || state.inventory())
        .await
        .map_err(|e| ApiError::internal(e.to_string()))
}

// ─── Model registry ─────────────────────────────────────────────────────────

/// A loaded model and where it runs.
#[derive(Clone)]
pub struct LoadedModel {
    pub embedding_job: JobModel,
    pub id: String,
    pub engine: Arc<Engine>,
    /// Workers holding its pipeline stages; empty for a local model.
    pub workers: Vec<std::net::SocketAddr>,
    /// Each worker's layer range, in worker order.
    pub stages: Vec<(usize, usize)>,
    pub created: u64,
}

impl LoadedModel {
    /// What `/v1/models` reports about this model.
    pub fn info(&self) -> ModelInfo {
        let mut info = ModelInfo::of_engine(&self.id, self.created, &self.engine);
        if let Some(placement) = &mut info.placement {
            placement.workers = self.workers.iter().map(|w| w.to_string()).collect();
            placement.stages = self.stages.clone();
        }
        info
    }
}

/// The models a server answers for, by id.
#[derive(Default)]
pub struct ModelRegistry {
    models: RwLock<Vec<LoadedModel>>,
    /// Ids being loaded, so concurrent loads of one id cannot both run.
    loading: Mutex<Vec<String>>,
    /// Gates serialising request-initiated loads of one id: requests that name
    /// a model the directory lists wait for its one load instead of failing.
    /// An entry is created the first time a request names that id.
    load_gates: Mutex<std::collections::HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
    /// Workers claimed by a model being loaded, loaded, or being unloaded.
    /// A worker serves one controller connection at a time, so a claim
    /// lasts until the model's pipeline has released it.
    workers: Mutex<Vec<std::net::SocketAddr>>,
}

impl ModelRegistry {
    /// A registry holding `engine` under its model name.
    pub fn with_model(engine: Arc<Engine>) -> Self {
        let id = engine.model_name().to_string();
        Self::with_model_named(engine, id)
    }

    /// A registry holding `engine` under `id`, which may differ from the
    /// engine's model name (its file stem): a directory server starts on a
    /// model under the id `/v1/models` lists its file by (`qwen3-8b`, or
    /// `a/model.gguf` when another file shares its stem), so the list and the
    /// served id agree.
    pub fn with_model_named(engine: Arc<Engine>, id: impl Into<String>) -> Self {
        let registry = Self::default();
        let id = id.into();
        registry.models.write().expect("fresh lock").push(LoadedModel {
            embedding_job: embedding_job(&engine, &id),
            id,
            engine,
            workers: Vec::new(),
            stages: Vec::new(),
            created: unix_time(),
        });
        registry
    }

    pub fn list(&self) -> Vec<LoadedModel> {
        self.models.read().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// The model a request names. With a single model loaded, any name
    /// selects it, as when a server only ever held one model, unless
    /// `names_another` says the name belongs to a model that is not loaded.
    /// Returns the model's id and engine.
    pub fn resolve(
        &self,
        requested: &str,
        names_another: impl FnOnce(&str) -> bool,
    ) -> Result<(String, Arc<Engine>), ApiError> {
        let only = {
            let models = self.models.read().unwrap_or_else(|p| p.into_inner());
            if let Some(model) = models.iter().find(|m| m.id == requested) {
                return Ok((model.id.clone(), Arc::clone(&model.engine)));
            }
            match models.as_slice() {
                [only] => (only.id.clone(), Arc::clone(&only.engine)),
                [] => {
                    return Err(ApiError::new(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "no model is loaded; load one with POST /v1/models/load",
                        "model_not_loaded",
                    ))
                }
                _ => {
                    return Err(ApiError::model_not_found(format!(
                        "model '{requested}' is not loaded"
                    )))
                }
            }
        };
        // Asked after the lock is released: the answer may list the models.
        if names_another(requested) {
            return Err(ApiError::model_not_found(format!(
                "model '{requested}' is not loaded; load it with POST /v1/models/load"
            )));
        }
        Ok(only)
    }

    /// The loaded model with a LoRA adapter named `name`: its engine and
    /// the adapter's id.  Names are unique across models (see
    /// [`crate::lora_api::vllm_load`]).  A model's own id is never an adapter's name here:
    /// callers look models up first.
    pub(crate) fn adapter(&self, name: &str) -> Option<(Arc<Engine>, usize)> {
        let models = self.models.read().unwrap_or_else(|p| p.into_inner());
        models
            .iter()
            .find_map(|m| m.engine.lora_id(name).map(|id| (Arc::clone(&m.engine), id)))
    }

    /// The loaded model with exactly this id, if it is loaded.
    fn loaded(&self, id: &str) -> Option<(String, Arc<Engine>)> {
        let models = self.models.read().unwrap_or_else(|p| p.into_inner());
        models
            .iter()
            .find(|m| m.id == id)
            .map(|m| (m.id.clone(), Arc::clone(&m.engine)))
    }

    /// The gate serialising request-initiated loads of `id`.
    fn load_gate(&self, id: &str) -> Arc<tokio::sync::Mutex<()>> {
        let mut gates = self.load_gates.lock().unwrap_or_else(|p| p.into_inner());
        Arc::clone(gates.entry(id.to_string()).or_default())
    }

    /// Reserve `id` for a load; dropping the guard releases it.
    fn reserve(&self, id: &str) -> Result<LoadGuard<'_>, ApiError> {
        let mut loading = self.loading.lock().unwrap_or_else(|p| p.into_inner());
        let loaded = self
            .models
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .any(|m| m.id == id);
        if loaded || loading.iter().any(|l| l == id) {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                format!("model '{id}' is already loaded or loading"),
                "model_exists",
            ));
        }
        loading.push(id.to_string());
        Ok(LoadGuard {
            registry: self,
            id: id.to_string(),
        })
    }

    /// Remove a model. Requests already running on it finish first; its
    /// memory (and, for a pipeline, its workers) is released after them.
    pub fn remove(&self, id: &str) -> Option<LoadedModel> {
        let mut models = self.models.write().unwrap_or_else(|p| p.into_inner());
        let index = models.iter().position(|m| m.id == id)?;
        Some(models.remove(index))
    }

    /// Claim `workers` for a load, failing if any is claimed already.
    /// Dropping the claim releases them unless it is kept.
    #[cfg(feature = "distributed")]
    fn claim_workers(&self, workers: &[std::net::SocketAddr]) -> crate::Result<WorkerClaim<'_>> {
        let mut claimed = self.workers.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(w) = workers.iter().find(|w| claimed.contains(w)) {
            return Err(crate::JoshuaError::InvalidRequest(format!(
                "worker {w} is in use by another model; unload it first"
            )));
        }
        claimed.extend_from_slice(workers);
        Ok(WorkerClaim {
            registry: self,
            workers: workers.to_vec(),
        })
    }

    /// Release workers a fully unloaded model held.
    fn release_workers(&self, workers: &[std::net::SocketAddr]) {
        self.workers
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .retain(|w| !workers.contains(w));
    }
}

#[cfg(feature = "distributed")]
struct WorkerClaim<'a> {
    registry: &'a ModelRegistry,
    workers: Vec<std::net::SocketAddr>,
}

#[cfg(feature = "distributed")]
impl WorkerClaim<'_> {
    /// Keep the workers claimed; unloading the model releases them.
    fn keep(mut self) {
        self.workers.clear();
    }
}

#[cfg(feature = "distributed")]
impl Drop for WorkerClaim<'_> {
    fn drop(&mut self) {
        self.registry.release_workers(&self.workers);
    }
}

struct LoadGuard<'a> {
    registry: &'a ModelRegistry,
    id: String,
}

impl LoadGuard<'_> {
    fn finish(self, model: LoadedModel) {
        self.registry
            .models
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .push(model);
    }
}

impl Drop for LoadGuard<'_> {
    fn drop(&mut self) {
        self.registry
            .loading
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .retain(|l| *l != self.id);
    }
}

/// What `/v1/models/load` may load and how.
pub struct ModelManager {
    /// Load requests name model files relative to this directory and cannot
    /// leave it.
    pub model_dir: PathBuf,
    /// Settings for a model run on this host, given its file (so defaults
    /// can depend on its size).
    pub engine_options: Arc<dyn Fn(&Path) -> EngineOptions + Send + Sync>,
    /// NPU backend attached to models run on this host, as at startup.
    pub npu_backend: Option<Arc<dyn crate::npu::NpuBackend>>,
    pub max_concurrency: Option<usize>,
    pub max_output_tokens: Option<u32>,
    /// Whether Ollama's `/api/pull` may fetch from this host, its private
    /// networks and link-local addresses (`--allow-private-pull`); off, it
    /// reaches public addresses only.
    pub allow_private_pull: bool,
    /// Workers started without a model that this controller may place
    /// models on.
    #[cfg(feature = "distributed")]
    pub workers: Vec<std::net::SocketAddr>,
    /// Shared key authenticating this controller to its workers.
    #[cfg(feature = "distributed")]
    pub cluster_key: Option<Vec<u8>>,
}

/// `POST /v1/models/load` request body.
#[derive(Debug, Default, serde::Deserialize)]
pub struct LoadModelRequest {
    /// GGUF file (or a directory holding one) under the model directory,
    /// or the id `/v1/models` lists a file there by.
    pub model: String,
    /// Name to serve it under; defaults to the id `/v1/models` lists the
    /// file by (its file stem unless that is ambiguous).  Another model
    /// file's path in the directory (`a/model.gguf`) is refused.
    #[serde(default)]
    pub id: Option<String>,
    /// Run the model on this host even when workers are configured.
    #[serde(default)]
    pub local: bool,
    /// Configured workers to place the model on; defaults to all of them.
    #[serde(default)]
    pub workers: Option<Vec<std::net::SocketAddr>>,
    /// Exclusive layer ends per worker; defaults to splitting by free memory.
    #[serde(default)]
    pub ends: Option<Vec<usize>>,
    /// Context window; defaults to the server's `--n-ctx` and overrides it
    /// for this model (on workers, no more than the model's trained context).
    #[serde(default)]
    pub n_ctx: Option<usize>,
    /// Concurrent remote sessions the workers reserve KV for; defaults to one.
    #[serde(default)]
    pub sessions: Option<usize>,
    /// Prompt tokens per pipeline step.
    #[serde(default)]
    pub chunk: Option<usize>,
}

/// `POST /v1/models/unload` request body.
#[derive(Debug, serde::Deserialize)]
pub struct UnloadModelRequest {
    pub id: String,
}

impl ModelManager {
    /// The directory's GGUFs and SLLM descriptors (two levels deep) that no
    /// model in `loaded` was loaded from, each under the id the inventory lists it by: its
    /// file stem or, when another file in the directory has the same stem
    /// (or a loaded model has it as its id), its path in the directory
    /// ([`Self::path_id`], `b/model.gguf`).  So loading one file does not
    /// change another's id, unless the load takes that file's stem as its
    /// id.  `POST /v1/models/load` takes either as `model`, and refuses
    /// another file's path as an `id`.  Left out: files a load would refuse (a symlink leading out of the
    /// directory), a second link to one file, and a file whose path a
    /// loaded model has as its id (it was loaded before the file appeared):
    /// no two entries share an id, so each id answers for its own entry.
    /// Only the directory is read, never a header: a request's model name
    /// is checked against these ids, and the inventory, off the async
    /// runtime, leaves out the GGUFs that are not models on their own.
    pub fn unloaded(&self, loaded: &[LoadedModel]) -> Vec<(String, PathBuf)> {
        let Ok(root) = self.model_dir.canonicalize() else {
            return Vec::new();
        };
        let mut targets = std::collections::HashSet::new();
        let files: Vec<(PathBuf, PathBuf)> = discover_model_files(&self.model_dir)
            .into_iter()
            .filter_map(|file| {
                let target = file.canonicalize().ok()?;
                let confined = target.starts_with(&root)
                    && (!is_sllm_manifest(&file) || validate_sllm_files(&root, &file).is_ok());
                (confined && targets.insert(target.clone())).then_some((file, target))
            })
            .collect();
        let stem = model_stem;
        let mut stems = std::collections::HashMap::<String, usize>::new();
        for (file, _) in &files {
            *stems.entry(stem(file)).or_default() += 1;
        }
        let loaded_from: Vec<PathBuf> = loaded
            .iter()
            .filter_map(|m| m.engine.model_path().canonicalize().ok())
            .collect();
        let taken = |id: &str| loaded.iter().any(|m| m.id == id);
        files
            .into_iter()
            .filter(|(_, target)| !loaded_from.contains(target))
            .filter_map(|(file, _)| {
                let stem = stem(&file);
                let id = if stems[&stem] > 1 || taken(&stem) {
                    self.path_id(&file)
                } else {
                    stem
                };
                (!taken(&id)).then_some((id, file))
            })
            .collect()
    }

    /// `file`'s path in the model directory, as an id: `b/model.gguf`.
    fn path_id(&self, file: &Path) -> String {
        let relative = file.strip_prefix(&self.model_dir).unwrap_or(file);
        let parts: Vec<_> = relative.iter().map(|part| part.to_string_lossy()).collect();
        parts.join("/")
    }

    /// The id the inventory lists `file` by, if it is a file of this model
    /// directory: the same choice [`Self::unloaded`] makes — its stem, or its
    /// path in the directory when another file shares that stem.
    pub fn inventory_id(&self, file: &Path) -> Option<String> {
        let target = file.canonicalize().ok()?;
        self.unloaded(&[])
            .into_iter()
            .find(|(_, path)| path.canonicalize().is_ok_and(|path| path == target))
            .map(|(id, _)| id)
    }

    /// Whether `id` is the path ([`Self::path_id`]) of a model the directory
    /// lists other than `target` (a canonical path).  A file is listed by its
    /// path once its stem is taken, so a load cannot take another listed
    /// file's path as its id: that file's id would answer with this model.
    /// Files the inventory leaves out (a link leading out of the directory,
    /// a GGUF that is not a model on its own) reserve nothing.  Reads the
    /// header of a file whose path is `id`, so call it off the async runtime.
    fn names_another_file(&self, id: &str, target: Option<&Path>) -> bool {
        let Ok(root) = self.model_dir.canonicalize() else {
            return false;
        };
        discover_model_files(&self.model_dir)
            .iter()
            .filter(|file| self.path_id(file) == id)
            .any(|file| {
                file.canonicalize()
                    .is_ok_and(|real| real.starts_with(&root) && Some(real.as_path()) != target)
                    && if is_sllm_manifest(file) {
                        validate_sllm_files(&root, file).is_ok()
                    } else {
                        GgufFacts::read(file)
                            .ok()
                            .is_none_or(|facts| facts.is_model())
                    }
            })
    }

    /// Resolve a requested model inside `model_dir`.
    fn resolve_path(&self, requested: &str) -> Result<PathBuf, ApiError> {
        let not_found = || {
            ApiError::model_not_found(format!(
                "model '{requested}' was not found in the model directory"
            ))
        };
        let root = self
            .model_dir
            .canonicalize()
            .map_err(|e| ApiError::internal(format!("model directory: {e}")))?;
        let inside = |path: &Path| -> Result<PathBuf, ApiError> {
            // Resolve symlinks first, so none can lead outside the root.
            let path = path.canonicalize().map_err(|_| not_found())?;
            if path.starts_with(&root) {
                Ok(path)
            } else {
                Err(not_found())
            }
        };
        let path = inside(&root.join(requested))?;
        if path.is_dir() {
            // The file picked inside a directory may itself be a symlink:
            // its target must stay inside the root, but the engine gets the
            // link so it finds the tokenizer beside it.
            let file = crate::engine::find_model_in_dir(&path).map_err(|error| {
                if error.to_string().contains("ambiguous model directory") {
                    ApiError::bad_request(error.to_string())
                } else {
                    not_found()
                }
            })?;
            inside(&file)?;
            Ok(file)
        } else {
            Ok(path)
        }
    }

    /// Load the model described by `req` (blocking).
    /// Workers it places the model on are claimed in `registry`.
    fn load(
        &self,
        req: &LoadModelRequest,
        path: &Path,
        id: String,
        #[cfg_attr(not(feature = "distributed"), allow(unused_variables))] registry: &ModelRegistry,
    ) -> crate::Result<LoadedModel> {
        let is_sllm = is_sllm_manifest(path);
        if is_sllm && self.on_workers(req) {
            return Err(crate::JoshuaError::InvalidRequest(
                "SLLM models cannot be placed on remote workers; set local: true".into(),
            ));
        }
        if is_sllm
            && (req.workers.is_some()
                || req.ends.is_some()
                || req.sessions.is_some()
                || req.chunk.is_some()
                || req.n_ctx.is_some())
        {
            return Err(crate::JoshuaError::InvalidRequest(
                "SLLM models support local loading without context or distributed overrides".into(),
            ));
        }
        if is_sllm {
            let root = self.model_dir.canonicalize()?;
            validate_sllm_files(&root, path).map_err(crate::JoshuaError::InvalidRequest)?;
        }
        let n_ctx = req
            .n_ctx
            .map(|n_ctx| {
                u32::try_from(n_ctx)
                    .map_err(|_| crate::JoshuaError::InvalidRequest("n_ctx too large".into()))
            })
            .transpose()?;
        #[cfg(feature = "distributed")]
        if self.on_workers(req) {
            return self.load_distributed(req, n_ctx, path, id, registry);
        }
        if req.workers.is_some() || req.ends.is_some() {
            return Err(crate::JoshuaError::InvalidRequest(
                "this server has no workers configured; omit 'workers' and 'ends'".into(),
            ));
        }
        let mut options = (self.engine_options)(path);
        options.n_ctx = Self::load_context(&options, n_ctx, None, false);
        let mut engine = Engine::with_options(path, options)?;
        if is_sllm {
            engine = engine.with_model_directory(&self.model_dir)?;
        } else if let Some(backend) = &self.npu_backend {
            engine = engine.with_npu_backend(Arc::clone(backend));
        }
        let engine = self.finish_engine(engine);
        Ok(LoadedModel {
            embedding_job: embedding_job(&engine, &id),
            id,
            engine: Arc::new(engine),
            workers: Vec::new(),
            stages: Vec::new(),
            created: unix_time(),
        })
    }

    /// Whether `req` places the model on workers rather than on this host.
    #[cfg(feature = "distributed")]
    fn on_workers(&self, req: &LoadModelRequest) -> bool {
        !req.local && (req.workers.is_some() || !self.workers.is_empty())
    }

    /// Whether `req` places the model on workers rather than on this host.
    #[cfg(not(feature = "distributed"))]
    fn on_workers(&self, _req: &LoadModelRequest) -> bool {
        false
    }

    /// The context window a load gives a model trained with `n_ctx_train`:
    /// the load's own `n_ctx`, else the server's `--n-ctx` in `options`;
    /// placed on workers, no more than `n_ctx_train`.  Every load, and
    /// [`Self::default_limits`], sizes the context here.
    fn load_context(
        options: &EngineOptions,
        n_ctx: Option<u32>,
        n_ctx_train: Option<u32>,
        on_workers: bool,
    ) -> u32 {
        let context = crate::engine::resolve_n_ctx(n_ctx.unwrap_or(options.n_ctx));
        match n_ctx_train {
            Some(trained) if on_workers => context.min(trained),
            _ => context,
        }
    }

    fn finish_engine(&self, mut engine: Engine) -> Engine {
        if let Some(max) = self.max_concurrency {
            engine = engine.with_max_concurrency(max);
        }
        if let Some(max) = self.max_output_tokens {
            engine = engine.with_max_output_tokens(max);
        }
        engine
    }

    /// The limits a load of `path` that names nothing else gives the
    /// model, as [`Self::load`] sets them: the context from
    /// [`Self::load_context`] and the output cap from
    /// `--max-output-tokens` ([`crate::engine::output_cap`]).
    pub fn default_limits(&self, path: &Path, facts: Option<&GgufFacts>) -> ModelLimits {
        let n_ctx_train = facts.and_then(|f| f.n_ctx_train);
        // Only the context is read here.  The options also settle (and log)
        // the file's page-cache plan, which is a load's business, not a
        // listing's: keep that out of the log on every `/v1/models`.
        let options =
            tracing::subscriber::with_default(tracing::subscriber::NoSubscriber::default(), || {
                (self.engine_options)(path)
            });
        let on_workers = self.on_workers(&LoadModelRequest::default());
        let context = Self::load_context(&options, None, n_ctx_train, on_workers);
        let output_cap = crate::engine::output_cap(self.max_output_tokens);
        ModelLimits::new(context, n_ctx_train, output_cap)
    }

    /// Place the model on workers: they receive only their stages, from this
    /// controller, and this host keeps just the tokenizer and sampling.
    /// `n_ctx` is the load's own context window, if it names one.
    #[cfg(feature = "distributed")]
    fn load_distributed(
        &self,
        req: &LoadModelRequest,
        n_ctx: Option<u32>,
        path: &Path,
        id: String,
        registry: &ModelRegistry,
    ) -> crate::Result<LoadedModel> {
        use crate::distributed::{
            pipeline::{Deployment, Limits, Pipeline},
            remote::PipelineBackend,
        };
        use crate::JoshuaError::{InvalidRequest, ModelLoad};
        let key = self.cluster_key.as_deref().ok_or_else(|| {
            InvalidRequest("set JOSHUA_CLUSTER_KEY on the controller to use workers".into())
        })?;
        let workers = match &req.workers {
            Some(workers) => {
                if let Some(w) = workers.iter().find(|w| !self.workers.contains(w)) {
                    return Err(InvalidRequest(format!("{w} is not a configured worker")));
                }
                workers.clone()
            }
            None => self.workers.clone(),
        };
        if workers.is_empty() {
            return Err(InvalidRequest("no workers to place the model on".into()));
        }
        // A worker holds one model at a time and serves one controller.
        let claim = registry.claim_workers(&workers)?;
        let facts = GgufFacts::read(path)?;
        let model_ctx = facts.n_ctx_train.ok_or_else(|| {
            let arch = facts.architecture.as_deref().unwrap_or_default();
            ModelLoad(format!(
                "{arch}: missing GGUF metadata key `{arch}.context_length`"
            ))
        })?;
        let defaults = Limits::default();
        let server = (self.engine_options)(path);
        let context = Self::load_context(&server, n_ctx, Some(model_ctx), true) as usize;
        let limits = Limits {
            context,
            chunk: req.chunk.unwrap_or(defaults.chunk).min(context),
            sessions: req.sessions.unwrap_or(defaults.sessions),
            ..defaults
        };
        // The controller maps the file only to tokenize and to read slices;
        // nothing is prefetched or loaded for compute here.  It renders the
        // chat, samples and reads tool calls, so the server's template,
        // sampling and tool-call parser flags apply.
        let options = EngineOptions::with_n_ctx(context as u32)
            .backend(crate::engine::ComputeBackend::Cpu)
            .lazy_weights(true)
            .prefill_chunk(limits.chunk)
            .sampling(server.sampling)
            .chat_template(server.chat_template)
            .trust_request_chat_template(server.trust_request_chat_template)
            .tool_call_parser(server.tool_call_parser);
        let engine = Engine::with_options(path, options)?;
        let pipeline = Pipeline::deploy(
            path,
            &workers,
            key,
            Deployment {
                ends: req.ends.clone(),
                limits,
            },
        )
        .map_err(|e| ModelLoad(format!("placing the model on workers: {e:#}")))?;
        let stages = pipeline
            .plan()
            .stages
            .iter()
            .map(|s| (s.start, s.end))
            .collect();
        let backend = PipelineBackend::new(pipeline);
        let capacity = backend.capacity();
        let engine = self
            .finish_engine(engine)
            .with_remote_backend(Arc::new(backend), capacity);
        claim.keep();
        Ok(LoadedModel {
            embedding_job: embedding_job(&engine, &id),
            id,
            engine: Arc::new(engine),
            workers,
            stages,
            created: unix_time(),
        })
    }
}

/// Map a model-load failure to the error a caller sees.
///
/// A load the caller asked for reports its cause (`UNPROCESSABLE_ENTITY` with
/// the engine's own message); anything else is an internal failure.
fn load_failure(err: crate::JoshuaError) -> ApiError {
    match err {
        crate::JoshuaError::ModelLoad(msg) => {
            ApiError::new(StatusCode::UNPROCESSABLE_ENTITY, msg, "model_load_failed")
        }
        e => ApiError::from(e),
    }
}

/// Load `req`'s model file, already resolved to `path`, as `id`.
///
/// `target` is `path` canonicalised when the caller has it: the id may not be
/// another listed file's path (see [`ModelManager::names_another_file`]), which
/// needs a header read and so stays inside the blocking load.
///
/// The reservation in `state.models` keeps any other load of the same id out
/// while this one runs, and the caller gets the loaded model back to answer
/// with (dropping its engine releases the weights).
async fn load_model_file(
    state: &AppState,
    req: LoadModelRequest,
    path: PathBuf,
    id: String,
    target: Option<PathBuf>,
) -> Result<LoadedModel, ApiError> {
    let state = Arc::clone(state);
    tokio::task::spawn_blocking(move || {
        let manager = manager(&state)?;
        if manager.names_another_file(&id, target.as_deref()) {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                format!("id '{id}' is the path of another model file in the model directory"),
                "model_exists",
            ));
        }
        let guard = state.models.reserve(&id)?;
        tracing::info!(model = %id, path = %path.display(), "loading model");
        let model = manager
            .load(&req, &path, id, &state.models)
            .map_err(load_failure)?;
        guard.finish(model.clone());
        Ok::<_, ApiError>(model)
    })
    .await
    .map_err(|e| ApiError::internal(e.to_string()))?
}

/// `POST /v1/models/load`'s answer: the model's `/v1/models` entry, with
/// its workers and stages also at the top level, where they have always
/// been.
fn model_json(model: &LoadedModel) -> serde_json::Value {
    let mut body = json!(model.info().card());
    let workers: Vec<String> = model.workers.iter().map(|w| w.to_string()).collect();
    body["workers"] = json!(workers);
    body["stages"] = json!(model.stages);
    body
}

/// The engine for the model `requested` names, loading it on first use.
///
/// A `--model-dir` server lists every valid model in its directory, so the
/// directory is the model store: a request selects a model by naming it, and
/// the first request for one that is not loaded maps it in — no
/// `POST /v1/models/load` needed first.  Loads of one id are serialised by
/// [`ModelRegistry::load_gate`], which `POST /v1/models/unload` holds across its
/// whole wait: a burst of requests for a cold model shares its single load and
/// a reload cannot overlap the model it replaces.
///
/// A name the directory does not list keeps the registry's own diagnosis,
/// which reports what *is* loaded ([`ModelRegistry::resolve`]).
pub(crate) async fn select_model(
    state: &AppState,
    requested: &str,
) -> Result<(String, Arc<Engine>), ApiError> {
    let unselected = match state.resolve(requested) {
        Ok(found) => return Ok(found),
        Err(e) => e,
    };
    // Only a file the inventory lists is loadable here.
    let requested = requested.trim();
    let Some((id, path)) = state
        .unloaded()
        .into_iter()
        .find(|(id, _)| id == requested)
    else {
        return Err(unselected);
    };
    // Every GGUF in the directory is listed by `unloaded`, but `/v1/models`
    // leaves out the ones that are not models on their own (an adapter, a
    // projector, an importance matrix).  Loading one would answer a bad name
    // with an engine error, so those stay on the unknown-model path.
    let is_model = if is_sllm_manifest(&path) {
        let root = manager(state)?
            .model_dir
            .canonicalize()
            .map_err(|e| ApiError::internal(format!("model directory: {e}")))?;
        let manifest = path.clone();
        tokio::task::spawn_blocking(move || validate_sllm_files(&root, &manifest).is_ok())
            .await
            .map_err(|e| ApiError::internal(e.to_string()))?
    } else {
        is_model_file(&path).await?
    };
    if !is_model {
        return Err(unselected);
    }
    let gate = state.models.load_gate(&id);
    let _held = gate.lock().await;
    // An unload of this id holds the same gate until the old engine is gone, so
    // by now the id is free; and a load that finished while this one waited is
    // reused rather than repeated.
    if let Some(found) = state.models.loaded(&id) {
        return Ok(found);
    }
    // Loading is logged by `load_model_file` with the file it maps; this says
    // why the load happened.
    tracing::info!(model = %id, "loading the model a request named");
    let target = path.canonicalize().ok();
    let model = load_model_file(
        state,
        LoadModelRequest {
            model: id.clone(),
            ..Default::default()
        },
        path,
        id.clone(),
        target,
    )
    .await?;
    Ok((model.id, Arc::clone(&model.engine)))
}

/// What a generation request runs: a loaded model, or (vLLM's
/// adapter-named models) one of its LoRA adapters on it.
pub(crate) struct Selected {
    /// The name to answer under: the model's id, or the adapter's name.
    pub model: String,
    pub engine: Arc<Engine>,
    /// The adapter the request named, which it runs at scale 1 unless it
    /// sends its own `lora` list.
    pub adapter: Option<usize>,
}

impl Selected {
    /// Run `options` with the named adapter (see [`Self::adapter`]).
    pub fn apply(&self, options: &mut GenerationOptions) {
        if let (Some(id), None) = (self.adapter, &options.lora) {
            options.lora = Some(vec![crate::types::LoraScale { id, scale: 1.0 }]);
        }
    }
}

/// [`select_model`], where the name may also be a loaded LoRA adapter's, as
/// vLLM serves each adapter as a model of its own.  A model id wins over an
/// adapter of the same name.
pub(crate) async fn select_generation(
    state: &AppState,
    requested: &str,
) -> Result<Selected, ApiError> {
    let name = requested.trim();
    // A model's id (loaded, or a model-directory model a request may load)
    // wins over an adapter's name.
    if let Some((engine, id)) = state.models.adapter(name) {
        if !names_a_model(state, name).await? {
            return Ok(Selected {
                model: name.to_string(),
                engine,
                adapter: Some(id),
            });
        }
    }
    if let Some(created) = state.adapter_model(name) {
        if !names_a_model(state, name).await? {
            return load_adapter_model(state, created).await;
        }
    }
    let (model, engine) = select_model(state, requested).await?;
    Ok(Selected {
        model,
        engine,
        adapter: None,
    })
}

/// Select an adapter model Ollama's create made: load its base (as a
/// request naming the base would) and then its adapter, at server-wide
/// scale 0 so it runs only for requests naming it.
async fn load_adapter_model(
    state: &AppState,
    created: crate::ollama_pull::AdapterModel,
) -> Result<Selected, ApiError> {
    let (_, engine) = select_model(state, &created.base).await.map_err(|e| {
        let status = e.into_response().status();
        ApiError::new(
            status,
            format!("model '{}' runs on '{}', which cannot be loaded", created.name, created.base),
            "model_not_found",
        )
    })?;
    // Serialised with the runtime routes, so one name is loaded once.
    let _serial = crate::lora_api::RUNTIME_LOADS.lock().await;
    if let Some((engine, id)) = state.models.adapter(&created.name) {
        return Ok(Selected { model: created.name, engine, adapter: Some(id) });
    }
    let loaded = tokio::task::spawn_blocking({
        let engine = Arc::clone(&engine);
        let (path, name) = (created.path.clone(), created.name.clone());
        move || engine.load_lora(&path, Some(&name), 0.0)
    })
    .await
    .map_err(|e| ApiError::internal(e.to_string()))?
    .map_err(|e| match e {
        crate::JoshuaError::ModelLoad(msg) | crate::JoshuaError::InvalidRequest(msg) => {
            ApiError::bad_request(format!(
                "model '{}': its adapter does not load on '{}': {msg}",
                created.name, created.base
            ))
        }
        e => ApiError::from(e),
    })?;
    Ok(Selected { model: created.name, engine, adapter: Some(loaded.id) })
}

/// Whether `name` is a model's id: a loaded model's, or that of a
/// model-directory file that is a model on its own ([`select_model`] would
/// load it).  A directory GGUF that is not a model (an adapter, a
/// projector) reserves no name.  Reads that file's header, off the runtime.
pub(crate) async fn names_a_model(state: &AppState, name: &str) -> Result<bool, ApiError> {
    if state.models.loaded(name).is_some() {
        return Ok(true);
    }
    match state.unloaded().into_iter().find(|(id, _)| id == name) {
        Some((_, path)) if is_sllm_manifest(&path) => Ok(true),
        Some((_, path)) => is_model_file(&path).await,
        None => Ok(false),
    }
}

/// Whether `name` identifies an SLLM model, loaded or discovered in the
/// managed model directory. Unlike `names_a_model`, this does not inspect GGUF
/// headers or load an unloaded model.
pub(crate) fn is_sllm_model(state: &AppState, name: &str) -> bool {
    if state
        .models
        .loaded(name)
        .is_some_and(|(_, engine)| engine.is_sllm())
    {
        return true;
    }
    state
        .unloaded()
        .into_iter()
        .any(|(id, path)| id == name && is_sllm_manifest(&path))
}

/// Whether `path` is a GGUF model on its own (not an adapter, projector or
/// importance matrix), read from its header — I/O, so off the async runtime.
async fn is_model_file(path: &Path) -> Result<bool, ApiError> {
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || {
        crate::model_info::GgufFacts::read(&path).is_ok_and(|facts| facts.is_model())
    })
    .await
    .map_err(|e| ApiError::internal(e.to_string()))
}

fn embedding_job(engine: &Engine, model: &str) -> JobModel {
    JobModel {
        model: model.to_string(),
        backend: device_label(engine.device()).to_string(),
        input_format: "text".to_string(),
        owner: Uuid::new_v4().to_string(),
        revision: if engine.supports_embeddings() { engine.embedding_revision() } else { None },
        max_inputs: 32,
        max_input_bytes: 256 << 10,
        max_output_bytes: 2 << 20,
    }
}

fn manager(state: &ServerState) -> Result<&ModelManager, ApiError> {
    state.manager.as_ref().ok_or_else(|| {
        ApiError::new(
            StatusCode::FORBIDDEN,
            "model management is disabled; start the server with --model-dir",
            "model_management_disabled",
        )
    })
}

/// `POST /v1/models/load` — load a model and serve it under its id.
async fn load_model(
    State(state): State<AppState>,
    Json(req): Json<LoadModelRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let unloaded = state.unloaded();
    let path = match manager(&state)?.resolve_path(&req.model) {
        Ok(path) => path,
        // A file the inventory lists by its stem, e.g. in a subdirectory.
        Err(e) => unloaded
            .iter()
            .find(|(id, _)| *id == req.model)
            .map(|(_, file)| file.clone())
            .ok_or(e)?,
    };
    // By default the model is served under the id the inventory lists its
    // file by, so the list and the served id agree; a file the inventory
    // does not list goes by its stem.
    let target = path.canonicalize().ok();
    let id = req.id.clone().unwrap_or_else(|| {
        unloaded
            .into_iter()
            .find(|(_, file)| target.is_some() && file.canonicalize().ok() == target)
            .map(|(id, _)| id)
            .unwrap_or_else(|| {
                path.file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default()
            })
    });
    if id.is_empty() {
        return Err(ApiError::bad_request("empty model id"));
    }
    // The id's gate serialises this load with a request-initiated load and with
    // an unload of the same id, so a load can never overlap the engine it
    // replaces.
    let gate = state.models.load_gate(&id);
    let _held = gate.lock().await;
    let model = load_model_file(&state, req, path, id, target).await?;
    Ok(Json(model_json(&model)))
}

/// `POST /v1/models/unload` — stop serving a model and release it.
async fn unload_model(
    State(state): State<AppState>,
    Json(req): Json<UnloadModelRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    manager(&state)?;
    unload(&state, &req.id).await?;
    Ok(Json(json!({"id": req.id, "object": "model", "unloaded": true})))
}

/// Unload model `id` (`404` when it is not loaded), returning once its
/// running requests have finished and its memory or workers are free.
pub(crate) async fn unload(state: &AppState, id: &str) -> Result<(), ApiError> {
    // Hold the id's gate from the removal until the old engine (and, on a
    // controller, its workers) is gone: a request that names the model waits
    // instead of mapping a second copy while the first still serves one.
    let gate = state.models.load_gate(id);
    let _held = gate.lock().await;
    let model = state
        .models
        .remove(id)
        .ok_or_else(|| ApiError::model_not_found(format!("model '{id}' is not loaded")))?;
    tracing::info!(model = %model.id, "unloading model");
    // New requests no longer find it. Wait for the ones already running,
    // then drop the engine here: that frees its weights or releases its
    // workers, so they are free for the next load once this returns.
    let state = Arc::clone(state);
    tokio::task::spawn_blocking(move || {
        let mut engine = model.engine;
        loop {
            match Arc::try_unwrap(engine) {
                Ok(engine) => break drop(engine),
                Err(shared) => engine = shared,
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        state.models.release_workers(&model.workers);
    })
    .await
    .map_err(|e| ApiError::internal(e.to_string()))
}

// ─── Router ───────────────────────────────────────────────────────────────────

/// A group of routes [`create_router_with`] can mount, by the API it
/// belongs to.  A program that serves Joshua's API to other tools can mount
/// the compatible APIs and leave model management out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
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
            .route("/v1/responses/{id}/input_items", get(crate::responses::input_items))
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
            .route("/v1/unload_lora_adapter", post(crate::lora_api::vllm_unload));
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

fn cors_layer(origins: &[String]) -> CorsLayer {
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
async fn count_requests(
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
async fn require_api_key(State(state): State<AppState>, mut req: Request, next: Next) -> Response {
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

// ─── Handlers ────────────────────────────────────────────────────────────────

/// `GET /health` — liveness plus a compact model/load summary.
async fn health(State(state): State<AppState>) -> Json<serde_json::Value> {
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
async fn ping() -> StatusCode {
    StatusCode::OK
}

/// `GET /version` — vLLM's `{"version": ...}`.
async fn version() -> Json<serde_json::Value> {
    Json(json!({ "version": env!("CARGO_PKG_VERSION") }))
}

/// `GET /status` — model inventory and live load.
async fn server_status(State(state): State<AppState>) -> Json<serde_json::Value> {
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
async fn metrics_json(State(state): State<AppState>) -> Json<serde_json::Value> {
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
async fn metrics_prometheus(State(state): State<AppState>) -> Response {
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
async fn props(State(state): State<AppState>) -> Result<Json<serde_json::Value>, ApiError> {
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
async fn slots(State(state): State<AppState>) -> Json<serde_json::Value> {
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
async fn tokenize(
    State(state): State<AppState>,
    Json(mut body): Json<serde_json::Value>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let (_, engine) = select_model(
        &state,
        body.get("model")
            .and_then(|v| v.as_str())
            .unwrap_or_default(),
    )
    .await?;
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
async fn detokenize(
    State(state): State<AppState>,
    Json(body): Json<serde_json::Value>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let (_, engine) = select_model(
        &state,
        body.get("model")
            .and_then(|v| v.as_str())
            .unwrap_or_default(),
    )
    .await?;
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
async fn server_load(State(state): State<AppState>) -> Json<serde_json::Value> {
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
async fn worker_info(State(state): State<AppState>) -> Result<Json<WorkerInfo>, ApiError> {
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

/// Sets its flag when dropped.  Held by a handler across the blocking
/// generation, so when hyper drops the handler future (the client hung up)
/// the engine sees the flag and stops decoding.
pub(crate) struct CancelOnDrop(Arc<AtomicBool>);

impl CancelOnDrop {
    pub(crate) fn new() -> Self {
        Self(Arc::new(AtomicBool::new(false)))
    }

    pub(crate) fn flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.0)
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// A server-sent-events body of the `data:` payloads `rx` receives, with a
/// keep-alive comment every 15 s while nothing else is sent (a long
/// prefill), so clients and proxies with read timeouts keep the stream.  It
/// holds `cancel`, so the generation feeding `rx` stops when the client
/// goes away.
pub(crate) fn sse_response(
    rx: tokio::sync::mpsc::UnboundedReceiver<String>,
    cancel: CancelOnDrop,
) -> Response {
    let events = stream::unfold((rx, cancel), |(mut rx, cancel)| async move {
        rx.recv()
            .await
            .map(|data| (Ok::<Event, Infallible>(Event::default().data(data)), (rx, cancel)))
    });
    Sse::new(events)
        .keep_alive(axum::response::sse::KeepAlive::default())
        .into_response()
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
    state
        .metrics
        .embed_tokens
        .fetch_add(prompt_tokens as u64, Ordering::Relaxed);
    Ok((vectors, prompt_tokens))
}

/// The `/v1/models` entries: [`ServerState::inventory`], then the Whisper
/// model.
async fn model_cards(state: AppState) -> Result<Vec<ModelCard>, ApiError> {
    Ok(inventory(&state)
        .await?
        .into_iter()
        .chain(state.whisper_info())
        .map(|model| model.card())
        .collect())
}

/// `GET /v1/models` (also `GET /models`, as llama-server serves it) — the
/// loaded models, the model directory's other files, and the Whisper model.
async fn list_models(State(state): State<AppState>) -> Result<Json<ModelListResponse>, ApiError> {
    Ok(Json(ModelListResponse::new(model_cards(state).await?)))
}

/// `GET /v1/models/{id}` — one model's `/v1/models` entry; an id no entry
/// has is OpenAI's `404`.
async fn retrieve_model(
    State(state): State<AppState>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Result<Json<ModelCard>, ApiError> {
    model_cards(state)
        .await?
        .into_iter()
        .find(|card| card.id == id)
        .map(Json)
        .ok_or_else(|| ApiError::unknown_model(&id))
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
    selected.apply(&mut options);
    let Selected { model, engine, .. } = selected;
    prepare_generation_options(&engine, &mut options)?;
    if engine.is_sllm() {
        validate_sllm_chat(&req.messages, req.tools.as_deref())?;
        engine
            .validate_generation_request(&req.messages, req.tools.as_deref(), &options)
            .map_err(ApiError::from)?;
    }
    // Answer a request the model cannot serve before a stream starts.
    engine.validate_options(&options).map_err(ApiError::from)?;
    let reasoning_output = req
        .reasoning_output(state.reasoning_format)
        .map_err(ApiError::bad_request)?;
    let prompt_logprobs = req.prompt_logprob_count().map_err(ApiError::bad_request)?;
    options.cache_scope = Some(crate::affinity::cache_scope(
        &headers,
        options.context_window,
        req.prompt_cache_key.as_deref(),
    ));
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
        state.metrics.streamed_requests.fetch_add(1, Ordering::Relaxed);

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
    let tool_call_format = if tools.is_some() {
        engine
            .tool_call_format_for_request(&messages, tools.as_deref(), &options)
            .map_err(ApiError::from)?
    } else {
        engine.tool_call_format()
    };
    let cancel = CancelOnDrop::new();
    // vLLM's `prompt_logprobs`: the rendered prompt, scored as it is
    // completed.
    options.prompt_logprobs = prompt_logprobs;
    let completion = tokio::task::spawn_blocking({
        let engine = Arc::clone(&engine);
        let tools = tools.clone();
        let flag = cancel.flag();
        move || {
            engine.complete_chat_cancellable_detailed(
                &messages,
                tools.as_deref(),
                &options,
                &flag,
            )
        }
    })
    .await
    .map_err(|e| ApiError::internal(e.to_string()))?
    .map_err(ApiError::from)?;
    state.metrics.record_generation(&completion.usage);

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
            logprobs: wants_logprobs
                .then(|| crate::logprobs::chat(&engine, &completion.logprobs, reasoning_output.splits(false))),
        }],
        completion.usage.clone(),
    );
    response.timings = Some(completion.timings);
    response.prompt_logprobs = (!completion.prompt_logprobs.is_empty())
        .then(|| crate::logprobs::prompt(&engine, &completion.prompt_logprobs));
    Ok(Json(response).into_response())
}
/// One piece of a chat completion's output, in the order to send it.
pub(crate) enum ChatPiece<'a> {
    /// Reasoning text.
    Reasoning(&'a str),
    /// Answer prose that is safe to send.
    Text(&'a str),
    /// Tool call `index` begins, with its id (the model's own, or one
    /// minted for it) and its function name.
    CallStart {
        index: usize,
        id: &'a str,
        name: &'a str,
    },
    /// More of call `index`'s JSON arguments.
    CallArgs { index: usize, delta: &'a str },
}

/// The prefix of the ids minted for an OpenAI response's tool calls.
const OPENAI_CALL_IDS: &str = "call_";
/// The prefix of the ids minted for an Anthropic response's `tool_use`
/// blocks.
const ANTHROPIC_CALL_IDS: &str = "toolu_";

/// The output post-processing every chat API shares, streaming or not: the
/// reasoning is split off first (by the engine, as it decodes), then the
/// answer goes through the model's tool-call reader, which passes prose on
/// at once and each call as it is written, without its markup.  Each API
/// maps the pieces onto its own wire events.
struct ChatOutput<'a> {
    calls: ToolCallStream<'a>,
    format: ToolCallFormat,
    /// The prefix of the ids minted for calls the model gives none.
    id_prefix: &'static str,
    /// Each call's id, as sent.
    ids: Vec<String>,
}

impl<'a> ChatOutput<'a> {
    fn new(format: ToolCallFormat, tools: Option<&'a [Tool]>, id_prefix: &'static str) -> Self {
        Self {
            calls: ToolCallStream::new(format, tools),
            format,
            id_prefix,
            ids: Vec::new(),
        }
    }

    /// One step of the split output: its reasoning, then what of the answer
    /// is safe to send now.
    fn push(&mut self, split: &Split, emit: &mut dyn FnMut(ChatPiece<'_>)) {
        if !split.reasoning.is_empty() {
            emit(ChatPiece::Reasoning(&split.reasoning));
        }
        if !split.content.is_empty() {
            let events = self.calls.push(&split.content);
            self.send(events, emit);
        }
    }

    /// After decoding: the rest of the answer, then the tool calls read
    /// from it, under the ids they were sent with.
    fn finish(mut self, emit: &mut dyn FnMut(ChatPiece<'_>)) -> Vec<ParsedToolCall> {
        let events = self.calls.finish();
        self.send(events, emit);
        let mut calls = self.calls.calls();
        for (call, id) in calls.iter_mut().zip(self.ids) {
            call.id = Some(id);
        }
        calls
    }

    fn send(&mut self, events: Vec<ToolEvent>, emit: &mut dyn FnMut(ChatPiece<'_>)) {
        for event in events {
            match event {
                ToolEvent::Text(text) => emit(ChatPiece::Text(&text)),
                ToolEvent::CallStart { index, id, name } => {
                    let id = id.unwrap_or_else(|| self.format.call_id(self.id_prefix));
                    emit(ChatPiece::CallStart {
                        index,
                        id: &id,
                        name: &name,
                    });
                    self.ids.push(id);
                }
                ToolEvent::CallArgs { index, delta } => emit(ChatPiece::CallArgs {
                    index,
                    delta: &delta,
                }),
            }
        }
    }
}

/// Run a streaming chat completion through the shared post-processing:
/// `emit` gets each piece as it is decoded, with the reasoning split off
/// when `split` (otherwise all of it is answer).  Calls the model gives no
/// id get one starting `id_prefix`.  Returns the completion and the tool
/// calls read from the answer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stream_chat_output(
    engine: &Engine,
    messages: &[ChatMessage],
    tools: Option<&[Tool]>,
    options: &GenerationOptions,
    cancel: &AtomicBool,
    split: bool,
    id_prefix: &'static str,
    emit: &mut dyn FnMut(ChatPiece<'_>),
) -> crate::error::Result<(Completion, Vec<ParsedToolCall>)> {
    let format = if tools.is_some() {
        engine.tool_call_format_for_request(messages, tools, options)?
    } else {
        engine.tool_call_format()
    };
    let mut output = ChatOutput::new(format, tools, id_prefix);
    let completion = if split {
        engine.complete_chat_streaming_split(messages, tools, options, cancel, &mut |s| {
            output.push(&s, emit)
        })
    } else {
        engine.complete_chat_streaming_detailed(messages, tools, options, cancel, &mut |delta| {
            let s = Split {
                content: delta.to_string(),
                ..Default::default()
            };
            output.push(&s, emit)
        })
    }?;
    Ok((completion, output.finish(emit)))
}

/// A finished chat completion after the shared post-processing.
pub(crate) struct ChatAnswer {
    /// The reasoning split off the output.
    pub(crate) reasoning: Option<String>,
    /// The answer as a stream sends it: the output after its reasoning,
    /// without its tool-call markup.
    pub(crate) content: String,
    /// The answer around its tool calls, trimmed as the tool-call parser
    /// leaves it (the answer itself when no tools were offered).
    pub(crate) prose: String,
    /// The tool calls in the answer, each with its id.
    pub(crate) calls: Vec<ParsedToolCall>,
}

/// [`stream_chat_output`] for a finished completion: the reasoning split
/// off its text when `split`, then the tool calls read from the answer when
/// `tools` were offered, with ids starting `id_prefix` for those the model
/// gives none.
pub(crate) fn chat_answer(
    engine: &Engine,
    completion: &Completion,
    split: bool,
    tools: Option<&[Tool]>,
    format: crate::tools::ToolCallFormat,
    id_prefix: &str,
) -> ChatAnswer {
    let (reasoning, text) = if split {
        crate::reasoning::split(
            engine.reasoning_format(),
            completion.reasoning_open,
            &completion.text,
        )
    } else {
        (None, completion.text.clone())
    };
    let Some(tools) = tools else {
        return ChatAnswer {
            reasoning,
            prose: text.clone(),
            content: text,
            calls: Vec::new(),
        };
    };
    let (content, mut calls) = crate::tools::read_tool_calls(format, tools, &text);
    for call in &mut calls {
        call.id.get_or_insert_with(|| format.call_id(id_prefix));
    }
    ChatAnswer {
        reasoning,
        prose: content.trim().to_string(),
        content,
        calls,
    }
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
    fn new(
        id: String,
        model: String,
        tx: tokio::sync::mpsc::UnboundedSender<String>,
    ) -> Self {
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
        let entries = sink.take();
        let answer = entries.iter().any(|e| !*split || e.answer);
        answer.then(|| crate::logprobs::chat(engine, &entries, *split))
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

    fn error(&mut self, message: &str) {
        let payload = json!({
            "error": {
                "message": message,
                "type": "server_error",
            }
        });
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
            emitter.error("generation failed");
        }
    }
}

/// One Anthropic SSE event.
struct AnthropicSse {
    event: &'static str,
    data: String,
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
    options.cache_scope = Some(crate::affinity::cache_scope(
        &headers,
        options.context_window,
        None,
    ));
    let tools_disabled = matches!(
        req.tool_choice
            .as_ref()
            .and_then(|choice| choice.get("type"))
            .and_then(|kind| kind.as_str()),
        Some("none")
    );
    let tools = if tools_disabled { None } else { tools };
    let model = if req.model.is_empty() {
        resolved_model
    } else {
        req.model.clone()
    };

    if req.stream.unwrap_or(false) {
        let id = format!("msg_{}", Uuid::new_v4().simple());
        if engine.is_sllm() {
            let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<AnthropicSse>();
            let cancel = CancelOnDrop::new();
            let flag = cancel.flag();
            let metrics = Arc::clone(&state.metrics);
            tokio::task::spawn_blocking({
                let engine = Arc::clone(&engine);
                let model = model.clone();
                move || {
                    let mut emitter = AnthropicStreamEmitter::new(id, model, tx);
                    match engine.complete_chat_cancellable_detailed(
                        &messages,
                        None,
                        &options,
                        &flag,
                    ) {
                        Ok(completion) => {
                            metrics.record_generation(&completion.usage);
                            emitter.message_start(completion.usage.prompt_tokens);
                            emitter.text(&completion.text);
                            emitter.finish(false, &completion);
                        }
                        Err(error) => emitter.error(&error.to_string()),
                    }
                }
            });
            let events = stream::unfold((rx, cancel), |(mut rx, cancel)| async move {
                rx.recv().await.map(|event| {
                    (
                        Ok::<Event, Infallible>(
                            Event::default().event(event.event).data(event.data),
                        ),
                        (rx, cancel),
                    )
                })
            });
            return Ok(Sse::new(events)
                .keep_alive(axum::response::sse::KeepAlive::default())
                .into_response());
        }
        let input_tokens = match engine.check_chat_prompt(&messages, tools.as_deref(), &options) {
            Ok(tokens) => tokens,
            Err(error) => return Ok(anthropic_error_response(ApiError::from(error))),
        };
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<AnthropicSse>();
        let cancel = CancelOnDrop::new();
        let flag = cancel.flag();
        state
            .metrics
            .streamed_requests
            .fetch_add(1, Ordering::Relaxed);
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
        let events = stream::unfold(
            (rx, cancel),
            |(mut rx, cancel)| async move {
                rx.recv().await.map(|event| {
                    (
                        Ok::<Event, Infallible>(
                            Event::default().event(event.event).data(event.data),
                        ),
                        (rx, cancel),
                    )
                })
            },
        );
        // Anthropic's clients take the same keep-alive comments.
        return Ok(Sse::new(events)
            .keep_alive(axum::response::sse::KeepAlive::default())
            .into_response());
    }

    let tool_call_format = if tools.is_some() {
        engine
            .tool_call_format_for_request(&messages, tools.as_deref(), &options)
            .map_err(ApiError::from)?
    } else {
        engine.tool_call_format()
    };
    let cancel = CancelOnDrop::new();
    let completion = tokio::task::spawn_blocking({
        let engine = Arc::clone(&engine);
        let tools = tools.clone();
        let flag = cancel.flag();
        move || engine.complete_chat_cancellable_detailed(&messages, tools.as_deref(), &options, &flag)
    })
    .await
    .map_err(|e| ApiError::internal(e.to_string()))?
    .map_err(ApiError::from)?;
    state.metrics.record_generation(&completion.usage);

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
    tx: tokio::sync::mpsc::UnboundedSender<AnthropicSse>,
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
        tx: tokio::sync::mpsc::UnboundedSender<AnthropicSse>,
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
        let _ = self.tx.send(AnthropicSse {
            event,
            data: data.to_string(),
        });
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

    fn error(&mut self, message: &str) {
        self.send(
            "error",
            json!({
                "type": "error",
                "error": {"type": "api_error", "message": message},
            }),
        );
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
    tx: tokio::sync::mpsc::UnboundedSender<AnthropicSse>,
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
            emitter.error("generation failed");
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
            return Err(ApiError::new(StatusCode::CONFLICT, "job model ownership changed", "job_owner_changed"));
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
        return Err(ApiError::new(StatusCode::PAYLOAD_TOO_LARGE, "too many inputs in embedding subbatch", "job_input_limit"));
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
    let limit = if headers.contains_key(JOB_OWNER_HEADER) { 2 << 20 } else { EMBEDDING_RESPONSE_LIMIT };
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
        return Err(ApiError::new(StatusCode::PAYLOAD_TOO_LARGE, "too many embedding inputs", "job_input_limit"));
    }
    Ok(())
}

/// An embedding response serialized within `limit` bytes, or refused.
pub(crate) fn embedding_response(
    value: &impl serde::Serialize,
    limit: usize,
) -> Result<Response, ApiError> {
    crate::job_admission::json_response(value, limit).map_err(|_| {
        ApiError::new(StatusCode::PAYLOAD_TOO_LARGE, "embedding response exceeds job buffer limit", "job_response_limit")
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
    if headers.get(JOB_OWNER_HEADER).is_some_and(|owner| owner.as_bytes() != whisper.job_owner.as_bytes()) {
        return Err(ApiError::new(StatusCode::CONFLICT, "job model ownership changed", "job_owner_changed"));
    }

    let mut file: Option<axum::body::Bytes> = None;
    let mut language: Option<String> = None;
    let mut response_format = "json".to_string();
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| ApiError::new(e.status(), format!("invalid multipart body: {e}"), "invalid_request_error"))?
    {
        match field.name().unwrap_or_default() {
            "file" => {
                let bytes = field
                    .bytes()
                    .await
                    .map_err(|e| ApiError::new(e.status(), format!("file upload failed: {e}"), "invalid_request_error"))?;
                file = Some(bytes);
            }
            "language" => {
                language = Some(field.text().await.map_err(|e| ApiError::new(e.status(), format!("invalid language field: {e}"), "invalid_request_error"))?);
            }
            "response_format" => {
                response_format = field.text().await.map_err(|e| ApiError::new(e.status(), format!("invalid response_format field: {e}"), "invalid_request_error"))?;
            }
            // `model`, `prompt`, `temperature`, … accepted and ignored.
            _ => {
                field.bytes().await.map_err(|e| ApiError::new(e.status(), format!("invalid multipart field: {e}"), "invalid_request_error"))?;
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
            return Err(ApiError::new(StatusCode::PAYLOAD_TOO_LARGE, "transcription response exceeds job buffer limit", "job_response_limit"));
        }
        return Ok(transcription.text.into_response());
    }
    crate::job_admission::json_response(&json!({
        "text": transcription.text,
        "duration": transcription.duration,
        "language": transcription.language,
    }), 2 << 20).map_err(|_| {
        ApiError::new(StatusCode::PAYLOAD_TOO_LARGE, "transcription response exceeds job buffer limit", "job_response_limit")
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
                1 => assert_eq!(result.unwrap_err().status, StatusCode::BAD_REQUEST),
                _ => assert_eq!(
                    result.unwrap_err().status,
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
// ─── API error type ───────────────────────────────────────────────────────────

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

/// Anthropic's HTTP error envelope for a request refused before its stream
/// starts: `{"type":"error","error":{"type":...,"message":...}}`.  Other
/// OpenAI-shaped HTTP errors on the Messages route are left unchanged.
fn anthropic_error_response(error: ApiError) -> Response {
    let status = error.status;
    let error_type = match status {
        StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY => "invalid_request_error",
        StatusCode::UNAUTHORIZED => "authentication_error",
        StatusCode::FORBIDDEN => "permission_error",
        StatusCode::NOT_FOUND => "not_found_error",
        StatusCode::PAYLOAD_TOO_LARGE => "request_too_large",
        StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
        StatusCode::SERVICE_UNAVAILABLE => "overloaded_error",
        _ => "api_error",
    };
    (
        status,
        Json(json!({
            "type": "error",
            "error": {
                "type": error_type,
                "message": error.body.error.message,
            },
        })),
    )
        .into_response()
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
            assert_eq!(check_api_key(configured, &with(header::AUTHORIZATION, "Bearer new")), Ok(()));
            assert_eq!(check_api_key(configured, &with(header::AUTHORIZATION, "bearer new")), Ok(()));
            assert_eq!(check_api_key(configured, &with(x_api_key.clone(), "new")), Ok(()));
            assert_eq!(
                check_api_key(configured, &with(header::AUTHORIZATION, "Bearer wrong")),
                Err(ApiKeyRejection::Invalid)
            );
            assert_eq!(
                check_api_key(configured, &with(header::AUTHORIZATION, "Basic new")),
                Err(ApiKeyRejection::Invalid)
            );
            assert_eq!(check_api_key(configured, &HeaderMap::new()), Err(ApiKeyRejection::Invalid));
        }
        assert_eq!(check_api_key("old,new", &with(x_api_key, "old")), Ok(()));
        assert_eq!(
            check_api_key(" , ", &with(header::AUTHORIZATION, "Bearer ")),
            Err(ApiKeyRejection::Misconfigured)
        );
    }

    use super::{
        AnthropicSse, AnthropicStreamEmitter, ChatOutput, ChatPiece, ChatStreamEmitter, UsageInfo,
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
        let returned = feed(ToolCallFormat::Mistral, ANTHROPIC_CALL_IDS, &[text], &mut |piece| {
            if let ChatPiece::CallStart { id, .. } = piece {
                sent.push(id.to_string());
            }
        });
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
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<AnthropicSse>();
        let mut emitter = AnthropicStreamEmitter::new("msg_1".into(), "m".into(), tx);
        emitter.message_start(3);
        let calls = feed(format, ANTHROPIC_CALL_IDS, pieces, &mut |piece| {
            emitter.piece(piece)
        });
        emitter.finish(!calls.is_empty(), &Completion::for_tests("", StopType::Eos));
        drop(emitter);
        let mut events = Vec::new();
        while let Ok(event) = rx.try_recv() {
            events.push((
                event.event.to_string(),
                serde_json::from_str(&event.data).unwrap(),
            ));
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
    fn prometheus_exports_embedding_usage() {
        use std::sync::atomic::Ordering;
        let metrics = super::ServerMetrics::default();
        metrics.embed_tokens.fetch_add(7, Ordering::Relaxed);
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
