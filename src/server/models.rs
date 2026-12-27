//! Model discovery, registry, dynamic load/unload management, name resolution,
//! and `/v1/models` handlers.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};

use axum::{extract::State, http::StatusCode, Json};
use serde_json::json;
use uuid::Uuid;

use crate::coordinator::JobModel;
use crate::engine::{Engine, EngineOptions};
use crate::model_info::{device_label, GgufFacts, ModelInfo, ModelLimits};
use crate::types::{unix_time, GenerationOptions, ModelCard, ModelListResponse};

use super::{ApiError, AppState, ServerState};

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
        registry
            .models
            .write()
            .expect("fresh lock")
            .push(LoadedModel {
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
        self.models
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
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
    pub(crate) fn loaded(&self, id: &str) -> Option<(String, Arc<Engine>)> {
        let models = self.models.read().unwrap_or_else(|p| p.into_inner());
        models
            .iter()
            .find(|m| m.id == id)
            .map(|m| (m.id.clone(), Arc::clone(&m.engine)))
    }

    /// The gate serialising request-initiated loads of `id`.
    pub(crate) fn load_gate(&self, id: &str) -> Arc<tokio::sync::Mutex<()>> {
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
    pub(super) fn claim_workers(
        &self,
        workers: &[std::net::SocketAddr],
    ) -> crate::Result<WorkerClaim<'_>> {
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
    pub(super) fn release_workers(&self, workers: &[std::net::SocketAddr]) {
        self.workers
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .retain(|w| !workers.contains(w));
    }
}

#[cfg(feature = "distributed")]
pub(super) struct WorkerClaim<'a> {
    registry: &'a ModelRegistry,
    workers: Vec<std::net::SocketAddr>,
}

#[cfg(feature = "distributed")]
impl WorkerClaim<'_> {
    /// Keep the workers claimed; unloading the model releases them.
    pub(super) fn keep(mut self) {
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
        if !is_sllm_manifest(&path) {
            if let Ok(facts) = crate::model_info::GgufFacts::read(&path) {
                if let Some(reason) = facts.non_model_reason() {
                    return Err(ApiError::bad_request(format!(
                        "cannot load '{id}': {reason}"
                    )));
                }
            }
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
    let Some((id, path)) = state.unloaded().into_iter().find(|(id, _)| id == requested) else {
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
        let status = e.status();
        ApiError::new(
            status,
            format!(
                "model '{}' runs on '{}', which cannot be loaded",
                created.name, created.base
            ),
            "model_not_found",
        )
    })?;
    // Serialised with the runtime routes, so one name is loaded once.
    let _serial = crate::lora_api::RUNTIME_LOADS.lock().await;
    if let Some((engine, id)) = state.models.adapter(&created.name) {
        return Ok(Selected {
            model: created.name,
            engine,
            adapter: Some(id),
        });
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
    Ok(Selected {
        model: created.name,
        engine,
        adapter: Some(loaded.id),
    })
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
        revision: if engine.supports_embeddings() {
            engine.embedding_revision()
        } else {
            None
        },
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
pub(crate) async fn load_model(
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
pub(crate) async fn unload_model(
    State(state): State<AppState>,
    Json(req): Json<UnloadModelRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    manager(&state)?;
    unload(&state, &req.id).await?;
    Ok(Json(
        json!({"id": req.id, "object": "model", "unloaded": true}),
    ))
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

/// The `/v1/models` entries: [`ServerState::inventory`], then the Whisper
/// model.
pub(crate) async fn model_cards(state: AppState) -> Result<Vec<ModelCard>, ApiError> {
    Ok(inventory(&state)
        .await?
        .into_iter()
        .chain(state.whisper_info())
        .map(|model| model.card())
        .collect())
}

/// `GET /v1/models` (also `GET /models`, as llama-server serves it) — the
/// loaded models, the model directory's other files, and the Whisper model.
pub(crate) async fn list_models(
    State(state): State<AppState>,
) -> Result<Json<ModelListResponse>, ApiError> {
    Ok(Json(ModelListResponse::new(model_cards(state).await?)))
}

/// `GET /v1/models/{id}` — one model's `/v1/models` entry; an id no entry
/// has is OpenAI's `404`.
pub(crate) async fn retrieve_model(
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
