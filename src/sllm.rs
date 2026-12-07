//! Persistent, bounded JSON-lines transport for `sllm-worker --model PATH`.
//!
//! SLLM owns loading, prompt conditioning, sampling, and source validation.
//! Joshua sends ordered role/content messages and returns the complete source
//! unchanged. No token-level GGUF sampler or streaming callback runs here.

use crate::types::{ChatMessage, GenerationOptions, Tool};
use crate::{JoshuaError, Result};
use serde::ser::SerializeSeq;
use serde::{Deserialize, Serialize, Serializer};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::sync::{Mutex, MutexGuard, TryLockError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Maximum wire frame size in either direction, including the LF delimiter.
pub const MAX_FRAME_BYTES: usize = 8 * 1024 * 1024;
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(300);
const POLL_INTERVAL: Duration = Duration::from_millis(10);
const SHUTDOWN_TIMEOUT: Duration = Duration::from_millis(50);
const REAP_TIMEOUT: Duration = Duration::from_millis(100);

/// Capabilities reported by the loaded worker, checked again after a restart.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct SllmMetadata {
    pub version: u32,
    pub model_id: String,
    pub kind: String,
    pub device: String,
    pub conditioned: bool,
    pub context_window: u32,
    pub prompt_context_bytes: Option<u32>,
    pub max_nodes: u32,
}

/// Why a complete, validated source generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SllmFinishReason {
    Stop,
    Length,
}

impl SllmFinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
        }
    }
}

/// A full worker generation. Usage is reported by SLLM, never retokenized.
#[derive(Debug)]
pub struct SllmCompletion {
    pub text: String,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub finish_reason: SllmFinishReason,
    /// Request write through full response validation; excludes reload/queueing.
    pub decode_seconds: f64,
}

/// One persistent worker (and one copy of its weights) per loaded model.
pub struct SllmBackend {
    path: PathBuf,
    runner: PathBuf,
    timeout: Duration,
    metadata: SllmMetadata,
    model_directory: Option<PathBuf>,
    worker: Mutex<Option<Worker>>,
}

impl SllmBackend {
    /// Discover the executable independently of the model descriptor.
    pub fn load(path: &Path) -> Result<Self> {
        Self::load_with_runner(path, &discover_runner()?, DEFAULT_TIMEOUT)
    }

    /// Load using an explicit executable and per-operation deadline.
    ///
    /// The timeout includes lock acquisition, lazy reload, and request I/O.
    /// The executable receives exactly `--model PATH`; no shell is invoked.
    pub fn load_with_runner(path: &Path, runner: &Path, timeout: Duration) -> Result<Self> {
        if timeout.is_zero() {
            return Err(invalid("worker timeout must be positive"));
        }
        if !path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.ends_with(".sllm.json"))
        {
            return Err(JoshuaError::ModelLoad(
                "SLLM requires a descriptor path ending in .sllm.json".into(),
            ));
        }
        let path = path.canonicalize().map_err(|error| {
            JoshuaError::ModelLoad(format!("SLLM descriptor {}: {error}", path.display()))
        })?;
        if !path.is_file() {
            return Err(JoshuaError::ModelLoad(
                "SLLM descriptor must be a file".into(),
            ));
        }
        let budget = Budget::new(timeout);
        let (worker, metadata) = Worker::load(&path, runner, &budget, None).map_err(|error| {
            JoshuaError::ModelLoad(format!("SLLM worker failed to load: {error}"))
        })?;
        Ok(Self {
            path,
            runner: runner.to_owned(),
            timeout,
            metadata,
            model_directory: None,
            worker: Mutex::new(Some(worker)),
        })
    }

    pub fn model_name(&self) -> &str {
        &self.metadata.model_id
    }

    pub fn context_window(&self) -> u32 {
        self.metadata.context_window
    }

    pub fn metadata(&self) -> &SllmMetadata {
        &self.metadata
    }

    pub(crate) fn set_model_directory(&mut self, root: &Path) -> Result<()> {
        let root = root.canonicalize()?;
        validate_model_files(&root, &self.path).map_err(JoshuaError::InvalidRequest)?;
        self.model_directory = Some(root);
        Ok(())
    }

    /// Return source only after receiving and validating the full worker reply.
    /// A failed transport is killed and reloaded lazily on the next request.
    pub fn generate(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        options: &GenerationOptions,
        cancel: Option<&AtomicBool>,
    ) -> Result<SllmCompletion> {
        let budget = Budget::new(self.timeout);
        budget.check(cancel)?;
        self.validate(messages, tools, options, &budget, cancel)?;
        let mut slot = self.lock_worker(&budget, cancel)?;
        let frame = encode_request(messages, options, &budget, cancel)?;
        if slot.is_none() {
            if let Some(root) = &self.model_directory {
                validate_model_files(root, &self.path).map_err(JoshuaError::InvalidRequest)?;
            }
            let (mut worker, metadata) = Worker::load(&self.path, &self.runner, &budget, cancel)?;
            if metadata != self.metadata {
                worker.terminate();
                return Err(protocol(
                    "metadata changed after worker restart; reload the model",
                ));
            }
            *slot = Some(worker);
        }
        let worker = slot.as_mut().expect("worker loaded");
        let started = Instant::now();
        let mut recoverable = false;
        let result = (|| {
            budget.check(cancel)?;
            worker.send(frame)?;
            match worker.receive(&budget, cancel)? {
                Reply::Generated { generation } => {
                    budget.check(cancel)?;
                    Ok(SllmCompletion {
                        text: generation.text,
                        prompt_tokens: generation.prompt_tokens,
                        completion_tokens: generation.completion_tokens,
                        finish_reason: generation.finish_reason,
                        decode_seconds: started.elapsed().as_secs_f64(),
                    })
                }
                Reply::Error { kind, message } => {
                    recoverable = matches!(kind, ErrorKind::InvalidRequest | ErrorKind::Inference);
                    Err(worker_error(kind, message))
                }
                _ => Err(protocol("expected generated or error response")),
            }
        })();
        if result.is_err() && !recoverable {
            worker.terminate();
            *slot = None;
        }
        result
    }

    fn lock_worker(
        &self,
        budget: &Budget,
        cancel: Option<&AtomicBool>,
    ) -> Result<MutexGuard<'_, Option<Worker>>> {
        loop {
            budget.check(cancel)?;
            match self.worker.try_lock() {
                Ok(guard) => return Ok(guard),
                Err(TryLockError::WouldBlock) => thread::sleep(budget.slice()),
                Err(TryLockError::Poisoned(error)) => {
                    let mut guard = error.into_inner();
                    if let Some(worker) = guard.as_mut() {
                        worker.terminate();
                    }
                    *guard = None;
                    self.worker.clear_poison();
                    return Ok(guard);
                }
            }
        }
    }

    fn validate(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        options: &GenerationOptions,
        budget: &Budget,
        cancel: Option<&AtomicBool>,
    ) -> Result<()> {
        if messages.is_empty() {
            return Err(invalid("messages must not be empty"));
        }
        for message in messages {
            budget.check(cancel)?;
            if !matches!(
                message.role.as_str(),
                "system" | "developer" | "user" | "assistant"
            ) {
                return Err(invalid(
                    "only system, developer, user, and assistant text roles are supported",
                ));
            }
            if message
                .images
                .as_ref()
                .is_some_and(|images| !images.is_empty())
            {
                return Err(invalid("images and media are unsupported"));
            }
            if message.tool_call_id.is_some()
                || message.tool_calls.as_ref().is_some_and(|calls| {
                    !calls.is_null() && !calls.as_array().is_some_and(Vec::is_empty)
                })
            {
                return Err(invalid("tool-call histories are unsupported"));
            }
            if message.name.is_some() {
                return Err(invalid("message names are unsupported"));
            }
            if message.reasoning_content.is_some() {
                return Err(invalid("reasoning content is unsupported"));
            }
        }
        if tools.is_some_and(|tools| !tools.is_empty()) {
            return Err(invalid("tool definitions and tool calls are unsupported"));
        }
        self.validate_generation_options(options)
    }

    pub(crate) fn validate_generation_options(&self, options: &GenerationOptions) -> Result<()> {
        if options.max_tokens == 0
            || options.max_tokens > self.metadata.max_nodes
            || (self.metadata.kind == "neural" && options.max_tokens < 2)
        {
            return Err(invalid(format!(
                "max_tokens must be {}..={} tree nodes",
                if self.metadata.kind == "neural" { 2 } else { 1 },
                self.metadata.max_nodes
            )));
        }
        if !options.temperature.is_finite() || options.temperature < 0.0 {
            return Err(invalid("temperature must be finite and non-negative"));
        }
        let defaults = GenerationOptions::default();
        if options.lora.is_some()
            || options.adapters.is_some()
            || options.typical_p != defaults.typical_p
            || options.repeat_last_n != defaults.repeat_last_n
            || options.chat_template.is_some()
            || options.add_generation_prompt != defaults.add_generation_prompt
            || options.continue_final_message.is_some()
            || options.include_stop_str_in_output
            || !options.stop_token_ids.is_empty()
            || options.ignore_eos
            || options.min_tokens != 0
            || !options.logit_bias.is_empty()
            || options.allowed_token_ids.is_some()
            || !options.bad_words.is_empty()
            || options.truncate_prompt_tokens.is_some()
            || options.top_n_sigma != defaults.top_n_sigma
            || options.xtc_probability != defaults.xtc_probability
            || options.xtc_threshold != defaults.xtc_threshold
            || options.mirostat != defaults.mirostat
            || options.mirostat_tau != defaults.mirostat_tau
            || options.mirostat_eta != defaults.mirostat_eta
            || options.dry != defaults.dry
            || options.reasoning_budget.is_some()
            || options.reasoning_budget_message.is_some()
            || options.logprobs.is_some()
            || options.prompt_logprobs.is_some()
            || options.logprob_sink.is_some()
        {
            return Err(invalid("token-level generation options are unsupported"));
        }
        if options.top_p != 1.0 && options.top_p != defaults.top_p {
            return Err(invalid("top_p sampling is unsupported; use 1"));
        }
        if options.top_k != 0 && options.top_k != defaults.top_k {
            return Err(invalid("top_k sampling is unsupported; use 0"));
        }
        if options.min_p != 0.0 && options.min_p != defaults.min_p {
            return Err(invalid("min_p sampling is unsupported; use 0"));
        }
        if options.repetition_penalty != 1.0
            && options.repetition_penalty != defaults.repetition_penalty
        {
            return Err(invalid("repetition penalties are unsupported; use 1"));
        }
        if options.presence_penalty != 0.0 || options.frequency_penalty != 0.0 {
            return Err(invalid("presence and frequency penalties are unsupported"));
        }
        if options.constraint.is_some() {
            return Err(invalid(
                "token grammar and response_format constraints are unsupported",
            ));
        }
        if !options.stop_sequences.is_empty() {
            return Err(invalid(
                "stop sequences can invalidate generated source and are unsupported",
            ));
        }
        if !options.chat_template_kwargs.is_empty() {
            return Err(invalid(
                "chat template and reasoning overrides are unsupported",
            ));
        }
        if options
            .context_window
            .is_some_and(|window| window != self.context_window())
        {
            return Err(invalid(
                "per-request context window overrides are unsupported",
            ));
        }
        Ok(())
    }
}

pub(crate) fn validate_model_files(
    root: &Path,
    manifest: &Path,
) -> std::result::Result<(), String> {
    let inside = |path: &Path| -> std::result::Result<PathBuf, String> {
        let resolved = path
            .canonicalize()
            .map_err(|e| format!("SLLM model file: {e}"))?;
        if !resolved.starts_with(root) || !resolved.is_file() {
            return Err(
                "SLLM manifest, checkpoint and sidecars must be files inside the model directory"
                    .into(),
            );
        }
        Ok(resolved)
    };
    let manifest = inside(manifest)?;
    let metadata = std::fs::metadata(&manifest).map_err(|e| e.to_string())?;
    if metadata.len() > 1024 * 1024 {
        return Err("SLLM manifest exceeds 1 MiB".into());
    }
    let file = std::fs::File::open(&manifest).map_err(|e| e.to_string())?;
    let descriptor: serde_json::Value = serde_json::from_reader(std::io::BufReader::new(file))
        .map_err(|e| format!("SLLM manifest: {e}"))?;
    if descriptor.get("format").and_then(|v| v.as_str()) != Some("sllm")
        || descriptor.get("version").and_then(|v| v.as_u64()) != Some(1)
        || !matches!(
            descriptor.get("kind").and_then(|v| v.as_str()),
            Some("neural" | "tiny")
        )
    {
        return Err(
            "SLLM manifest requires format 'sllm', version 1 and kind 'neural' or 'tiny'".into(),
        );
    }
    let checkpoint = descriptor
        .get("checkpoint")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "SLLM manifest requires a checkpoint path".to_string())?;
    let checkpoint = manifest.parent().unwrap_or(root).join(checkpoint);
    if descriptor.get("kind").and_then(|value| value.as_str()) == Some("neural")
        && checkpoint.extension().and_then(|value| value.to_str()) != Some("bin")
    {
        return Err("SLLM neural checkpoint paths must end in .bin".into());
    }
    let resolved = inside(&checkpoint)?;
    for base in [&checkpoint, &resolved] {
        for suffix in [".json", ".text.bin", ".prompt.bin", ".text-prompt.bin"] {
            let mut name = base.as_os_str().to_owned();
            name.push(suffix);
            let sidecar = PathBuf::from(name);
            match std::fs::symlink_metadata(&sidecar) {
                Ok(_) => {
                    inside(&sidecar)?;
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(format!("SLLM sidecar: {e}")),
            }
        }
    }
    Ok(())
}

fn discover_runner() -> Result<PathBuf> {
    if let Some(runner) = std::env::var_os("JOSHUA_SLLM_RUNNER") {
        if runner.is_empty() {
            return Err(JoshuaError::ModelLoad("JOSHUA_SLLM_RUNNER is empty".into()));
        }
        return Ok(PathBuf::from(runner));
    }
    let name = if cfg!(windows) {
        "sllm-worker.exe"
    } else {
        "sllm-worker"
    };
    if let Ok(executable) = std::env::current_exe() {
        let sibling = executable.with_file_name(name);
        if sibling.is_file() {
            return Ok(sibling);
        }
    }
    Ok(PathBuf::from(name))
}

#[derive(Serialize)]
struct GenerateCommand<'a> {
    op: &'static str,
    request: GenerateRequest<'a>,
}

#[derive(Serialize)]
struct GenerateRequest<'a> {
    messages: WireMessages<'a>,
    max_tokens: u32,
    temperature: f32,
    top_p: f32,
    stop: [(); 0],
    seed: Option<u64>,
    tools: [(); 0],
    tool_choice: &'static str,
}

struct WireMessages<'a>(&'a [ChatMessage]);

impl Serialize for WireMessages<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Message<'a> {
            role: &'a str,
            content: &'a str,
            tool_calls: [(); 0],
        }
        let mut sequence = serializer.serialize_seq(Some(self.0.len()))?;
        for message in self.0 {
            sequence.serialize_element(&Message {
                role: &message.role,
                content: &message.content,
                tool_calls: [],
            })?;
        }
        sequence.end()
    }
}

fn encode_request(
    messages: &[ChatMessage],
    options: &GenerationOptions,
    budget: &Budget,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<u8>> {
    let mut output = BoundedWriter {
        bytes: Vec::new(),
        budget,
        cancel,
    };
    let command = GenerateCommand {
        op: "generate",
        request: GenerateRequest {
            messages: WireMessages(messages),
            max_tokens: options.max_tokens,
            temperature: options.temperature,
            top_p: 1.0,
            stop: [],
            seed: options.seed,
            tools: [],
            tool_choice: "none",
        },
    };
    if let Err(error) = serde_json::to_writer(&mut output, &command) {
        budget.check(cancel)?;
        return Err(invalid(format!(
            "cannot encode request (8 MiB frame limit): {error}"
        )));
    }
    reserve_frame(&mut output.bytes, 1);
    output.bytes.push(b'\n');
    Ok(output.bytes)
}

struct BoundedWriter<'a> {
    bytes: Vec<u8>,
    budget: &'a Budget,
    cancel: Option<&'a AtomicBool>,
}

impl Write for BoundedWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.budget.check(self.cancel).map_err(io::Error::other)?;
        if bytes.len() > MAX_FRAME_BYTES - 1 - self.bytes.len() {
            return Err(io::Error::other("SLLM request exceeds 8 MiB"));
        }
        reserve_frame(&mut self.bytes, bytes.len());
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn reserve_frame(frame: &mut Vec<u8>, additional: usize) {
    let required = frame.len() + additional;
    if required > frame.capacity() {
        let capacity = required
            .max(frame.capacity().saturating_mul(2))
            .max(1024)
            .min(MAX_FRAME_BYTES);
        frame.reserve_exact(capacity - frame.len());
    }
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Reply {
    Ready {
        #[serde(flatten)]
        metadata: SllmMetadata,
    },
    Generated {
        generation: WireGeneration,
    },
    Error {
        kind: ErrorKind,
        message: String,
    },
    Bye,
}

#[derive(Deserialize)]
struct WireGeneration {
    text: String,
    #[serde(default, rename = "tool_calls", deserialize_with = "empty_tool_calls")]
    _tool_calls: (),
    finish_reason: SllmFinishReason,
    prompt_tokens: u32,
    completion_tokens: u32,
}

fn empty_tool_calls<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<(), D::Error> {
    struct Empty;
    impl<'de> serde::de::Visitor<'de> for Empty {
        type Value = ();
        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("an empty tool_calls array")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut sequence: A,
        ) -> std::result::Result<(), A::Error> {
            if sequence.next_element::<serde::de::IgnoredAny>()?.is_some() {
                return Err(serde::de::Error::custom(
                    "SLLM tool-call responses are unsupported",
                ));
            }
            Ok(())
        }
    }
    deserializer.deserialize_seq(Empty)
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum ErrorKind {
    InvalidRequest,
    Inference,
    Load,
    Protocol,
}

fn worker_error(kind: ErrorKind, message: String) -> JoshuaError {
    match kind {
        ErrorKind::InvalidRequest => invalid(message),
        ErrorKind::Inference => JoshuaError::Inference(format!("SLLM worker: {message}")),
        ErrorKind::Load => JoshuaError::ModelLoad(format!("SLLM worker: {message}")),
        ErrorKind::Protocol => protocol(message),
    }
}

struct Budget {
    started: Instant,
    timeout: Duration,
}

impl Budget {
    fn new(timeout: Duration) -> Self {
        Self {
            started: Instant::now(),
            timeout,
        }
    }
    fn check(&self, cancel: Option<&AtomicBool>) -> Result<()> {
        if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            return Err(JoshuaError::Cancelled);
        }
        if self.started.elapsed() >= self.timeout {
            return Err(JoshuaError::Inference("SLLM worker timed out".into()));
        }
        Ok(())
    }
    fn slice(&self) -> Duration {
        self.timeout
            .saturating_sub(self.started.elapsed())
            .min(POLL_INTERVAL)
    }
}

struct Worker {
    child: Option<Child>,
    requests: Option<SyncSender<Vec<u8>>>,
    replies: Option<Receiver<io::Result<Vec<u8>>>>,
    io_thread: Option<JoinHandle<()>>,
}

impl Worker {
    fn load(
        path: &Path,
        runner: &Path,
        budget: &Budget,
        cancel: Option<&AtomicBool>,
    ) -> Result<(Self, SllmMetadata)> {
        // A runner written moments ago can still be open for writing in a
        // child another thread forked before its exec (every process that
        // writes then runs a file races this way), and exec then fails with
        // ETXTBSY until that child execs and drops the descriptor: retry
        // briefly within the load budget, as Go's os/exec and cargo do.
        let mut busy_retries = 0;
        let mut child = loop {
            budget.check(cancel)?;
            let spawned = Command::new(runner)
                .arg("--model")
                .arg(path)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn();
            match spawned {
                Err(error)
                    if error.kind() == io::ErrorKind::ExecutableFileBusy && busy_retries < 50 =>
                {
                    busy_retries += 1;
                    thread::sleep(budget.slice());
                }
                other => {
                    break other.map_err(|error| {
                        JoshuaError::ModelLoad(format!(
                            "cannot start SLLM runner {}: {error}",
                            runner.display()
                        ))
                    })?
                }
            }
        };
        let mut stdin = child.stdin.take().expect("piped stdin");
        let stdout = child.stdout.take().expect("piped stdout");
        let (request_tx, request_rx) = mpsc::sync_channel::<Vec<u8>>(1);
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let mut worker = Self {
            child: Some(child),
            requests: Some(request_tx),
            replies: Some(reply_rx),
            io_thread: None,
        };
        let spawn = thread::Builder::new()
            .name("sllm-transport".into())
            .spawn(move || {
                let mut stdout = BufReader::new(stdout);
                let ready = read_frame(&mut stdout);
                let failed = ready.is_err();
                if reply_tx.send(ready).is_err() || failed {
                    return;
                }
                while let Ok(frame) = request_rx.recv() {
                    let reply = stdin
                        .write_all(&frame)
                        .and_then(|()| stdin.flush())
                        .and_then(|()| read_frame(&mut stdout));
                    let failed = reply.is_err();
                    if reply_tx.send(reply).is_err() || failed {
                        break;
                    }
                }
            });
        match spawn {
            Ok(handle) => worker.io_thread = Some(handle),
            Err(error) => {
                worker.terminate();
                return Err(JoshuaError::Io(error));
            }
        }
        let loaded = (|| match worker.receive(budget, cancel)? {
            Reply::Ready { metadata } => {
                if metadata.version != 1 {
                    return Err(protocol(format!(
                        "unsupported version {}; expected 1",
                        metadata.version
                    )));
                }
                if metadata.model_id.is_empty()
                    || !matches!(metadata.kind.as_str(), "neural" | "tiny")
                    || !matches!(metadata.device.as_str(), "cpu" | "cuda")
                    || (metadata.kind == "neural" && metadata.context_window == 0)
                    || metadata.prompt_context_bytes == Some(0)
                    || metadata.conditioned != metadata.prompt_context_bytes.is_some()
                    || metadata.max_nodes != 4096
                {
                    return Err(protocol("invalid ready metadata"));
                }
                Ok(metadata)
            }
            Reply::Error { kind, message } => Err(worker_error(kind, message)),
            _ => Err(protocol("expected ready handshake")),
        })();
        match loaded {
            Ok(metadata) => Ok((worker, metadata)),
            Err(error) => {
                worker.terminate();
                Err(error)
            }
        }
    }

    fn send(&self, frame: Vec<u8>) -> Result<()> {
        self.requests
            .as_ref()
            .expect("live worker")
            .try_send(frame)
            .map_err(|_| protocol("worker request channel closed or busy"))
    }

    fn receive(&self, budget: &Budget, cancel: Option<&AtomicBool>) -> Result<Reply> {
        loop {
            budget.check(cancel)?;
            match self
                .replies
                .as_ref()
                .expect("live worker")
                .recv_timeout(budget.slice())
            {
                Ok(Ok(frame)) => {
                    budget.check(cancel)?;
                    let reply = serde_json::from_slice(&frame)
                        .map_err(|error| protocol(format!("malformed reply: {error}")))?;
                    budget.check(cancel)?;
                    return Ok(reply);
                }
                Ok(Err(error)) => return Err(protocol(format!("transport failed: {error}"))),
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(protocol("worker closed stdout or exited"))
                }
            }
        }
    }

    fn terminate(&mut self) {
        self.requests.take();
        self.replies.take();
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let started = Instant::now();
            loop {
                match child.try_wait() {
                    Ok(Some(_)) => break,
                    _ if started.elapsed() < REAP_TIMEOUT => {
                        thread::sleep(Duration::from_millis(1))
                    }
                    _ => {
                        let _ =
                            thread::Builder::new()
                                .name("sllm-reaper".into())
                                .spawn(move || {
                                    let _ = child.wait();
                                });
                        break;
                    }
                }
            }
        }
        if let Some(handle) = self.io_thread.take() {
            if handle.is_finished() {
                let _ = handle.join();
            }
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        if self.child.is_some() && self.send(b"{\"op\":\"shutdown\"}\n".to_vec()).is_ok() {
            let _ = self.receive(&Budget::new(SHUTDOWN_TIMEOUT), None);
        }
        self.terminate();
    }
}

fn read_frame(reader: &mut impl BufRead) -> io::Result<Vec<u8>> {
    let mut frame = Vec::new();
    loop {
        let buffer = match reader.fill_buf() {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        if buffer.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "SLLM EOF before frame delimiter",
            ));
        }
        let newline = buffer.iter().position(|&byte| byte == b'\n');
        let length = newline.unwrap_or(buffer.len());
        if length > MAX_FRAME_BYTES - 1 - frame.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "SLLM response exceeds 8 MiB",
            ));
        }
        reserve_frame(&mut frame, length);
        frame.extend_from_slice(&buffer[..length]);
        reader.consume(length + usize::from(newline.is_some()));
        if newline.is_some() {
            return Ok(frame);
        }
    }
}

fn invalid(message: impl Into<String>) -> JoshuaError {
    JoshuaError::InvalidRequest(format!("SLLM: {}", message.into()))
}

fn protocol(message: impl Into<String>) -> JoshuaError {
    JoshuaError::Inference(format!("SLLM worker protocol: {}", message.into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outgoing_frame_counts_newline_and_never_grows_past_limit() {
        let budget = Budget::new(Duration::from_secs(10));
        let options = GenerationOptions::default();
        let mut messages = [ChatMessage::text("user", "")];
        let overhead = encode_request(&messages, &options, &budget, None)
            .unwrap()
            .len();
        messages[0].content = "a".repeat(MAX_FRAME_BYTES - overhead);
        let frame = encode_request(&messages, &options, &budget, None).unwrap();
        assert_eq!(frame.len(), MAX_FRAME_BYTES);
        assert!(frame.capacity() <= MAX_FRAME_BYTES);
        assert_eq!(frame.last(), Some(&b'\n'));
        messages[0].content.push('a');
        assert!(matches!(
            encode_request(&messages, &options, &budget, None),
            Err(JoshuaError::InvalidRequest(_))
        ));
    }

    #[test]
    fn incoming_frame_requires_newline_within_limit() {
        let mut bytes = vec![b' '; MAX_FRAME_BYTES];
        bytes[MAX_FRAME_BYTES - 1] = b'\n';
        let frame = read_frame(&mut BufReader::with_capacity(17, bytes.as_slice())).unwrap();
        assert_eq!(frame.len(), MAX_FRAME_BYTES - 1);
        assert!(frame.capacity() <= MAX_FRAME_BYTES);
        bytes[MAX_FRAME_BYTES - 1] = b' ';
        bytes.push(b'\n');
        assert_eq!(
            read_frame(&mut BufReader::with_capacity(17, bytes.as_slice()))
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(
            read_frame(&mut b"{}".as_slice()).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
    }
}
