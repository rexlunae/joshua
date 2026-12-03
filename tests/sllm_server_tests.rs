//! HTTP contracts for tree generation, with a standalone deterministic worker.
//! No checkpoint download, GPU, or process-global runner environment is needed.
#![cfg(unix)]

use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use joshua::server::{create_router, ModelManager, ModelRegistry, ServerMetrics, ServerState};
use joshua::types::ChatCompletionRequest;
use joshua::{ComputeBackend, Engine, EngineOptions, GenerationOptions};
use serde_json::{json, Value};
use tower::ServiceExt;

const SOURCE: &str = "def answer():\n    return 42\n";

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let path = std::env::current_dir()
            .unwrap()
            .join(format!(".joshua-sllm-server-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn manifest(root: &Path, name: &str, checkpoint: &str) -> PathBuf {
    let path = root.join(name);
    std::fs::write(
        &path,
        json!({
            "format": "sllm", "version": 1, "kind": "neural", "checkpoint": checkpoint,
            "language": "python", "allow_unconditional": false
        })
        .to_string(),
    )
    .unwrap();
    path
}

struct Fixture {
    app: Router,
    engine: Arc<Engine>,
    descriptor: PathBuf,
    dir: TempDir,
}

impl Fixture {
    fn new() -> Self {
        Self::named("tree.sllm.json")
    }

    fn named(name: &str) -> Self {
        let dir = TempDir::new();
        let descriptor = manifest(&dir.0, name, "model.bin");
        std::fs::write(dir.0.join("model.bin"), b"fake checkpoint").unwrap();
        let worker = dir.0.join("fake-worker");
        std::fs::write(&worker, r#"#!/bin/sh
printf '%s\n' '{"op":"ready","version":1,"model_id":"tree","kind":"neural","device":"cpu","conditioned":true,"context_window":1024,"prompt_context_bytes":1024,"max_nodes":4096}'
while IFS= read -r request; do
    printf '%s\n' "$request" >> "$2.requests"
    case "$request" in
        *crash-worker*) exit 1 ;;
        *block-generation*) kill -STOP $$ ;;
        *force-length*)
            printf '%s\n' '{"op":"generated","generation":{"text":"def answer():\n    return 42\n","prompt_tokens":7,"completion_tokens":2,"finish_reason":"length"}}'
            ;;
        *'"op":"generate"'*)
            printf '%s\n' '{"op":"generated","generation":{"text":"def answer():\n    return 42\n","prompt_tokens":7,"completion_tokens":9,"finish_reason":"stop"}}'
            ;;
        *) exit 0 ;;
    esac
done
"#).unwrap();
        std::fs::set_permissions(&worker, std::fs::Permissions::from_mode(0o700)).unwrap();
        let engine = Engine::with_sllm_runner(
            &descriptor,
            EngineOptions::default().backend(ComputeBackend::Cpu),
            worker,
            Duration::from_secs(5),
        )
        .unwrap()
        .with_model_directory(&dir.0)
        .unwrap();
        let engine = Arc::new(engine);
        Self {
            app: create_router(Arc::new(ServerState::new(Arc::clone(&engine)))),
            engine,
            descriptor,
            dir,
        }
    }

    fn requests(&self) -> String {
        std::fs::read_to_string(format!("{}.requests", self.descriptor.display()))
            .unwrap_or_default()
    }
}

async fn post(app: &Router, path: &str, body: Value) -> (StatusCode, bool, String) {
    let response = app
        .clone()
        .oneshot(
            Request::post(path)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let sse = response
        .headers()
        .get(header::CONTENT_TYPE)
        .is_some_and(|v| {
            v.to_str()
                .unwrap_or_default()
                .starts_with("text/event-stream")
        });
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .unwrap();
    (status, sse, String::from_utf8(bytes.to_vec()).unwrap())
}

async fn get_json(app: &Router, path: &str) -> Value {
    let response = app
        .clone()
        .oneshot(Request::get(path).body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

fn request(path: &str, stream: bool, prompt: &str) -> Value {
    match path {
        "/api/generate" => {
            json!({"model":"tree", "prompt":prompt, "stream":stream, "options":{"num_predict":4}})
        }
        "/api/chat" => {
            json!({"model":"tree", "messages":[{"role":"user","content":prompt}], "stream":stream, "options":{"num_predict":4}})
        }
        "/v1/completions" => json!({"model":"tree", "prompt":prompt, "max_tokens":4}),
        _ => {
            json!({"model":"tree", "messages":[{"role":"user","content":prompt}], "stream":stream, "max_tokens":4})
        }
    }
}

#[test]
fn model_defaults_apply_only_to_omitted_sampling_fields() {
    let defaults = GenerationOptions {
        top_p: 1.0,
        top_k: 0,
        min_p: 0.0,
        repetition_penalty: 1.0,
        ..Default::default()
    };
    let omitted: ChatCompletionRequest =
        serde_json::from_value(json!({"model":"tree","messages":[]})).unwrap();
    let options = omitted
        .to_generation_options_with_defaults(&defaults)
        .unwrap();
    assert_eq!(
        (
            options.top_p,
            options.top_k,
            options.min_p,
            options.repetition_penalty
        ),
        (1.0, 0, 0.0, 1.0)
    );
    let explicit: ChatCompletionRequest = serde_json::from_value(json!({
        "model":"tree", "messages":[], "top_p":0.9, "top_k":40, "min_p":0.05, "repetition_penalty":1.1
    })).unwrap();
    let options = explicit
        .to_generation_options_with_defaults(&defaults)
        .unwrap();
    assert_eq!(
        (
            options.top_p,
            options.top_k,
            options.min_p,
            options.repetition_penalty
        ),
        (0.9, 40, 0.05, 1.1)
    );
    assert_eq!(omitted.to_generation_options().unwrap().top_k, 0);
}

#[tokio::test]
async fn model_properties_report_tree_defaults_and_capabilities() {
    let fixture = Fixture::new();
    let props = get_json(&fixture.app, "/props").await;
    let defaults = &props["default_generation_settings"];
    assert_eq!(defaults["top_p"], 1.0);
    assert_eq!(defaults["top_k"], 0);
    assert_eq!(defaults["min_p"], 0.0);
    assert_eq!(defaults["repeat_penalty"], 1.0);
    let worker = get_json(&fixture.app, "/v1/worker/info").await;
    assert_eq!(worker["capabilities"]["embeddings"], false);
    assert_eq!(worker["capabilities"]["tools"], false);
    assert_eq!(worker["capabilities"]["streaming"], true);
    assert!(fixture.requests().is_empty());
}

#[tokio::test]
async fn all_completion_apis_preserve_source_usage_and_explicit_finish_reason() {
    let fixture = Fixture::new();
    for prompt in ["write a function", "force-length"] {
        let length = prompt == "force-length";
        let actions = if length { 2 } else { 9 };
        for path in [
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/messages",
            "/api/chat",
            "/api/generate",
        ] {
            let (status, _, body) = post(&fixture.app, path, request(path, false, prompt)).await;
            assert_eq!(status, StatusCode::OK, "{path}: {body}");
            let body: Value = serde_json::from_str(&body).unwrap();
            match path {
                "/v1/messages" => {
                    assert_eq!(body["content"][0]["text"], SOURCE);
                    assert_eq!(
                        body["stop_reason"],
                        if length { "max_tokens" } else { "end_turn" }
                    );
                    assert_eq!(body["usage"]["output_tokens"], actions);
                }
                "/api/chat" | "/api/generate" => {
                    assert_eq!(
                        if path == "/api/chat" {
                            &body["message"]["content"]
                        } else {
                            &body["response"]
                        },
                        SOURCE
                    );
                    assert_eq!(body["done_reason"], if length { "length" } else { "stop" });
                    assert_eq!(body["eval_count"], actions);
                }
                _ => {
                    assert_eq!(
                        if path == "/v1/completions" {
                            &body["choices"][0]["text"]
                        } else {
                            &body["choices"][0]["message"]["content"]
                        },
                        SOURCE
                    );
                    assert_eq!(
                        body["choices"][0]["finish_reason"],
                        if length { "length" } else { "stop" }
                    );
                    assert_eq!(body["usage"]["completion_tokens"], actions);
                    assert_eq!(body["usage"]["total_tokens"], actions + 7);
                }
            }
        }
    }
    let requests = fixture.requests();
    assert_eq!(requests.lines().count(), 10);
    for line in requests.lines() {
        let wire: Value = serde_json::from_str(line).unwrap();
        assert_eq!(wire["request"]["max_tokens"], 4);
        assert_eq!(wire["request"]["top_p"], 1.0);
    }
}

#[tokio::test]
async fn responses_api_accepts_text_and_rejects_unsupported_controls() {
    let fixture = Fixture::new();
    let (status, _, body) = post(
        &fixture.app,
        "/v1/responses",
        json!({"model":"tree","input":"write a function","max_output_tokens":4}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let body: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(body["output"][0]["content"][0]["text"], SOURCE);
    assert_eq!(body["usage"]["output_tokens"], 9);

    let (status, sse, body) = post(
        &fixture.app,
        "/v1/responses",
        json!({
            "model":"tree",
            "input":"write a function",
            "tools":[{"type":"function","name":"edit","parameters":{}}],
            "stream":true
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(!sse);
    assert_eq!(fixture.requests().lines().count(), 1);
}

#[tokio::test]
async fn streams_emit_complete_source_and_worker_finish_reason() {
    let fixture = Fixture::new();
    for prompt in ["write a function", "force-length"] {
        let length = prompt == "force-length";
        for path in [
            "/v1/chat/completions",
            "/v1/messages",
            "/api/chat",
            "/api/generate",
        ] {
            let (status, _, body) = post(&fixture.app, path, request(path, true, prompt)).await;
            assert_eq!(status, StatusCode::OK, "{path}: {body}");
            let events: Vec<Value> = body
                .lines()
                .filter_map(|line| {
                    serde_json::from_str(line.strip_prefix("data: ").unwrap_or(line)).ok()
                })
                .collect();
            let pieces: Vec<&str> = events
                .iter()
                .filter_map(|event| match path {
                    "/v1/chat/completions" => event["choices"][0]["delta"]["content"].as_str(),
                    "/v1/messages" => event["delta"]["text"].as_str(),
                    "/api/chat" if event["done"] == false => event["message"]["content"].as_str(),
                    "/api/generate" if event["done"] == false => event["response"].as_str(),
                    _ => None,
                })
                .filter(|s| !s.is_empty())
                .collect();
            assert_eq!(pieces, [SOURCE], "{path}: {body}");
            if path == "/v1/messages" {
                let start = events
                    .iter()
                    .find(|event| event["type"] == "message_start")
                    .unwrap();
                assert_eq!(start["message"]["usage"]["input_tokens"], 7);
            }
            let reason = events
                .iter()
                .find_map(|event| match path {
                    "/v1/chat/completions" => event["choices"][0]["finish_reason"].as_str(),
                    "/v1/messages" => event["delta"]["stop_reason"].as_str(),
                    _ => event["done_reason"].as_str(),
                })
                .unwrap();
            assert_eq!(
                reason,
                match (path, length) {
                    ("/v1/messages", true) => "max_tokens",
                    ("/v1/messages", false) => "end_turn",
                    (_, true) => "length",
                    (_, false) => "stop",
                }
            );
        }
    }
}

#[tokio::test]
async fn unsupported_requests_fail_before_streaming_or_worker_generation() {
    let fixture = Fixture::new();
    for extra in [
        json!({"top_p":0.9}),
        json!({"top_k":40}),
        json!({"top_k":-1}),
        json!({"min_p":0.05}),
        json!({"repetition_penalty":1.1}),
        json!({"presence_penalty":0.5}),
        json!({"stop":["return"]}),
        json!({"response_format":{"type":"json_object"}}),
        json!({"context_window":1024}),
        json!({"logit_bias":{"12":100}}),
        json!({"tool_choice":"required"}),
        json!({"tool_choice":{"type":"function","function":{"name":"edit"}}}),
        json!({"chat_template_kwargs":{"enable_thinking":true}}),
        json!({"tools":[{"type":"function","function":{"name":"edit"}}],"tool_choice":"none"}),
        json!({"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"AAAA","format":"wav"}}]}]}),
    ] {
        let mut body = request("/v1/chat/completions", true, "write a function");
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let (status, sse, response) = post(&fixture.app, "/v1/chat/completions", body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{response}");
        assert!(!sse, "validation sent SSE headers: {response}");
    }
    for path in ["/v1/chat/completions", "/v1/completions"] {
        let mut body = request(path, true, "write a function");
        body["stream"] = json!(true);
        body["stop_token_ids"] = json!([7]);
        let (status, sse, response) = post(&fixture.app, path, body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{path}: {response}");
        assert!(!sse, "{path} validation sent SSE headers: {response}");
    }
    for path in ["/api/chat", "/api/generate"] {
        for extra in [
            json!({"options":{"top_p":0.9}}),
            json!({"options":{"num_ctx":1024}}),
            json!({"options":{"repeat_penalty":1.1}}),
            json!({"options":{"num_predict":-1}}),
            json!({"options":{"num_predict":0}}),
            json!({"format":"json"}),
            json!({"images":["AAAA"]}),
            json!({"context":[1,2,3]}),
        ] {
            let mut body = request(path, true, "write a function");
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let (status, _, response) = post(&fixture.app, path, body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{path}: {response}");
        }
    }
    let (status, sse, body) = post(&fixture.app, "/v1/messages", json!({
        "model":"tree", "messages":[{"role":"user","content":"write a function"}],
        "max_tokens":4, "stream":true, "tools":[{"name":"edit","input_schema":{}}], "tool_choice":{"type":"none"}
    })).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(!sse);
    assert!(
        fixture.requests().is_empty(),
        "rejected request reached worker"
    );
}

#[tokio::test]
async fn ollama_rejects_loaded_and_unloaded_sllm_adapter_bases_without_replacing_adapter() {
    let fixture = Fixture::new();
    manifest(&fixture.dir.0, "cold.sllm.json", "model.bin");
    let app = create_router(Arc::new(ServerState {
        manager: Some(managed_manager(&fixture.dir.0)),
        ..ServerState::new(Arc::clone(&fixture.engine))
    }));
    let adapter_dir = fixture.dir.0.join(".adapters/custom-code");
    std::fs::create_dir_all(&adapter_dir).unwrap();
    let manifest_path = adapter_dir.join("joshua-adapter.json");
    let original = br#"{"from":"previous-base","adapter":"."}"#;
    std::fs::write(&manifest_path, original).unwrap();

    for base in ["tree", "cold"] {
        let (status, _, response) = post(
            &app,
            "/api/create",
            json!({
                "model":"custom-code",
                "from":base,
                "adapters":{"adapter_model.safetensors":"sha256:0000000000000000000000000000000000000000000000000000000000000000"},
                "stream":false
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{base}: {response}");
        assert!(response.contains("cannot be used as Ollama adapter bases"));
        assert_eq!(std::fs::read(&manifest_path).unwrap(), original);
    }
}

#[tokio::test]
async fn dropping_openai_sllm_streams_cancels_worker_generation() {
    for (path, body) in [
        (
            "/v1/chat/completions",
            json!({
                "model":"tree", "messages":[{"role":"user","content":"block-generation"}],
                "max_tokens":4, "stream":true
            }),
        ),
        (
            "/v1/completions",
            json!({
                "model":"tree", "prompt":"block-generation", "max_tokens":4, "stream":true
            }),
        ),
    ] {
        let fixture = Fixture::new();
        let response = fixture
            .app
            .clone()
            .oneshot(
                Request::post(path)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        for _ in 0..100 {
            if fixture.requests().contains("\"op\":\"generate\"") {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            fixture.requests().contains("\"op\":\"generate\""),
            "worker did not begin generation"
        );
        drop(response.into_body());

        let next = if path == "/v1/chat/completions" {
            request(path, false, "write a function")
        } else {
            json!({"model":"tree","prompt":"write a function","max_tokens":4,"stream":false})
        };
        let next_request = tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                let result = post(&fixture.app, path, next.clone()).await;
                if result.0 != StatusCode::SERVICE_UNAVAILABLE {
                    break result;
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        })
        .await
        .expect("cancelled worker kept the next generation blocked");
        assert_eq!(next_request.0, StatusCode::OK, "{}", next_request.2);
    }
}

fn managed_manager(root: &Path) -> ModelManager {
    ModelManager {
        model_dir: root.to_path_buf(),
        engine_options: Arc::new(|_| EngineOptions::default()),
        npu_backend: None,
        max_concurrency: None,
        max_output_tokens: None,
        allow_private_pull: false,
        #[cfg(feature = "distributed")]
        workers: vec!["127.0.0.1:1".parse().unwrap()],
        #[cfg(feature = "distributed")]
        cluster_key: None,
    }
}

fn managed_app(root: &Path) -> Router {
    create_router(Arc::new(ServerState {
        models: ModelRegistry::default(),
        manager: Some(managed_manager(root)),
        whisper: None,
        api_key: None,
        cors_origins: Vec::new(),
        metrics: Arc::new(ServerMetrics::default()),
        reasoning_format: Default::default(),
        responses: Default::default(),
        allow_runtime_lora: false,
    }))
}

#[test]
fn model_manager_discovers_sllm_without_a_worker_or_weight_load() {
    let dir = TempDir::new();
    let family = dir.0.join("python");
    std::fs::create_dir(&family).unwrap();
    std::fs::write(family.join("model.bin"), b"checkpoint").unwrap();
    manifest(&family, "tree.sllm.json", "model.bin");
    let manager = managed_manager(&dir.0);
    let models = manager.unloaded(&[]);
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].0, "tree");
}

#[test]
fn model_manager_discovers_in_root_gguf_symlinks() {
    let dir = TempDir::new();
    let target = dir.0.join(".weights");
    std::fs::write(&target, b"GGUF placeholder").unwrap();
    let link = dir.0.join("model.gguf");
    symlink(target, &link).unwrap();

    let models = managed_manager(&dir.0).unloaded(&[]);
    assert_eq!(models, vec![("model".into(), link)]);
}

#[tokio::test]
async fn startup_preserves_filename_id_without_reloading() {
    let fixture = Fixture::named("file-id.sllm.json");
    assert_eq!(fixture.engine.model_name(), "tree");
    let registry = ModelRegistry::with_model_named(Arc::clone(&fixture.engine), "file-id");
    assert_eq!(registry.list().len(), 1);
    let state = Arc::new(ServerState {
        models: registry,
        manager: Some(ModelManager {
            engine_options: Arc::new(|_| panic!("startup model must not reload")),
            ..managed_manager(&fixture.dir.0)
        }),
        whisper: None,
        api_key: None,
        cors_origins: Vec::new(),
        metrics: Arc::new(ServerMetrics::default()),
        reasoning_format: Default::default(),
        responses: Default::default(),
        allow_runtime_lora: false,
    });
    let (_, selected) = state
        .resolve("file-id")
        .ok()
        .expect("startup model did not resolve");
    assert!(Arc::ptr_eq(&selected, &fixture.engine));
    assert_eq!(state.models.list().len(), 1);
}

#[tokio::test]
async fn worker_restarts_recheck_descriptor_checkpoint_and_sidecar_confinement() {
    for changed in ["descriptor", "checkpoint", "sidecar"] {
        let fixture = Fixture::new();
        let outside = TempDir::new();
        let external = outside.0.join("model.bin");
        std::fs::write(&external, b"outside").unwrap();
        let (status, _, _) = post(
            &fixture.app,
            "/api/generate",
            request("/api/generate", false, "crash-worker"),
        )
        .await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        match changed {
            "descriptor" => {
                manifest(&fixture.dir.0, "tree.sllm.json", external.to_str().unwrap());
            }
            "checkpoint" => {
                std::fs::remove_file(fixture.dir.0.join("model.bin")).unwrap();
                symlink(&external, fixture.dir.0.join("model.bin")).unwrap();
            }
            "sidecar" => {
                symlink(&external, fixture.dir.0.join("model.bin.prompt.bin")).unwrap();
            }
            _ => unreachable!(),
        }
        let (status, _, body) = post(
            &fixture.app,
            "/api/generate",
            request("/api/generate", false, "write a function"),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{changed}: {body}");
        assert_eq!(fixture.requests().lines().count(), 1);
    }
}

#[tokio::test]
async fn ollama_nonstreaming_disconnects_cancel_the_active_worker() {
    for path in ["/api/chat", "/api/generate"] {
        let fixture = Fixture::new();
        let app = fixture.app.clone();
        let pending = tokio::spawn(async move {
            post(&app, path, request(path, false, "block-generation")).await
        });
        tokio::time::timeout(Duration::from_secs(2), async {
            while !fixture.requests().contains("block-generation") {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        pending.abort();
        assert!(pending.await.unwrap_err().is_cancelled());
        tokio::time::timeout(Duration::from_secs(2), async {
            while fixture.engine.in_flight() != 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        let (status, _, body) =
            post(&fixture.app, path, request(path, false, "write a function")).await;
        assert_eq!(status, StatusCode::OK, "{path}: {body}");
    }
}

#[tokio::test]
async fn ollama_system_content_reaches_the_prompt_encoder() {
    let fixture = Fixture::new();
    let mut body = request("/api/generate", false, "write a function");
    body["system"] = json!("Return Python source only");
    let (status, _, response) = post(&fixture.app, "/api/generate", body.clone()).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    let wire: Value = serde_json::from_str(fixture.requests().lines().next().unwrap()).unwrap();
    assert_eq!(wire["request"]["messages"][0]["role"], "system");
    assert_eq!(
        wire["request"]["messages"][0]["content"],
        "Return Python source only"
    );
    assert_eq!(wire["request"]["messages"][1]["role"], "user");
    body["messages"] = json!([{"role":"user","content":"write a function"}]);
    let (status, _, response) = post(&fixture.app, "/api/chat", body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{response}");
    assert_eq!(fixture.requests().lines().count(), 1);
}

#[test]
fn inventory_disambiguates_cross_format_id_collisions() {
    let dir = TempDir::new();
    let mut header = b"GGUF".to_vec();
    header.extend_from_slice(&3u32.to_le_bytes());
    header.extend_from_slice(&0u64.to_le_bytes());
    header.extend_from_slice(&1u64.to_le_bytes());
    header.extend_from_slice(&("general.architecture".len() as u64).to_le_bytes());
    header.extend_from_slice(b"general.architecture");
    header.extend_from_slice(&8u32.to_le_bytes());
    header.extend_from_slice(&5u64.to_le_bytes());
    header.extend_from_slice(b"llama");
    std::fs::write(dir.0.join("tree.gguf"), header).unwrap();
    std::fs::write(dir.0.join("model.bin"), b"checkpoint").unwrap();
    manifest(&dir.0, "tree.sllm.json", "model.bin");
    let ids = managed_manager(&dir.0)
        .unloaded(&[])
        .into_iter()
        .map(|(id, _)| id)
        .collect::<Vec<_>>();
    assert_eq!(ids.len(), 2);
    assert!(ids.contains(&"tree.gguf".to_string()));
    assert!(ids.contains(&"tree.sllm.json".to_string()));
}

#[tokio::test]
async fn managed_loads_reject_descriptor_checkpoint_and_sidecar_escapes() {
    let root = TempDir::new();
    let outside = TempDir::new();
    std::fs::write(outside.0.join("model.bin"), b"outside").unwrap();
    let external = manifest(&outside.0, "outside.sllm.json", "model.bin");
    symlink(&external, root.0.join("descriptor.sllm.json")).unwrap();
    symlink(outside.0.join("model.bin"), root.0.join("model.bin")).unwrap();
    manifest(&root.0, "checkpoint.sllm.json", "model.bin");
    manifest(
        &root.0,
        "absolute.sllm.json",
        outside.0.join("model.bin").to_str().unwrap(),
    );
    manifest(
        &root.0,
        "relative.sllm.json",
        &format!(
            "../{}/model.bin",
            outside.0.file_name().unwrap().to_str().unwrap()
        ),
    );
    let app = managed_app(&root.0);
    for name in [
        "descriptor.sllm.json",
        "checkpoint.sllm.json",
        "absolute.sllm.json",
        "relative.sllm.json",
    ] {
        let (status, _, body) =
            post(&app, "/v1/models/load", json!({"model":name,"local":true})).await;
        assert!(status.is_client_error(), "{name}: {status} {body}");
    }
    assert!(managed_manager(&root.0).unloaded(&[]).is_empty());
    std::fs::remove_file(root.0.join("model.bin")).unwrap();
    std::fs::write(root.0.join("model.bin"), b"inside").unwrap();
    for suffix in [".json", ".text.bin", ".prompt.bin", ".text-prompt.bin"] {
        let path = root.0.join(format!("model.bin{suffix}"));
        symlink(outside.0.join("model.bin"), &path).unwrap();
        let (status, _, body) = post(
            &app,
            "/v1/models/load",
            json!({"model":"checkpoint.sllm.json","local":true}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{suffix}: {body}");
        assert!(managed_manager(&root.0).unloaded(&[]).is_empty());
        std::fs::remove_file(path).unwrap();
    }
    let nested = root.0.join("nested");
    std::fs::create_dir(&nested).unwrap();
    let target = manifest(&nested, "actual.sllm.json", "model.bin");
    symlink(outside.0.join("model.bin"), nested.join("model.bin")).unwrap();
    symlink(target, root.0.join("alias.sllm.json")).unwrap();
    let (status, _, body) = post(
        &app,
        "/v1/models/load",
        json!({"model":"alias.sllm.json","local":true}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
}

#[tokio::test]
async fn model_load_rechecks_checkpoint_containment_after_discovery() {
    let root = TempDir::new();
    let outside = TempDir::new();
    std::fs::write(root.0.join("model.bin"), b"inside").unwrap();
    std::fs::write(outside.0.join("model.bin"), b"outside").unwrap();
    manifest(&root.0, "tree.sllm.json", "model.bin");
    std::fs::remove_file(root.0.join("model.bin")).unwrap();
    symlink(outside.0.join("model.bin"), root.0.join("model.bin")).unwrap();
    let (status, _, body) = post(
        &managed_app(&root.0),
        "/v1/models/load",
        json!({"model":"tree.sllm.json","local":true}),
    )
    .await;
    assert!(status.is_client_error(), "{status}: {body}");
}

#[tokio::test]
async fn neural_checkpoints_cannot_hide_recorder_extension_rewrites() {
    let root = TempDir::new();
    let outside = TempDir::new();
    std::fs::write(root.0.join("model.pt"), b"inside").unwrap();
    std::fs::write(outside.0.join("model.bin"), b"outside").unwrap();
    symlink(outside.0.join("model.bin"), root.0.join("model.bin")).unwrap();
    manifest(&root.0, "tree.sllm.json", "model.pt");
    let (status, _, body) = post(
        &managed_app(&root.0),
        "/v1/models/load",
        json!({"model":"tree.sllm.json","local":true}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body.contains("must end in .bin"), "{body}");
}

#[tokio::test]
async fn managed_sllm_rejects_ambiguous_directories_and_remote_placement() {
    let root = TempDir::new();
    std::fs::write(root.0.join("model.bin"), b"inside").unwrap();
    manifest(&root.0, "one.sllm.json", "model.bin");
    manifest(&root.0, "two.sllm.json", "model.bin");
    let app = managed_app(&root.0);
    for body in [
        json!({"model":".","local":true}),
        json!({"model":"one.sllm.json","workers":["127.0.0.1:1"]}),
        json!({"model":"one.sllm.json","local":true,"n_ctx":128}),
    ] {
        let (status, _, response) = post(&app, "/v1/models/load", body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{response}");
    }
    #[cfg(feature = "distributed")]
    {
        let (status, _, body) =
            post(&app, "/v1/models/load", json!({"model":"one.sllm.json"})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(body.contains("local: true"), "{body}");
    }
}
