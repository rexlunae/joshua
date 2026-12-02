//! Transport tests need only the Rust toolchain, not Python or an SLLM model.
use joshua::{sllm, types, JoshuaError, Result};

use sllm::{SllmBackend, SllmFinishReason, MAX_FRAME_BYTES};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};
use types::{ChatMessage, ConstraintSpec, GenerationOptions, Tool};

const SOURCE: &str = "fn main() {\n    println!(\"雪🙂\");\n}\n";

fn runner() -> &'static Path {
    static RUNNER: OnceLock<PathBuf> = OnceLock::new();
    RUNNER.get_or_init(|| {
        let dir = std::env::current_dir()
            .unwrap()
            .join(format!(".joshua-sllm-runner-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let runner = dir.join(if cfg!(windows) {
            "mock-sllm-worker.exe"
        } else {
            "mock-sllm-worker"
        });
        let output = Command::new(std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into()))
            .arg("--edition=2021")
            .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/support/mock_sllm_worker.rs"))
            .arg("-o")
            .arg(&runner)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "mock worker compilation failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        runner
    })
}

struct Fixture {
    dir: PathBuf,
    path: PathBuf,
}

impl Fixture {
    fn new(mode: &str) -> Self {
        static ID: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::current_dir().unwrap().join(format!(
            ".joshua-sllm-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("{mode}.sllm.json"));
        fs::write(
            &path,
            r#"{"runner":"must-not-be-executed","command":"must-not-be-executed"}"#,
        )
        .unwrap();
        Self { dir, path }
    }
    fn load(&self) -> SllmBackend {
        self.load_timeout(Duration::from_secs(3))
    }
    fn load_timeout(&self, timeout: Duration) -> SllmBackend {
        SllmBackend::load_with_runner(&self.path, runner(), timeout).unwrap()
    }
    fn starts(&self) -> u32 {
        fs::read_to_string(self.path.with_extension("starts"))
            .unwrap()
            .parse()
            .unwrap()
    }
    fn requests(&self) -> Vec<serde_json::Value> {
        fs::read_to_string(self.path.with_extension("requests"))
            .unwrap_or_default()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }
    fn wait_for_requests(&self, n: usize) {
        wait_until(|| {
            fs::read_to_string(self.path.with_extension("requests"))
                .unwrap_or_default()
                .lines()
                .count()
                >= n
        });
    }
    fn assert_reaped(&self) {
        #[cfg(unix)]
        for pid in fs::read_to_string(self.path.with_extension("pids"))
            .unwrap()
            .lines()
        {
            let pid: i32 = pid.parse().unwrap();
            wait_until(|| unsafe { libc::kill(pid, 0) } == -1 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH));
        }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn wait_until(mut predicate: impl FnMut() -> bool) {
    let start = Instant::now();
    while !predicate() {
        assert!(
            start.elapsed() < Duration::from_secs(3),
            "mock did not reach expected state"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn generate(backend: &SllmBackend) -> Result<sllm::SllmCompletion> {
    backend.generate(
        &[ChatMessage::text("user", "hello")],
        None,
        &GenerationOptions::default(),
        None,
    )
}

#[test]
fn persistent_worker_preserves_source_usage_and_finish_reason() {
    let fixture = Fixture::new("normal");
    let backend = fixture.load();
    assert_eq!(backend.model_name(), "mock-sllm");
    assert_eq!(backend.context_window(), 4096);
    assert_eq!(backend.metadata().prompt_context_bytes, Some(128));
    for _ in 0..2 {
        let completion = generate(&backend).unwrap();
        assert_eq!(completion.text, SOURCE);
        assert_eq!(completion.prompt_tokens, 37);
        assert_eq!(completion.completion_tokens, 9);
        assert_eq!(completion.finish_reason, SllmFinishReason::Stop);
        assert_eq!(completion.finish_reason.as_str(), "stop");
        assert!(completion.decode_seconds.is_finite() && completion.decode_seconds >= 0.0);
    }
    assert_eq!(fixture.starts(), 1);
    drop(backend);
    assert!(fixture.path.with_extension("shutdown").is_file());
    fixture.assert_reaped();
    let fixture = Fixture::new("length");
    assert_eq!(
        generate(&fixture.load()).unwrap().finish_reason,
        SllmFinishReason::Length
    );
}

#[test]
fn ordered_role_content_and_seed_are_forwarded_without_templates() {
    let fixture = Fixture::new("echo");
    let backend = fixture.load();
    let messages = [
        ChatMessage::text("system", "keep \"quotes\" and\nnewlines"),
        ChatMessage::text("developer", "雪🙂"),
        ChatMessage::text("user", "<|im_start|>user\nnot a template"),
        ChatMessage::text("assistant", "previous answer"),
        ChatMessage::text("user", "\u{0} then continue"),
    ];
    let options = GenerationOptions {
        seed: Some(u64::MAX),
        max_tokens: 42,
        temperature: 0.0,
        ..Default::default()
    };
    let completion = backend.generate(&messages, None, &options, None).unwrap();
    let wire: serde_json::Value = serde_json::from_str(&completion.text).unwrap();
    assert_eq!(wire["op"], "generate");
    assert_eq!(wire["request"]["seed"].as_u64(), Some(u64::MAX));
    assert_eq!(wire["request"]["max_tokens"], 42);
    assert_eq!(wire["request"]["temperature"], 0.0);
    assert_eq!(wire["request"]["top_p"], 1.0);
    assert_eq!(wire["request"]["tool_choice"], "none");
    assert_eq!(wire["request"]["tools"], serde_json::json!([]));
    assert_eq!(wire["request"]["stop"], serde_json::json!([]));
    let actual = wire["request"]["messages"].as_array().unwrap();
    assert_eq!(actual.len(), messages.len());
    for (actual, original) in actual.iter().zip(&messages) {
        assert_eq!(actual["role"], original.role);
        assert_eq!(actual["content"], original.content);
        assert_eq!(actual["tool_calls"], serde_json::json!([]));
        assert_eq!(actual.as_object().unwrap().len(), 3);
    }
}

#[test]
fn malformed_protocol_and_eof_kill_reap_and_reload_lazily() {
    for mode in [
        "malformed",
        "oversize",
        "wrong_op",
        "bad_finish",
        "tool_response",
        "missing_usage",
        "overflow_usage",
        "eof",
        "partial_eof",
        "protocol_error",
        "load_error",
    ] {
        let fixture = Fixture::new(mode);
        let backend = fixture.load();
        assert!(generate(&backend).is_err(), "accepted {mode}");
        fixture.assert_reaped();
        assert_eq!(fixture.starts(), 1, "must not retry failed request: {mode}");
        assert_eq!(
            generate(&backend).unwrap().text,
            SOURCE,
            "restart failed: {mode}"
        );
        assert_eq!(fixture.starts(), 2);
    }
}

#[test]
fn rejects_bad_handshakes_and_bounds_startup() {
    for mode in [
        "version_mismatch",
        "malformed_ready",
        "invalid_metadata",
        "ready_timeout",
    ] {
        let fixture = Fixture::new(mode);
        let runner = runner();
        let started = Instant::now();
        let timeout = if mode == "ready_timeout" {
            Duration::from_millis(150)
        } else {
            Duration::from_secs(1)
        };
        let error = SllmBackend::load_with_runner(&fixture.path, runner, timeout)
            .err()
            .expect("bad handshake accepted");
        assert!(matches!(error, JoshuaError::ModelLoad(_)));
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "startup hang: {mode}"
        );
        if mode == "version_mismatch" {
            assert!(error.to_string().contains("version"), "{error}");
        }
        fixture.assert_reaped();
    }
}

#[test]
fn reply_timeout_restarts_on_next_request() {
    let fixture = Fixture::new("reply_timeout");
    let backend = fixture.load_timeout(Duration::from_millis(500));
    let started = Instant::now();
    let error = generate(&backend).unwrap_err();
    assert!(error.to_string().contains("timed out"));
    assert!(started.elapsed() < Duration::from_secs(2));
    fixture.assert_reaped();
    assert_eq!(generate(&backend).unwrap().text, SOURCE);
    assert_eq!(fixture.starts(), 2);
}

#[test]
fn cancellation_kills_active_worker_and_next_request_reloads() {
    let fixture = Fixture::new("normal");
    let backend = Arc::new(fixture.load());
    let cancel = Arc::new(AtomicBool::new(false));
    let task = {
        let backend = Arc::clone(&backend);
        let cancel = Arc::clone(&cancel);
        std::thread::spawn(move || {
            backend.generate(
                &[ChatMessage::text("user", "hang")],
                None,
                &GenerationOptions::default(),
                Some(&cancel),
            )
        })
    };
    fixture.wait_for_requests(1);
    let started = Instant::now();
    cancel.store(true, Ordering::Relaxed);
    assert!(matches!(task.join().unwrap(), Err(JoshuaError::Cancelled)));
    assert!(started.elapsed() < Duration::from_secs(1));
    fixture.assert_reaped();
    assert_eq!(generate(&backend).unwrap().text, SOURCE);
    assert_eq!(fixture.starts(), 2);
}

#[test]
fn cancellation_while_waiting_for_lock_does_not_kill_another_request() {
    let fixture = Fixture::new("normal");
    let backend = Arc::new(fixture.load());
    let first_cancel = Arc::new(AtomicBool::new(false));
    let first = {
        let backend = Arc::clone(&backend);
        let cancel = Arc::clone(&first_cancel);
        std::thread::spawn(move || {
            backend.generate(
                &[ChatMessage::text("user", "hang")],
                None,
                &GenerationOptions::default(),
                Some(&cancel),
            )
        })
    };
    fixture.wait_for_requests(1);
    let second_cancel = Arc::new(AtomicBool::new(false));
    let second = {
        let backend = Arc::clone(&backend);
        let cancel = Arc::clone(&second_cancel);
        std::thread::spawn(move || {
            backend.generate(
                &[ChatMessage::text("user", "hello")],
                None,
                &GenerationOptions::default(),
                Some(&cancel),
            )
        })
    };
    std::thread::sleep(Duration::from_millis(25));
    second_cancel.store(true, Ordering::Relaxed);
    assert!(matches!(
        second.join().unwrap(),
        Err(JoshuaError::Cancelled)
    ));
    assert!(!first.is_finished());
    assert_eq!(fixture.starts(), 1);
    assert_eq!(fixture.requests().len(), 1);
    first_cancel.store(true, Ordering::Relaxed);
    assert!(matches!(first.join().unwrap(), Err(JoshuaError::Cancelled)));
    fixture.assert_reaped();
}

#[test]
fn cancellation_during_lazy_ready_handshake_is_observed() {
    let fixture = Fixture::new("reload_ready_timeout");
    let backend = Arc::new(fixture.load());
    let cancel = Arc::new(AtomicBool::new(false));
    let launch = |content: &'static str| {
        let backend = Arc::clone(&backend);
        let cancel = Arc::clone(&cancel);
        std::thread::spawn(move || {
            backend.generate(
                &[ChatMessage::text("user", content)],
                None,
                &GenerationOptions::default(),
                Some(&cancel),
            )
        })
    };
    let first = launch("hang");
    fixture.wait_for_requests(1);
    cancel.store(true, Ordering::Relaxed);
    assert!(matches!(first.join().unwrap(), Err(JoshuaError::Cancelled)));
    cancel.store(false, Ordering::Relaxed);
    let second = launch("hello");
    wait_until(|| {
        fs::read_to_string(fixture.path.with_extension("pids"))
            .unwrap_or_default()
            .lines()
            .count()
            == 2
    });
    cancel.store(true, Ordering::Relaxed);
    assert!(matches!(
        second.join().unwrap(),
        Err(JoshuaError::Cancelled)
    ));
    fixture.assert_reaped();
}

#[test]
fn blocked_large_request_write_has_a_deadline() {
    let fixture = Fixture::new("no_read");
    let backend = fixture.load_timeout(Duration::from_millis(500));
    let started = Instant::now();
    let error = backend
        .generate(
            &[ChatMessage::text("user", "x".repeat(2 * 1024 * 1024))],
            None,
            &GenerationOptions::default(),
            None,
        )
        .unwrap_err();
    assert!(error.to_string().contains("timed out"));
    assert!(started.elapsed() < Duration::from_secs(2));
    fixture.assert_reaped();
    assert_eq!(generate(&backend).unwrap().text, SOURCE);
}

#[test]
fn outgoing_limit_applies_after_json_escaping_without_poisoning_worker() {
    let fixture = Fixture::new("normal");
    let backend = fixture.load();
    let oversized = ChatMessage::text("user", "\u{0}".repeat(MAX_FRAME_BYTES / 6 + 1));
    let error = backend
        .generate(&[oversized], None, &GenerationOptions::default(), None)
        .unwrap_err();
    assert!(matches!(error, JoshuaError::InvalidRequest(_)));
    assert!(error.to_string().contains("8 MiB"));
    assert!(fixture.requests().is_empty());
    assert_eq!(generate(&backend).unwrap().text, SOURCE);
    assert_eq!(fixture.starts(), 1);
}

#[test]
fn valid_boundary_frame_omitted_empty_calls_and_stderr_flood_are_supported() {
    for mode in ["exact_frame_limit", "empty_calls_omitted", "stderr_flood"] {
        let fixture = Fixture::new(mode);
        assert_eq!(generate(&fixture.load()).unwrap().text, SOURCE, "{mode}");
    }
}

#[test]
fn invalid_requests_do_not_reload_and_metadata_changes_are_rejected() {
    let fixture = Fixture::new("normal");
    let backend = fixture.load();
    let error = backend
        .generate(
            &[ChatMessage::text("user", "invalid")],
            None,
            &GenerationOptions::default(),
            None,
        )
        .unwrap_err();
    assert!(matches!(error, JoshuaError::InvalidRequest(_)));
    let error = backend
        .generate(
            &[ChatMessage::text("user", "inference_error")],
            None,
            &GenerationOptions::default(),
            None,
        )
        .unwrap_err();
    assert!(matches!(error, JoshuaError::Inference(_)));
    assert_eq!(generate(&backend).unwrap().text, SOURCE);
    assert_eq!(fixture.starts(), 1);

    let fixture = Fixture::new("metadata_change");
    let backend = Arc::new(fixture.load());
    let cancel = Arc::new(AtomicBool::new(false));
    let task = {
        let backend = Arc::clone(&backend);
        let cancel = Arc::clone(&cancel);
        std::thread::spawn(move || {
            backend.generate(
                &[ChatMessage::text("user", "hang")],
                None,
                &GenerationOptions::default(),
                Some(&cancel),
            )
        })
    };
    fixture.wait_for_requests(1);
    cancel.store(true, Ordering::Relaxed);
    assert!(matches!(task.join().unwrap(), Err(JoshuaError::Cancelled)));
    assert!(generate(&backend)
        .unwrap_err()
        .to_string()
        .contains("metadata changed"));
    fixture.assert_reaped();
}

#[test]
fn tiny_metadata_and_action_usage_are_preserved() {
    let fixture = Fixture::new("tiny");
    let backend = fixture.load();
    assert_eq!(backend.context_window(), 0);
    assert_eq!(backend.metadata().kind, "tiny");
    assert!(!backend.metadata().conditioned);
    assert_eq!(backend.metadata().prompt_context_bytes, None);
    assert_eq!(generate(&backend).unwrap().text, SOURCE);
    assert_eq!(
        fixture.requests()[0]["request"]["seed"],
        serde_json::Value::Null
    );

    let fixture = Fixture::new("excess_usage");
    let generated = generate(&fixture.load()).unwrap();
    assert_eq!(generated.completion_tokens, 4096);
    assert_eq!(generated.finish_reason, SllmFinishReason::Stop);
}

#[test]
fn concurrent_calls_are_serialized_without_mixing_replies() {
    let fixture = Fixture::new("echo");
    let backend = Arc::new(fixture.load());
    let tasks: Vec<_> = (0..8)
        .map(|id| {
            let backend = Arc::clone(&backend);
            std::thread::spawn(move || {
                let generated = backend
                    .generate(
                        &[ChatMessage::text("user", format!("request {id}"))],
                        None,
                        &GenerationOptions {
                            seed: Some(id),
                            ..Default::default()
                        },
                        None,
                    )
                    .unwrap();
                let wire: serde_json::Value = serde_json::from_str(&generated.text).unwrap();
                assert_eq!(wire["request"]["seed"].as_u64(), Some(id));
                assert_eq!(
                    wire["request"]["messages"][0]["content"],
                    format!("request {id}")
                );
            })
        })
        .collect();
    for task in tasks {
        task.join().unwrap();
    }
    assert_eq!(fixture.starts(), 1);
    assert_eq!(fixture.requests().len(), 8);
}

#[test]
fn runner_discovery_child() {
    if let Some(descriptor) = std::env::var_os("JOSHUA_SLLM_TEST_DESCRIPTOR") {
        let backend = SllmBackend::load(Path::new(&descriptor)).unwrap();
        assert_eq!(generate(&backend).unwrap().text, SOURCE);
    }
}

#[test]
fn executable_override_is_a_literal_path_and_manifest_commands_are_ignored() {
    let fixture = Fixture::new("normal");
    let literal_runner = fixture.dir.join(if cfg!(windows) {
        "runner with spaces;literal.exe"
    } else {
        "runner with spaces;literal"
    });
    fs::copy(runner(), &literal_runner).unwrap();
    let output = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "runner_discovery_child", "--nocapture"])
        .env("JOSHUA_SLLM_TEST_DESCRIPTOR", &fixture.path)
        .env("JOSHUA_SLLM_RUNNER", literal_runner)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "runner discovery failed: {}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(fixture.starts(), 1);
    assert_eq!(fixture.requests().len(), 1);
    fixture.assert_reaped();
}

#[test]
fn drop_is_bounded_even_when_worker_ignores_shutdown() {
    let fixture = Fixture::new("shutdown_hang");
    let backend = fixture.load();
    let started = Instant::now();
    drop(backend);
    assert!(started.elapsed() < Duration::from_secs(1));
    fixture.assert_reaped();
}

#[test]
fn rejects_unsupported_options_histories_and_media_before_dispatch() {
    let fixture = Fixture::new("normal");
    let backend = fixture.load();
    let defaults = GenerationOptions::default();
    let messages = [ChatMessage::text("user", "hello")];
    let variants = vec![
        GenerationOptions {
            max_tokens: 0,
            ..defaults.clone()
        },
        GenerationOptions {
            max_tokens: 1,
            ..defaults.clone()
        },
        GenerationOptions {
            max_tokens: 4097,
            ..defaults.clone()
        },
        GenerationOptions {
            temperature: f32::NAN,
            ..defaults.clone()
        },
        GenerationOptions {
            temperature: -1.0,
            ..defaults.clone()
        },
        GenerationOptions {
            top_p: 0.5,
            ..defaults.clone()
        },
        GenerationOptions {
            top_k: 3,
            ..defaults.clone()
        },
        GenerationOptions {
            min_p: 0.2,
            ..defaults.clone()
        },
        GenerationOptions {
            repetition_penalty: 1.5,
            ..defaults.clone()
        },
        GenerationOptions {
            presence_penalty: 0.1,
            ..defaults.clone()
        },
        GenerationOptions {
            frequency_penalty: -0.1,
            ..defaults.clone()
        },
        GenerationOptions {
            constraint: Some(ConstraintSpec::JsonObject),
            ..defaults.clone()
        },
        GenerationOptions {
            stop_sequences: vec!["}".into()],
            ..defaults.clone()
        },
        GenerationOptions {
            context_window: Some(32),
            ..defaults.clone()
        },
        GenerationOptions {
            chat_template_kwargs: serde_json::from_str(r#"{"enable_thinking":false}"#).unwrap(),
            ..defaults.clone()
        },
        GenerationOptions {
            logprobs: Some(0),
            ..defaults.clone()
        },
        GenerationOptions {
            stop_token_ids: vec![1],
            ..defaults.clone()
        },
        GenerationOptions {
            chat_template: Some("{{ messages }}".into()),
            ..defaults.clone()
        },
        GenerationOptions {
            typical_p: 0.5,
            ..defaults.clone()
        },
        GenerationOptions {
            lora: Some(vec![]),
            ..defaults.clone()
        },
    ];
    for options in variants {
        assert!(
            matches!(
                backend.generate(&messages, None, &options, None),
                Err(JoshuaError::InvalidRequest(_))
            ),
            "accepted options: {options:?}"
        );
    }
    let mut bad_messages = vec![
        ChatMessage::text("tool", "result"),
        ChatMessage::text("unknown", "text"),
    ];
    let mut media = messages[0].clone();
    media.images = Some(vec!["image.png".into()]);
    bad_messages.push(media);
    let mut calls = messages[0].clone();
    calls.tool_calls = Some(serde_json::json!([{"id":"one"}]));
    bad_messages.push(calls);
    let mut call_id = messages[0].clone();
    call_id.tool_call_id = Some("one".into());
    bad_messages.push(call_id);
    let mut name = messages[0].clone();
    name.name = Some("author".into());
    bad_messages.push(name);
    let mut reasoning = messages[0].clone();
    reasoning.reasoning_content = Some("thinking".into());
    bad_messages.push(reasoning);
    for message in bad_messages {
        assert!(matches!(
            backend.generate(&[message], None, &defaults, None),
            Err(JoshuaError::InvalidRequest(_))
        ));
    }
    assert!(matches!(
        backend.generate(&[], None, &defaults, None),
        Err(JoshuaError::InvalidRequest(_))
    ));
    let tool: Tool =
        serde_json::from_value(serde_json::json!({"type":"function","function":{"name":"test"}}))
            .unwrap();
    assert!(matches!(
        backend.generate(&messages, Some(&[tool]), &defaults, None),
        Err(JoshuaError::InvalidRequest(_))
    ));
    assert!(fixture.requests().is_empty());
    assert!(backend
        .generate(
            &messages,
            Some(&[]),
            &GenerationOptions {
                top_p: 1.0,
                top_k: 0,
                min_p: 0.0,
                repetition_penalty: 1.0,
                context_window: Some(4096),
                ..defaults
            },
            None
        )
        .is_ok());
    assert_eq!(fixture.starts(), 1);
}

#[test]
fn pre_cancelled_request_does_not_touch_worker_and_paths_are_not_commands() {
    let fixture = Fixture::new("normal");
    let backend = fixture.load();
    assert!(matches!(
        backend.generate(
            &[ChatMessage::text("user", "hello")],
            None,
            &GenerationOptions::default(),
            Some(&AtomicBool::new(true))
        ),
        Err(JoshuaError::Cancelled)
    ));
    assert!(fixture.requests().is_empty());
    assert_eq!(generate(&backend).unwrap().text, SOURCE);
    assert_eq!(fixture.starts(), 1);
    assert!(SllmBackend::load_with_runner(
        &fixture.path.with_extension("gguf"),
        runner(),
        Duration::from_secs(1)
    )
    .is_err());
    let error = SllmBackend::load_with_runner(
        &fixture.path,
        Path::new("sllm-worker --run-shell-command"),
        Duration::from_secs(1),
    )
    .err()
    .unwrap();
    assert!(error.to_string().contains("cannot start SLLM runner"));
    assert!(SllmBackend::load_with_runner(&fixture.path, runner(), Duration::ZERO).is_err());
}
