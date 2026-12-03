#![cfg(unix)]

use joshua::{ChatMessage, Engine, EngineOptions, JoshuaError};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

struct Fixture {
    dir: PathBuf,
    descriptor: PathBuf,
    runner: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        Self::with_kind("neural")
    }

    fn with_kind(kind: &str) -> Self {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::current_dir()
            .unwrap()
            .join(format!(".joshua-sllm-engine-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&dir).unwrap();
        let descriptor = dir.join("fixture.sllm.json");
        std::fs::write(
            &descriptor,
            format!(
                r#"{{"format":"sllm","version":1,"kind":"{kind}","checkpoint":"model.bin"}}"#
            ),
        )
        .unwrap();
        let runner = dir.join("worker");
        let script = r##"#!/bin/sh
printf '%s\n' '{"op":"ready","version":1,"model_id":"fixture","kind":"__KIND__","device":"cpu","conditioned":true,"context_window":8,"prompt_context_bytes":32,"max_nodes":4096}'
while IFS= read -r request; do
    case "$request" in
        *'"op":"shutdown"'*) printf '%s\n' '{"op":"bye"}'; exit 0 ;;
        *) printf x >> "$0.count"
           printf '%s\n' '{"op":"generated","generation":{"text":"1\n","tool_calls":[],"finish_reason":"stop","prompt_tokens":2,"completion_tokens":3}}' ;;
    esac
done
"##;
        std::fs::write(&runner, script.replace("__KIND__", kind)).unwrap();
        std::fs::set_permissions(&runner, std::fs::Permissions::from_mode(0o700)).unwrap();
        Self {
            dir,
            descriptor,
            runner,
        }
    }

    fn engine(&self) -> Engine {
        Engine::with_sllm_runner(
            &self.descriptor,
            EngineOptions::default(),
            &self.runner,
            Duration::from_secs(5),
        )
        .unwrap()
    }

    fn requests(&self) -> usize {
        std::fs::read(self.runner.with_extension("count")).map_or(0, |bytes| bytes.len())
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn tree_actions_do_not_turn_a_completed_tree_into_a_length_stop() {
    let fixture = Fixture::new();
    let engine = fixture.engine().with_max_concurrency(16);
    assert!(engine.is_sllm());
    assert_eq!(engine.model_name(), "fixture");
    assert_eq!(engine.n_ctx(), 8);
    assert_eq!(engine.max_concurrency(), 1);
    let mut options = engine.default_generation_options();
    options.max_tokens = 2;
    let result = engine
        .complete_chat_detailed(&[ChatMessage::text("user", "return one")], None, &options)
        .unwrap();
    assert_eq!(result.text, "1\n");
    assert_eq!(result.usage.prompt_tokens, 2);
    assert_eq!(result.usage.completion_tokens, 3);
    assert_eq!(result.usage.total_tokens, 5);
    assert_eq!(result.finish_reason(), "stop");
    assert_eq!(fixture.requests(), 1);
}

#[test]
fn cli_run_uses_generation_defaults_compatible_with_sllm() {
    let fixture = Fixture::new();
    let output = Command::new(env!("CARGO_BIN_EXE_joshua"))
        .args([
            "run",
            "--model",
            fixture.descriptor.to_str().unwrap(),
            "return one",
            "--max-tokens",
            "2",
        ])
        .env("JOSHUA_SLLM_RUNNER", &fixture.runner)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "CLI failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&output.stdout), "1\n\n");
    assert_eq!(fixture.requests(), 1);
}

#[test]
fn tiny_sllm_accepts_a_one_node_generation_budget() {
    let fixture = Fixture::with_kind("tiny");
    let engine = fixture.engine();
    let options = joshua::GenerationOptions {
        max_tokens: 1,
        ..engine.default_generation_options()
    };
    let result = engine
        .complete_chat_detailed(&[ChatMessage::text("user", "return one")], None, &options)
        .unwrap();
    assert_eq!(result.text, "1\n");
    assert_eq!(fixture.requests(), 1);
}

#[test]
fn sllm_sampling_defaults_keep_only_temperature_overrides() {
    let fixture = Fixture::new();
    let engine = fixture
        .engine()
        .with_sampling_overrides(joshua::SamplingOverrides {
            temperature: Some(0.35),
            ..Default::default()
        });
    for profile in [
        joshua::SamplingProfile::OpenAi,
        joshua::SamplingProfile::Ollama,
    ] {
        let defaults = engine.sampling_defaults(profile);
        assert_eq!(defaults.temperature, 0.35);
        assert_eq!(defaults.top_k, 0);
        assert_eq!(defaults.top_p, 1.0);
        assert_eq!(defaults.repetition_penalty, 1.0);
    }
}

#[test]
fn raw_and_buffered_streaming_preserve_the_complete_source() {
    let fixture = Fixture::new();
    let engine = fixture.engine();
    let options = engine.default_generation_options();
    let (raw, _, _, _) = engine.complete_raw("return one", &options).unwrap();
    let mut chunks = Vec::new();
    let result = engine
        .complete_chat_streaming_detailed(
            &[ChatMessage::text("user", "return one")],
            None,
            &options,
            &AtomicBool::new(false),
            &mut |text| chunks.push(text.to_owned()),
        )
        .unwrap();
    assert_eq!(raw, result.text);
    assert_eq!(chunks, vec![result.text]);
    assert_eq!(fixture.requests(), 2);
    assert_eq!(engine.kv_reuse_count(), 0);
}

#[test]
fn unsupported_features_and_precancelled_requests_do_no_generation() {
    let fixture = Fixture::new();
    let engine = fixture.engine();
    let messages = [ChatMessage::text("user", "return one")];
    let mut options = engine.default_generation_options();
    options.stop_sequences.push("\n".into());
    assert!(matches!(
        engine.complete(&messages, &options),
        Err(JoshuaError::InvalidRequest(_))
    ));
    options.stop_sequences.clear();
    options.top_p = 0.9;
    assert!(matches!(
        engine.complete(&messages, &options),
        Err(JoshuaError::InvalidRequest(_))
    ));
    options.top_p = 1.0;
    options.top_k = -1;
    assert!(matches!(
        engine.complete(&messages, &options),
        Err(JoshuaError::InvalidRequest(_))
    ));
    assert!(matches!(
        engine.tokenize("hello", false),
        Err(JoshuaError::InvalidRequest(_))
    ));
    assert!(matches!(
        engine.embed(&["hello".into()]),
        Err(JoshuaError::InvalidRequest(_))
    ));
    let cancelled = AtomicBool::new(true);
    assert!(matches!(
        engine.complete_chat_cancellable(
            &messages,
            None,
            &engine.default_generation_options(),
            &cancelled
        ),
        Err(JoshuaError::Cancelled)
    ));
    assert!(cancelled.load(Ordering::Relaxed));
    assert_eq!(fixture.requests(), 0);
}

#[test]
fn descriptor_directories_are_resolved_without_guessing_between_models() {
    let fixture = Fixture::new();
    assert_eq!(
        joshua::engine::find_model_in_dir(&fixture.dir).unwrap(),
        fixture.descriptor
    );
    std::fs::write(fixture.dir.join("other.sllm.json"), "{}").unwrap();
    assert!(joshua::engine::find_model_in_dir(&fixture.dir).is_err());
    std::fs::remove_file(fixture.dir.join("other.sllm.json")).unwrap();
    std::fs::write(fixture.dir.join("model.gguf"), "GGUF").unwrap();
    assert!(joshua::engine::find_model_in_dir(&fixture.dir).is_err());
}
