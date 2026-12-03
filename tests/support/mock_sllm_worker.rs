//! Standalone, std-only worker compiled by sllm_transport_tests with rustc.
//! Modes are selected by the descriptor filename; its other contents are
//! deliberately ignored, including any attempted runner/shell configuration.

use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::time::Duration;

const MAX_FRAME: usize = 8 * 1024 * 1024;

fn pause() {
    std::thread::sleep(Duration::from_secs(60));
}

fn record(path: &Path, suffix: &str, text: &str) {
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path.with_extension(suffix))
        .unwrap();
    writeln!(file, "{text}").unwrap();
}

fn quoted(text: &str) -> String {
    let mut result = String::from("\"");
    for ch in text.chars() {
        match ch {
            '"' => result.push_str("\\\""),
            '\\' => result.push_str("\\\\"),
            '\n' => result.push_str("\\n"),
            '\r' => result.push_str("\\r"),
            '\t' => result.push_str("\\t"),
            ch if ch < ' ' => result.push_str(&format!("\\u{:04x}", ch as u32)),
            ch => result.push(ch),
        }
    }
    result.push('"');
    result
}

fn reply(text: &str, finish: &str, calls: &str) -> String {
    format!("{{\"op\":\"generated\",\"generation\":{{\"text\":{},\"tool_calls\":{calls},\"finish_reason\":\"{finish}\",\"prompt_tokens\":37,\"completion_tokens\":9}}}}", quoted(text))
}

fn send(text: &str) {
    let mut stdout = io::stdout().lock();
    writeln!(stdout, "{text}").unwrap();
    stdout.flush().unwrap();
}

fn main() {
    let mut args = std::env::args_os().skip(1);
    assert_eq!(args.next().unwrap(), "--model");
    let path_buf = std::path::PathBuf::from(args.next().unwrap());
    assert!(args.next().is_none());
    let path = path_buf.as_path();
    let mode = path
        .file_name()
        .unwrap()
        .to_str()
        .unwrap()
        .strip_suffix(".sllm.json")
        .unwrap();
    let starts_path = path.with_extension("starts");
    let starts = fs::read_to_string(&starts_path)
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0)
        + 1;
    fs::write(starts_path, starts.to_string()).unwrap();
    record(path, "pids", &std::process::id().to_string());
    if mode == "ready_timeout" || (mode == "reload_ready_timeout" && starts > 1) {
        pause();
    }
    if mode == "malformed_ready" {
        send("not json");
        pause();
        return;
    }
    if mode == "stderr_flood" {
        io::stderr()
            .write_all(&vec![b'x'; 4 * 1024 * 1024])
            .unwrap();
    }
    let version = if mode == "version_mismatch" { 2 } else { 1 };
    let model_id = if mode == "metadata_change" && starts > 1 {
        "changed"
    } else {
        "mock-sllm"
    };
    let device = if mode == "invalid_metadata" {
        "metal"
    } else {
        "cpu"
    };
    if mode == "tiny" {
        send(&format!("{{\"op\":\"ready\",\"version\":{version},\"model_id\":\"{model_id}\",\"kind\":\"tiny\",\"device\":\"{device}\",\"conditioned\":false,\"context_window\":0,\"prompt_context_bytes\":null,\"max_nodes\":4096}}"));
    } else {
        send(&format!("{{\"op\":\"ready\",\"version\":{version},\"model_id\":\"{model_id}\",\"kind\":\"neural\",\"device\":\"{device}\",\"conditioned\":true,\"context_window\":4096,\"prompt_context_bytes\":128,\"max_nodes\":4096}}"));
    }
    if mode == "no_read" && starts == 1 {
        pause();
    }
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        if line == "{\"op\":\"shutdown\"}" {
            record(path, "shutdown", "shutdown");
            if mode == "shutdown_hang" {
                pause();
            }
            send("{\"op\":\"bye\"}");
            return;
        }
        record(path, "requests", &line);
        if line.contains("\"content\":\"hang\"") || (mode == "reply_timeout" && starts == 1) {
            pause();
        }
        if line.contains("\"content\":\"invalid\"") {
            send("{\"op\":\"error\",\"kind\":\"invalid_request\",\"message\":\"unsupported request from mock\"}");
            continue;
        }
        if line.contains("\"content\":\"inference_error\"") {
            send("{\"op\":\"error\",\"kind\":\"inference\",\"message\":\"mock failed to sample valid source\"}");
            continue;
        }
        if starts == 1 {
            match mode {
                "malformed" => {
                    send("{not json}");
                    continue;
                }
                "oversize" => {
                    let mut stdout = io::stdout().lock();
                    stdout.write_all(&vec![b' '; MAX_FRAME + 1]).unwrap();
                    stdout.flush().unwrap();
                    pause();
                    continue;
                }
                "wrong_op" => {
                    send("{\"op\":\"bye\"}");
                    continue;
                }
                "bad_finish" => {
                    send(&reply("bad", "tool_calls", "[]"));
                    continue;
                }
                "tool_response" => {
                    send(&reply("bad", "stop", "[{}]"));
                    continue;
                }
                "missing_usage" => {
                    send("{\"op\":\"generated\",\"generation\":{\"text\":\"bad\",\"finish_reason\":\"stop\"}}");
                    continue;
                }
                "overflow_usage" => {
                    send(&reply("bad", "stop", "[]").replace(
                        "\"completion_tokens\":9",
                        "\"completion_tokens\":4294967296",
                    ));
                    continue;
                }
                "excess_usage" => {
                    send(
                        &reply("bad", "stop", "[]")
                            .replace("\"completion_tokens\":9", "\"completion_tokens\":4096"),
                    );
                    continue;
                }
                "eof" => return,
                "partial_eof" => {
                    print!("{}", reply("partial", "stop", "[]"));
                    io::stdout().flush().unwrap();
                    return;
                }
                "protocol_error" | "load_error" => {
                    let kind = mode.strip_suffix("_error").unwrap();
                    send(&format!(
                        "{{\"op\":\"error\",\"kind\":\"{kind}\",\"message\":\"mock failure\"}}"
                    ));
                    continue;
                }
                _ => (),
            }
        }
        let text = if mode == "echo" {
            line.as_str()
        } else {
            "fn main() {\n    println!(\"雪🙂\");\n}\n"
        };
        let mut generated = reply(text, if mode == "length" { "length" } else { "stop" }, "[]");
        if mode == "empty_calls_omitted" {
            generated = generated.replace("\"tool_calls\":[],", "");
        }
        if mode == "exact_frame_limit" {
            generated.extend(std::iter::repeat(' ').take(MAX_FRAME - 1 - generated.len()));
        }
        send(&generated);
    }
}
