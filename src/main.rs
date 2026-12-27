//! Joshua CLI — start the inference server or run a one-shot completion.
//!
//! # Usage
//!
//! ```text
//! # Start the OpenAI-compatible server
//! joshua serve --model ./weights/gemma-3-270m-it-q4_k_m.gguf
//!
//! # One-shot chat completion
//! joshua run --model ./weights/gemma-3-270m-it-q4_k_m.gguf "What is Rust?"
//!
//! # Embed text
//! joshua embed --model ./weights/nomic-embed.gguf "Hello world"
//!
//! # Score a corpus (perplexity — the quality measurement)
//! joshua ppl --model ./weights/model.gguf --file held-out.txt --json
//! ```

use std::path::PathBuf;

use clap::{Parser, Subcommand};
use tracing_subscriber::EnvFilter;

#[cfg(feature = "distributed")]
mod cluster_cli;

use joshua::{
    engine::Engine,
    serve_cli::{load_engine, total_ram_bytes, DeviceArg, ModelLoadArgs, ServeArgs},
    types::{checked_reasoning_template_kwargs, GenerationOptions, ReasoningEffort},
    ChatMessage, EngineOptions,
};

/// An mmap-based LLM inference engine — a Rust clone of Cactus.
#[derive(Parser)]
#[command(name = "joshua", version, about, long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run CPU DeepSeek V4 generation on an explicit static cluster (experimental).
    #[cfg(feature = "distributed")]
    ClusterRun(cluster_cli::ClusterRun),
    /// Serve pipeline stages assigned by a controller, starting without a
    /// model (experimental, CPU Qwen3 dense). Each controller streams this
    /// worker only its stage's tensors; set JOSHUA_CLUSTER_KEY on both.
    #[cfg(feature = "distributed")]
    Worker {
        /// Address controllers connect to.
        #[arg(long, default_value = "127.0.0.1:7070")]
        listen: std::net::SocketAddr,
        /// Keep received stages here and reuse them when the same model is
        /// loaded again; by default they are deleted on unload.
        #[arg(long, env = "JOSHUA_WORKER_CACHE")]
        cache_dir: Option<PathBuf>,
        /// Copy stage weights into memory instead of mapping the slice file.
        #[arg(long)]
        no_mmap: bool,
    },
    /// Start the OpenAI-compatible HTTP API server.
    Serve(ServeArgs),
    /// Describe every `serve` flag and cargo feature of this build, for
    /// programs that configure Joshua (a settings UI).
    Options {
        /// Print the description as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Route whole requests across independent `joshua serve` workers.
    ///
    /// Each chat/completion/embedding request runs entirely on one worker,
    /// chosen by model and load; see docs/request-routing.md.
    Route {
        /// HTTP addresses of `joshua serve` workers, comma-separated or
        /// repeated (e.g. `10.0.0.2:8080,10.0.0.3:8080`).
        #[arg(
            long = "worker",
            env = "JOSHUA_ROUTE_WORKERS",
            value_delimiter = ',',
            required = true
        )]
        workers: Vec<std::net::SocketAddr>,
        /// Address to listen on.
        #[arg(short, long, default_value = "127.0.0.1:8090")]
        addr: String,
        /// Require this API key from clients on /v1 routes.
        #[arg(long, env = "JOSHUA_API_KEY")]
        api_key: Option<String>,
        /// API key to present to workers (their --api-key).
        #[arg(long, env = "JOSHUA_WORKER_API_KEY")]
        worker_api_key: Option<String>,
        /// Requests in flight per worker; defaults to each worker's reported
        /// --max-concurrency.
        #[arg(long)]
        worker_slots: Option<usize>,
        /// Requests allowed to wait for a free slot when every worker is
        /// full; beyond this the router answers 429.
        #[arg(long, default_value_t = 64)]
        queue_depth: usize,
        /// Longest a queued request waits for a slot before a 503, in ms.
        #[arg(long, default_value_t = 30_000)]
        queue_timeout_ms: u64,
        /// Interval between worker health probes, in ms.
        #[arg(long, default_value_t = 2_000)]
        health_interval_ms: u64,
        /// Timeout for connecting to a worker and for a health probe, in ms.
        #[arg(long, default_value_t = 2_000)]
        connect_timeout_ms: u64,
        /// Longest a dispatched request waits for the worker's first output
        /// (the whole JSON response, or the first stream event) before a
        /// 504, in ms; 0 waits indefinitely.  Workers compute a completion
        /// before sending it, so this also bounds generation time.
        #[arg(long, default_value_t = 600_000)]
        response_timeout_ms: u64,
        /// Largest non-streaming worker response the router buffers, in
        /// bytes; larger ones are answered with a 502.
        #[arg(long, default_value_t = joshua::coordinator::DEFAULT_MAX_RESPONSE_BYTES)]
        max_response_bytes: usize,
        /// Serve HTTPS with this PEM certificate chain (needs --tls-key and
        /// a build with the `tls` cargo feature).  Only the client-facing
        /// hop is encrypted; worker connections stay plain HTTP.
        #[arg(long, env = "JOSHUA_TLS_CERT", requires = "tls_key")]
        tls_cert: Option<PathBuf>,
        /// PEM private key for --tls-cert.
        #[arg(long, env = "JOSHUA_TLS_KEY", requires = "tls_cert")]
        tls_key: Option<PathBuf>,
    },
    /// Run a single chat completion and print the response.
    Run {
        /// Path to the GGUF model file.
        #[arg(short, long, env = "JOSHUA_MODEL_PATH")]
        model: PathBuf,
        /// The user message to send to the model.
        prompt: String,
        /// Maximum tokens to generate.
        #[arg(long, default_value_t = 256)]
        max_tokens: u32,
        /// Sampling temperature (0 = greedy).
        #[arg(long, default_value_t = 0.7)]
        temperature: f32,
        /// Sampler seed, for reproducible sampled output.
        #[arg(long)]
        seed: Option<u64>,
        /// Reasoning effort for models whose chat template takes one or a
        /// thinking switch: none, minimal, low, medium, high, xhigh, max.
        #[arg(long, value_parser = parse_reasoning_effort)]
        reasoning_effort: Option<ReasoningEffort>,
        /// Turn thinking on or off on models with a switch (Qwen3, GLM-4.5,
        /// DeepSeek-V3.1, …).
        #[arg(long)]
        enable_thinking: Option<bool>,
        #[command(flatten)]
        load: ModelLoadArgs,
    },
    /// Run a repeatable generation benchmark and print throughput.
    Bench {
        /// Path to the GGUF model file.
        #[arg(short, long, env = "JOSHUA_MODEL_PATH")]
        model: PathBuf,
        /// Maximum tokens generated per prompt.
        #[arg(long, default_value_t = 128)]
        max_tokens: u32,
        /// Repeats per prompt. With more than one run, the first is a warmup
        /// and is excluded from the reported throughput means.
        #[arg(long, default_value_t = 1)]
        runs: u32,
        /// Sampling temperature (0 = greedy, the most comparable setting).
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        /// Sampler seed.
        #[arg(long)]
        seed: Option<u64>,
        #[command(flatten)]
        load: ModelLoadArgs,
        /// Prompt to run; repeat for several.  Defaults to a small built-in
        /// mix of prose and code.
        #[arg(long = "prompt")]
        prompts: Vec<String>,
        /// Emit one JSON object instead of a table.
        #[arg(long)]
        json: bool,
    },
    /// Score text and report perplexity — a data-driven quality measurement
    /// for a checkpoint (compare a compressed model against its source on the
    /// same corpus).
    Ppl {
        /// Path to the GGUF model file.
        #[arg(short, long, env = "JOSHUA_MODEL_PATH")]
        model: PathBuf,
        /// UTF-8 text file to score.  `-` reads standard input.
        #[arg(short, long)]
        file: PathBuf,
        #[command(flatten)]
        load: ModelLoadArgs,
        /// Tokens per scored window (defaults to the context window).
        #[arg(long)]
        window: Option<usize>,
        /// Score at most this many tokens (0 = the whole file).
        #[arg(long, default_value_t = 0)]
        limit: usize,
        /// Wrap the text with the tokenizer's BOS/EOS special tokens.
        #[arg(long)]
        bos: bool,
        /// Emit one JSON object instead of text.
        #[arg(long)]
        json: bool,
    },
    /// Verify correctness (logits, perplexity, mode invariance) and collect
    /// performance/memory baselines.
    Verify(joshua::verify::VerifyArgs),
    /// Print host, model, and build information for a benchmark report.
    Report {
        /// Optional GGUF model whose size and header describe the run.
        #[arg(short, long, env = "JOSHUA_MODEL_PATH")]
        model: Option<PathBuf>,
        /// Emit one JSON object instead of text.
        #[arg(long)]
        json: bool,
    },
    /// Transcribe a WAV file with a Whisper model.
    Transcribe {
        /// Whisper model directory (model.safetensors + config.json + tokenizer.json).
        #[arg(short, long, env = "JOSHUA_WHISPER_MODEL")]
        model: PathBuf,
        /// Path to the WAV file.
        audio: PathBuf,
        /// Spoken language as a two-letter code (default: auto/en).
        #[arg(long)]
        language: Option<String>,
        /// Translate to English instead of transcribing.
        #[arg(long, default_value_t = false)]
        translate: bool,
    },
    /// Embed one or more texts and print their vector representations.
    Embed {
        /// Path to the GGUF embedding model file.
        #[arg(short, long, env = "JOSHUA_MODEL_PATH")]
        model: PathBuf,
        /// Compute backend: auto, cpu, metal, or cuda.
        #[arg(long, env = "JOSHUA_DEVICE", value_enum, default_value_t = DeviceArg::Auto)]
        device: DeviceArg,
        /// Texts to embed.
        texts: Vec<String>,
    },
}

fn main() -> anyhow::Result<()> {
    // Initialise tracing (respects RUST_LOG env var).
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env())
        .init();

    // Opt-in P-core affinity (JOSHUA_CPU_AFFINITY) and NUMA placement
    // (JOSHUA_NUMA).  Both are inherited only by threads created afterwards,
    // so they run before the tokio runtime and every worker pool exist.
    joshua::cpu_pinning::apply_p_core_affinity();
    joshua::numa::apply_process_policy();
    joshua::simd::register_worker_start_hook();

    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?
        .block_on(async_main())
}

async fn async_main() -> anyhow::Result<()> {
    let cli = Cli::parse();

    match cli.command {
        #[cfg(feature = "distributed")]
        Commands::ClusterRun(args) => args.run()?,
        #[cfg(feature = "distributed")]
        Commands::Worker {
            listen,
            cache_dir,
            no_mmap,
        } => {
            let key = joshua::serve_cli::cluster_key()?
                .ok_or_else(|| anyhow::anyhow!("set JOSHUA_CLUSTER_KEY to 64 hex characters"))?;
            let listener = std::net::TcpListener::bind(listen)?;
            tracing::info!("worker waiting for a controller on {}", listener.local_addr()?);
            let config = joshua::distributed::pipeline::AgentConfig {
                cache_dir,
                mmap: !no_mmap,
                ..Default::default()
            };
            tokio::task::spawn_blocking(move || {
                joshua::distributed::pipeline::serve_agent(&listener, &key, &config)
            })
            .await??;
        }
        Commands::Serve(args) => args.run().await?,
        Commands::Options { json } => {
            let catalog = joshua::serve_cli::catalog();
            if json {
                println!("{}", serde_json::to_string_pretty(&catalog)?);
            } else {
                println!("joshua {}", catalog.version);
                for feature in &catalog.features {
                    let mark = if feature.enabled { "+" } else { "-" };
                    println!("{mark}{:<12} {}", feature.name, feature.summary);
                }
                let mut heading = None;
                for option in &catalog.options {
                    if option.heading != heading {
                        heading = option.heading.clone();
                        println!("\n{}:", heading.as_deref().unwrap_or("Options"));
                    }
                    println!("  --{:<28} {}", option.name, option.help);
                }
            }
        }

        Commands::Route {
            workers,
            addr,
            api_key,
            worker_api_key,
            worker_slots,
            queue_depth,
            queue_timeout_ms,
            health_interval_ms,
            connect_timeout_ms,
            response_timeout_ms,
            max_response_bytes,
            tls_cert,
            tls_key,
        } => {
            use std::time::Duration;
            #[cfg(not(feature = "tls"))]
            if tls_cert.is_some() || tls_key.is_some() {
                anyhow::bail!(
                    "this build has no TLS support — rebuild with `cargo build --features tls`"
                );
            }
            let config = joshua::coordinator::CoordinatorConfig {
                api_key,
                worker_api_key,
                worker_slots,
                queue_depth,
                queue_timeout: Duration::from_millis(queue_timeout_ms),
                health_interval: Duration::from_millis(health_interval_ms.max(1)),
                connect_timeout: Duration::from_millis(connect_timeout_ms.max(1)),
                response_timeout: (response_timeout_ms > 0)
                    .then(|| Duration::from_millis(response_timeout_ms)),
                max_response_bytes,
                ..joshua::coordinator::CoordinatorConfig::new(workers)
            };
            match (tls_cert, tls_key) {
                (Some(cert), Some(key)) => {
                    #[cfg(feature = "tls")]
                    joshua::coordinator::serve_tls(config, &addr, &cert, &key).await?;
                    #[cfg(not(feature = "tls"))]
                    {
                        let _ = (cert, key, config);
                        unreachable!("rejected above");
                    }
                }
                // clap's `requires` rejects one flag without the other.
                _ => joshua::coordinator::serve(config, &addr).await?,
            }
        }

        Commands::Bench {
            model,
            max_tokens,
            runs,
            temperature,
            seed,
            load,
            prompts,
            json,
        } => {
            let prompts = if prompts.is_empty() {
                default_bench_prompts()
            } else {
                prompts
            };
            let engine = load_engine(&model, &load)?;
            let runs = runs.max(1);
            let started = std::time::Instant::now();
            let mut rows = Vec::new();
            let mut decode_tps = Vec::new();
            let mut prefill_tps = Vec::new();
            let mut total_completion = 0u64;
            let mut total_prompt = 0u64;
            for prompt in &prompts {
                for run in 0..runs {
                    let messages = vec![ChatMessage::text("user", prompt.clone())];
                    let options = GenerationOptions {
                        max_tokens,
                        temperature,
                        seed,
                        ..GenerationOptions::default()
                    };
                    let start = std::time::Instant::now();
                    let (text, usage, prefill, decode) =
                        engine.complete(&messages, &options)?;
                    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
                    total_prompt += usage.prompt_tokens as u64;
                    total_completion += usage.completion_tokens as u64;
                    // The first repeat warms the page cache and allocator;
                    // exclude it from the throughput means when a later run
                    // is available so the report describes warmed decoding.
                    let warmup = runs > 1 && run == 0;
                    if !warmup {
                        prefill_tps.push(prefill);
                        decode_tps.push(decode);
                    }
                    rows.push(serde_json::json!({
                        "prompt_index": rows.len() / runs as usize,
                        "run": run,
                        "warmup": warmup,
                        "latency_ms": elapsed_ms,
                        "prompt_tokens": usage.prompt_tokens,
                        "completion_tokens": usage.completion_tokens,
                        "prefill_tps": prefill,
                        "decode_tps": decode,
                        "output": text,
                    }));
                }
            }
            let wall_s = started.elapsed().as_secs_f64();
            let mean = |values: &[f64]| {
                if values.is_empty() {
                    0.0
                } else {
                    values.iter().sum::<f64>() / values.len() as f64
                }
            };
            let report = serde_json::json!({
                "object": "joshua.bench",
                "version": env!("CARGO_PKG_VERSION"),
                "model": engine.model_name(),
                "model_path": engine.model_path(),
                "backend": format!("{:?}", engine.device()),
                "n_ctx": engine.n_ctx(),
                "max_tokens": max_tokens,
                "runs": runs,
                "warmup_runs": if runs > 1 { 1 } else { 0 },
                "prompts": prompts.len(),
                "wall_seconds": wall_s,
                "prompt_tokens": total_prompt,
                "completion_tokens": total_completion,
                "mean_prefill_tps": mean(&prefill_tps),
                "mean_decode_tps": mean(&decode_tps),
                "expert_cache": engine.expert_cache_diagnostics(),
                "results": rows,
            });
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "model={} backend={:?} n_ctx={} max_tokens={} runs={} prompts={}",
                    engine.model_name(),
                    engine.device(),
                    engine.n_ctx(),
                    max_tokens,
                    runs,
                    prompts.len()
                );
                println!(
                    "prompt_tokens={} completion_tokens={} wall={wall_s:.2}s \
                     mean_prefill={:.1}t/s mean_decode={:.1}t/s",
                    total_prompt,
                    total_completion,
                    mean(&prefill_tps),
                    mean(&decode_tps)
                );
                if let Some(cache) = &report["expert_cache"].as_object() {
                    println!("expert_cache={}", serde_json::Value::Object((*cache).clone()));
                }
                println!(
                    "{:>4} {:>4} {:>10} {:>8} {:>10} {:>10}",
                    "p", "run", "latency_ms", "prompt", "prefill", "decode"
                );
                for row in &rows {
                    println!(
                        "{:>4} {:>4} {:>10.1} {:>8} {:>10.1} {:>10.1}",
                        row["prompt_index"].as_u64().unwrap_or(0),
                        row["run"].as_u64().unwrap_or(0),
                        row["latency_ms"].as_f64().unwrap_or(0.0),
                        row["prompt_tokens"].as_u64().unwrap_or(0),
                        row["prefill_tps"].as_f64().unwrap_or(0.0),
                        row["decode_tps"].as_f64().unwrap_or(0.0),
                    );
                }
            }
        }

        Commands::Ppl {
            model,
            file,
            load,
            window,
            limit,
            bos,
            json,
        } => {
            let text = if file.as_os_str() == "-" {
                let mut buf = String::new();
                use std::io::Read;
                std::io::stdin()
                    .read_to_string(&mut buf)
                    .map_err(|e| anyhow::anyhow!("reading stdin: {e}"))?;
                buf
            } else {
                std::fs::read_to_string(&file)
                    .map_err(|e| anyhow::anyhow!("reading {}: {e}", file.display()))?
            };
            let engine = load_engine(&model, &load)?;
            // The engine resolves 0 to its default context, so bound and default
            // the window from what it actually loaded — not from the raw flag,
            // where `--n-ctx 0` would invert `clamp`'s bounds and panic.
            let n_ctx = engine.n_ctx();
            if n_ctx < 2 {
                // A window needs two tokens: position 0 predicts token 1.
                anyhow::bail!(
                    "context window of {n_ctx} token(s) is too small to score: a window needs \
                     at least 2 tokens"
                );
            }
            let n_ctx = n_ctx as usize;
            let mut tokens = engine.tokenize(&text, bos)?;
            if limit > 0 && tokens.len() > limit {
                tokens.truncate(limit);
            }
            let window = ppl_window(window, n_ctx);

            if tokens.len() < 2 {
                anyhow::bail!(
                    "need at least 2 tokens to score (got {}); is the tokenizer the model's own?",
                    tokens.len()
                );
            }
            let started = std::time::Instant::now();
            let acc = engine.perplexity(&tokens, window)?;
            let elapsed_s = started.elapsed().as_secs_f64();
            let Some(ppl) = acc.perplexity() else {
                anyhow::bail!("no token could be scored ({} skipped)", acc.skipped());
            };
            let mean_nll = acc.mean_nll().unwrap_or(f64::NAN);
            let bpt = acc.bits_per_token().unwrap_or(f64::NAN);
            if json {
                println!(
                    "{}",
                    serde_json::json!({
                        "object": "joshua.ppl",
                        "model": model,
                        "file": file,
                        "window": window,
                        "bos": bos,
                        "tokens": tokens.len(),
                        "scored_tokens": acc.scored(),
                        "skipped_tokens": acc.skipped(),
                        "mean_nll": mean_nll,
                        "bits_per_token": bpt,
                        "perplexity": ppl,
                        "elapsed_s": elapsed_s,
                        "tokens_per_s": acc.scored() as f64 / elapsed_s.max(1e-9),
                    })
                );
            } else {
                println!("model      {}", model.display());
                println!("file       {}", file.display());
                println!(
                    "tokens     {} ({} scored, {} skipped, window {})",
                    tokens.len(),
                    acc.scored(),
                    acc.skipped(),
                    window
                );
                println!("mean nll   {mean_nll:.6} nats/token");
                println!("bits/token {bpt:.6}");
                println!("perplexity {ppl:.6}");
                println!(
                    "speed      {:.2} scored tokens/s ({elapsed_s:.1}s)",
                    acc.scored() as f64 / elapsed_s.max(1e-9)
                );
            }
        }

        Commands::Verify(args) => {
            let outcome = joshua::verify::run(args);
            if let Some(err) = &outcome.error {
                eprintln!("error: {err}");
            }
            if outcome.exit_code != 0 {
                std::process::exit(outcome.exit_code);
            }
        }

        Commands::Report { model, json } => {
            let cpu = cpu_model().unwrap_or_else(|| "unknown".to_string());
            let ram = total_ram_bytes().map(|b| b as f64 / (1024.0 * 1024.0 * 1024.0));
            let model_info = model.as_ref().and_then(|path| {
                std::fs::metadata(path).ok().map(|metadata| {
                    serde_json::json!({
                        "path": path,
                        "bytes": metadata.len(),
                        "gib": metadata.len() as f64 / (1024.0 * 1024.0 * 1024.0),
                    })
                })
            });
            let report = serde_json::json!({
                "object": "joshua.report",
                "version": env!("CARGO_PKG_VERSION"),
                "os": std::env::consts::OS,
                "arch": std::env::consts::ARCH,
                "cpu": cpu,
                "logical_cpus": std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(0),
                "ram_bytes": total_ram_bytes(),
                "ram_gib": ram,
                "model": model_info,
            });
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("joshua {} ({} {})", env!("CARGO_PKG_VERSION"), std::env::consts::OS, std::env::consts::ARCH);
                println!("cpu: {cpu}");
                println!(
                    "logical_cpus: {}",
                    std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(0)
                );
                if let Some(ram) = ram {
                    println!("ram: {ram:.1} GiB");
                }
                if let Some(model) = &model_info {
                    println!(
                        "model: {} ({:.1} GiB)",
                        model["path"].as_str().unwrap_or("?"),
                        model["gib"].as_f64().unwrap_or(0.0)
                    );
                }
            }
        }

        Commands::Transcribe {
            model,
            audio,
            language,
            translate,
        } => {
            let whisper = joshua::whisper::WhisperEngine::new(&model)?;
            let bytes = std::fs::read(&audio)?;
            let result = whisper.transcribe_wav(&bytes, language.as_deref(), translate)?;
            println!("{}", result.text);
            eprintln!("\n[duration: {:.1}s]", result.duration);
        }

        Commands::Run {
            model,
            prompt,
            max_tokens,
            temperature,
            seed,
            reasoning_effort,
            enable_thinking,
            load,
        } => {
            // Reject contradictory reasoning flags before loading the model.
            let chat_template_kwargs =
                checked_reasoning_template_kwargs(reasoning_effort, enable_thinking, None)
                    .map_err(anyhow::Error::msg)?;
            let engine = load_engine(&model, &load)?;
            let messages = vec![ChatMessage::text("user".to_string(), prompt)];
            let options = GenerationOptions {
                max_tokens,
                temperature,
                seed,
                chat_template_kwargs,
                reasoning_effort,
                enable_thinking,
                ..engine.default_generation_options()
            };
            let (text, usage, prefill_tps, decode_tps) = engine.complete(&messages, &options)?;
            println!("{text}");
            eprintln!(
                "\n[tokens: prompt={} completion={} | prefill={:.1}t/s decode={:.1}t/s]",
                usage.prompt_tokens, usage.completion_tokens, prefill_tps, decode_tps
            );
            if joshua::megakernel::requested() {
                eprintln!("[megakernel: {} fused decode steps]", joshua::megakernel::fused_steps());
            }
            let spec = engine.speculative_stats();
            if spec.drafted > 0 {
                eprintln!(
                    "[speculative: accepted {}/{} drafted ({:.0}%) over {} verify steps]",
                    spec.accepted,
                    spec.drafted,
                    spec.acceptance_rate() * 100.0,
                    spec.verify_steps
                );
            }
        }

        Commands::Embed {
            model,
            device,
            texts,
        } => {
            if texts.is_empty() {
                anyhow::bail!("At least one text is required");
            }
            let opts = EngineOptions::default().backend(device.into());
            let engine = Engine::with_options(&model, opts)?;
            let embeddings = engine.embed(&texts)?;
            for (i, emb) in embeddings.iter().enumerate() {
                let preview: Vec<String> = emb.iter().take(8).map(|v| format!("{v:.4}")).collect();
                println!(
                    "Text {i}: dim={} [{}, ...]",
                    emb.len(),
                    preview.join(", ")
                );
            }
        }
    }

    Ok(())
}




/// Parse a `--reasoning-effort` value with the API's spelling.
fn parse_reasoning_effort(s: &str) -> Result<ReasoningEffort, String> {
    serde_json::from_value(serde_json::Value::String(s.to_ascii_lowercase())).map_err(|_| {
        format!("unknown reasoning effort `{s}` (none, minimal, low, medium, high, xhigh, max)")
    })
}

fn default_bench_prompts() -> Vec<String> {
    vec![
        "Write a haiku about memory-mapped model weights.".to_string(),
        "Explain in one paragraph why reusing a KV cache matters for chat latency."
            .to_string(),
        "Complete this Python function and explain the invariant it relies on:\n\n\
         def fibonacci(n):"
            .to_string(),
    ]
}

fn cpu_model() -> Option<String> {
    let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    text.lines()
        .find_map(|line| line.strip_prefix("model name"))
        .and_then(|rest| rest.split_once(':'))
        .map(|(_, value)| value.trim().to_string())
}







fn ppl_window(window: Option<usize>, n_ctx: usize) -> usize {
    window.unwrap_or(n_ctx).clamp(2, n_ctx.max(2))
}





#[cfg(test)]
mod tests {
    use super::*;
    use joshua::serve_cli::*;
    use joshua::{SsdExpertCache, VramExpertCache};

    #[test]
    fn a_model_directory_is_the_model_directory() {
        let dir = std::env::current_dir()
            .unwrap()
            .join(format!(".joshua-serve-dir-{}", uuid::Uuid::new_v4()));
        let other = dir.join("other");
        std::fs::create_dir_all(&other).unwrap();
        let file = dir.join("model.gguf");
        std::fs::write(&file, b"never read here").unwrap();

        // A file stays a file: no model directory is implied.
        assert_eq!(
            serve_targets(Some(file.clone()), None).unwrap(),
            (Some(file.clone()), None)
        );
        // Without --model, --model-dir is taken as given.
        assert_eq!(
            serve_targets(None, Some(other.clone())).unwrap(),
            (None, Some(other.clone()))
        );
        // A directory is the model directory; starting on one needs a model
        // this fixture cannot write, so it says so rather than booting empty.
        let err = serve_targets(Some(dir.clone()), None).unwrap_err();
        assert!(
            err.to_string().contains("no loadable GGUF or SLLM model"),
            "{err}"
        );
        // Naming the same directory twice is unambiguous, and still needs a
        // model to start on; two different directories are refused outright.
        let err = serve_targets(Some(dir.clone()), Some(dir.clone())).unwrap_err();
        assert!(
            err.to_string().contains("no loadable GGUF or SLLM model"),
            "{err}"
        );
        let err = serve_targets(Some(dir.clone()), Some(other.clone())).unwrap_err();
        assert!(err.to_string().contains("give it once"), "{err}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn only_managed_startup_models_receive_model_directory_confinement() {
        let dir = std::env::current_dir()
            .unwrap()
            .join(format!(".joshua-startup-root-{}", uuid::Uuid::new_v4()));
        let root = dir.join("managed");
        let external = dir.join("external.sllm.json");
        std::fs::create_dir_all(&root).unwrap();
        let managed = root.join("managed.sllm.json");
        std::fs::write(&managed, "{}").unwrap();
        std::fs::write(&external, "{}").unwrap();

        assert!(startup_model_is_managed(true, &managed, &root).unwrap());
        assert!(!startup_model_is_managed(true, &external, &root).unwrap());
        assert!(!startup_model_is_managed(
            false,
            &external,
            &dir.join("missing-model-dir")
        )
        .unwrap());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn serve_accepts_a_valid_sllm_descriptor_directory() {
        let dir = std::env::current_dir()
            .unwrap()
            .join(format!(".joshua-sllm-cli-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("model.bin"), b"checkpoint").unwrap();
        let descriptor = dir.join("tree.sllm.json");
        std::fs::write(
            &descriptor,
            r#"{"format":"sllm","version":1,"kind":"neural","checkpoint":"model.bin"}"#,
        )
        .unwrap();
        assert_eq!(
            serve_targets(Some(dir.clone()), None).unwrap(),
            (Some(descriptor), Some(dir.clone()))
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn ppl_window_is_clamped_to_context() {
        assert_eq!(ppl_window(Some(512), 512), 512);
        assert_eq!(ppl_window(Some(128), 512), 128);
        assert_eq!(ppl_window(Some(1024), 512), 512);
        assert_eq!(ppl_window(None, 512), 512);
    }

    #[test]
    fn chat_template_flag_reads_a_file_or_takes_jinja_text() {
        let dir = std::env::current_dir()
            .unwrap()
            .join(format!(".joshua-template-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("tpl.jinja");
        std::fs::write(&file, "{{ messages }}").unwrap();
        let missing = dir.join("missing.jinja");
        let flag = |value: &str| chat_template_source(Some(value.to_string()), None);

        // A path is read, through either flag.
        let read = Some("{{ messages }}".to_string());
        assert_eq!(flag(&file.to_string_lossy()).unwrap(), read);
        assert_eq!(
            chat_template_source(None, Some(file.clone())).unwrap(),
            read
        );
        // Jinja text is the template.
        let literal = "{% for m in messages %}{{ m.content }}{% endfor %}";
        assert_eq!(flag(literal).unwrap().as_deref(), Some(literal));
        // A missing file or a built-in name would render as itself.
        for value in [missing.to_string_lossy().to_string(), "chatml".into()] {
            let err = flag(&value).unwrap_err().to_string();
            assert!(err.contains("not a Jinja template"), "{value}: {err}");
        }
        assert!(chat_template_source(None, Some(missing)).is_err());
        // A path that exists but cannot be read is an error, even when its
        // name has braces that would otherwise make it Jinja text.
        let unreadable = dir.join("{tpl}");
        std::fs::create_dir_all(&unreadable).unwrap();
        assert!(flag(&unreadable.to_string_lossy()).is_err());
        assert_eq!(chat_template_source(None, None).unwrap(), None);
        // The trust switch parses, off by default.
        let serve = ["joshua", "serve", "--model", "m.gguf"];
        let cli = |args: &[&str]| Cli::try_parse_from(serve.iter().chain(args)).unwrap();
        let trusted = |args: &[&str]| match cli(args).command {
            Commands::Serve(ServeArgs {
                trust_request_chat_template,
                ..
            }) => trust_request_chat_template,
            _ => panic!("expected the serve subcommand"),
        };
        assert!(!trusted(&[]));
        assert!(trusted(&["--trust-request-chat-template"]));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn bounded_weight_lock_cli_requires_locking_and_rejects_overflow() {
        let run = ["joshua", "run", "--model", "model.gguf", "prompt"];
        assert!(Cli::try_parse_from(run.into_iter().chain(["--mlock-weight-budget", "4096"])).is_err());
        assert!(Cli::try_parse_from(run.into_iter().chain([
            "--mlock-hot-weights=required", "--mlock-weight-budget", "4096",
        ])).is_ok());
        assert!(Cli::try_parse_from(run.into_iter().chain([
            "--mlock-hot-weights=required", "--mlock-weight-budget", "18446744073709551615",
        ])).is_err());
    }

    #[test]
    fn bench_and_report_cli_parse_repeatable_prompts_and_origins() {
        let cli = Cli::try_parse_from([
            "joshua",
            "bench",
            "--model",
            "m.gguf",
            "--max-tokens",
            "8",
            "--prompt",
            "one",
            "--prompt",
            "two",
        ])
        .unwrap();
        match cli.command {
            Commands::Bench {
                max_tokens,
                prompts,
                ..
            } => {
                assert_eq!(max_tokens, 8);
                assert_eq!(prompts, vec!["one".to_string(), "two".to_string()]);
            }
            _ => panic!("expected the bench subcommand"),
        }

        let cli = Cli::try_parse_from([
            "joshua",
            "serve",
            "--model",
            "m.gguf",
            "--cors-origin",
            "https://a.example,https://b.example",
        ])
        .unwrap();
        match cli.command {
            Commands::Serve(ServeArgs { cors_origin, .. }) => {
                assert_eq!(cors_origin, vec!["https://a.example", "https://b.example"]);
            }
            _ => panic!("expected the serve subcommand"),
        }

        assert!(Cli::try_parse_from(["joshua", "report", "--json"]).is_ok());
    }

    #[test]
    fn serve_takes_llama_servers_reasoning_format() {
        use joshua::reasoning::ReasoningOutput;
        let parse = |extra: &[&str]| {
            let mut args = vec!["joshua", "serve", "--model", "m.gguf"];
            args.extend_from_slice(extra);
            match Cli::try_parse_from(args).map(|cli| cli.command) {
                Ok(Commands::Serve(ServeArgs { reasoning_format, .. })) => Ok(reasoning_format),
                Ok(_) => unreachable!(),
                Err(e) => Err(e.to_string()),
            }
        };
        assert_eq!(parse(&[]), Ok(ReasoningOutput::Separate));
        assert_eq!(parse(&["--reasoning-format", "none"]), Ok(ReasoningOutput::Inline));
        assert!(parse(&["--reasoning-format", "xml"]).is_err());
    }

    #[test]
    fn every_model_loading_command_takes_the_same_load_flags() {
        let flags = [
            "--n-ctx", "512", "--device", "cpu", "--expert-placement", "host",
            "--dense-placement", "cpu", "--pin-hot-experts", "3", "--prefill-chunk", "64",
        ];
        let commands: [&[&str]; 4] = [
            &["joshua", "serve", "--model", "m.gguf"],
            &["joshua", "run", "--model", "m.gguf", "hi"],
            &["joshua", "bench", "--model", "m.gguf"],
            &["joshua", "ppl", "--model", "m.gguf", "--file", "t.txt"],
        ];
        for command in commands {
            let cli = Cli::try_parse_from(command.iter().chain(&flags))
                .unwrap_or_else(|e| panic!("{command:?}: {e}"));
            let load = match cli.command {
                Commands::Serve(ServeArgs { load, .. })
                | Commands::Run { load, .. }
                | Commands::Bench { load, .. }
                | Commands::Ppl { load, .. } => load,
                _ => unreachable!(),
            };
            assert_eq!(load.n_ctx, 512, "{command:?}");
            assert_eq!(load.pin_hot_experts, 3, "{command:?}");
            assert_eq!(load.prefill_chunk, 64, "{command:?}");
            let opts = load.engine_options(None);
            assert_eq!(opts.n_ctx, 512, "{command:?}");
            assert_eq!(opts.device_expert_cache, VramExpertCache::Auto, "{command:?}");
        }
    }

    #[test]
    fn vram_cache_overrides_leave_ssd_cache_independent() {
        for (value, expected) in [
            ("auto", VramExpertCache::Auto),
            ("0", VramExpertCache::Disabled),
            ("2048", VramExpertCache::Bytes(2 << 30)),
        ] {
            let cli = Cli::try_parse_from([
                "joshua", "bench", "--model", "m.gguf", "--vram-expert-cache", value,
                "--ssd-expert-cache", "128",
            ]).unwrap();
            let Commands::Bench { load, .. } = cli.command else { unreachable!() };
            let opts = load.engine_options(None);
            assert_eq!(opts.device_expert_cache, expected);
            assert_eq!(opts.ssd_expert_cache, SsdExpertCache::Bytes(128 << 20));
        }
    }

    #[test]
    fn route_cli_splits_the_worker_list() {        let cli = Cli::try_parse_from([
            "joshua",
            "route",
            "--worker",
            "10.0.0.1:1,10.0.0.2:2",
            "--worker",
            "10.0.0.3:3",
        ])
        .unwrap();
        match cli.command {
            Commands::Route {
                workers,
                queue_depth,
                ..
            } => {
                let expected: Vec<std::net::SocketAddr> =
                    ["10.0.0.1:1", "10.0.0.2:2", "10.0.0.3:3"]
                        .map(|a| a.parse().unwrap())
                        .into();
                assert_eq!(workers, expected);
                assert_eq!(queue_depth, 64);
            }
            _ => panic!("expected the route subcommand"),
        }
        assert!(Cli::try_parse_from(["joshua", "route"]).is_err());
        // Workers are addresses, like the controller's --worker list.
        assert!(Cli::try_parse_from(["joshua", "route", "--worker", "http://a:1"]).is_err());
    }

    /// A model that fits in RAM is prefetched whole; a model larger than RAM
    /// gets the dense/expert pinning split instead.
    #[test]
    fn cache_plan_splits_on_whether_the_model_fits_in_ram() {
        let ram = Some(24 * 1024 * 1024 * 1024); // 24 GiB, like this Mac

        // 400 MiB model: prefetch the whole file into the page cache.
        assert_eq!(cache_plan_for(Some(400 * 1024 * 1024), ram), (false, true));
        // Exactly RAM-sized still prefetches (the cache is reclaimable).
        assert_eq!(cache_plan_for(ram, ram), (false, true));
        // Larger than RAM: only the hot set is prefetched.
        assert_eq!(
            cache_plan_for(Some(64 * 1024 * 1024 * 1024), ram),
            (true, false)
        );
        // Unknown model size or unknown RAM: both off (manual control).
        assert_eq!(cache_plan_for(None, ram), (false, false));
        assert_eq!(cache_plan_for(Some(1), None), (false, false));
        assert_eq!(cache_plan_for(None, None), (false, false));
    }

    /// The huge-page default is transparent on Linux (best-effort there) and
    /// off on platforms with no file-backed huge-page API.
    #[test]
    fn default_huge_pages_follows_the_platform() {
        let expected = if cfg!(target_os = "linux") {
            HugePagesArg::Transparent
        } else {
            HugePagesArg::Off
        };
        assert_eq!(default_huge_pages(), expected);
    }

    /// RAM detection works where supported and never panics elsewhere.
    #[test]
    fn total_ram_bytes_reads_without_panicking() {
        if let Some(bytes) = total_ram_bytes() {
            assert!(bytes > 0, "reported RAM must be positive");
        }
    }

    /// Directory page-cache sizing excludes a configured `--ple` `.gguf`
    /// sidecar even when it sorts alphabetically before the model file.
    #[test]
    fn model_file_size_excludes_ple_sidecar() {
        let dir = std::env::temp_dir().join(format!(
            "joshua-main-ple-size-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sidecar = dir.join("a_engram.gguf");
        let model = dir.join("z_model.gguf");
        std::fs::write(&sidecar, vec![0u8; 64]).unwrap();
        std::fs::write(&model, vec![0u8; 4096]).unwrap();

        assert_eq!(model_file_size(&dir, Some(&sidecar)), Some(4096));
        assert_eq!(
            cache_plan_for(model_file_size(&dir, Some(&sidecar)), Some(1024)),
            (true, false)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
