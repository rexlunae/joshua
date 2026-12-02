# SLLM models in Joshua

Joshua can serve SLLM tree checkpoints through the CLI and the OpenAI,
Anthropic, and Ollama completion APIs. A persistent `sllm-worker` process owns
the checkpoint and generates validated source. This integration runs on CPU;
no Joshua Cargo feature or GGUF conversion is needed.

## Build and select the worker

Build the worker from the SLLM checkout containing `sllm-worker`, with the
compatible `uast` checkout beside it. The worker needs Rust 1.92 or newer,
a C/C++ build toolchain for its native parsers, and Python development/runtime
libraries for PyO3. These are worker requirements, not Joshua dependencies.
The private `uast` repository requires authenticated Git access.

```sh
git clone git@github.com:rexlunae/uast.git uast
git -C uast checkout --detach cef426a0dd5089d9b2d8d7945276c4b89975d91d
cd sllm
cargo build --locked -p sllm-infer --bin sllm-worker
export JOSHUA_SLLM_RUNNER="$PWD/target/debug/sllm-worker"
```

`JOSHUA_SLLM_RUNNER` names an executable, not a shell command. If unset, Joshua
looks for `sllm-worker` beside its executable, then on `PATH`. The worker runs
with `--model PATH` and exchanges bounded JSON lines over stdin/stdout. Keep
the worker and Joshua protocol versions compatible.

The `uast` revision above preserves the language and checkpoint types used by
SLLM main at `343e27d`. Newer `uast` revisions change that API; do not replace
this pin with `main` without migrating and verifying SLLM. Set `PYO3_PYTHON`
at build time if Python discovery selects the wrong interpreter, and retain
that Python runtime when installing the worker on another machine.

## Describe a checkpoint

Save a descriptor with the suffix `.sllm.json`, for example
`models/python/tree.sllm.json`:

```json
{
  "format": "sllm",
  "version": 1,
  "kind": "neural",
  "checkpoint": "model.bin",
  "language": "python",
  "name": "python-tree",
  "allow_unconditional": false,
  "no_text": false,
  "no_copy": false
}
```

`checkpoint` is resolved relative to the descriptor. `kind` is `neural` or
`tiny`; `language` and `name` are optional. The three Boolean options default
to `false`. `no_text` disables the learned text head and uses its tiny text
table; `no_copy` disables learned identifier copying.

Neural checkpoint paths must end in `.bin`, matching Burn's recorder, so the
file checked during managed loading is exactly the file the worker opens.

A neural checkpoint can use learned prompt conditioning when its training
and saved prompt encoder support it. Ordered text messages reach that encoder;
Joshua does not inject a GGUF chat template. A tiny checkpoint, or a neural
checkpoint without learned prompt conditioning, requires the explicit
diagnostic opt-in `"allow_unconditional": true`. Its output is not conditioned
on the supplied prompt; it is useful for checking
the integration, not assessing instruction following.

Keep the neural checkpoint and its sidecars together. Sidecar suffixes are
**appended** to the checkpoint filename:

| File | Purpose |
| --- | --- |
| `model.bin` | Neural tree weights |
| `model.bin.json` | Model configuration and tiny text table |
| `model.bin.text.bin` | Learned text head, when present |
| `model.bin.prompt.bin` | Learned prompt encoder, when present |
| `model.bin.text-prompt.bin` | Text-head prompt conditioning, when present |

Which sidecars are required depends on the checkpoint configuration and the
`no_text` setting. The worker validates them at load. Tiny checkpoints use
their JSON checkpoint instead of neural weights. Neither format needs
Joshua's `tokenizer.json`.

## CLI and model directories

```sh
joshua serve --model models/python/tree.sllm.json --device cpu
joshua chat --model models/python/tree.sllm.json --device cpu \
  --max-tokens 128 'Write a function that adds two integers'
```

`chat` is an alias for `run`. Both accept a descriptor or a directory containing
a single SLLM model. A directory mixing SLLM descriptors and GGUF files, or
containing multiple descriptors, requires an explicit filename.

`joshua serve --model-dir models` discovers GGUF files and valid SLLM
descriptors up to two subdirectory levels deep. IDs use the file stem unless
another model has that stem; collisions use the relative filename including
its model suffix. For example, a unique `python/tree.sllm.json` is listed as
`tree`, while colliding models can be selected as `python/tree.sllm.json`.
Models load on first use. As with GGUF, `serve --model DIRECTORY` exposes the
directory's inventory and starts with its first available model.

Dynamic model loading requires the descriptor, checkpoint, and all existing
sidecars to resolve to files within `model_dir`. Symlink targets outside that
directory are rejected. Checks run during discovery, loading, and every lazy
worker restart after cancellation or a transport failure.
Treat this directory as trusted deployment storage: administrators must not
mutate files or symlinks while a load is in progress.

SLLM has no remote layer placement. A controller configured with `--worker`
must explicitly load an SLLM model locally:

```sh
curl http://127.0.0.1:8080/v1/models/load \
  -H 'Content-Type: application/json' \
  -d '{"model":"python/tree.sllm.json","local":true}'
```

Remote `workers`, `ends`, `sessions`, and `chunk` settings are rejected for
SLLM, as is a dynamic-load `n_ctx` override. Add the server's API key header
when authentication is configured.

## Requests, streaming, and usage

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"python-tree","messages":[{"role":"user","content":"Write an identity function"}],"max_tokens":128,"temperature":0.7,"stream":true}'
```

The corresponding APIs are `/v1/messages`, `/v1/responses`, `/v1/completions`,
`/api/chat`, and `/api/generate`. Ollama uses `options.num_predict` for the
budget.
Ollama `/api/generate` forwards its `system` string as a system message;
`/api/chat` takes system messages in `messages`. Legacy token-ID `context`
and text-token `logit_bias` are unsupported.

For SLLM, `max_tokens` is a **tree node budget**, not a text-token limit.
`completion_tokens` (Anthropic `output_tokens`, Ollama `eval_count`) counts
**tree actions**, which can exceed that node budget. Prompt usage comes from
the worker's prompt accounting, not a GGUF tokenizer. These counts are not
directly comparable with text-model token counts. The worker's explicit finish
reason controls the response: `stop`/`end_turn` for completed generation, or
`length`/`max_tokens` for an exhausted budget.

The worker completes and validates the tree and rendered source before Joshua
emits generated text. Streaming APIs retain their usual SSE or NDJSON framing,
but receive the complete source as one text update after generation finishes.
Joshua does not truncate that text to an action count or stream partial trees.
Request validation runs before streaming headers where possible; generation
failures after headers use the API's stream error event. Client cancellation
abandons the active worker request.

Omitted sampling controls use neutral tree defaults: `top_p=1`, `top_k=0`,
`min_p=0`, and `repetition_penalty=1` (`repeat_penalty` in Ollama).
Temperature and seed are supported. Explicit nonneutral token filters or
penalties are rejected, including values that happen to equal GGUF defaults.
Anthropic keeps its existing default temperature of 1.0.

SLLM currently rejects tool definitions and tool-call histories, media input,
stop strings, JSON/schema or token-grammar constraints, reasoning/chat-template
overrides, per-request context overrides, and token speculative decoding.
Offering tools with `tool_choice: "none"` still fails: the adapter cannot emit
tool calls. Ollama format, infill suffix, raw/template overrides, and nonpositive
`num_predict` are unsupported. Text tokenization, embeddings, and GGUF
accelerator backends are unavailable for an SLLM model.

## Validation

Joshua's transport and API regression tests need no model download:

```sh
cargo test -p joshua --test sllm_transport_tests --test sllm_engine_tests --test sllm_server_tests
```

The SLLM checkout tests the real checkpoint worker and direct-backend parity:

```sh
cargo test --locked -p sllm-infer --test worker
```

End-to-end verification on macOS arm64 CPU/Burn ndarray used a count-trained
tiny JSON model and an 8-dimensional, one-layer neural model with learned
prompt and leaf-text conditioning. Joshua matched direct SLLM text, usage,
and finish reasons for 2- and 8-node budgets, seeded repetitions, conversations,
and Unicode prompts. The paired diagnostic prompts selected `1` and `2`.
This establishes integration parity on small fixtures, not general instruction
quality, production-scale latency, or accelerator performance.
