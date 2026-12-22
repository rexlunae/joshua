//! Streaming response framers (SSE and NDJSON), cancellation guard, and
//! shared chat-output post-processing used across the HTTP API adapters.

use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use axum::{
    http::{header, HeaderValue},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
};
use futures_util::stream;
use serde_json::Value;

use crate::engine::{Completion, Engine};
use crate::reasoning::Split;
use crate::tools::{ParsedToolCall, ToolCallFormat, ToolCallStream, ToolEvent};
use crate::types::{ChatMessage, GenerationOptions, LogprobSink, Tool};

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

/// A server-sent-events body mapping each item received from `rx` into an
/// SSE [`Event`], with a keep-alive comment every 15 s while nothing else is
/// sent (a long prefill), so clients and proxies with read timeouts keep the
/// stream.  `guard` lives as long as the response body, so a
/// [`CancelOnDrop`] stops the generation feeding `rx` when the client goes
/// away.
fn sse_stream_response<T, G, F>(
    rx: tokio::sync::mpsc::UnboundedReceiver<T>,
    guard: G,
    to_event: F,
) -> Response
where
    T: Send + 'static,
    G: Send + 'static,
    F: FnMut(T) -> Event + Send + 'static,
{
    let events = stream::unfold((rx, guard, to_event), |(mut rx, guard, mut to_event)| async move {
        rx.recv().await.map(|item| {
            (
                Ok::<Event, Infallible>(to_event(item)),
                (rx, guard, to_event),
            )
        })
    });
    Sse::new(events)
        .keep_alive(KeepAlive::default())
        .into_response()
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
    sse_stream_response(rx, cancel, |data| Event::default().data(data))
}

/// A server-sent-events body of named `(event, data)` pairs, with the same
/// 15 s keep-alive and disconnect cancellation as [`sse_response`].
pub(crate) fn sse_named_response(
    rx: tokio::sync::mpsc::UnboundedReceiver<(&'static str, String)>,
    cancel: CancelOnDrop,
) -> Response {
    sse_stream_response(rx, cancel, |(event, data)| {
        Event::default().event(event).data(data)
    })
}

/// Newline-delimited JSON response body: each object sent on `rx` as one
/// line ending in `\n`.  `guard` lives as long as the response body, so a
/// guard such as [`CancelOnDrop`] stops the work behind the stream when the
/// client disconnects.
pub(crate) fn ndjson_response<G: Send + 'static>(
    rx: tokio::sync::mpsc::UnboundedReceiver<Value>,
    guard: G,
) -> Response {
    let stream = stream::unfold((rx, guard), |(mut rx, guard)| async move {
        rx.recv()
            .await
            .map(|line| (Ok::<String, Infallible>(format!("{line}\n")), (rx, guard)))
    });
    let mut response = axum::body::Body::from_stream(stream).into_response();
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/x-ndjson"),
    );
    response
}

/// Drain the log-probabilities released so far from `sink` when any entry is
/// an answer token (or all entries when `split` is false), rendered in OpenAI
/// chat logprobs format.
pub(crate) fn take_answer_logprobs(
    engine: &Engine,
    sink: &LogprobSink,
    split: bool,
) -> Option<Value> {
    let entries = sink.take();
    entries
        .iter()
        .any(|e| !split || e.answer)
        .then(|| crate::logprobs::chat(engine, &entries, split))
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
pub(crate) const OPENAI_CALL_IDS: &str = "call_";
/// The prefix of the ids minted for an Anthropic response's `tool_use`
/// blocks.
pub(crate) const ANTHROPIC_CALL_IDS: &str = "toolu_";

/// The output post-processing every chat API shares, streaming or not: the
/// reasoning is split off first (by the engine, as it decodes), then the
/// answer goes through the model's tool-call reader, which passes prose on
/// at once and each call as it is written, without its markup.  Each API
/// maps the pieces onto its own wire events.
pub(crate) struct ChatOutput<'a> {
    calls: ToolCallStream<'a>,
    format: ToolCallFormat,
    /// The prefix of the ids minted for calls the model gives none.
    id_prefix: &'static str,
    /// Each call's id, as sent.
    ids: Vec<String>,
}

impl<'a> ChatOutput<'a> {
    pub(crate) fn new(
        format: ToolCallFormat,
        tools: Option<&'a [Tool]>,
        id_prefix: &'static str,
    ) -> Self {
        Self {
            calls: ToolCallStream::new(format, tools),
            format,
            id_prefix,
            ids: Vec::new(),
        }
    }

    /// One step of the split output: its reasoning, then what of the answer
    /// is safe to send now.
    pub(crate) fn push(&mut self, split: &Split, emit: &mut dyn FnMut(ChatPiece<'_>)) {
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
    pub(crate) fn finish(mut self, emit: &mut dyn FnMut(ChatPiece<'_>)) -> Vec<ParsedToolCall> {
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
    let format = crate::server::resolve_tool_call_format(engine, messages, tools, options)?;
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
    format: ToolCallFormat,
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
