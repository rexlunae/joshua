//! MessagePack as an alternative wire format to JSON on every HTTP API.
//!
//! Two middlewares wrap the routes, so the OpenAI, Anthropic, Ollama,
//! llama.cpp-native and Responses handlers keep speaking JSON and need no
//! per-API code: [`decode_request`] inside the API-key check and job
//! admission, and [`negotiate`] outside everything:
//!
//! - **Requests.**  A body sent as `Content-Type: application/msgpack` (also
//!   `application/x-msgpack` or `application/vnd.msgpack`) is decoded and
//!   handed to the route as the equivalent JSON.  A body that is not one
//!   well-formed MessagePack value with string map keys is refused with 400.
//!   An empty body passes through (bodyless GETs from clients that set
//!   `Content-Type` on every request).
//! - **Responses.**  A JSON response is re-encoded as MessagePack when the
//!   client's `Accept` ranks MessagePack above JSON (q-values, with an
//!   explicit type outranking a wildcard at equal q).  JSON stays the
//!   default: no `Accept`, `*/*`, or a tie between explicit types all give
//!   JSON.  `Vary: Accept` is set on every negotiable response.
//! - **Streams.**  A streaming response (`text/event-stream` for the OpenAI,
//!   Anthropic and Responses APIs; `application/x-ndjson` for Ollama) becomes
//!   a plain sequence of MessagePack values, one per event, under the same
//!   MessagePack content type, when `Accept` ranks MessagePack above the
//!   stream's own type.  MessagePack values are self-delimiting, so no
//!   length prefix or SSE framing is added: every MessagePack library's
//!   streaming unpacker (`msgpack.Unpacker`, msgpackr's `unpackMultiple`,
//!   `rmp_serde::Deserializer` on a reader, …) reads the stream directly.
//!   Each value is the event's `data` decoded from JSON; a data field that is
//!   not JSON (OpenAI's terminal `[DONE]`) becomes a MessagePack string.
//!   SSE event names are dropped: every named event joshua sends repeats its
//!   name in the payload's `type` field.  Keep-alive comments are dropped.
//!
//! Other bodies (multipart uploads, Prometheus text, blobs) pass through.

use axum::body::{Body, Bytes};
use axum::extract::Request;
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use serde_json::Value;

/// The MessagePack media types accepted in `Content-Type` and `Accept`.
const MSGPACK_TYPES: [&str; 3] = [
    "application/msgpack",
    "application/x-msgpack",
    "application/vnd.msgpack",
];

/// The largest MessagePack request body read.  The decoded JSON is then held
/// to the route's own body limit, as a JSON request would be.
pub const MAX_REQUEST_BYTES: usize = 2 << 20;

/// Whether a `Content-Type` value names MessagePack.
pub fn is_msgpack(content_type: &str) -> bool {
    let essence = content_type.split(';').next().unwrap_or("").trim();
    MSGPACK_TYPES
        .iter()
        .any(|t| t.eq_ignore_ascii_case(essence))
}

/// The q-value and specificity (2 exact, 1 `type/*`, 0 `*/*`) of the most
/// specific `Accept` range matching `media`, or `None` when none does.
fn accept_rank(accept: &str, media: &str) -> Option<(f32, u8)> {
    let (ty, sub) = media.split_once('/')?;
    let mut best: Option<(f32, u8)> = None;
    for range in accept.split(',') {
        let mut parts = range.split(';');
        let name = parts.next().unwrap_or("").trim();
        let Some((rty, rsub)) = name.split_once('/') else {
            continue;
        };
        let specificity = if rty == "*" && rsub == "*" {
            0
        } else if rty.eq_ignore_ascii_case(ty) && rsub == "*" {
            1
        } else if rty.eq_ignore_ascii_case(ty) && rsub.eq_ignore_ascii_case(sub) {
            2
        } else {
            continue;
        };
        let q = parts
            .filter_map(|p| p.trim().split_once('='))
            .find(|(k, _)| k.trim().eq_ignore_ascii_case("q"))
            .and_then(|(_, v)| v.trim().parse::<f32>().ok())
            .unwrap_or(1.0)
            .clamp(0.0, 1.0);
        if best.is_none_or(|(_, s)| specificity > s) {
            best = Some((q, specificity));
        }
    }
    best
}

/// The MessagePack type to answer with instead of `native` (the response's
/// own media type), when `accept` prefers MessagePack; else `None`.
pub fn preferred_msgpack(accept: &str, native: &str) -> Option<&'static str> {
    let (q_native, s_native) = accept_rank(accept, native).unwrap_or((0.0, 0));
    let (mut q, mut s, mut chosen) = (0.0, 0, MSGPACK_TYPES[0]);
    for t in MSGPACK_TYPES {
        if let Some((tq, ts)) = accept_rank(accept, t) {
            if tq > q || (tq == q && ts > s) {
                (q, s, chosen) = (tq, ts, t);
            }
        }
    }
    let wins = q > 0.0 && (q > q_native || (q == q_native && s > s_native));
    wins.then_some(chosen)
}

/// Decode one MessagePack value (and nothing after it) as JSON.
pub fn decode(bytes: &[u8]) -> Result<Value, String> {
    let mut de = rmp_serde::Deserializer::new(bytes);
    let value: Value = serde::Deserialize::deserialize(&mut de).map_err(|e| e.to_string())?;
    let rest = de.into_inner();
    if !rest.is_empty() {
        return Err(format!(
            "{} trailing bytes after the MessagePack value",
            rest.len()
        ));
    }
    Ok(value)
}

/// Encode a JSON value as MessagePack.
pub fn encode(value: &Value) -> Vec<u8> {
    // Serializing a `serde_json::Value` cannot fail: its maps have string
    // keys and every number fits a MessagePack integer or float.
    rmp_serde::to_vec(value).expect("JSON value encodes as MessagePack")
}

/// The MessagePack frame for one SSE event, or `None` for an event without
/// data (a keep-alive comment).
fn sse_frame(event: &[u8]) -> Option<Vec<u8>> {
    let mut data: Option<Vec<u8>> = None;
    for line in event.split(|&b| b == b'\n') {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        let Some(value) = line.strip_prefix(b"data:") else {
            continue;
        };
        let value = value.strip_prefix(b" ").unwrap_or(value);
        match &mut data {
            Some(d) => {
                d.push(b'\n');
                d.extend_from_slice(value);
            }
            None => data = Some(value.to_vec()),
        }
    }
    data.map(|d| text_frame(&d))
}

/// The MessagePack frame for one JSON text: the decoded value, or the text
/// as a string when it is not JSON.
fn text_frame(text: &[u8]) -> Vec<u8> {
    match serde_json::from_slice::<Value>(text) {
        Ok(value) => encode(&value),
        Err(_) => encode(&Value::String(String::from_utf8_lossy(text).into_owned())),
    }
}

/// Splits a byte stream into whole events ended by a delimiter: a blank line
/// for SSE, a newline for NDJSON.
pub(crate) struct EventFramer {
    buf: Vec<u8>,
    delimiter: &'static [u8],
}

impl EventFramer {
    pub(crate) fn sse() -> Self {
        Self {
            buf: Vec::new(),
            delimiter: b"\n\n",
        }
    }

    pub(crate) fn lines() -> Self {
        Self {
            buf: Vec::new(),
            delimiter: b"\n",
        }
    }

    /// Add bytes; return every event completed so far, delimiters included.
    pub(crate) fn push(&mut self, data: &[u8]) -> Option<Bytes> {
        self.buf.extend_from_slice(data);
        let d = self.delimiter;
        let end = self.buf.windows(d.len()).rposition(|w| w == d)? + d.len();
        let rest = self.buf.split_off(end);
        Some(Bytes::from(std::mem::replace(&mut self.buf, rest)))
    }

    /// Split completed events into the individual events.
    fn split<'a>(&self, events: &'a [u8]) -> impl Iterator<Item = &'a [u8]> + use<'a> {
        let d = self.delimiter;
        let mut rest = events;
        std::iter::from_fn(move || {
            if rest.is_empty() {
                return None;
            }
            let at = rest.windows(d.len()).position(|w| w == d);
            let (event, next) = match at {
                Some(i) => (&rest[..i], &rest[i + d.len()..]),
                None => (rest, &rest[rest.len()..]),
            };
            rest = next;
            Some(event)
        })
    }

    /// Bytes left over when the stream ended (an unterminated last line).
    fn finish(self) -> Vec<u8> {
        self.buf
    }
}

/// Which streaming format a response body is in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Native {
    Json,
    Sse,
    Ndjson,
}

impl Native {
    fn of(headers: &HeaderMap) -> Option<Self> {
        let ct = headers.get(header::CONTENT_TYPE)?.to_str().ok()?;
        let essence = ct.split(';').next()?.trim().to_ascii_lowercase();
        match essence.as_str() {
            "application/json" => Some(Self::Json),
            "text/event-stream" => Some(Self::Sse),
            "application/x-ndjson" => Some(Self::Ndjson),
            _ => None,
        }
    }

    fn media(self) -> &'static str {
        match self {
            Self::Json => "application/json",
            Self::Sse => "text/event-stream",
            Self::Ndjson => "application/x-ndjson",
        }
    }
}

/// A 400 for an undecodable MessagePack body, in the route's error shape.
fn bad_body(path: &str, message: String) -> Response {
    let message = format!("invalid MessagePack request body: {message}");
    let body = if path.starts_with("/api/") {
        serde_json::json!({ "error": message })
    } else {
        serde_json::to_value(crate::types::ErrorResponse::new(
            message,
            "invalid_request_error",
        ))
        .unwrap_or(Value::Null)
    };
    (StatusCode::BAD_REQUEST, axum::Json(body)).into_response()
}

/// Request middleware: hand a MessagePack body to the route as JSON.
///
/// Layer it inside the API-key check and job admission, so an
/// unauthenticated or over-budget request is refused before its body is
/// read.  An empty body (a bodyless GET from a client that sets
/// `Content-Type` on every request) passes through untouched.
pub async fn decode_request(req: Request, next: Next) -> Response {
    let msgpack_body = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(is_msgpack);
    if !msgpack_body {
        return next.run(req).await;
    }
    let path = req.uri().path().to_string();
    let (mut parts, body) = req.into_parts();
    let bytes = match axum::body::to_bytes(body, MAX_REQUEST_BYTES).await {
        Ok(bytes) => bytes,
        Err(e) => return bad_body(&path, e.to_string()),
    };
    parts.headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    if bytes.is_empty() {
        return next.run(Request::from_parts(parts, Body::empty())).await;
    }
    match decode(&bytes) {
        Ok(value) => {
            let json = serde_json::to_vec(&value).expect("JSON value serializes");
            parts
                .headers
                .insert(header::CONTENT_LENGTH, HeaderValue::from(json.len()));
            next.run(Request::from_parts(parts, Body::from(json))).await
        }
        Err(message) => bad_body(&path, message),
    }
}

/// Response middleware: answer in MessagePack when `Accept` asks for it.
/// Layer it outside every route, so errors from the API-key check and
/// [`decode_request`] are negotiated too.
pub async fn negotiate(req: Request, next: Next) -> Response {
    // `Accept` is list-valued: repeated fields mean the same as one joined
    // with commas.
    let accept = req
        .headers()
        .get_all(header::ACCEPT)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .collect::<Vec<_>>()
        .join(", ");
    let response = next.run(req).await;
    respond((!accept.is_empty()).then_some(accept.as_str()), response).await
}

/// Re-encode a response for the client's `Accept`.
async fn respond(accept: Option<&str>, response: Response) -> Response {
    let Some(native) = Native::of(response.headers()) else {
        return response;
    };
    let (mut parts, body) = response.into_parts();
    parts
        .headers
        .append(header::VARY, HeaderValue::from_static("accept"));
    let Some(msgpack) = accept.and_then(|a| preferred_msgpack(a, native.media())) else {
        return Response::from_parts(parts, body);
    };
    parts
        .headers
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(msgpack));
    parts.headers.remove(header::CONTENT_LENGTH);
    let body = match native {
        Native::Json => {
            // The handler built this body in memory, so reading it back
            // whole adds no unbounded buffering.
            let bytes = match axum::body::to_bytes(body, usize::MAX).await {
                Ok(bytes) => bytes,
                Err(e) => {
                    tracing::warn!("reading a JSON response to re-encode failed: {e}");
                    return StatusCode::INTERNAL_SERVER_ERROR.into_response();
                }
            };
            // Job admission counts a job until its response body is gone;
            // the re-encoded body carries the lease on in place of the one
            // just drained.
            let lease = parts
                .extensions
                .remove::<std::sync::Arc<crate::job_admission::JobLease>>();
            let frame = text_frame(&bytes);
            Body::from_stream(
                futures_util::stream::iter([Ok::<_, axum::Error>(Bytes::from(frame))]).map(
                    move |chunk| {
                        let _held = &lease;
                        chunk
                    },
                ),
            )
        }
        Native::Sse | Native::Ndjson => {
            let framer = if native == Native::Sse {
                EventFramer::sse()
            } else {
                EventFramer::lines()
            };
            Body::from_stream(frames(body, framer, native))
        }
    };
    Response::from_parts(parts, body)
}

/// A streamed body re-encoded as one MessagePack value per event.
fn frames(
    body: Body,
    framer: EventFramer,
    native: Native,
) -> impl futures_util::Stream<Item = Result<Bytes, axum::Error>> {
    let frame = move |event: &[u8]| -> Option<Vec<u8>> {
        match native {
            Native::Sse => sse_frame(event),
            _ => {
                let line = event.strip_suffix(b"\r").unwrap_or(event);
                (!line.trim_ascii().is_empty()).then(|| text_frame(line))
            }
        }
    };
    futures_util::stream::unfold(
        Some((body.into_data_stream(), framer)),
        move |state| async move {
            let (mut body, mut framer) = state?;
            loop {
                match body.next().await {
                    Some(Ok(chunk)) => {
                        let Some(events) = framer.push(&chunk) else {
                            continue;
                        };
                        let out: Vec<u8> =
                            framer.split(&events).filter_map(frame).flatten().collect();
                        if out.is_empty() {
                            continue;
                        }
                        return Some((Ok(Bytes::from(out)), Some((body, framer))));
                    }
                    Some(Err(e)) => return Some((Err(e), None)),
                    None => {
                        // SSE drops an unterminated event; NDJSON's last
                        // line may lack its newline.
                        let rest = framer.finish();
                        if native == Native::Ndjson {
                            if let Some(out) = frame(&rest) {
                                return Some((Ok(Bytes::from(out)), None));
                            }
                        }
                        return None;
                    }
                }
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::post;
    use axum::Router;
    use serde_json::json;
    use tower::ServiceExt;

    fn app() -> Router {
        Router::new()
            .route(
                "/echo",
                post(|axum::Json(v): axum::Json<Value>| async move { axum::Json(v) }),
            )
            .route(
                "/sse",
                post(|| async {
                    let events = futures_util::stream::iter([
                        Ok::<_, std::convert::Infallible>(
                            axum::response::sse::Event::default().data(r#"{"i":1}"#),
                        ),
                        Ok(axum::response::sse::Event::default()
                            .event("message_stop")
                            .data(r#"{"type":"message_stop"}"#)),
                        Ok(axum::response::sse::Event::default().comment("keep-alive")),
                        Ok(axum::response::sse::Event::default().data("[DONE]")),
                    ]);
                    axum::response::sse::Sse::new(events)
                }),
            )
            .route(
                "/ndjson",
                post(|| async {
                    (
                        [(header::CONTENT_TYPE, "application/x-ndjson")],
                        "{\"a\":1}\n{\"done\":true}",
                    )
                }),
            )
            .route(
                "/api/show",
                post(|axum::Json(v): axum::Json<Value>| async move { axum::Json(v) }),
            )
            .layer(axum::middleware::from_fn(decode_request))
            .layer(axum::middleware::from_fn(negotiate))
    }

    async fn call(
        path: &str,
        content_type: &str,
        accept: Option<&str>,
        body: Vec<u8>,
    ) -> (StatusCode, HeaderMap, Bytes) {
        let mut req = Request::post(path).header(header::CONTENT_TYPE, content_type);
        if let Some(a) = accept {
            req = req.header(header::ACCEPT, a);
        }
        let res = app()
            .oneshot(req.body(Body::from(body)).unwrap())
            .await
            .unwrap();
        let (parts, body) = res.into_parts();
        let bytes = axum::body::to_bytes(body, usize::MAX).await.unwrap();
        (parts.status, parts.headers, bytes)
    }

    fn ct(headers: &HeaderMap) -> &str {
        headers[header::CONTENT_TYPE].to_str().unwrap()
    }

    fn read_all(mut bytes: &[u8]) -> Vec<Value> {
        let mut out = Vec::new();
        while !bytes.is_empty() {
            let mut de = rmp_serde::Deserializer::new(bytes);
            out.push(serde::Deserialize::deserialize(&mut de).unwrap());
            bytes = de.into_inner();
        }
        out
    }

    #[test]
    fn accept_negotiation() {
        let native = "application/json";
        assert_eq!(
            preferred_msgpack("application/msgpack", native),
            Some("application/msgpack")
        );
        assert_eq!(
            preferred_msgpack("application/x-msgpack", native),
            Some("application/x-msgpack")
        );
        assert_eq!(
            preferred_msgpack("application/vnd.msgpack, */*;q=0.1", native),
            Some("application/vnd.msgpack")
        );
        // An explicit type beats a wildcard at the same q.
        assert_eq!(
            preferred_msgpack("application/msgpack, */*", native),
            Some("application/msgpack")
        );
        // JSON stays the default.
        assert_eq!(preferred_msgpack("*/*", native), None);
        assert_eq!(preferred_msgpack("application/json", native), None);
        assert_eq!(
            preferred_msgpack("application/json, application/msgpack", native),
            None
        );
        assert_eq!(
            preferred_msgpack("application/json;q=0.5, application/msgpack", native),
            Some("application/msgpack")
        );
        assert_eq!(
            preferred_msgpack("application/msgpack;q=0.5, application/json", native),
            None
        );
        assert_eq!(preferred_msgpack("application/msgpack;q=0", native), None);
        // An alias that wins through a wildcard is the one answered with.
        assert_eq!(
            preferred_msgpack(
                "application/*, application/msgpack;q=0",
                "text/event-stream"
            ),
            Some("application/x-msgpack")
        );
        // Streams compare MessagePack with the stream's own type.
        assert_eq!(
            preferred_msgpack(
                "text/event-stream, application/msgpack",
                "text/event-stream"
            ),
            None
        );
        assert_eq!(
            preferred_msgpack("application/msgpack", "text/event-stream"),
            Some("application/msgpack")
        );
    }

    #[test]
    fn content_type_detection() {
        assert!(is_msgpack("application/msgpack"));
        assert!(is_msgpack("Application/X-MsgPack; charset=binary"));
        assert!(is_msgpack("application/vnd.msgpack"));
        assert!(!is_msgpack("application/json"));
    }

    #[test]
    fn decode_rejects_trailing_bytes_and_non_string_keys() {
        let mut bytes = encode(&json!({"a": 1}));
        assert_eq!(decode(&bytes).unwrap(), json!({"a": 1}));
        bytes.push(0xc0);
        assert!(decode(&bytes).is_err());
        let int_key = rmp_serde::to_vec(&std::collections::BTreeMap::from([(1u8, 2u8)])).unwrap();
        assert!(decode(&int_key).is_err());
    }

    #[tokio::test]
    async fn msgpack_request_and_response() {
        let body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "temperature": 0.5, "n": -3});
        let (status, headers, bytes) = call(
            "/echo",
            "application/msgpack",
            Some("application/msgpack"),
            encode(&body),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(ct(&headers), "application/msgpack");
        assert_eq!(headers[header::VARY], "accept");
        assert_eq!(decode(&bytes).unwrap(), body);
    }

    #[tokio::test]
    async fn msgpack_request_json_response_by_default() {
        let body = json!({"x": [1, 2.5, "s", null, true]});
        let (status, headers, bytes) =
            call("/echo", "application/x-msgpack", None, encode(&body)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(ct(&headers), "application/json");
        assert_eq!(serde_json::from_slice::<Value>(&bytes).unwrap(), body);
    }

    #[tokio::test]
    async fn json_request_msgpack_response() {
        let body = json!({"k": "v"});
        let (_, headers, bytes) = call(
            "/echo",
            "application/json",
            Some("application/msgpack"),
            serde_json::to_vec(&body).unwrap(),
        )
        .await;
        assert_eq!(ct(&headers), "application/msgpack");
        assert_eq!(decode(&bytes).unwrap(), body);
    }

    #[tokio::test]
    async fn bad_msgpack_body_is_400_in_route_shape() {
        let (status, _, bytes) = call("/echo", "application/msgpack", None, vec![0xc1]).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
        let (status, headers, bytes) = call(
            "/api/show",
            "application/msgpack",
            Some("application/msgpack"),
            vec![0xc1],
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(ct(&headers), "application/msgpack");
        assert!(decode(&bytes).unwrap()["error"].is_string());
    }

    #[tokio::test]
    async fn repeated_accept_fields_are_ranked_together() {
        let req = Request::post("/echo")
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::ACCEPT, "application/json;q=0.5")
            .header(header::ACCEPT, "application/msgpack")
            .body(Body::from("{\"a\":1}"))
            .unwrap();
        let res = app().oneshot(req).await.unwrap();
        assert_eq!(ct(res.headers()), "application/msgpack");
    }

    #[tokio::test]
    async fn an_empty_msgpack_body_passes_through() {
        let app = Router::new()
            .route(
                "/models",
                axum::routing::get(|| async { axum::Json(json!({"data": []})) }),
            )
            .layer(axum::middleware::from_fn(decode_request))
            .layer(axum::middleware::from_fn(negotiate));
        let req = Request::get("/models")
            .header(header::CONTENT_TYPE, "application/msgpack")
            .header(header::ACCEPT, "application/msgpack")
            .body(Body::empty())
            .unwrap();
        let res = app.oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(res.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(decode(&bytes).unwrap(), json!({"data": []}));
    }

    #[tokio::test]
    async fn sse_becomes_msgpack_sequence() {
        let (_, headers, bytes) = call(
            "/sse",
            "application/json",
            Some("application/msgpack"),
            b"{}".to_vec(),
        )
        .await;
        assert_eq!(ct(&headers), "application/msgpack");
        assert_eq!(
            read_all(&bytes),
            vec![
                json!({"i": 1}),
                json!({"type": "message_stop"}),
                json!("[DONE]")
            ]
        );
    }

    #[tokio::test]
    async fn sse_stays_sse_without_msgpack_accept() {
        let (_, headers, bytes) = call(
            "/sse",
            "application/json",
            Some("text/event-stream"),
            b"{}".to_vec(),
        )
        .await;
        assert!(ct(&headers).starts_with("text/event-stream"));
        assert!(bytes.starts_with(b"data: {\"i\":1}\n\n"));
    }

    #[tokio::test]
    async fn ndjson_becomes_msgpack_sequence() {
        let (_, headers, bytes) = call(
            "/ndjson",
            "application/json",
            Some("application/msgpack"),
            Vec::new(),
        )
        .await;
        assert_eq!(ct(&headers), "application/msgpack");
        assert_eq!(
            read_all(&bytes),
            vec![json!({"a": 1}), json!({"done": true})]
        );
    }

    #[test]
    fn framer_splits_events_across_chunks() {
        let mut f = EventFramer::sse();
        assert!(f.push(b"data: {\"a\"").is_none());
        let events = f.push(b":1}\n\ndata: [DONE]\n\ndata: x").unwrap();
        let frames: Vec<_> = f.split(&events).filter_map(sse_frame).collect();
        assert_eq!(frames.len(), 2);
        assert_eq!(decode(&frames[0]).unwrap(), json!({"a": 1}));
        assert_eq!(f.finish(), b"data: x");
    }

    #[test]
    fn sse_framer_only_releases_whole_events() {
        let mut f = EventFramer::sse();
        assert_eq!(f.push(b"data: a"), None);
        assert_eq!(
            f.push(b"bc\n\ndata: d").as_deref(),
            Some(&b"data: abc\n\n"[..])
        );
        assert_eq!(
            f.push(b"\n\ndata: e\n\ndata").as_deref(),
            Some(&b"data: d\n\ndata: e\n\n"[..])
        );
        assert_eq!(f.buf, b"data");
    }
}
