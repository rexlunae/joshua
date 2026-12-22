//! Shared request-to-[`GenerationOptions`] finalization, validation, and
//! non-streaming chat execution helpers used across every HTTP API adapter.

use std::sync::Arc;

use axum::http::HeaderMap;
use serde_json::Value;

use crate::engine::{Completion, Engine};
use crate::sampling::{SamplingDefaults, SamplingProfile};
use crate::tools::ToolCallFormat;
use crate::types::{ChatMessage, GenerationOptions, Tool};

use super::{ApiError, AppState, CancelOnDrop, Selected};

pub(crate) fn sampling_defaults(engine: &Engine, profile: SamplingProfile) -> SamplingDefaults {
    engine.sampling_defaults(profile)
}

pub(crate) fn prepare_generation_options(
    engine: &Engine,
    options: &mut GenerationOptions,
) -> Result<(), ApiError> {
    if engine.is_sllm() {
        if options.top_p != 1.0
            || options.top_k != 0
            || options.min_p != 0.0
            || options.repetition_penalty != 1.0
            || options.typical_p != 1.0
            || options.repeat_last_n != 64
            || options.presence_penalty != 0.0
            || options.frequency_penalty != 0.0
            || options.mirostat != 0
            || options.mirostat_tau != 5.0
            || options.mirostat_eta != 0.1
            || options.xtc_probability != 0.0
            || options.xtc_threshold != 0.1
            || !options.stop_sequences.is_empty()
            || options.constraint.is_some()
            || options.logprobs.is_some()
            || options.prompt_logprobs.is_some()
            || options.logprob_sink.is_some()
            || !options.logit_bias.is_empty()
            || options.allowed_token_ids.is_some()
            || !options.bad_words.is_empty()
            || options.truncate_prompt_tokens.is_some()
            || options.lora.is_some()
            || options.adapters.is_some()
            || options.chat_template.is_some()
            || !options.chat_template_kwargs.is_empty()
            || options.continue_final_message.is_some()
            || !options.add_generation_prompt
            || options.reasoning_budget.is_some()
            || options.reasoning_budget_message.is_some()
            || options
                .context_window
                .is_some_and(|window| window != engine.n_ctx())
        {
            return Err(ApiError::bad_request(
                "SLLM does not support token-level sampling, prompt, context or template controls",
            ));
        }
        options.max_tokens = options.max_tokens.min(engine.max_output_tokens());
    }
    Ok(())
}

pub(crate) fn validate_sllm_chat(
    messages: &[ChatMessage],
    tools: Option<&[Tool]>,
) -> Result<(), ApiError> {
    if tools.is_some_and(|tools| !tools.is_empty()) {
        return Err(ApiError::bad_request(
            "SLLM models do not support tools or tool calls",
        ));
    }
    if messages.iter().any(|message| {
        !matches!(
            message.role.as_str(),
            "system" | "developer" | "user" | "assistant"
        ) || message
            .images
            .as_ref()
            .is_some_and(|images| !images.is_empty())
            || message.name.is_some()
            || message.tool_calls.as_ref().is_some_and(|calls| {
                !calls.is_null() && !calls.as_array().is_some_and(Vec::is_empty)
            })
            || message.tool_call_id.is_some()
            || message.reasoning_content.is_some()
    }) {
        return Err(ApiError::bad_request(
            "SLLM supports only system, developer, user and assistant text messages",
        ));
    }
    Ok(())
}

/// Apply the common post-mapping steps to a request's [`GenerationOptions`]:
/// optional LoRA adapter selection, SLLM/output-token preparation, optional
/// session cache scope, and optional engine validation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_generation_options(
    engine: &Engine,
    options: &mut GenerationOptions,
    selected: Option<&Selected>,
    headers: Option<&HeaderMap>,
    scope_to_context_window: bool,
    prompt_cache_key: Option<&str>,
    validate_options: bool,
) -> Result<(), ApiError> {
    if let Some(selected) = selected {
        selected.apply(options);
    }
    prepare_generation_options(engine, options)?;
    if let Some(headers) = headers {
        let window = scope_to_context_window
            .then_some(options.context_window)
            .flatten();
        options.cache_scope = Some(crate::affinity::cache_scope(
            headers,
            window,
            prompt_cache_key,
        ));
    }
    if validate_options {
        engine.validate_options(options).map_err(ApiError::from)?;
    }
    Ok(())
}

/// Choose the model id reported back in a response: echo the caller's name
/// when non-empty, otherwise use the resolved registry id.
pub(crate) fn response_model_name(requested: &str, resolved: String) -> String {
    if requested.is_empty() {
        resolved
    } else {
        requested.to_string()
    }
}

/// Extract the optional `"model"` string field from a generic JSON body.
pub(crate) fn json_model_name(body: &Value) -> &str {
    body.get("model")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
}

/// Resolve the tool-call format for a chat request: request-aware when tools
/// are offered, or the engine default otherwise.
pub(crate) fn resolve_tool_call_format(
    engine: &Engine,
    messages: &[ChatMessage],
    tools: Option<&[Tool]>,
    options: &GenerationOptions,
) -> crate::error::Result<ToolCallFormat> {
    if tools.is_some() {
        engine.tool_call_format_for_request(messages, tools, options)
    } else {
        Ok(engine.tool_call_format())
    }
}

/// Run a non-streaming chat completion off the async runtime with disconnect
/// cancellation, returning both the resolved tool-call format and the
/// finished [`Completion`] while recording usage in `state.metrics`.
pub(crate) async fn complete_chat_blocking(
    state: &AppState,
    engine: &Arc<Engine>,
    messages: Vec<ChatMessage>,
    tools: Option<Vec<Tool>>,
    options: GenerationOptions,
) -> Result<(ToolCallFormat, Completion), ApiError> {
    let tool_call_format =
        resolve_tool_call_format(engine, &messages, tools.as_deref(), &options)
            .map_err(ApiError::from)?;
    let cancel = CancelOnDrop::new();
    let completion = tokio::task::spawn_blocking({
        let engine = Arc::clone(engine);
        let flag = cancel.flag();
        move || {
            engine.complete_chat_cancellable_detailed(&messages, tools.as_deref(), &options, &flag)
        }
    })
    .await
    .map_err(|e| ApiError::internal(e.to_string()))?
    .map_err(ApiError::from)?;
    state.metrics.record_generation(&completion.usage);
    Ok((tool_call_format, completion))
}
