//! Vendor-neutral modular HTTP vision+tools driver (`modular`):
//! - Supports OpenAI-compatible `/v1/chat/completions` (OpenAI, DeepSeek,
//!   local Ollama / vLLM on Water's 7900 XTX) AND Anthropic `/v1/messages`.
//! - Optional speech adapter (`speech_url` pointing to Libri/Hex `/stt/streams`
//!   and `/tts/stream`), or pure text+vision+tools with zero audio overhead.

use anyhow::{Context, Result, anyhow, bail};
use async_trait::async_trait;
use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;
use reqwest::Client;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::brain::tools::{to_anthropic_tools, to_openai_chat_tools};
use crate::brain::{
    BrainConfig, BrainEventIn, BrainEventOut, LiveBrain, ModularProvider, resolve_secret,
};

pub const DEFAULT_OPENAI_COMPAT_URL: &str = "https://api.openai.com";
pub const DEFAULT_OPENAI_COMPAT_MODEL: &str = "gpt-6.1-terra";
pub const DEFAULT_ANTHROPIC_URL: &str = "https://api.anthropic.com";
pub const DEFAULT_ANTHROPIC_MODEL: &str = "claude-sonnet-4-6";

pub struct ModularBrain {
    tx_in: mpsc::Sender<BrainEventIn>,
    rx_out: mpsc::Receiver<BrainEventOut>,
    worker: tokio::task::JoinHandle<()>,
}

impl ModularBrain {
    pub fn new(config: BrainConfig) -> Result<Self> {
        let client = Client::builder()
            .timeout(std::time::Duration::from_secs(90))
            .build()
            .context("failed to build HTTP client for modular driver")?;

        let api_key = config
            .api_key
            .clone()
            .or_else(|| match config.modular_provider {
                ModularProvider::OpenAiCompat => {
                    resolve_secret("OPENAI_API_KEY", Some("OPENAI_API_KEY_FILE"))
                        .or_else(|| resolve_secret("PARASAIL_API_KEY", None))
                }
                ModularProvider::Anthropic => {
                    resolve_secret("ANTHROPIC_API_KEY", Some("ANTHROPIC_API_KEY_FILE"))
                }
            });

        let (tx_in, rx_in) = mpsc::channel::<BrainEventIn>(64);
        let (tx_out, rx_out) = mpsc::channel::<BrainEventOut>(128);

        let worker = tokio::spawn(async move {
            run_modular_loop(client, config, api_key, rx_in, tx_out).await;
        });

        Ok(Self {
            tx_in,
            rx_out,
            worker,
        })
    }
}

#[async_trait]
impl LiveBrain for ModularBrain {
    fn driver_name(&self) -> &'static str {
        "modular"
    }

    async fn send(&mut self, event: BrainEventIn) -> Result<()> {
        self.tx_in
            .send(event)
            .await
            .map_err(|_| anyhow!("modular brain closed"))
    }

    async fn recv(&mut self) -> Option<BrainEventOut> {
        self.rx_out.recv().await
    }

    async fn close(&mut self) -> Result<()> {
        self.worker.abort();
        Ok(())
    }
}

async fn run_modular_loop(
    client: Client,
    config: BrainConfig,
    api_key: Option<String>,
    mut rx_in: mpsc::Receiver<BrainEventIn>,
    tx_out: mpsc::Sender<BrainEventOut>,
) {
    let mut latest_frame: Option<Vec<u8>> = None;
    let mut latest_context: Option<String> = None;
    let mut history: Vec<Value> = Vec::new();
    let mut pending_tool_calls: usize = 0;
    let mut audio_buf: Vec<u8> = Vec::new();

    while let Some(ev) = rx_in.recv().await {
        match ev {
            BrainEventIn::VideoFrame { jpeg, .. } => {
                latest_frame = Some(jpeg);
            }
            BrainEventIn::ContextUpdate(ctx) => {
                latest_context = Some(ctx);
            }
            BrainEventIn::AudioIn(pcm) => {
                // Optional STT adapter when `speech_url` is configured.
                if let Some(ref speech_url) = config.speech_url {
                    audio_buf.extend_from_slice(&pcm);
                    // Trigger STT every ~1.5s of 16 kHz s16le mono audio (~48 KB).
                    if audio_buf.len() >= 48_000 {
                        let chunk = std::mem::take(&mut audio_buf);
                        if let Ok(Some(text)) = transcribe_chunk(&client, speech_url, &chunk).await
                        {
                            let _ = tx_out
                                .send(BrainEventOut::Transcript {
                                    role: "user".to_owned(),
                                    text: text.clone(),
                                    final_turn: true,
                                })
                                .await;
                            push_user_turn(
                                &config.modular_provider,
                                &mut history,
                                &text,
                                latest_context.take().as_deref(),
                                latest_frame.as_deref(),
                            );
                            if let Err(e) = invoke_model(
                                &client,
                                &config,
                                api_key.as_deref(),
                                &mut history,
                                &mut pending_tool_calls,
                                &tx_out,
                            )
                            .await
                            {
                                let _ = tx_out.send(BrainEventOut::Error(e.to_string())).await;
                            }
                        }
                    }
                }
            }
            BrainEventIn::UserText(text) => {
                push_user_turn(
                    &config.modular_provider,
                    &mut history,
                    &text,
                    latest_context.take().as_deref(),
                    latest_frame.as_deref(),
                );
                if let Err(e) = invoke_model(
                    &client,
                    &config,
                    api_key.as_deref(),
                    &mut history,
                    &mut pending_tool_calls,
                    &tx_out,
                )
                .await
                {
                    let _ = tx_out.send(BrainEventOut::Error(e.to_string())).await;
                }
            }
            BrainEventIn::ToolResult {
                call_id,
                name,
                output,
                is_error,
            } => {
                push_tool_result(
                    &config.modular_provider,
                    &mut history,
                    &call_id,
                    &name,
                    &output,
                    is_error,
                    latest_frame.as_deref(),
                );
                pending_tool_calls = pending_tool_calls.saturating_sub(1);
                if pending_tool_calls == 0
                    && let Err(e) = invoke_model(
                        &client,
                        &config,
                        api_key.as_deref(),
                        &mut history,
                        &mut pending_tool_calls,
                        &tx_out,
                    )
                    .await
                {
                    let _ = tx_out.send(BrainEventOut::Error(e.to_string())).await;
                }
            }
        }
    }
}

fn push_user_turn(
    provider: &ModularProvider,
    history: &mut Vec<Value>,
    text: &str,
    context: Option<&str>,
    frame_jpeg: Option<&[u8]>,
) {
    let full_text = match context {
        Some(c) if !c.is_empty() => format!("[desktop-context] {c}\n\n{text}"),
        _ => text.to_owned(),
    };
    match provider {
        ModularProvider::OpenAiCompat => {
            let mut content = vec![json!({ "type": "text", "text": full_text })];
            if let Some(jpeg) = frame_jpeg {
                content.push(json!({
                    "type": "image_url",
                    "image_url": {
                        "url": format!("data:image/jpeg;base64,{}", B64.encode(jpeg))
                    }
                }));
            }
            history.push(json!({ "role": "user", "content": content }));
        }
        ModularProvider::Anthropic => {
            let mut content = vec![json!({ "type": "text", "text": full_text })];
            if let Some(jpeg) = frame_jpeg {
                content.push(json!({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": B64.encode(jpeg)
                    }
                }));
            }
            history.push(json!({ "role": "user", "content": content }));
        }
    }
}

fn push_tool_result(
    provider: &ModularProvider,
    history: &mut Vec<Value>,
    call_id: &str,
    _name: &str,
    output: &Value,
    is_error: bool,
    frame_jpeg: Option<&[u8]>,
) {
    let serialized = output.to_string();
    match provider {
        ModularProvider::OpenAiCompat => {
            history.push(json!({
                "role": "tool",
                "tool_call_id": call_id,
                "content": serialized
            }));
            if let Some(jpeg) = frame_jpeg {
                history.push(json!({
                    "role": "user",
                    "content": [
                        { "type": "text", "text": "Updated screen frame after tool execution:" },
                        {
                            "type": "image_url",
                            "image_url": { "url": format!("data:image/jpeg;base64,{}", B64.encode(jpeg)) }
                        }
                    ]
                }));
            }
        }
        ModularProvider::Anthropic => {
            let mut blocks = vec![json!({ "type": "text", "text": serialized })];
            if let Some(jpeg) = frame_jpeg {
                blocks.push(json!({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": B64.encode(jpeg)
                    }
                }));
            }
            history.push(json!({
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": call_id,
                    "is_error": is_error,
                    "content": blocks
                }]
            }));
        }
    }
}

async fn invoke_model(
    client: &Client,
    config: &BrainConfig,
    api_key: Option<&str>,
    history: &mut Vec<Value>,
    pending_tool_calls: &mut usize,
    tx_out: &mpsc::Sender<BrainEventOut>,
) -> Result<()> {
    match config.modular_provider {
        ModularProvider::OpenAiCompat => {
            invoke_openai_compat(client, config, api_key, history, pending_tool_calls, tx_out).await
        }
        ModularProvider::Anthropic => {
            invoke_anthropic(client, config, api_key, history, pending_tool_calls, tx_out).await
        }
    }
}

async fn invoke_openai_compat(
    client: &Client,
    config: &BrainConfig,
    api_key: Option<&str>,
    history: &mut Vec<Value>,
    pending_tool_calls: &mut usize,
    tx_out: &mpsc::Sender<BrainEventOut>,
) -> Result<()> {
    let base = config
        .endpoint
        .as_deref()
        .unwrap_or(DEFAULT_OPENAI_COMPAT_URL)
        .trim_end_matches('/');
    let url = if base.ends_with("/chat/completions") {
        base.to_owned()
    } else if base.ends_with("/v1") {
        format!("{base}/chat/completions")
    } else {
        format!("{base}/v1/chat/completions")
    };
    let model = config
        .model
        .as_deref()
        .unwrap_or(DEFAULT_OPENAI_COMPAT_MODEL);

    let mut messages = Vec::with_capacity(history.len() + 1);
    if !config.system_prompt.trim().is_empty() {
        messages.push(json!({ "role": "system", "content": config.system_prompt }));
    }
    messages.extend(history.iter().cloned());

    let mut body = json!({
        "model": model,
        "messages": messages
    });
    if !config.tools.is_empty() {
        body["tools"] = to_openai_chat_tools(&config.tools);
        body["tool_choice"] = json!("auto");
    }

    let mut req = client.post(&url).json(&body);
    if let Some(key) = api_key {
        req = req.bearer_auth(key);
    }
    let resp = req
        .send()
        .await
        .with_context(|| format!("modular OpenAI-compat request to {url} failed"))?;
    let status = resp.status();
    let val: Value = resp
        .json()
        .await
        .context("invalid OpenAI-compat response JSON")?;
    if !status.is_success() {
        bail!("modular OpenAI-compat HTTP {status}: {val}");
    }

    let msg = val
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .and_then(|c| c.get("message"))
        .cloned()
        .ok_or_else(|| anyhow!("missing choices[0].message in OpenAI-compat response"))?;

    history.push(msg.clone());

    let has_tool_calls = msg
        .get("tool_calls")
        .and_then(Value::as_array)
        .is_some_and(|c| !c.is_empty());

    if let Some(content) = msg.get("content").and_then(Value::as_str)
        && !content.is_empty()
    {
        let _ = tx_out
            .send(BrainEventOut::Transcript {
                role: "assistant".to_owned(),
                text: content.to_owned(),
                final_turn: !has_tool_calls,
            })
            .await;
        if let Some(ref speech_url) = config.speech_url
            && config.voice_enabled
            && let Ok(pcm) = synthesize_speech(client, speech_url, content).await
        {
            let _ = tx_out.send(BrainEventOut::AudioOut(pcm)).await;
        }
    }

    if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
        for call in calls {
            let id = call
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let func = &call["function"];
            let name = func
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let args_raw = func
                .get("arguments")
                .and_then(Value::as_str)
                .unwrap_or("{}");
            let args = serde_json::from_str::<Value>(args_raw).unwrap_or_else(|_| json!({}));
            if !name.is_empty() {
                *pending_tool_calls += 1;
                let _ = tx_out
                    .send(BrainEventOut::ToolCall { id, name, args })
                    .await;
            }
        }
    }
    Ok(())
}

async fn invoke_anthropic(
    client: &Client,
    config: &BrainConfig,
    api_key: Option<&str>,
    history: &mut Vec<Value>,
    pending_tool_calls: &mut usize,
    tx_out: &mpsc::Sender<BrainEventOut>,
) -> Result<()> {
    let base = config
        .endpoint
        .as_deref()
        .unwrap_or(DEFAULT_ANTHROPIC_URL)
        .trim_end_matches('/');
    let url = if base.ends_with("/messages") {
        base.to_owned()
    } else if base.ends_with("/v1") {
        format!("{base}/messages")
    } else {
        format!("{base}/v1/messages")
    };
    let model = config.model.as_deref().unwrap_or(DEFAULT_ANTHROPIC_MODEL);

    let mut body = json!({
        "model": model,
        "max_tokens": 2048,
        "messages": history
    });
    if !config.system_prompt.trim().is_empty() {
        body["system"] = json!(config.system_prompt);
    }
    if !config.tools.is_empty() {
        body["tools"] = to_anthropic_tools(&config.tools);
    }

    let mut req = client
        .post(&url)
        .header("anthropic-version", "2023-06-01")
        .json(&body);
    if let Some(key) = api_key {
        req = req.header("x-api-key", key);
    }
    let resp = req
        .send()
        .await
        .with_context(|| format!("modular Anthropic request to {url} failed"))?;
    let status = resp.status();
    let val: Value = resp
        .json()
        .await
        .context("invalid Anthropic response JSON")?;
    if !status.is_success() {
        bail!("modular Anthropic HTTP {status}: {val}");
    }

    let content_blocks = val
        .get("content")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    history.push(json!({
        "role": "assistant",
        "content": content_blocks
    }));

    let has_tool_use = content_blocks
        .iter()
        .any(|b| b.get("type").and_then(Value::as_str) == Some("tool_use"));

    for block in &content_blocks {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => {
                if let Some(text) = block.get("text").and_then(Value::as_str)
                    && !text.is_empty()
                {
                    let _ = tx_out
                        .send(BrainEventOut::Transcript {
                            role: "assistant".to_owned(),
                            text: text.to_owned(),
                            final_turn: !has_tool_use,
                        })
                        .await;
                    if let Some(ref speech_url) = config.speech_url
                        && config.voice_enabled
                        && let Ok(pcm) = synthesize_speech(client, speech_url, text).await
                    {
                        let _ = tx_out.send(BrainEventOut::AudioOut(pcm)).await;
                    }
                }
            }
            Some("tool_use") => {
                let id = block
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let name = block
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let args = block.get("input").cloned().unwrap_or_else(|| json!({}));
                if !name.is_empty() {
                    *pending_tool_calls += 1;
                    let _ = tx_out
                        .send(BrainEventOut::ToolCall { id, name, args })
                        .await;
                }
            }
            _ => {}
        }
    }

    Ok(())
}

async fn transcribe_chunk(client: &Client, speech_url: &str, pcm: &[u8]) -> Result<Option<String>> {
    let url = format!("{}/stt/streams", speech_url.trim_end_matches('/'));
    let resp = client
        .post(&url)
        .header("content-type", "application/octet-stream")
        .body(pcm.to_vec())
        .send()
        .await?;
    if !resp.status().is_success() {
        return Ok(None);
    }
    let v: Value = resp.json().await?;
    Ok(v.get("text")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned))
}

async fn synthesize_speech(client: &Client, speech_url: &str, text: &str) -> Result<Vec<u8>> {
    let url = format!("{}/tts/stream", speech_url.trim_end_matches('/'));
    let resp = client
        .post(&url)
        .json(&json!({ "text": text, "format": "pcm_24000" }))
        .send()
        .await?;
    if !resp.status().is_success() {
        bail!("speech TTS returned {}", resp.status());
    }
    Ok(resp.bytes().await?.to_vec())
}
