//! OpenAI Realtime WebSocket driver (`openai-realtime`):
//! - Configurable WS URL + `Authorization: Bearer <OPENAI_API_KEY>` +
//!   `OpenAI-Beta: realtime=v1`.
//! - Supports `session.update`, PCM16 audio append/playback, vision image
//!   frames, function calling, and `input_audio_buffer.speech_started` barge-in.

use anyhow::{Context, Result, anyhow};
use async_trait::async_trait;
use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;

use crate::brain::tools::to_openai_realtime_tools;
use crate::brain::{BrainConfig, BrainEventIn, BrainEventOut, LiveBrain, resolve_secret};

pub const DEFAULT_OPENAI_REALTIME_WS_URL: &str = "wss://api.openai.com/v1/realtime";
pub const DEFAULT_OPENAI_REALTIME_MODEL: &str = "gpt-realtime";

pub struct OpenAiRealtimeBrain {
    tx_in: mpsc::Sender<BrainEventIn>,
    rx_out: mpsc::Receiver<BrainEventOut>,
    worker: tokio::task::JoinHandle<()>,
}

impl OpenAiRealtimeBrain {
    pub async fn connect(config: BrainConfig) -> Result<Self> {
        let base_url = config
            .endpoint
            .clone()
            .unwrap_or_else(|| DEFAULT_OPENAI_REALTIME_WS_URL.to_owned());
        let model = config
            .model
            .clone()
            .unwrap_or_else(|| DEFAULT_OPENAI_REALTIME_MODEL.to_owned());
        let url = if base_url.contains("model=") {
            base_url.clone()
        } else {
            let sep = if base_url.contains('?') { '&' } else { '?' };
            format!("{base_url}{sep}model={model}")
        };

        let api_key = config
            .api_key
            .clone()
            .or_else(|| resolve_secret("OPENAI_API_KEY", Some("OPENAI_API_KEY_FILE")));
        let is_local = url.starts_with("ws://127.0.0.1") || url.starts_with("ws://localhost");
        if api_key.is_none() && !is_local {
            return Err(anyhow!(
                "OPENAI_API_KEY (or OPENAI_API_KEY_FILE) is required for openai-realtime"
            ));
        }

        let mut req = url
            .as_str()
            .into_client_request()
            .context("invalid OpenAI Realtime WebSocket URL")?;
        if let Some(key) = api_key {
            let auth = HeaderValue::from_str(&format!("Bearer {key}"))
                .context("invalid OPENAI_API_KEY header characters")?;
            req.headers_mut().insert("Authorization", auth);
        }
        req.headers_mut()
            .insert("OpenAI-Beta", HeaderValue::from_static("realtime=v1"));

        let (ws, _) = connect_async(req)
            .await
            .with_context(|| format!("failed to connect OpenAI Realtime WebSocket ({url})"))?;

        let (tx_in, rx_in) = mpsc::channel::<BrainEventIn>(64);
        let (tx_out, rx_out) = mpsc::channel::<BrainEventOut>(128);

        let worker = tokio::spawn(async move {
            run_openai_loop(ws, config, rx_in, tx_out).await;
        });

        Ok(Self {
            tx_in,
            rx_out,
            worker,
        })
    }
}

#[async_trait]
impl LiveBrain for OpenAiRealtimeBrain {
    fn driver_name(&self) -> &'static str {
        "openai-realtime"
    }

    async fn send(&mut self, event: BrainEventIn) -> Result<()> {
        self.tx_in
            .send(event)
            .await
            .map_err(|_| anyhow!("openai-realtime session closed"))
    }

    async fn recv(&mut self) -> Option<BrainEventOut> {
        self.rx_out.recv().await
    }

    async fn close(&mut self) -> Result<()> {
        self.worker.abort();
        Ok(())
    }
}

pub fn build_session_update(config: &BrainConfig) -> Value {
    let modalities = if config.voice_enabled {
        json!(["text", "audio"])
    } else {
        json!(["text"])
    };
    json!({
        "type": "session.update",
        "session": {
            "modalities": modalities,
            "instructions": config.system_prompt,
            "input_audio_format": "pcm16",
            "output_audio_format": "pcm16",
            "input_audio_transcription": { "model": "whisper-1" },
            "tools": to_openai_realtime_tools(&config.tools),
            "tool_choice": "auto"
        }
    })
}

pub fn encode_outbound_messages(event: BrainEventIn) -> Vec<Value> {
    match event {
        BrainEventIn::AudioIn(pcm) => vec![json!({
            "type": "input_audio_buffer.append",
            "audio": B64.encode(pcm)
        })],
        BrainEventIn::VideoFrame { jpeg, .. } => vec![json!({
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [{
                    "type": "input_image",
                    "image_url": format!("data:image/jpeg;base64,{}", B64.encode(jpeg))
                }]
            }
        })],
        BrainEventIn::UserText(text) => vec![
            json!({
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{
                        "type": "input_text",
                        "text": text
                    }]
                }
            }),
            json!({ "type": "response.create" }),
        ],
        BrainEventIn::ContextUpdate(note) => vec![json!({
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [{
                    "type": "input_text",
                    "text": format!("[desktop-context] {note}")
                }]
            }
        })],
        BrainEventIn::ToolResult {
            call_id,
            output,
            is_error,
            ..
        } => {
            let payload = if is_error {
                json!({ "error": output })
            } else {
                output
            };
            vec![
                json!({
                    "type": "conversation.item.create",
                    "item": {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": payload.to_string()
                    }
                }),
                json!({ "type": "response.create" }),
            ]
        }
    }
}

async fn run_openai_loop(
    ws: tokio_tungstenite::WebSocketStream<
        tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
    >,
    config: BrainConfig,
    mut rx_in: mpsc::Receiver<BrainEventIn>,
    tx_out: mpsc::Sender<BrainEventOut>,
) {
    let (mut sink, mut stream) = ws.split();
    let update = build_session_update(&config);
    if let Err(e) = sink.send(Message::Text(update.to_string().into())).await {
        let _ = tx_out
            .send(BrainEventOut::Error(format!(
                "openai-realtime session.update failed: {e}"
            )))
            .await;
        return;
    }

    loop {
        tokio::select! {
            maybe_in = rx_in.recv() => {
                match maybe_in {
                    Some(ev) => {
                        for msg in encode_outbound_messages(ev) {
                            if let Err(e) = sink.send(Message::Text(msg.to_string().into())).await {
                                let _ = tx_out.send(BrainEventOut::Error(format!("openai-realtime write failed: {e}"))).await;
                                return;
                            }
                        }
                    }
                    None => {
                        let _ = sink.close().await;
                        return;
                    }
                }
            }
            maybe_msg = stream.next() => {
                match maybe_msg {
                    Some(Ok(Message::Text(txt))) => {
                        handle_server_event(&txt, &tx_out).await;
                    }
                    Some(Ok(Message::Ping(p))) => {
                        let _ = sink.send(Message::Pong(p)).await;
                    }
                    Some(Ok(Message::Close(_))) | None => return,
                    Some(Err(e)) => {
                        let _ = tx_out.send(BrainEventOut::Error(format!("openai-realtime socket error: {e}"))).await;
                        return;
                    }
                    _ => {}
                }
            }
        }
    }
}

async fn handle_server_event(raw: &str, tx_out: &mpsc::Sender<BrainEventOut>) {
    let Ok(val) = serde_json::from_str::<Value>(raw) else {
        return;
    };
    let ev_type = val.get("type").and_then(Value::as_str).unwrap_or_default();

    match ev_type {
        "session.created" | "session.updated" => {
            let _ = tx_out
                .send(BrainEventOut::StatusNote(format!(
                    "openai-realtime {ev_type}"
                )))
                .await;
        }
        "input_audio_buffer.speech_started" => {
            let _ = tx_out.send(BrainEventOut::Interrupt).await;
        }
        "response.audio.delta" => {
            if let Some(b64) = val.get("delta").and_then(Value::as_str)
                && let Ok(bytes) = B64.decode(b64)
            {
                let _ = tx_out.send(BrainEventOut::AudioOut(bytes)).await;
            }
        }
        "response.audio_transcript.delta" | "response.text.delta" => {
            if let Some(delta) = val.get("delta").and_then(Value::as_str)
                && !delta.is_empty()
            {
                let _ = tx_out
                    .send(BrainEventOut::Transcript {
                        role: "assistant".to_owned(),
                        text: delta.to_owned(),
                        final_turn: false,
                    })
                    .await;
            }
        }
        "response.audio_transcript.done" | "response.text.done" => {
            let text = val
                .get("transcript")
                .or_else(|| val.get("text"))
                .and_then(Value::as_str)
                .unwrap_or_default();
            if !text.is_empty() {
                let _ = tx_out
                    .send(BrainEventOut::Transcript {
                        role: "assistant".to_owned(),
                        text: text.to_owned(),
                        final_turn: true,
                    })
                    .await;
            }
        }
        "conversation.item.input_audio_transcription.completed" => {
            if let Some(text) = val.get("transcript").and_then(Value::as_str)
                && !text.is_empty()
            {
                let _ = tx_out
                    .send(BrainEventOut::Transcript {
                        role: "user".to_owned(),
                        text: text.to_owned(),
                        final_turn: true,
                    })
                    .await;
            }
        }
        "response.function_call_arguments.done" => {
            let id = val
                .get("call_id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let name = val
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let raw_args = val.get("arguments").and_then(Value::as_str).unwrap_or("{}");
            let args = serde_json::from_str::<Value>(raw_args).unwrap_or_else(|_| json!({}));
            if !name.is_empty() {
                let _ = tx_out
                    .send(BrainEventOut::ToolCall { id, name, args })
                    .await;
            }
        }
        "error" => {
            let msg = val
                .get("error")
                .and_then(|e| e.get("message"))
                .and_then(Value::as_str)
                .unwrap_or("unknown OpenAI Realtime error");
            let _ = tx_out.send(BrainEventOut::Error(msg.to_owned())).await;
        }
        _ => {}
    }
}
