//! Gemini Live bidirectional WebSocket driver (`gemini-live`):
//! - Setup with `contextWindowCompression`, `sessionResumption`, audio
//!   transcription, `MEDIA_RESOLUTION_MEDIUM`, `NON_BLOCKING` tools, and
//!   optional `proactivity` / `proactive_video`.
//! - Transparent reconnect on `goAway` using the latest `sessionResumptionUpdate.newHandle`.

use anyhow::{Context, Result, anyhow};
use async_trait::async_trait;
use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message;

use crate::brain::tools::to_gemini_tools;
use crate::brain::{BrainConfig, BrainEventIn, BrainEventOut, LiveBrain, resolve_secret};

pub const DEFAULT_GEMINI_WS_URL: &str = "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent";
pub const DEFAULT_GEMINI_MODEL: &str = "models/gemini-4-live";
pub const DEFAULT_GEMINI_VOICE: &str = "Charon";

pub struct GeminiLiveBrain {
    tx_in: mpsc::Sender<BrainEventIn>,
    rx_out: mpsc::Receiver<BrainEventOut>,
    worker: tokio::task::JoinHandle<()>,
}

impl GeminiLiveBrain {
    pub async fn connect(config: BrainConfig) -> Result<Self> {
        let base_url = config
            .endpoint
            .clone()
            .unwrap_or_else(|| DEFAULT_GEMINI_WS_URL.to_owned());
        let api_key = config
            .api_key
            .clone()
            .or_else(|| resolve_secret("GEMINI_API_KEY", Some("GEMINI_API_KEY_FILE")));

        let full_url = build_gemini_ws_url(&base_url, api_key.as_deref())?;
        // Verify initial WebSocket connection before spawning background session loop.
        let (ws, _) = connect_async(&full_url)
            .await
            .with_context(|| format!("failed to connect Gemini Live WebSocket ({base_url})"))?;

        let (tx_in, rx_in) = mpsc::channel::<BrainEventIn>(64);
        let (tx_out, rx_out) = mpsc::channel::<BrainEventOut>(128);

        let worker = tokio::spawn(async move {
            run_gemini_loop(ws, full_url, config, rx_in, tx_out).await;
        });

        Ok(Self {
            tx_in,
            rx_out,
            worker,
        })
    }
}

#[async_trait]
impl LiveBrain for GeminiLiveBrain {
    fn driver_name(&self) -> &'static str {
        "gemini-live"
    }

    async fn send(&mut self, event: BrainEventIn) -> Result<()> {
        self.tx_in
            .send(event)
            .await
            .map_err(|_| anyhow!("gemini-live session closed"))
    }

    async fn recv(&mut self) -> Option<BrainEventOut> {
        self.rx_out.recv().await
    }

    async fn close(&mut self) -> Result<()> {
        self.worker.abort();
        Ok(())
    }
}

fn build_gemini_ws_url(base: &str, api_key: Option<&str>) -> Result<String> {
    if base.contains("key=") {
        return Ok(base.to_owned());
    }
    if let Some(key) = api_key {
        let sep = if base.contains('?') { '&' } else { '?' };
        Ok(format!("{base}{sep}key={key}"))
    } else if base.starts_with("ws://127.0.0.1") || base.starts_with("ws://localhost") {
        Ok(base.to_owned())
    } else {
        Err(anyhow!(
            "GEMINI_API_KEY (or GEMINI_API_KEY_FILE) is required for gemini-live"
        ))
    }
}

pub fn build_setup_payload(config: &BrainConfig, resume_handle: Option<&str>) -> Value {
    let model = config.model.as_deref().unwrap_or(DEFAULT_GEMINI_MODEL);
    let modalities = if config.voice_enabled {
        json!(["AUDIO"])
    } else {
        json!(["TEXT"])
    };

    let session_resumption = match resume_handle {
        Some(h) if !h.is_empty() => json!({ "handle": h }),
        _ => json!({}),
    };

    let mut generation_config = json!({
        "responseModalities": modalities,
        "mediaResolution": "MEDIA_RESOLUTION_MEDIUM"
    });
    if config.voice_enabled {
        let voice = config
            .voice_name
            .as_deref()
            .filter(|v| !v.trim().is_empty())
            .unwrap_or(DEFAULT_GEMINI_VOICE);
        generation_config["speechConfig"] = json!({
            "voiceConfig": {
                "prebuiltVoiceConfig": {
                    "voiceName": voice
                }
            }
        });
    }

    let mut setup = json!({
        "model": model,
        "generationConfig": generation_config,
        "contextWindowCompression": {
            "slidingWindow": {}
        },
        "sessionResumption": session_resumption,
        "inputAudioTranscription": {},
        "outputAudioTranscription": {},
        "tools": to_gemini_tools(&config.tools)
    });

    if !config.system_prompt.trim().is_empty() {
        setup["systemInstruction"] = json!({
            "parts": [{ "text": config.system_prompt }]
        });
    }

    if config.proactivity || config.proactive_video {
        setup["proactivity"] = json!({
            "proactiveAudio": config.proactivity,
            "proactiveVideo": config.proactive_video
        });
    }

    json!({ "setup": setup })
}

pub fn encode_outbound_event(event: BrainEventIn) -> Value {
    match event {
        BrainEventIn::AudioIn(pcm) => json!({
            "realtimeInput": {
                "audio": {
                    "mimeType": "audio/pcm;rate=16000",
                    "data": B64.encode(pcm)
                }
            }
        }),
        BrainEventIn::VideoFrame { jpeg, .. } => json!({
            "realtimeInput": {
                "video": {
                    "mimeType": "image/jpeg",
                    "data": B64.encode(jpeg)
                }
            }
        }),
        BrainEventIn::UserText(text) => json!({
            "clientContent": {
                "turns": [{
                    "role": "user",
                    "parts": [{ "text": text }]
                }],
                "turnComplete": true
            }
        }),
        BrainEventIn::ContextUpdate(note) => json!({
            "clientContent": {
                "turns": [{
                    "role": "user",
                    "parts": [{ "text": format!("[desktop-context] {note}") }]
                }],
                "turnComplete": false
            }
        }),
        BrainEventIn::ToolResult {
            call_id,
            name,
            output,
            is_error,
        } => {
            let response = if is_error {
                json!({ "error": output })
            } else {
                json!({ "result": output })
            };
            json!({
                "toolResponse": {
                    "functionResponses": [{
                        "id": call_id,
                        "name": name,
                        "response": response
                    }]
                }
            })
        }
    }
}

async fn run_gemini_loop(
    initial_ws: tokio_tungstenite::WebSocketStream<
        tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
    >,
    ws_url: String,
    config: BrainConfig,
    mut rx_in: mpsc::Receiver<BrainEventIn>,
    tx_out: mpsc::Sender<BrainEventOut>,
) {
    let mut current_ws = Some(initial_ws);
    let mut resume_handle: Option<String> = None;

    loop {
        let ws = match current_ws.take() {
            Some(stream) => stream,
            None => match connect_async(&ws_url).await {
                Ok((stream, _)) => stream,
                Err(e) => {
                    let _ = tx_out
                        .send(BrainEventOut::Error(format!(
                            "gemini-live reconnect failed: {e}"
                        )))
                        .await;
                    return;
                }
            },
        };

        let (mut sink, mut stream) = ws.split();
        let setup_msg = build_setup_payload(&config, resume_handle.as_deref());
        if let Err(e) = sink.send(Message::Text(setup_msg.to_string().into())).await {
            let _ = tx_out
                .send(BrainEventOut::Error(format!(
                    "gemini-live setup send failed: {e}"
                )))
                .await;
            return;
        }

        let mut need_reconnect = false;
        let mut client_closed = false;
        let mut setup_ready = false;

        loop {
            tokio::select! {
                maybe_in = rx_in.recv(), if setup_ready => {
                    match maybe_in {
                        Some(ev) => {
                            let payload = encode_outbound_event(ev);
                            if let Err(e) = sink.send(Message::Text(payload.to_string().into())).await {
                                let _ = tx_out.send(BrainEventOut::Error(format!("gemini-live write failed: {e}"))).await;
                                need_reconnect = resume_handle.is_some();
                                break;
                            }
                        }
                        None => {
                            client_closed = true;
                            let _ = sink.close().await;
                            break;
                        }
                    }
                }
                maybe_msg = stream.next() => {
                    match maybe_msg {
                        Some(Ok(Message::Text(txt))) => {
                            let (saw_setup, go_away) = handle_server_json(&txt, &mut resume_handle, &tx_out).await;
                            if saw_setup {
                                setup_ready = true;
                            }
                            if go_away {
                                need_reconnect = true;
                                let _ = sink.close().await;
                                break;
                            }
                        }
                        Some(Ok(Message::Binary(bin))) => {
                            if let Ok(txt) = std::str::from_utf8(&bin) {
                                let (saw_setup, go_away) = handle_server_json(txt, &mut resume_handle, &tx_out).await;
                                if saw_setup {
                                    setup_ready = true;
                                }
                                if go_away {
                                    need_reconnect = true;
                                    let _ = sink.close().await;
                                    break;
                                }
                            }
                        }
                        Some(Ok(Message::Ping(p))) => {
                            let _ = sink.send(Message::Pong(p)).await;
                        }
                        Some(Ok(Message::Close(frame))) => {
                            if let Some(cf) = frame {
                                let _ = tx_out
                                    .send(BrainEventOut::Error(format!(
                                        "gemini-live closed ({}): {}",
                                        cf.code, cf.reason
                                    )))
                                    .await;
                            } else if !setup_ready {
                                let _ = tx_out
                                    .send(BrainEventOut::Error(
                                        "gemini-live closed before setupComplete".to_owned(),
                                    ))
                                    .await;
                            }
                            if resume_handle.is_some() {
                                need_reconnect = true;
                            }
                            break;
                        }
                        None => {
                            if !setup_ready {
                                let _ = tx_out
                                    .send(BrainEventOut::Error(
                                        "gemini-live stream ended before setupComplete".to_owned(),
                                    ))
                                    .await;
                            }
                            if resume_handle.is_some() {
                                need_reconnect = true;
                            }
                            break;
                        }
                        Some(Err(e)) => {
                            let _ = tx_out.send(BrainEventOut::Error(format!("gemini-live socket error: {e}"))).await;
                            if resume_handle.is_some() {
                                need_reconnect = true;
                            }
                            break;
                        }
                        _ => {}
                    }
                }
            }
        }

        if client_closed || !need_reconnect {
            break;
        }
        let _ = tx_out
            .send(BrainEventOut::StatusNote(
                "reconnecting gemini-live with saved session resumption handle".to_owned(),
            ))
            .await;
    }
}

/// Processes a Gemini Live JSON frame. Returns `(saw_setup_complete, go_away)`.
async fn handle_server_json(
    raw: &str,
    resume_handle: &mut Option<String>,
    tx_out: &mpsc::Sender<BrainEventOut>,
) -> (bool, bool) {
    let Ok(val) = serde_json::from_str::<Value>(raw) else {
        return (false, false);
    };

    let mut saw_setup = false;
    if val.get("setupComplete").is_some() {
        saw_setup = true;
        let _ = tx_out
            .send(BrainEventOut::StatusNote(
                "gemini-live setup complete".to_owned(),
            ))
            .await;
    }

    if let Some(update) = val.get("sessionResumptionUpdate")
        && let Some(handle) = update.get("newHandle").and_then(Value::as_str)
        && !handle.is_empty()
    {
        *resume_handle = Some(handle.to_owned());
        let _ = tx_out
            .send(BrainEventOut::StatusNote(format!(
                "session resumption handle updated ({handle})"
            )))
            .await;
    }

    if let Some(sc) = val.get("serverContent") {
        if sc.get("interrupted").and_then(Value::as_bool) == Some(true) {
            let _ = tx_out.send(BrainEventOut::Interrupt).await;
        }
        let turn_complete = sc
            .get("turnComplete")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        if let Some(txt) = sc
            .get("inputTranscription")
            .and_then(|t| t.get("text"))
            .and_then(Value::as_str)
            && !txt.is_empty()
        {
            let _ = tx_out
                .send(BrainEventOut::Transcript {
                    role: "user".to_owned(),
                    text: txt.to_owned(),
                    final_turn: false,
                })
                .await;
        }

        if let Some(txt) = sc
            .get("outputTranscription")
            .and_then(|t| t.get("text"))
            .and_then(Value::as_str)
            && !txt.is_empty()
        {
            let _ = tx_out
                .send(BrainEventOut::Transcript {
                    role: "assistant".to_owned(),
                    text: txt.to_owned(),
                    final_turn: turn_complete,
                })
                .await;
        }

        if let Some(parts) = sc
            .get("modelTurn")
            .and_then(|mt| mt.get("parts"))
            .and_then(Value::as_array)
        {
            for part in parts {
                if let Some(text) = part.get("text").and_then(Value::as_str)
                    && !text.is_empty()
                {
                    let _ = tx_out
                        .send(BrainEventOut::Transcript {
                            role: "assistant".to_owned(),
                            text: text.to_owned(),
                            final_turn: turn_complete,
                        })
                        .await;
                }
                if let Some(inline) = part.get("inlineData")
                    && let Some(data_b64) = inline.get("data").and_then(Value::as_str)
                    && let Ok(bytes) = B64.decode(data_b64)
                {
                    let _ = tx_out.send(BrainEventOut::AudioOut(bytes)).await;
                }
            }
        }
    }

    if let Some(calls) = val
        .get("toolCall")
        .and_then(|tc| tc.get("functionCalls"))
        .and_then(Value::as_array)
    {
        for call in calls {
            let id = call
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let name = call
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let args = call.get("args").cloned().unwrap_or_else(|| json!({}));
            if !name.is_empty() {
                let _ = tx_out
                    .send(BrainEventOut::ToolCall { id, name, args })
                    .await;
            }
        }
    }

    if val.get("goAway").is_some() {
        let _ = tx_out
            .send(BrainEventOut::StatusNote(
                "gemini-live goAway received; triggering transparent resume".to_owned(),
            ))
            .await;
        return (saw_setup, true);
    }

    (saw_setup, false)
}
