//! Vendor-agnostic `LiveBrain` async trait and driver factory supporting
//! `gemini-live`, `openai-realtime`, and `modular` (OpenAI-compat & Anthropic).

pub mod gemini_live;
pub mod modular;
pub mod openai_realtime;
pub mod tools;

use std::str::FromStr;

use anyhow::Result;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::brain::tools::ToolDeclaration;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum DriverKind {
    GeminiLive,
    #[serde(rename = "openai-realtime")]
    OpenAiRealtime,
    Modular,
}

impl std::fmt::Display for DriverKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::GeminiLive => write!(f, "gemini-live"),
            Self::OpenAiRealtime => write!(f, "openai-realtime"),
            Self::Modular => write!(f, "modular"),
        }
    }
}

impl FromStr for DriverKind {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "gemini-live" | "gemini" => Ok(Self::GeminiLive),
            "openai-realtime" | "openai" => Ok(Self::OpenAiRealtime),
            "modular" => Ok(Self::Modular),
            other => Err(format!(
                "invalid brain driver '{other}' (expected gemini-live, openai-realtime, or modular)"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum ModularProvider {
    #[serde(rename = "openai-compat")]
    OpenAiCompat,
    Anthropic,
}

impl std::fmt::Display for ModularProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OpenAiCompat => write!(f, "openai-compat"),
            Self::Anthropic => write!(f, "anthropic"),
        }
    }
}

impl FromStr for ModularProvider {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "openai" | "openai-compat" | "openai_compat" => Ok(Self::OpenAiCompat),
            "anthropic" | "claude" => Ok(Self::Anthropic),
            other => Err(format!(
                "invalid modular provider '{other}' (expected openai-compat or anthropic)"
            )),
        }
    }
}

#[derive(Debug, Clone)]
pub enum BrainEventIn {
    /// Raw 16 kHz s16le mono PCM audio chunk.
    AudioIn(Vec<u8>),
    /// Encoded JPEG screen frame.
    VideoFrame {
        jpeg: Vec<u8>,
        width: u32,
        height: u32,
    },
    /// User text steering / prompt turn.
    UserText(String),
    /// Result of a previously dispatched tool call.
    ToolResult {
        call_id: String,
        name: String,
        output: Value,
        is_error: bool,
    },
    /// Lightweight desktop context update (active window, workspace, mode).
    ContextUpdate(String),
}

#[derive(Debug, Clone, PartialEq)]
pub enum BrainEventOut {
    /// Raw 24 kHz s16le mono PCM audio chunk.
    AudioOut(Vec<u8>),
    Transcript {
        role: String,
        text: String,
        final_turn: bool,
    },
    ToolCall {
        id: String,
        name: String,
        args: Value,
    },
    /// Barge-in / turn interruption — playback should flush immediately.
    Interrupt,
    StatusNote(String),
    Error(String),
}

#[derive(Debug, Clone)]
pub struct BrainConfig {
    pub driver: DriverKind,
    pub model: Option<String>,
    pub endpoint: Option<String>,
    pub api_key: Option<String>,
    pub voice_enabled: bool,
    pub voice_name: Option<String>,
    pub system_prompt: String,
    pub proactivity: bool,
    pub proactive_video: bool,
    pub modular_provider: ModularProvider,
    pub speech_url: Option<String>,
    pub tools: Vec<ToolDeclaration>,
}

#[async_trait]
pub trait LiveBrain: Send {
    fn driver_name(&self) -> &'static str;
    async fn send(&mut self, event: BrainEventIn) -> Result<()>;
    async fn recv(&mut self) -> Option<BrainEventOut>;
    async fn close(&mut self) -> Result<()>;
}

pub async fn connect_brain(config: BrainConfig) -> Result<Box<dyn LiveBrain>> {
    match config.driver {
        DriverKind::GeminiLive => {
            let brain = gemini_live::GeminiLiveBrain::connect(config).await?;
            Ok(Box::new(brain))
        }
        DriverKind::OpenAiRealtime => {
            let brain = openai_realtime::OpenAiRealtimeBrain::connect(config).await?;
            Ok(Box::new(brain))
        }
        DriverKind::Modular => {
            let brain = modular::ModularBrain::new(config)?;
            Ok(Box::new(brain))
        }
    }
}

pub fn resolve_secret(env_var: &str, file_env_var: Option<&str>) -> Option<String> {
    if let Ok(val) = std::env::var(env_var) {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_owned());
        }
    }
    if let Some(fvar) = file_env_var
        && let Ok(path) = std::env::var(fvar)
        && let Ok(contents) = std::fs::read_to_string(path.trim())
    {
        let trimmed = contents.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_owned());
        }
    }
    None
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DriverProbe {
    pub driver: DriverKind,
    pub model: String,
    pub endpoint: String,
    pub credentials_present: bool,
    pub credential_source: String,
}

pub fn probe_driver(
    driver: DriverKind,
    model: Option<&str>,
    endpoint: Option<&str>,
    modular_provider: ModularProvider,
) -> DriverProbe {
    match driver {
        DriverKind::GeminiLive => {
            let key = resolve_secret("GEMINI_API_KEY", Some("GEMINI_API_KEY_FILE"));
            DriverProbe {
                driver,
                model: model
                    .unwrap_or(gemini_live::DEFAULT_GEMINI_MODEL)
                    .to_owned(),
                endpoint: endpoint
                    .unwrap_or(gemini_live::DEFAULT_GEMINI_WS_URL)
                    .to_owned(),
                credentials_present: key.is_some(),
                credential_source: "GEMINI_API_KEY / GEMINI_API_KEY_FILE".to_owned(),
            }
        }
        DriverKind::OpenAiRealtime => {
            let key = resolve_secret("OPENAI_API_KEY", Some("OPENAI_API_KEY_FILE"));
            DriverProbe {
                driver,
                model: model
                    .unwrap_or(openai_realtime::DEFAULT_OPENAI_REALTIME_MODEL)
                    .to_owned(),
                endpoint: endpoint
                    .unwrap_or(openai_realtime::DEFAULT_OPENAI_REALTIME_WS_URL)
                    .to_owned(),
                credentials_present: key.is_some(),
                credential_source: "OPENAI_API_KEY / OPENAI_API_KEY_FILE".to_owned(),
            }
        }
        DriverKind::Modular => match modular_provider {
            ModularProvider::OpenAiCompat => {
                let key = resolve_secret("OPENAI_API_KEY", Some("OPENAI_API_KEY_FILE"))
                    .or_else(|| resolve_secret("PARASAIL_API_KEY", None));
                let ep = endpoint
                    .unwrap_or(modular::DEFAULT_OPENAI_COMPAT_URL)
                    .to_owned();
                let is_local = ep.contains("127.0.0.1") || ep.contains("localhost");
                DriverProbe {
                    driver,
                    model: model
                        .unwrap_or(modular::DEFAULT_OPENAI_COMPAT_MODEL)
                        .to_owned(),
                    endpoint: ep,
                    credentials_present: key.is_some() || is_local,
                    credential_source: if is_local {
                        "local endpoint (no key required)".to_owned()
                    } else {
                        "OPENAI_API_KEY / PARASAIL_API_KEY".to_owned()
                    },
                }
            }
            ModularProvider::Anthropic => {
                let key = resolve_secret("ANTHROPIC_API_KEY", Some("ANTHROPIC_API_KEY_FILE"));
                DriverProbe {
                    driver,
                    model: model.unwrap_or(modular::DEFAULT_ANTHROPIC_MODEL).to_owned(),
                    endpoint: endpoint
                        .unwrap_or(modular::DEFAULT_ANTHROPIC_URL)
                        .to_owned(),
                    credentials_present: key.is_some(),
                    credential_source: "ANTHROPIC_API_KEY / ANTHROPIC_API_KEY_FILE".to_owned(),
                }
            }
        },
    }
}
