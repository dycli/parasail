//! Configuration loading for `parasail`: `~/.config/parasail/config.toml`
//! overlaid with `PARASAIL_*` environment variables and CLI flags.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::brain::{DriverKind, ModularProvider};
use crate::safety::SafetyMode;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub mode: SafetyMode,
    pub driver: DriverKind,
    pub model: Option<String>,
    pub endpoint: Option<String>,
    pub modular_provider: ModularProvider,
    pub hud_socket: Option<PathBuf>,
    pub output: Option<String>,
    pub wayland_display: Option<String>,
    pub sway_sock: Option<PathBuf>,
    pub max_capture_width: u32,
    pub jpeg_quality: u8,
    pub diff_threshold: f32,
    pub frame_interval_ms: u64,
    pub confirm_destructive: bool,
    pub proactivity: bool,
    pub proactive_video: bool,
    pub speech_url: Option<String>,
    pub bridge_url: Option<String>,
    pub voice_name: String,
    pub aec_source: String,
    pub aec_sink: String,
    pub system_prompt: Option<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            mode: SafetyMode::Guide,
            driver: DriverKind::GeminiLive,
            model: None,
            endpoint: None,
            modular_provider: ModularProvider::OpenAiCompat,
            hud_socket: None,
            output: None,
            wayland_display: None,
            sway_sock: None,
            max_capture_width: 1280,
            jpeg_quality: 80,
            diff_threshold: 0.015,
            frame_interval_ms: 1000,
            confirm_destructive: true,
            proactivity: false,
            proactive_video: false,
            speech_url: None,
            bridge_url: None,
            voice_name: "Charon".to_owned(),
            aec_source: "parasail-aec-source".to_owned(),
            aec_sink: "parasail-aec-sink".to_owned(),
            system_prompt: None,
        }
    }
}

impl Config {
    pub fn default_config_path() -> Option<PathBuf> {
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME")
            && !xdg.trim().is_empty()
        {
            return Some(PathBuf::from(xdg).join("parasail").join("config.toml"));
        }
        std::env::var("HOME")
            .ok()
            .filter(|h| !h.trim().is_empty())
            .map(|h| {
                PathBuf::from(h)
                    .join(".config")
                    .join("parasail")
                    .join("config.toml")
            })
    }

    pub fn default_hud_socket() -> PathBuf {
        if let Ok(path) = std::env::var("PARASAIL_HUD_SOCKET")
            && !path.trim().is_empty()
        {
            return PathBuf::from(path);
        }
        if let Ok(runtime) = std::env::var("XDG_RUNTIME_DIR")
            && !runtime.trim().is_empty()
        {
            return PathBuf::from(runtime).join("parasail").join("hud.sock");
        }
        PathBuf::from("/tmp/parasail/hud.sock")
    }

    pub fn resolved_hud_socket(&self) -> PathBuf {
        self.hud_socket
            .clone()
            .unwrap_or_else(Self::default_hud_socket)
    }

    pub fn load(path: Option<&Path>) -> Result<Self> {
        let target = path
            .map(Path::to_path_buf)
            .or_else(Self::default_config_path);
        let mut cfg = if let Some(p) = target
            && p.exists()
        {
            let raw = std::fs::read_to_string(&p)
                .with_context(|| format!("failed to read config {}", p.display()))?;
            toml::from_str::<Config>(&raw)
                .with_context(|| format!("failed to parse config {}", p.display()))?
        } else {
            Config::default()
        };
        cfg.apply_env();
        Ok(cfg)
    }

    pub fn apply_env(&mut self) {
        if let Ok(v) = std::env::var("PARASAIL_MODE")
            && let Ok(parsed) = v.parse::<SafetyMode>()
        {
            self.mode = parsed;
        }
        if let Ok(v) = std::env::var("PARASAIL_DRIVER")
            && let Ok(parsed) = v.parse::<DriverKind>()
        {
            self.driver = parsed;
        }
        if let Ok(v) = std::env::var("PARASAIL_MODEL")
            && !v.trim().is_empty()
        {
            self.model = Some(v);
        }
        if let Ok(v) = std::env::var("PARASAIL_ENDPOINT")
            && !v.trim().is_empty()
        {
            self.endpoint = Some(v);
        }
        if let Ok(v) = std::env::var("PARASAIL_MODULAR_PROVIDER")
            && let Ok(parsed) = v.parse::<ModularProvider>()
        {
            self.modular_provider = parsed;
        }
        if let Ok(v) = std::env::var("PARASAIL_HUD_SOCKET")
            && !v.trim().is_empty()
        {
            self.hud_socket = Some(PathBuf::from(v));
        }
        if let Ok(v) = std::env::var("PARASAIL_OUTPUT")
            && !v.trim().is_empty()
        {
            self.output = Some(v);
        }
        if let Ok(v) = std::env::var("PARASAIL_SPEECH_URL")
            && !v.trim().is_empty()
        {
            self.speech_url = Some(v);
        }
        if let Ok(v) = std::env::var("PARASAIL_BRIDGE_URL")
            && !v.trim().is_empty()
        {
            self.bridge_url = Some(v);
        }
        if let Ok(v) = std::env::var("PARASAIL_VOICE")
            && !v.trim().is_empty()
        {
            self.voice_name = v;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_toml_config_with_defaults() {
        let raw = r#"
mode = "drive"
driver = "openai-realtime"
max_capture_width = 1600
jpeg_quality = 85
"#;
        let cfg: Config = toml::from_str(raw).unwrap();
        assert_eq!(cfg.mode, SafetyMode::Drive);
        assert_eq!(cfg.driver, DriverKind::OpenAiRealtime);
        assert_eq!(cfg.max_capture_width, 1600);
        assert_eq!(cfg.jpeg_quality, 85);
        assert_eq!(cfg.aec_source, "parasail-aec-source");
        assert_eq!(cfg.aec_sink, "parasail-aec-sink");
    }
}
