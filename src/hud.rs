//! Local HUD JSONL Unix socket server (`$XDG_RUNTIME_DIR/parasail/hud.sock`,
//! mode `0600`) and `parasail ctl` client.

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{broadcast, mpsc};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum AnnotationKind {
    Circle,
    Box,
    Arrow,
    Label,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AnnotationItem {
    pub id: String,
    pub kind: AnnotationKind,
    pub x: f64,
    pub y: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub w: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub h: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub x2: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub y2: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
}

/// Server -> HUD newline JSON events.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum HudEvent {
    Status {
        mode: String,
        state: String,
        speaking: bool,
        listening: bool,
        transcript: String,
        driver: String,
    },
    Annotations {
        items: Vec<AnnotationItem>,
    },
    ConfirmRequest {
        id: String,
        action: String,
        reason: String,
    },
    ConfirmClear,
    SteerPrompt {
        open: bool,
    },
}

/// HUD / `parasail ctl` -> Server newline JSON commands.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum HudCommand {
    Pause,
    Resume,
    Stop,
    ToggleMode,
    TextSteer { text: String },
    OpenSteer,
    Confirm { id: String },
    Cancel { id: String },
    ClearAnnotations,
}

#[derive(Default)]
struct HudSnapshot {
    last_status: Option<String>,
    last_annotations: Option<String>,
    pending_confirm: Option<String>,
}

pub struct HudServer {
    socket_path: PathBuf,
    tx_events: broadcast::Sender<String>,
    snapshot: Arc<Mutex<HudSnapshot>>,
    accept_task: tokio::task::JoinHandle<()>,
}

impl HudServer {
    pub fn bind(socket_path: PathBuf) -> Result<(Self, mpsc::Receiver<HudCommand>)> {
        if let Some(parent) = socket_path.parent() {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("failed to create HUD socket directory {}", parent.display())
            })?;
            let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
        }
        if socket_path.exists() {
            let _ = std::fs::remove_file(&socket_path);
        }

        let listener = UnixListener::bind(&socket_path)
            .with_context(|| format!("failed to bind HUD socket {}", socket_path.display()))?;
        std::fs::set_permissions(&socket_path, std::fs::Permissions::from_mode(0o600))
            .with_context(|| format!("failed to chmod 0600 {}", socket_path.display()))?;

        let (tx_events, _) = broadcast::channel::<String>(128);
        let (tx_cmds, rx_cmds) = mpsc::channel::<HudCommand>(64);
        let snapshot = Arc::new(Mutex::new(HudSnapshot::default()));
        let tx_events_bg = tx_events.clone();
        let snapshot_bg = snapshot.clone();

        let accept_task = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let mut rx_ev = tx_events_bg.subscribe();
                let tx_cmd = tx_cmds.clone();
                // Snapshot current state immediately so late-connecting HUD
                // clients (e.g. Quickshell polling every 1.5s) light up at once.
                let initial_lines: Vec<String> = {
                    let guard = snapshot_bg.lock().unwrap_or_else(|e| e.into_inner());
                    [
                        guard.last_status.clone(),
                        guard.last_annotations.clone(),
                        guard.pending_confirm.clone(),
                    ]
                    .into_iter()
                    .flatten()
                    .collect()
                };
                tokio::spawn(async move {
                    let (reader, mut writer) = stream.into_split();
                    let write_task = tokio::spawn(async move {
                        for line in initial_lines {
                            if writer.write_all(line.as_bytes()).await.is_err()
                                || writer.write_all(b"\n").await.is_err()
                                || writer.flush().await.is_err()
                            {
                                return;
                            }
                        }
                        while let Ok(line) = rx_ev.recv().await {
                            if writer.write_all(line.as_bytes()).await.is_err() {
                                break;
                            }
                            if writer.write_all(b"\n").await.is_err() {
                                break;
                            }
                            if writer.flush().await.is_err() {
                                break;
                            }
                        }
                    });

                    let mut lines = BufReader::new(reader).lines();
                    while let Ok(Some(line)) = lines.next_line().await {
                        let trimmed = line.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        match serde_json::from_str::<HudCommand>(trimmed) {
                            Ok(cmd) => {
                                if tx_cmd.send(cmd).await.is_err() {
                                    break;
                                }
                            }
                            Err(e) => {
                                tracing::warn!("ignoring invalid HUD command JSON: {e}");
                            }
                        }
                    }
                    write_task.abort();
                });
            }
        });

        Ok((
            Self {
                socket_path,
                tx_events,
                snapshot,
                accept_task,
            },
            rx_cmds,
        ))
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    pub fn emit(&self, event: &HudEvent) {
        if let Ok(line) = serde_json::to_string(event) {
            if let Ok(mut guard) = self.snapshot.lock() {
                match event {
                    HudEvent::Status { .. } => guard.last_status = Some(line.clone()),
                    HudEvent::Annotations { items } => {
                        guard.last_annotations = if items.is_empty() {
                            None
                        } else {
                            Some(line.clone())
                        };
                    }
                    HudEvent::ConfirmRequest { .. } => guard.pending_confirm = Some(line.clone()),
                    HudEvent::ConfirmClear => guard.pending_confirm = None,
                    HudEvent::SteerPrompt { .. } => {}
                }
            }
            let _ = self.tx_events.send(line);
        }
    }
}

impl Drop for HudServer {
    fn drop(&mut self) {
        self.accept_task.abort();
        let _ = std::fs::remove_file(&self.socket_path);
    }
}

/// Sends a single newline-delimited JSON command to a running `parasail` HUD
/// Unix socket (used by `parasail ctl`).
pub async fn send_ctl_command(socket_path: &Path, cmd: &HudCommand) -> Result<()> {
    let mut stream = UnixStream::connect(socket_path).await.with_context(|| {
        format!(
            "failed to connect to parasail HUD socket {} (is parasail run active?)",
            socket_path.display()
        )
    })?;
    let mut line = serde_json::to_string(cmd)?;
    line.push('\n');
    stream
        .write_all(line.as_bytes())
        .await
        .context("failed to write command to HUD socket")?;
    stream.flush().await.context("failed to flush HUD socket")?;
    stream
        .shutdown()
        .await
        .context("failed to half-close HUD socket")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::MetadataExt;
    use tempfile::TempDir;

    #[tokio::test]
    async fn hud_socket_jsonl_round_trip_and_permissions() {
        let dir = TempDir::new().unwrap();
        let sock = dir.path().join("hud.sock");
        let (server, mut rx_cmds) = HudServer::bind(sock.clone()).unwrap();

        let mode = std::fs::metadata(&sock).unwrap().mode() & 0o777;
        assert_eq!(mode, 0o600);

        // Connect a mock HUD listener before emitting an event.
        let client = UnixStream::connect(&sock).await.unwrap();
        let mut reader = BufReader::new(client).lines();

        // Give accept task a tick to subscribe.
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;

        let status = HudEvent::Status {
            mode: "guide".into(),
            state: "running".into(),
            speaking: false,
            listening: true,
            transcript: "hello".into(),
            driver: "gemini-live".into(),
        };
        server.emit(&status);

        let line = tokio::time::timeout(std::time::Duration::from_secs(2), reader.next_line())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let decoded: HudEvent = serde_json::from_str(&line).unwrap();
        assert_eq!(decoded, status);

        // A late-connecting HUD client must receive the latest cached status immediately.
        let late_client = UnixStream::connect(&sock).await.unwrap();
        let mut late_reader = BufReader::new(late_client).lines();
        let replayed =
            tokio::time::timeout(std::time::Duration::from_secs(2), late_reader.next_line())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
        let decoded_late: HudEvent = serde_json::from_str(&replayed).unwrap();
        assert_eq!(decoded_late, status);

        // Send a ctl command and verify server receives it.
        send_ctl_command(&sock, &HudCommand::Confirm { id: "cfm-1".into() })
            .await
            .unwrap();
        let got = tokio::time::timeout(std::time::Duration::from_secs(2), rx_cmds.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(got, HudCommand::Confirm { id: "cfm-1".into() });
    }
}
