//! PipeWire duplex audio via `pw-cat` with automatic `parasail-aec-source` /
//! `parasail-aec-sink` node detection and instant playback flush on barge-in.
//! Completely skipped in `--text` and `autonomous` modes (zero subprocesses).

use std::process::{Command, Stdio};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, Command as TokioCommand};
use tokio::sync::mpsc;

pub const CAPTURE_SAMPLE_RATE: u32 = 16_000;
pub const PLAYBACK_SAMPLE_RATE: u32 = 24_000;
/// 40 ms of 16 kHz mono s16le PCM = 640 samples = 1280 bytes.
pub const CAPTURE_CHUNK_BYTES: usize = 1280;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipeWireProbe {
    pub pw_cat_available: bool,
    pub aec_source_detected: bool,
    pub aec_sink_detected: bool,
    pub aec_source_name: String,
    pub aec_sink_name: String,
}

#[derive(Debug)]
pub enum PlaybackCmd {
    Pcm(Vec<u8>),
    /// Immediately flush and drop all buffered playback audio (barge-in).
    Interrupt,
    Shutdown,
}

pub struct AudioDuplex {
    pub rx_mic: mpsc::Receiver<Vec<u8>>,
    pub tx_spk: mpsc::Sender<PlaybackCmd>,
    /// True when both PipeWire WebRTC AEC3 virtual nodes are active.
    pub aec_active: bool,
    capture_task: tokio::task::JoinHandle<()>,
    playback_task: tokio::task::JoinHandle<()>,
}

impl AudioDuplex {
    /// Starts PipeWire full-duplex capture (16 kHz s16le mono) and playback
    /// (24 kHz s16le mono), auto-targeting `aec_source` / `aec_sink` when
    /// present in PipeWire or falling back to system defaults.
    pub fn start(aec_source: &str, aec_sink: &str) -> Result<Self> {
        let probe = probe_pipewire(aec_source, aec_sink);
        let aec_active = probe.aec_source_detected && probe.aec_sink_detected;
        let source_target = aec_active.then(|| aec_source.to_owned());
        let sink_target = aec_active.then(|| aec_sink.to_owned());
        tracing::info!(
            aec_active,
            aec_source_detected = probe.aec_source_detected,
            aec_sink_detected = probe.aec_sink_detected,
            "starting PipeWire audio duplex"
        );

        let (tx_mic, rx_mic) = mpsc::channel::<Vec<u8>>(64);
        let (tx_spk, rx_spk) = mpsc::channel::<PlaybackCmd>(64);

        let mut rec_child = spawn_pw_record(source_target.as_deref())?;
        let mut stdout = rec_child
            .stdout
            .take()
            .context("pw-cat record stdout missing")?;

        let capture_task = tokio::spawn(async move {
            let mut buf = vec![0u8; CAPTURE_CHUNK_BYTES];
            loop {
                match stdout.read(&mut buf).await {
                    Ok(0) => break,
                    Ok(n) => {
                        if tx_mic.send(buf[..n].to_vec()).await.is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        tracing::debug!("pw-cat record read ended: {e}");
                        break;
                    }
                }
            }
            let _ = rec_child.kill().await;
            let _ = rec_child.wait().await;
        });

        let playback_task = tokio::spawn(async move {
            playback_loop(rx_spk, sink_target).await;
        });

        Ok(Self {
            rx_mic,
            tx_spk,
            aec_active,
            capture_task,
            playback_task,
        })
    }

    pub async fn interrupt(&self) {
        let _ = self.tx_spk.send(PlaybackCmd::Interrupt).await;
    }

    pub async fn shutdown(self) {
        let _ = self.tx_spk.send(PlaybackCmd::Shutdown).await;
        self.capture_task.abort();
        let _ = self.playback_task.await;
    }
}

async fn playback_loop(mut rx: mpsc::Receiver<PlaybackCmd>, sink_target: Option<String>) {
    let mut child: Option<Child> = None;

    while let Some(cmd) = rx.recv().await {
        match cmd {
            PlaybackCmd::Pcm(bytes) => {
                if bytes.is_empty() {
                    continue;
                }
                if child.is_none() {
                    match spawn_pw_playback(sink_target.as_deref()) {
                        Ok(c) => child = Some(c),
                        Err(e) => {
                            tracing::warn!("failed to spawn pw-cat playback: {e}");
                            continue;
                        }
                    }
                }
                if let Some(ref mut c) = child
                    && let Some(ref mut stdin) = c.stdin
                    && let Err(e) = stdin.write_all(&bytes).await
                {
                    tracing::debug!("pw-cat playback write failed ({e}), resetting");
                    let _ = c.kill().await;
                    let _ = c.wait().await;
                    child = None;
                }
            }
            PlaybackCmd::Interrupt => {
                // Kill playback immediately so PipeWire drops any queued tail.
                if let Some(mut c) = child.take() {
                    let _ = c.kill().await;
                    let _ = c.wait().await;
                }
                // Drain any pending PCM packets already queued in the channel.
                while let Ok(pending) = rx.try_recv() {
                    if matches!(pending, PlaybackCmd::Shutdown) {
                        return;
                    }
                }
            }
            PlaybackCmd::Shutdown => break,
        }
    }

    if let Some(mut c) = child.take() {
        let _ = c.kill().await;
        let _ = c.wait().await;
    }
}

fn spawn_pw_record(target: Option<&str>) -> Result<Child> {
    let mut cmd = TokioCommand::new("pw-cat");
    cmd.args([
        "--record",
        "--format",
        "s16",
        "--rate",
        &CAPTURE_SAMPLE_RATE.to_string(),
        "--channels",
        "1",
        "--raw",
    ]);
    if let Some(t) = target {
        cmd.args(["--target", t]);
    }
    cmd.arg("-")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    cmd.spawn().context("failed to spawn pw-cat --record")
}

fn spawn_pw_playback(target: Option<&str>) -> Result<Child> {
    let mut cmd = TokioCommand::new("pw-cat");
    cmd.args([
        "--playback",
        "--format",
        "s16",
        "--rate",
        &PLAYBACK_SAMPLE_RATE.to_string(),
        "--channels",
        "1",
        "--raw",
    ]);
    if let Some(t) = target {
        cmd.args(["--target", t]);
    }
    cmd.arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    cmd.spawn().context("failed to spawn pw-cat --playback")
}

pub fn probe_pipewire(aec_source: &str, aec_sink: &str) -> PipeWireProbe {
    let pw_cat_available = Command::new("pw-cat")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok();

    let node_listing = Command::new("pw-cli")
        .args(["list-objects", "Node"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .or_else(|| {
            Command::new("wpctl")
                .arg("status")
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        })
        .unwrap_or_default();

    let aec_source_detected = !aec_source.is_empty() && node_listing.contains(aec_source);
    let aec_sink_detected = !aec_sink.is_empty() && node_listing.contains(aec_sink);

    PipeWireProbe {
        pw_cat_available,
        aec_source_detected,
        aec_sink_detected,
        aec_source_name: aec_source.to_owned(),
        aec_sink_name: aec_sink.to_owned(),
    }
}
