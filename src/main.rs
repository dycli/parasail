use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};

use parasail::brain::{DriverKind, ModularProvider};
use parasail::config::Config;
use parasail::doctor::{format_doctor_human, run_doctor};
use parasail::hud::{HudCommand, send_ctl_command};
use parasail::mcp::McpServer;
use parasail::runtime::capture::CaptureBackend;
use parasail::safety::SafetyMode;
use parasail::session::run_live_session;

#[derive(Debug, Parser)]
#[command(
    name = "parasail",
    version,
    about = "Native, vendor-agnostic real-time voice + text + screen computer-use runtime for Wayland"
)]
struct Cli {
    /// Optional path to config file (defaults to ~/.config/parasail/config.toml).
    #[arg(long, global = true, env = "PARASAIL_CONFIG")]
    config: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Check Wayland capture, virtual input, compositor IPC, AT-SPI2, evdev, PipeWire, and brain driver.
    Doctor {
        /// Output machine-readable JSON report.
        #[arg(long)]
        json: bool,
        #[arg(long)]
        driver: Option<DriverKind>,
        #[arg(long)]
        output: Option<String>,
    },
    /// Run a live voice, text, or autonomous computer-use session.
    Run {
        #[arg(long, value_parser = clap::value_parser!(SafetyMode))]
        mode: Option<SafetyMode>,
        #[arg(long, value_parser = clap::value_parser!(DriverKind))]
        driver: Option<DriverKind>,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        endpoint: Option<String>,
        #[arg(long, value_parser = clap::value_parser!(ModularProvider))]
        modular_provider: Option<ModularProvider>,
        /// Enable full-duplex PipeWire voice I/O.
        #[arg(long)]
        voice: bool,
        /// Run in text+vision mode (skips PipeWire audio completely).
        #[arg(long)]
        text: bool,
        #[arg(long)]
        hud_socket: Option<PathBuf>,
        #[arg(long)]
        output: Option<String>,
    },
    /// Send a control command to a running parasail session over the local HUD Unix socket.
    Ctl {
        #[arg(long)]
        hud_socket: Option<PathBuf>,
        #[command(subcommand)]
        action: CtlAction,
    },
    /// Run the newline-delimited JSON-RPC 2.0 stdio MCP server.
    Mcp {
        #[arg(long, value_parser = clap::value_parser!(SafetyMode))]
        mode: Option<SafetyMode>,
        #[arg(long, value_parser = clap::value_parser!(DriverKind))]
        driver: Option<DriverKind>,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        endpoint: Option<String>,
        #[arg(long)]
        hud_socket: Option<PathBuf>,
        #[arg(long)]
        output: Option<String>,
    },
    /// Capture a native Wayland frame (or run a N-frame capture latency benchmark).
    Capture {
        #[arg(long)]
        output: Option<String>,
        /// Save captured frame to file path.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Output format: jpeg or png.
        #[arg(long, default_value = "jpeg")]
        format: String,
        #[arg(long)]
        max_width: Option<u32>,
        /// Force zwlr_screencopy_manager_v1 instead of ext-image-copy-capture-v1.
        #[arg(long)]
        force_wlr: bool,
        /// Run N consecutive captures and print latency summary (median, p95, min, max).
        #[arg(long)]
        bench: Option<usize>,
    },
}

#[derive(Debug, Subcommand)]
enum CtlAction {
    Pause,
    Resume,
    Stop,
    ToggleMode,
    TextSteer {
        #[arg(trailing_var_arg = true)]
        text: Vec<String>,
    },
    OpenSteer,
    Confirm {
        id: String,
    },
    Cancel {
        id: String,
    },
    ClearAnnotations,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();
    let mut cfg = Config::load(cli.config.as_deref())?;

    match cli.command {
        Commands::Doctor {
            json,
            driver,
            output,
        } => {
            if let Some(d) = driver {
                cfg.driver = d;
            }
            if let Some(o) = output {
                cfg.output = Some(o);
            }
            let report = run_doctor(&cfg).await;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print!("{}", format_doctor_human(&report));
            }
        }
        Commands::Run {
            mode,
            driver,
            model,
            endpoint,
            modular_provider,
            voice,
            text,
            hud_socket,
            output,
        } => {
            if let Some(m) = mode {
                cfg.mode = m;
            }
            if let Some(d) = driver {
                cfg.driver = d;
            }
            if let Some(m) = model {
                cfg.model = Some(m);
            }
            if let Some(e) = endpoint {
                cfg.endpoint = Some(e);
            }
            if let Some(mp) = modular_provider {
                cfg.modular_provider = mp;
            }
            if let Some(sock) = hud_socket {
                cfg.hud_socket = Some(sock);
            }
            if let Some(o) = output {
                cfg.output = Some(o);
            }
            let text_only = text || (!voice && cfg.mode == SafetyMode::Autonomous);
            run_live_session(cfg, voice && !text_only, text_only).await?;
        }
        Commands::Ctl { hud_socket, action } => {
            let sock = hud_socket.unwrap_or_else(|| cfg.resolved_hud_socket());
            let cmd = match action {
                CtlAction::Pause => HudCommand::Pause,
                CtlAction::Resume => HudCommand::Resume,
                CtlAction::Stop => HudCommand::Stop,
                CtlAction::ToggleMode => HudCommand::ToggleMode,
                CtlAction::TextSteer { text } => {
                    let joined = text.join(" ");
                    if joined.trim().is_empty() {
                        HudCommand::OpenSteer
                    } else {
                        HudCommand::TextSteer { text: joined }
                    }
                }
                CtlAction::OpenSteer => HudCommand::OpenSteer,
                CtlAction::Confirm { id } => HudCommand::Confirm { id },
                CtlAction::Cancel { id } => HudCommand::Cancel { id },
                CtlAction::ClearAnnotations => HudCommand::ClearAnnotations,
            };
            send_ctl_command(&sock, &cmd).await?;
        }
        Commands::Mcp {
            mode,
            driver,
            model,
            endpoint,
            hud_socket,
            output,
        } => {
            if let Some(m) = mode {
                cfg.mode = m;
            }
            if let Some(d) = driver {
                cfg.driver = d;
            }
            if let Some(m) = model {
                cfg.model = Some(m);
            }
            if let Some(e) = endpoint {
                cfg.endpoint = Some(e);
            }
            if let Some(sock) = hud_socket {
                cfg.hud_socket = Some(sock);
            }
            if let Some(o) = output {
                cfg.output = Some(o);
            }
            let mut server = McpServer::new(cfg);
            server.serve_stdio().await?;
        }
        Commands::Capture {
            output,
            out,
            format,
            max_width,
            force_wlr,
            bench,
        } => {
            let mut backend = CaptureBackend::connect(
                cfg.wayland_display.as_deref(),
                output.clone().or(cfg.output.clone()),
            )?;
            if let Some(n) = bench {
                let count = n.max(1);
                let mut capture_ms = Vec::with_capacity(count);
                let mut encode_ms = Vec::with_capacity(count);
                let mut total_ms = Vec::with_capacity(count);
                let mut last_proto = String::new();
                let mut last_dims = (0u32, 0u32);
                let mut last_bytes = 0usize;

                for _ in 0..count {
                    let t0 = Instant::now();
                    let frame = if force_wlr {
                        backend.capture_wlr(output.as_deref())?
                    } else {
                        backend.capture_frame(output.as_deref())?
                    };
                    let t1 = Instant::now();
                    let encoded = if format.eq_ignore_ascii_case("png") {
                        frame.encode_png()?
                    } else {
                        frame
                            .encode_jpeg(
                                max_width.or(Some(cfg.max_capture_width)),
                                cfg.jpeg_quality,
                            )?
                            .0
                    };
                    let t2 = Instant::now();

                    last_proto = frame.protocol.to_string();
                    last_dims = (frame.width, frame.height);
                    last_bytes = encoded.len();
                    capture_ms.push(t1.duration_since(t0).as_secs_f64() * 1000.0);
                    encode_ms.push(t2.duration_since(t1).as_secs_f64() * 1000.0);
                    total_ms.push(t2.duration_since(t0).as_secs_f64() * 1000.0);
                }
                capture_ms.sort_by(f64::total_cmp);
                encode_ms.sort_by(f64::total_cmp);
                total_ms.sort_by(f64::total_cmp);

                let summary = serde_json::json!({
                    "count": count,
                    "protocol": last_proto,
                    "native_width": last_dims.0,
                    "native_height": last_dims.1,
                    "format": format,
                    "encoded_bytes": last_bytes,
                    "capture_median_ms": percentile(&capture_ms, 50.0),
                    "capture_p95_ms": percentile(&capture_ms, 95.0),
                    "encode_median_ms": percentile(&encode_ms, 50.0),
                    "total_median_ms": percentile(&total_ms, 50.0),
                    "total_p95_ms": percentile(&total_ms, 95.0),
                    "total_min_ms": total_ms.first().copied().unwrap_or(0.0),
                    "total_max_ms": total_ms.last().copied().unwrap_or(0.0),
                });
                println!("{}", serde_json::to_string_pretty(&summary)?);
                return Ok(());
            }

            let frame = if force_wlr {
                backend.capture_wlr(output.as_deref())?
            } else {
                backend.capture_frame(output.as_deref())?
            };
            let bytes = match format.to_ascii_lowercase().as_str() {
                "png" => frame.encode_png()?,
                "jpeg" | "jpg" => {
                    frame
                        .encode_jpeg(max_width.or(Some(cfg.max_capture_width)), cfg.jpeg_quality)?
                        .0
                }
                other => bail!("unsupported format '{other}' (expected jpeg or png)"),
            };
            if let Some(path) = out {
                std::fs::write(&path, &bytes)
                    .with_context(|| format!("failed to write {}", path.display()))?;
                println!(
                    "captured {}x{} via {} ({} bytes) -> {}",
                    frame.width,
                    frame.height,
                    frame.protocol,
                    bytes.len(),
                    path.display()
                );
            } else {
                println!(
                    "captured {}x{} via {} ({} bytes)",
                    frame.width,
                    frame.height,
                    frame.protocol,
                    bytes.len()
                );
            }
        }
    }

    Ok(())
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * (sorted.len() - 1) as f64).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}
