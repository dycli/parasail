//! Session orchestrator (`parasail run` and bounded `run_task`), coordinating
//! desktop capture, input, compositor IPC, AT-SPI2, PipeWire audio, safety
//! kernel, HUD Unix socket, and swappable `LiveBrain`.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, BufReader};

use crate::brain::tools::default_tools;
use crate::brain::{BrainConfig, BrainEventIn, BrainEventOut, LiveBrain, connect_brain};
use crate::config::Config;
use crate::hud::{AnnotationItem, HudCommand, HudEvent, HudServer};
use crate::runtime::atspi::{AtspiClient, AtspiElement};
use crate::runtime::audio::{AudioDuplex, PlaybackCmd};
use crate::runtime::capture::{
    CaptureBackend, CapturedFrame, CropFormat, ZoomRegion, frame_diff_score, zoom_region,
};
use crate::runtime::input::InputBackend;
use crate::runtime::ipc::{CompositorIpc, detect_compositor};
use crate::runtime::resolve_point;
use crate::safety::{
    ActionKind, EvdevMonitor, PendingConfirm, PhysicalSignal, SafetyDecision, SafetyKernel,
    SafetyMode, SafetyState,
};

pub const DEFAULT_SYSTEM_PROMPT: &str = "\
You are Parasail, a concise, fast, accurate real-time Wayland desktop assistant. \
You see the user's screen and can inspect AT-SPI2 accessibility elements, zoom into small controls, \
annotate the HUD overlay, or (when permitted by mode) operate the pointer and keyboard. \
In Guide mode you are strictly read-only: explain and annotate, never attempt to click or type. \
For speed in Drive/Autonomous mode, prefer compound tools (`click_and_type`, `click_element`, `batch`) \
to complete multi-step UI sequences in a single turn instead of chaining separate click/type/hotkey calls. \
Always prefer exact AT-SPI2 or zoomed coordinates over guessing.";

const MAX_BATCH_STEPS: usize = 12;
const MAX_BATCH_WAIT_MS: u64 = 1_000;
const POST_ACTION_SETTLE_MS: u64 = 35;
const BURST_WINDOW: Duration = Duration::from_secs(3);

pub fn is_mutating_tool(name: &str) -> bool {
    matches!(
        name,
        "click"
            | "double_click"
            | "right_click"
            | "drag"
            | "scroll"
            | "type_text"
            | "hotkey"
            | "focus_window"
            | "click_and_type"
            | "click_element"
            | "batch"
    )
}

enum BatchStep {
    Action {
        name: String,
        args: Value,
        kind: ActionKind,
    },
    Wait(Duration),
}

pub fn adaptive_frame_interval(config_interval_ms: u64, in_burst: bool) -> Duration {
    let idle_ms = config_interval_ms.max(200);
    if in_burst {
        Duration::from_millis(idle_ms.clamp(120, 250))
    } else {
        Duration::from_millis(idle_ms)
    }
}

async fn encode_jpeg_async(
    frame: CapturedFrame,
    max_width: Option<u32>,
    quality: u8,
) -> Result<(Vec<u8>, u32, u32)> {
    tokio::task::spawn_blocking(move || frame.encode_jpeg(max_width, quality))
        .await
        .context("JPEG encoder task panicked")?
}

#[derive(Debug)]
pub enum ToolOutcome {
    Executed(Value),
    PendingConfirm {
        pending: PendingConfirm,
        tool_name: String,
        args: Value,
    },
    Denied(String),
}

/// Shared execution engine enforcing `SafetyKernel` over all desktop actions.
pub struct DesktopRuntime {
    pub config: Config,
    pub safety: SafetyKernel,
    pub capture: Option<CaptureBackend>,
    pub input: Option<InputBackend>,
    pub ipc: Option<Box<dyn CompositorIpc>>,
    pub atspi: Option<AtspiClient>,
    pub last_frame: Option<CapturedFrame>,
    pub annotations: Vec<AnnotationItem>,
}

impl DesktopRuntime {
    pub fn init(config: Config) -> Self {
        let safety = SafetyKernel::new(config.mode, config.confirm_destructive);
        let capture =
            CaptureBackend::connect(config.wayland_display.as_deref(), config.output.clone()).ok();
        // Connect virtual pointer/keyboard lazily in `ensure_input()` so read-only
        // Guide sessions never attach virtual input devices to the compositor.
        let input = None;
        let ipc = detect_compositor(config.wayland_display.clone(), config.sway_sock.clone()).ok();
        Self {
            config,
            safety,
            capture,
            input,
            ipc,
            atspi: None,
            last_frame: None,
            annotations: Vec::new(),
        }
    }

    /// Queries AT-SPI2 using a cached D-Bus session connection, reconnecting
    /// once automatically if the cached bus connection dropped.
    pub async fn find_atspi_elements(
        &mut self,
        query: Option<&str>,
        role: Option<&str>,
        max_results: usize,
    ) -> Result<Vec<AtspiElement>> {
        if let Some(ref client) = self.atspi
            && let Ok(items) = client.find_elements(query, role, max_results).await
        {
            return Ok(items);
        }
        let client = AtspiClient::connect().await?;
        let items = client.find_elements(query, role, max_results).await?;
        self.atspi = Some(client);
        Ok(items)
    }

    pub fn output_extent(&self) -> (u32, u32) {
        if let Some(ref ipc) = self.ipc
            && let Ok(out) = ipc.primary_output(self.config.output.as_deref())
            && out.width > 0
            && out.height > 0
        {
            return (out.width, out.height);
        }
        if let Some(ref frame) = self.last_frame {
            return (frame.width, frame.height);
        }
        (1920, 1080)
    }

    pub fn focused_window_context(&self) -> (Option<String>, Option<String>) {
        if let Some(ref ipc) = self.ipc
            && let Ok(wins) = ipc.list_windows()
            && let Some(focused) = wins.into_iter().find(|w| w.focused)
        {
            return (Some(focused.title), Some(focused.app_id));
        }
        (None, None)
    }

    pub fn capture_now(&mut self, output_override: Option<&str>) -> Result<CapturedFrame> {
        if self.capture.is_none() {
            self.capture = Some(CaptureBackend::connect(
                self.config.wayland_display.as_deref(),
                self.config.output.clone(),
            )?);
        }
        let frame = self
            .capture
            .as_mut()
            .expect("capture backend initialized")
            .capture_frame(output_override)?;
        self.last_frame = Some(frame.clone());
        Ok(frame)
    }

    pub fn release_all_inputs(&mut self) {
        if let Some(ref mut input) = self.input {
            let _ = input.release_all();
        }
    }

    /// Executes a tool call strictly through `SafetyKernel`.
    pub async fn execute_tool(
        &mut self,
        name: &str,
        args: &Value,
        hud: Option<&HudServer>,
    ) -> ToolOutcome {
        let (out_w, out_h) = self.output_extent();
        let (win_title, app_id) = self.focused_window_context();

        if matches!(name, "click_and_type" | "click_element" | "batch") {
            return self
                .execute_compound_tool(
                    name,
                    args,
                    out_w,
                    out_h,
                    win_title.as_deref(),
                    app_id.as_deref(),
                    hud,
                )
                .await;
        }

        let action_kind = match parse_action_kind(name, args, out_w, out_h) {
            Ok(a) => a,
            Err(e) => return ToolOutcome::Denied(e.to_string()),
        };

        match self
            .safety
            .evaluate(&action_kind, win_title.as_deref(), app_id.as_deref())
        {
            SafetyDecision::Deny(reason) => return ToolOutcome::Denied(reason),
            SafetyDecision::RequireConfirm(pending) => {
                if let Some(h) = hud {
                    h.emit(&HudEvent::ConfirmRequest {
                        id: pending.id.clone(),
                        action: pending.action.clone(),
                        reason: pending.reason.clone(),
                    });
                }
                return ToolOutcome::PendingConfirm {
                    pending,
                    tool_name: name.to_owned(),
                    args: args.clone(),
                };
            }
            SafetyDecision::Allow => {}
        }

        match self
            .dispatch_allowed(name, args, &action_kind, out_w, out_h, hud)
            .await
        {
            Ok(val) => ToolOutcome::Executed(val),
            Err(e) => ToolOutcome::Denied(e.to_string()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_compound_tool(
        &mut self,
        name: &str,
        args: &Value,
        out_w: u32,
        out_h: u32,
        win_title: Option<&str>,
        app_id: Option<&str>,
        hud: Option<&HudServer>,
    ) -> ToolOutcome {
        let mut matched_element: Option<Value> = None;

        let steps = match name {
            "click_and_type" => match expand_click_and_type(args, out_w, out_h) {
                Ok(s) => s,
                Err(e) => return ToolOutcome::Denied(e.to_string()),
            },
            "batch" => match expand_batch_steps(args, out_w, out_h) {
                Ok(s) => s,
                Err(e) => return ToolOutcome::Denied(e.to_string()),
            },
            "click_element" => {
                // Fast-fail read-only / paused / terminated states before D-Bus lookup.
                let probe = ActionKind::Click {
                    x: 0,
                    y: 0,
                    context: None,
                };
                if (self.safety.mode == SafetyMode::Guide
                    || !matches!(self.safety.state, SafetyState::Running))
                    && let SafetyDecision::Deny(reason) =
                        self.safety.evaluate(&probe, win_title, app_id)
                {
                    return ToolOutcome::Denied(reason);
                }
                let query = args.get("query").and_then(Value::as_str);
                let role = args.get("role").and_then(Value::as_str);
                if query.is_none() && role.is_none() {
                    return ToolOutcome::Denied(
                        "click_element requires 'query' and/or 'role'".to_owned(),
                    );
                }
                let elements = match self.find_atspi_elements(query, role, 12).await {
                    Ok(el) => el,
                    Err(e) => return ToolOutcome::Denied(format!("AT-SPI2 lookup failed: {e}")),
                };
                let Some(target) = elements.into_iter().find(|e| e.center.is_some()) else {
                    return ToolOutcome::Denied(format!(
                        "no visible AT-SPI2 element found for query={query:?} role={role:?}"
                    ));
                };
                let (cx, cy) = target.center.unwrap();
                let label = if !target.name.is_empty() {
                    target.name.clone()
                } else {
                    target.role.clone()
                };
                matched_element = Some(json!({
                    "app": target.app,
                    "role": target.role,
                    "name": target.name,
                    "center": [cx, cy]
                }));
                let mut synth = json!({
                    "x": cx,
                    "y": cy,
                    "normalized": false,
                    "context": label
                });
                if let Some(t) = args.get("text").and_then(Value::as_str) {
                    synth["text"] = json!(t);
                }
                if let Some(cf) = args.get("clear_first").and_then(Value::as_bool) {
                    synth["clear_first"] = json!(cf);
                }
                if let Some(pe) = args.get("press_enter").and_then(Value::as_bool) {
                    synth["press_enter"] = json!(pe);
                }
                match expand_click_and_optional_type(&synth, out_w, out_h) {
                    Ok(s) => s,
                    Err(e) => return ToolOutcome::Denied(e.to_string()),
                }
            }
            other => return ToolOutcome::Denied(format!("unsupported compound tool '{other}'")),
        };

        // Pre-validate EVERY step through SafetyKernel before executing any input.
        for step in &steps {
            if let BatchStep::Action { kind, .. } = step {
                match self.safety.evaluate(kind, win_title, app_id) {
                    SafetyDecision::Allow => {}
                    SafetyDecision::Deny(reason) => return ToolOutcome::Denied(reason),
                    SafetyDecision::RequireConfirm(pending) => {
                        if let Some(h) = hud {
                            h.emit(&HudEvent::ConfirmRequest {
                                id: pending.id.clone(),
                                action: pending.action.clone(),
                                reason: pending.reason.clone(),
                            });
                        }
                        return ToolOutcome::PendingConfirm {
                            pending,
                            tool_name: name.to_owned(),
                            args: args.clone(),
                        };
                    }
                }
            }
        }

        let mut results = Vec::with_capacity(steps.len());
        for step in steps {
            match step {
                BatchStep::Wait(dur) => {
                    tokio::time::sleep(dur).await;
                    results.push(json!({ "ok": true, "action": "wait_ms", "ms": dur.as_millis() }));
                }
                BatchStep::Action {
                    name: step_name,
                    args: step_args,
                    kind,
                } => match self
                    .dispatch_allowed(&step_name, &step_args, &kind, out_w, out_h, hud)
                    .await
                {
                    Ok(val) => results.push(val),
                    Err(e) => {
                        return ToolOutcome::Denied(format!(
                            "{name} failed on step '{step_name}': {e}"
                        ));
                    }
                },
            }
        }

        let mut payload = json!({
            "ok": true,
            "action": name,
            "steps_executed": results.len(),
            "results": results
        });
        if let Some(el) = matched_element {
            payload["element"] = el;
        }
        ToolOutcome::Executed(payload)
    }

    async fn dispatch_allowed(
        &mut self,
        name: &str,
        args: &Value,
        action: &ActionKind,
        out_w: u32,
        out_h: u32,
        hud: Option<&HudServer>,
    ) -> Result<Value> {
        match action {
            ActionKind::Click { x, y, .. } => {
                self.ensure_input()?;
                self.safety.record_commanded_cursor(*x, *y);
                self.input.as_mut().unwrap().click(*x, *y, out_w, out_h)?;
                Ok(json!({ "ok": true, "action": "click", "x": x, "y": y }))
            }
            ActionKind::DoubleClick { x, y, .. } => {
                self.ensure_input()?;
                self.safety.record_commanded_cursor(*x, *y);
                self.input
                    .as_mut()
                    .unwrap()
                    .double_click(*x, *y, out_w, out_h)?;
                Ok(json!({ "ok": true, "action": "double_click", "x": x, "y": y }))
            }
            ActionKind::RightClick { x, y, .. } => {
                self.ensure_input()?;
                self.safety.record_commanded_cursor(*x, *y);
                self.input
                    .as_mut()
                    .unwrap()
                    .right_click(*x, *y, out_w, out_h)?;
                Ok(json!({ "ok": true, "action": "right_click", "x": x, "y": y }))
            }
            ActionKind::Drag { x1, y1, x2, y2 } => {
                self.ensure_input()?;
                self.safety.record_commanded_cursor(*x2, *y2);
                self.input
                    .as_mut()
                    .unwrap()
                    .drag(*x1, *y1, *x2, *y2, out_w, out_h)?;
                Ok(json!({ "ok": true, "action": "drag", "from": [x1, y1], "to": [x2, y2] }))
            }
            ActionKind::Scroll { dx, dy } => {
                self.ensure_input()?;
                let normalized = args.get("normalized").and_then(Value::as_bool);
                let pos = match (
                    args.get("x").and_then(Value::as_f64),
                    args.get("y").and_then(Value::as_f64),
                ) {
                    (Some(rx), Some(ry)) => {
                        let (px, py) = resolve_point(rx, ry, normalized, out_w, out_h);
                        self.safety.record_commanded_cursor(px, py);
                        (Some(px), Some(py))
                    }
                    _ => (None, None),
                };
                self.input
                    .as_mut()
                    .unwrap()
                    .scroll(pos.0, pos.1, out_w, out_h, *dx, *dy)?;
                Ok(json!({ "ok": true, "action": "scroll", "delta_x": dx, "delta_y": dy }))
            }
            ActionKind::TypeText { text } => {
                self.ensure_input()?;
                self.input.as_mut().unwrap().type_text(text)?;
                Ok(json!({ "ok": true, "action": "type_text", "chars": text.chars().count() }))
            }
            ActionKind::Hotkey { chord } => {
                self.ensure_input()?;
                self.input.as_mut().unwrap().hotkey(chord)?;
                Ok(json!({ "ok": true, "action": "hotkey", "chord": chord }))
            }
            ActionKind::FocusWindow { query } => {
                let ipc = self
                    .ipc
                    .as_ref()
                    .ok_or_else(|| anyhow!("compositor IPC is unavailable"))?;
                ipc.focus_window(query)?;
                Ok(json!({ "ok": true, "action": "focus_window", "query": query }))
            }
            ActionKind::ReadOnly { .. } => match name {
                "zoom_region" => {
                    let frame = match self.last_frame.clone() {
                        Some(f) => f,
                        None => self.capture_now(None)?,
                    };
                    let x = args.get("x").and_then(Value::as_f64).unwrap_or(0.0);
                    let y = args.get("y").and_then(Value::as_f64).unwrap_or(0.0);
                    let w = args.get("w").and_then(Value::as_f64).unwrap_or(0.25);
                    let h = args.get("h").and_then(Value::as_f64).unwrap_or(0.25);
                    let normalized = args
                        .get("normalized")
                        .and_then(Value::as_bool)
                        .unwrap_or(w <= 1.0 && h <= 1.0 && x <= 1.0 && y <= 1.0);
                    let cropped = zoom_region(
                        &frame,
                        ZoomRegion {
                            x,
                            y,
                            w,
                            h,
                            normalized,
                        },
                        CropFormat::Png,
                        self.config.jpeg_quality,
                    )?;
                    Ok(json!({
                        "ok": true,
                        "mime": cropped.mime,
                        "rect": cropped.rect,
                        "width": cropped.width,
                        "height": cropped.height,
                        "data_base64": B64.encode(&cropped.data)
                    }))
                }
                "atspi_find" => {
                    let query = args.get("query").and_then(Value::as_str);
                    let role = args.get("role").and_then(Value::as_str);
                    let max_results = args
                        .get("max_results")
                        .and_then(Value::as_u64)
                        .unwrap_or(20) as usize;
                    let items = self.find_atspi_elements(query, role, max_results).await?;
                    Ok(json!({ "ok": true, "count": items.len(), "elements": items }))
                }
                "annotate" => {
                    let raw_items = args
                        .get("items")
                        .ok_or_else(|| anyhow!("annotate requires 'items' array"))?;
                    let items: Vec<AnnotationItem> = serde_json::from_value(raw_items.clone())
                        .context("invalid annotation items")?;
                    self.annotations = items.clone();
                    if let Some(h) = hud {
                        h.emit(&HudEvent::Annotations {
                            items: items.clone(),
                        });
                    }
                    Ok(json!({ "ok": true, "count": items.len() }))
                }
                "clear_annotations" => {
                    self.annotations.clear();
                    if let Some(h) = hud {
                        h.emit(&HudEvent::Annotations { items: Vec::new() });
                    }
                    Ok(json!({ "ok": true, "cleared": true }))
                }
                "ask_bridge" => {
                    let prompt = args
                        .get("prompt")
                        .and_then(Value::as_str)
                        .ok_or_else(|| anyhow!("ask_bridge requires 'prompt'"))?;
                    if let Some(ref url) = self.config.bridge_url {
                        let client = reqwest::Client::new();
                        let resp = client
                            .post(url)
                            .json(&json!({ "prompt": prompt }))
                            .send()
                            .await
                            .with_context(|| format!("ask_bridge POST {url} failed"))?;
                        let text = resp.text().await.unwrap_or_default();
                        Ok(json!({ "ok": true, "response": text }))
                    } else {
                        Ok(json!({
                            "ok": false,
                            "error": "bridge_url is not configured (set PARASAIL_BRIDGE_URL or bridge_url in config.toml)"
                        }))
                    }
                }
                other => bail!("unknown tool '{other}'"),
            },
        }
    }

    fn ensure_input(&mut self) -> Result<()> {
        if self.input.is_none() {
            self.input = Some(InputBackend::connect(self.config.wayland_display.clone())?);
        }
        Ok(())
    }
}

pub fn parse_action_kind(name: &str, args: &Value, out_w: u32, out_h: u32) -> Result<ActionKind> {
    let normalized = args.get("normalized").and_then(Value::as_bool);
    match name {
        "click" | "double_click" | "right_click" => {
            let rx = args
                .get("x")
                .and_then(Value::as_f64)
                .ok_or_else(|| anyhow!("{name} requires numeric 'x'"))?;
            let ry = args
                .get("y")
                .and_then(Value::as_f64)
                .ok_or_else(|| anyhow!("{name} requires numeric 'y'"))?;
            let (x, y) = resolve_point(rx, ry, normalized, out_w, out_h);
            let context = args
                .get("context")
                .and_then(Value::as_str)
                .map(str::to_owned);
            Ok(match name {
                "click" => ActionKind::Click { x, y, context },
                "double_click" => ActionKind::DoubleClick { x, y, context },
                _ => ActionKind::RightClick { x, y, context },
            })
        }
        "drag" => {
            let rx1 = args
                .get("x1")
                .and_then(Value::as_f64)
                .ok_or_else(|| anyhow!("drag requires 'x1'"))?;
            let ry1 = args
                .get("y1")
                .and_then(Value::as_f64)
                .ok_or_else(|| anyhow!("drag requires 'y1'"))?;
            let rx2 = args
                .get("x2")
                .and_then(Value::as_f64)
                .ok_or_else(|| anyhow!("drag requires 'x2'"))?;
            let ry2 = args
                .get("y2")
                .and_then(Value::as_f64)
                .ok_or_else(|| anyhow!("drag requires 'y2'"))?;
            let (x1, y1) = resolve_point(rx1, ry1, normalized, out_w, out_h);
            let (x2, y2) = resolve_point(rx2, ry2, normalized, out_w, out_h);
            Ok(ActionKind::Drag { x1, y1, x2, y2 })
        }
        "scroll" => {
            let dx = args.get("delta_x").and_then(Value::as_i64).unwrap_or(0) as i32;
            let dy = args
                .get("delta_y")
                .and_then(Value::as_i64)
                .ok_or_else(|| anyhow!("scroll requires integer 'delta_y'"))?
                as i32;
            Ok(ActionKind::Scroll { dx, dy })
        }
        "type_text" => {
            let text = args
                .get("text")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("type_text requires 'text'"))?
                .to_owned();
            Ok(ActionKind::TypeText { text })
        }
        "hotkey" => {
            let chord = args
                .get("chord")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("hotkey requires 'chord'"))?
                .to_owned();
            Ok(ActionKind::Hotkey { chord })
        }
        "focus_window" => {
            let query = args
                .get("query")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("focus_window requires 'query'"))?
                .to_owned();
            Ok(ActionKind::FocusWindow { query })
        }
        "zoom_region" | "atspi_find" | "annotate" | "clear_annotations" | "ask_bridge" => {
            Ok(ActionKind::ReadOnly {
                name: name.to_owned(),
            })
        }
        other => bail!("unsupported tool '{other}'"),
    }
}

fn expand_click_and_type(args: &Value, out_w: u32, out_h: u32) -> Result<Vec<BatchStep>> {
    if args.get("text").and_then(Value::as_str).is_none() {
        bail!("click_and_type requires string 'text'");
    }
    expand_click_and_optional_type(args, out_w, out_h)
}

fn expand_click_and_optional_type(args: &Value, out_w: u32, out_h: u32) -> Result<Vec<BatchStep>> {
    let click_kind = parse_action_kind("click", args, out_w, out_h)?;
    let mut steps = vec![BatchStep::Action {
        name: "click".to_owned(),
        args: args.clone(),
        kind: click_kind,
    }];
    let clear_first = args
        .get("clear_first")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let text = args.get("text").and_then(Value::as_str);
    let press_enter = args
        .get("press_enter")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    if clear_first || text.is_some() || press_enter {
        // Brief focus settle so browsers/Electron register caret focus before keys arrive.
        steps.push(BatchStep::Wait(Duration::from_millis(18)));
    }
    if clear_first {
        let chord_args = json!({ "chord": "ctrl+a" });
        let kind = parse_action_kind("hotkey", &chord_args, out_w, out_h)?;
        steps.push(BatchStep::Action {
            name: "hotkey".to_owned(),
            args: chord_args,
            kind,
        });
    }
    if let Some(t) = text
        && !t.is_empty()
    {
        let type_args = json!({ "text": t });
        let kind = parse_action_kind("type_text", &type_args, out_w, out_h)?;
        steps.push(BatchStep::Action {
            name: "type_text".to_owned(),
            args: type_args,
            kind,
        });
    }
    if press_enter {
        let enter_args = json!({ "chord": "Return" });
        let kind = parse_action_kind("hotkey", &enter_args, out_w, out_h)?;
        steps.push(BatchStep::Action {
            name: "hotkey".to_owned(),
            args: enter_args,
            kind,
        });
    }
    Ok(steps)
}

fn expand_batch_steps(args: &Value, out_w: u32, out_h: u32) -> Result<Vec<BatchStep>> {
    let raw = args
        .get("steps")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("batch requires 'steps' array"))?;
    if raw.is_empty() {
        bail!("batch 'steps' must not be empty");
    }
    if raw.len() > MAX_BATCH_STEPS {
        bail!("batch supports at most {MAX_BATCH_STEPS} steps per call");
    }
    let mut out = Vec::with_capacity(raw.len());
    for (idx, step) in raw.iter().enumerate() {
        let action = step
            .get("action")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("batch step {idx} missing 'action' string"))?;
        if action == "wait_ms" {
            let ms = step
                .get("ms")
                .and_then(Value::as_u64)
                .ok_or_else(|| anyhow!("batch step {idx} wait_ms requires integer 'ms'"))?
                .min(MAX_BATCH_WAIT_MS);
            out.push(BatchStep::Wait(Duration::from_millis(ms)));
            continue;
        }
        const ALLOWED_BATCH_ACTIONS: &[&str] = &[
            "click",
            "double_click",
            "right_click",
            "drag",
            "scroll",
            "type_text",
            "hotkey",
            "focus_window",
        ];
        if !ALLOWED_BATCH_ACTIONS.contains(&action) {
            bail!("batch step {idx} unsupported action '{action}'");
        }
        let kind = parse_action_kind(action, step, out_w, out_h)
            .with_context(|| format!("batch step {idx} ({action})"))?;
        out.push(BatchStep::Action {
            name: action.to_owned(),
            args: step.clone(),
            kind,
        });
    }
    Ok(out)
}

pub fn build_brain_config(config: &Config, voice_enabled: bool) -> BrainConfig {
    BrainConfig {
        driver: config.driver,
        model: config.model.clone(),
        endpoint: config.endpoint.clone(),
        api_key: None,
        voice_enabled,
        voice_name: Some(config.voice_name.clone()),
        system_prompt: config
            .system_prompt
            .clone()
            .unwrap_or_else(|| DEFAULT_SYSTEM_PROMPT.to_owned()),
        proactivity: config.proactivity,
        proactive_video: config.proactive_video,
        modular_provider: config.modular_provider,
        speech_url: config.speech_url.clone(),
        tools: default_tools(),
    }
}

/// Runs an interactive or autonomous live session (`parasail run`).
pub async fn run_live_session(config: Config, voice: bool, text_mode: bool) -> Result<()> {
    let voice_active = voice && !text_mode && config.mode != SafetyMode::Autonomous;
    let hud_path = config.resolved_hud_socket();
    let (hud, mut rx_hud) = HudServer::bind(hud_path.clone())?;

    let mut runtime = DesktopRuntime::init(config.clone());
    let mut brain = connect_brain(build_brain_config(&config, voice_active)).await?;

    let mut audio = if voice_active {
        match AudioDuplex::start(&config.aec_source, &config.aec_sink) {
            Ok(a) => Some(a),
            Err(e) => {
                tracing::warn!("PipeWire audio unavailable ({e}); continuing in text-only mode");
                None
            }
        }
    } else {
        None
    };

    let mut evdev = if config.mode == SafetyMode::Drive {
        Some(EvdevMonitor::open_all())
    } else {
        None
    };

    let mut pending_calls: HashMap<String, (String, String, Value)> = HashMap::new();
    let mut speaking = false;
    let mut playback_ends_at = Instant::now();
    let mut last_transcript = String::new();
    let mut last_sent_frame: Option<CapturedFrame> = None;
    let aec_active = audio.as_ref().is_some_and(|a| a.aec_active);

    emit_status(
        &hud,
        &runtime.safety,
        brain.driver_name(),
        speaking,
        audio.is_some(),
        &last_transcript,
    );

    // Optional stdin steering channel in `--text` mode.
    let (tx_stdin, mut rx_stdin) = tokio::sync::mpsc::channel::<String>(16);
    if text_mode {
        tokio::spawn(async move {
            let mut lines = BufReader::new(tokio::io::stdin()).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let trimmed = line.trim();
                if !trimmed.is_empty() && tx_stdin.send(trimmed.to_owned()).await.is_err() {
                    break;
                }
            }
        });
    }

    // Push an initial screen frame immediately so the model sees the desktop at t=0.
    if runtime.safety.state == SafetyState::Running
        && let Ok(frame) = runtime.capture_now(None)
        && let Ok((jpeg, width, height)) = encode_jpeg_async(
            frame.clone(),
            Some(config.max_capture_width),
            config.jpeg_quality,
        )
        .await
    {
        last_sent_frame = Some(frame);
        let _ = brain
            .send(BrainEventIn::VideoFrame {
                jpeg,
                width,
                height,
            })
            .await;
    }

    let mut burst_until = Instant::now() + BURST_WINDOW;
    let mut next_frame_at =
        tokio::time::Instant::now() + adaptive_frame_interval(config.frame_interval_ms, true);
    let mut safety_tick = tokio::time::interval(Duration::from_millis(25));

    loop {
        if runtime.safety.state == SafetyState::Terminated {
            break;
        }

        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                runtime.safety.terminate();
                runtime.release_all_inputs();
                break;
            }
            _ = safety_tick.tick(), if runtime.safety.mode == SafetyMode::Drive => {
                let signal = if let Some(ref mon) = evdev && mon.is_active() {
                    mon.poll(&mut runtime.safety)
                } else if let Some(ref ipc) = runtime.ipc
                    && let Ok(Some(cur)) = ipc.cursor_pos()
                {
                    runtime.safety.check_cursor_deadband(cur, Instant::now())
                } else {
                    PhysicalSignal::None
                };

                match signal {
                    PhysicalSignal::Takeover => {
                        runtime.release_all_inputs();
                        if let Some(ref a) = audio {
                            a.interrupt().await;
                        }
                        speaking = false;
                        emit_status(&hud, &runtime.safety, brain.driver_name(), speaking, audio.is_some(), &last_transcript);
                    }
                    PhysicalSignal::EmergencyStop => {
                        runtime.release_all_inputs();
                        if let Some(ref a) = audio {
                            a.interrupt().await;
                        }
                        emit_status(&hud, &runtime.safety, brain.driver_name(), false, false, "emergency stop (double-Esc)");
                        break;
                    }
                    PhysicalSignal::None => {}
                }
            }
            _ = tokio::time::sleep_until(next_frame_at) => {
                if runtime.safety.state == SafetyState::Running
                    && let Ok(frame) = runtime.capture_now(None)
                {
                    let changed = match &last_sent_frame {
                        Some(prev) => frame_diff_score(prev, &frame) >= config.diff_threshold,
                        None => true,
                    };
                    if changed
                        && let Ok((jpeg, width, height)) = encode_jpeg_async(
                            frame.clone(),
                            Some(config.max_capture_width),
                            config.jpeg_quality,
                        )
                        .await
                    {
                        last_sent_frame = Some(frame);
                        let _ = brain.send(BrainEventIn::VideoFrame { jpeg, width, height }).await;
                    }
                }
                let in_burst = Instant::now() < burst_until;
                next_frame_at = tokio::time::Instant::now()
                    + adaptive_frame_interval(config.frame_interval_ms, in_burst);
            }
            Some(pcm) = async {
                match audio.as_mut() {
                    Some(a) => a.rx_mic.recv().await,
                    None => std::future::pending().await,
                }
            } => {
                // Without active PipeWire AEC3 nodes, suppress mic frames while
                // our own speaker output is playing (+ 450ms room reverb tail)
                // so speaker audio cannot trigger a self-interruption loop.
                let echo_gated = !aec_active
                    && Instant::now() < playback_ends_at + Duration::from_millis(450);
                if runtime.safety.state == SafetyState::Running && !echo_gated {
                    let _ = brain.send(BrainEventIn::AudioIn(pcm)).await;
                }
            }
            Some(line) = rx_stdin.recv() => {
                burst_until = Instant::now() + BURST_WINDOW;
                next_frame_at = tokio::time::Instant::now();
                let _ = brain.send(BrainEventIn::UserText(line)).await;
            }
            Some(cmd) = rx_hud.recv() => {
                match cmd {
                    HudCommand::Pause => {
                        runtime.safety.pause();
                        runtime.release_all_inputs();
                        if let Some(ref a) = audio { a.interrupt().await; }
                        speaking = false;
                    }
                    HudCommand::Resume => {
                        runtime.safety.resume();
                        burst_until = Instant::now() + BURST_WINDOW;
                        next_frame_at = tokio::time::Instant::now();
                    }
                    HudCommand::Stop => {
                        runtime.safety.terminate();
                        runtime.release_all_inputs();
                        if let Some(ref a) = audio { a.interrupt().await; }
                        emit_status(&hud, &runtime.safety, brain.driver_name(), false, false, "stopped");
                        break;
                    }
                    HudCommand::ToggleMode => {
                        runtime.safety.toggle_mode();
                        runtime.release_all_inputs();
                        if runtime.safety.mode == SafetyMode::Drive && evdev.is_none() {
                            evdev = Some(EvdevMonitor::open_all());
                        }
                    }
                    HudCommand::TextSteer { text } => {
                        if !text.trim().is_empty() {
                            burst_until = Instant::now() + BURST_WINDOW;
                            next_frame_at = tokio::time::Instant::now();
                            let _ = brain.send(BrainEventIn::UserText(text)).await;
                        }
                    }
                    HudCommand::OpenSteer => {
                        hud.emit(&HudEvent::SteerPrompt { open: true });
                    }
                    HudCommand::Confirm { id } => {
                        if runtime.safety.confirm_local(&id).is_ok() {
                            hud.emit(&HudEvent::ConfirmClear);
                            if let Some((call_id, tool_name, tool_args)) = pending_calls.remove(&id) {
                                let outcome = runtime.execute_tool(&tool_name, &tool_args, Some(&hud)).await;
                                let push_frame = matches!(outcome, ToolOutcome::Executed(_))
                                    && is_mutating_tool(&tool_name);
                                if push_frame {
                                    push_post_action_frame(
                                        &mut runtime,
                                        brain.as_mut(),
                                        &mut last_sent_frame,
                                    )
                                    .await;
                                    burst_until = Instant::now() + BURST_WINDOW;
                                    next_frame_at = tokio::time::Instant::now()
                                        + adaptive_frame_interval(config.frame_interval_ms, true);
                                }
                                send_tool_outcome(brain.as_mut(), call_id, tool_name, outcome).await;
                            }
                        }
                    }
                    HudCommand::Cancel { id } => {
                        if runtime.safety.cancel_local(&id).is_ok() {
                            hud.emit(&HudEvent::ConfirmClear);
                            if let Some((call_id, tool_name, _)) = pending_calls.remove(&id) {
                                let _ = brain.send(BrainEventIn::ToolResult {
                                    call_id,
                                    name: tool_name,
                                    output: json!({ "cancelled": true, "reason": "user cancelled via local HUD" }),
                                    is_error: true,
                                }).await;
                            }
                        }
                    }
                    HudCommand::ClearAnnotations => {
                        runtime.annotations.clear();
                        hud.emit(&HudEvent::Annotations { items: Vec::new() });
                    }
                }
                emit_status(&hud, &runtime.safety, brain.driver_name(), speaking, audio.is_some(), &last_transcript);
            }
            maybe_ev = brain.recv() => {
                let Some(ev) = maybe_ev else {
                    break;
                };
                match ev {
                    BrainEventOut::AudioOut(pcm) => {
                        speaking = true;
                        // 24 kHz mono s16le = 48 bytes per millisecond.
                        let chunk_ms = (pcm.len() as u64 / 48).max(1);
                        let now = Instant::now();
                        playback_ends_at = playback_ends_at.max(now) + Duration::from_millis(chunk_ms);
                        if let Some(ref a) = audio {
                            let _ = a.tx_spk.send(PlaybackCmd::Pcm(pcm)).await;
                        }
                    }
                    BrainEventOut::Transcript { role, text, final_turn } => {
                        last_transcript = format!("{role}: {text}");
                        if role == "user" {
                            burst_until = Instant::now() + BURST_WINDOW;
                        }
                        if text_mode {
                            println!("[{role}] {text}");
                        }
                        if final_turn && role == "assistant" {
                            speaking = false;
                        }
                        emit_status(&hud, &runtime.safety, brain.driver_name(), speaking, audio.is_some(), &last_transcript);
                    }
                    BrainEventOut::ToolCall { id, name, args } => {
                        match runtime.execute_tool(&name, &args, Some(&hud)).await {
                            ToolOutcome::Executed(val) => {
                                if is_mutating_tool(&name) {
                                    push_post_action_frame(
                                        &mut runtime,
                                        brain.as_mut(),
                                        &mut last_sent_frame,
                                    )
                                    .await;
                                    burst_until = Instant::now() + BURST_WINDOW;
                                    next_frame_at = tokio::time::Instant::now()
                                        + adaptive_frame_interval(config.frame_interval_ms, true);
                                }
                                let _ = brain.send(BrainEventIn::ToolResult {
                                    call_id: id,
                                    name,
                                    output: val,
                                    is_error: false,
                                }).await;
                            }
                            ToolOutcome::Denied(reason) => {
                                let _ = brain.send(BrainEventIn::ToolResult {
                                    call_id: id,
                                    name,
                                    output: json!({ "error": reason }),
                                    is_error: true,
                                }).await;
                            }
                            ToolOutcome::PendingConfirm { pending, tool_name, args } => {
                                pending_calls.insert(pending.id.clone(), (id, tool_name, args));
                                emit_status(&hud, &runtime.safety, brain.driver_name(), speaking, audio.is_some(), &last_transcript);
                            }
                        }
                    }
                    BrainEventOut::Interrupt => {
                        speaking = false;
                        playback_ends_at = Instant::now();
                        if let Some(ref a) = audio {
                            a.interrupt().await;
                        }
                        emit_status(&hud, &runtime.safety, brain.driver_name(), false, audio.is_some(), &last_transcript);
                    }
                    BrainEventOut::StatusNote(note) => {
                        tracing::info!("{note}");
                    }
                    BrainEventOut::Error(err) => {
                        tracing::error!("brain error: {err}");
                        if text_mode {
                            eprintln!("[error] {err}");
                        }
                    }
                }
            }
        }
    }

    runtime.release_all_inputs();
    let _ = brain.close().await;
    if let Some(a) = audio {
        a.shutdown().await;
    }
    Ok(())
}

async fn push_post_action_frame(
    runtime: &mut DesktopRuntime,
    brain: &mut dyn LiveBrain,
    last_sent_frame: &mut Option<CapturedFrame>,
) {
    tokio::time::sleep(Duration::from_millis(POST_ACTION_SETTLE_MS)).await;
    if let Ok(frame) = runtime.capture_now(None)
        && let Ok((jpeg, width, height)) = encode_jpeg_async(
            frame.clone(),
            Some(runtime.config.max_capture_width),
            runtime.config.jpeg_quality,
        )
        .await
    {
        *last_sent_frame = Some(frame);
        let _ = brain
            .send(BrainEventIn::VideoFrame {
                jpeg,
                width,
                height,
            })
            .await;
    }
}

async fn send_tool_outcome(
    brain: &mut dyn LiveBrain,
    call_id: String,
    name: String,
    outcome: ToolOutcome,
) {
    match outcome {
        ToolOutcome::Executed(output) => {
            let _ = brain
                .send(BrainEventIn::ToolResult {
                    call_id,
                    name,
                    output,
                    is_error: false,
                })
                .await;
        }
        ToolOutcome::Denied(reason) => {
            let _ = brain
                .send(BrainEventIn::ToolResult {
                    call_id,
                    name,
                    output: json!({ "error": reason }),
                    is_error: true,
                })
                .await;
        }
        ToolOutcome::PendingConfirm { pending, .. } => {
            let _ = brain
                .send(BrainEventIn::ToolResult {
                    call_id,
                    name,
                    output: json!({ "error": format!("confirmation required: {}", pending.reason) }),
                    is_error: true,
                })
                .await;
        }
    }
}

fn emit_status(
    hud: &HudServer,
    safety: &SafetyKernel,
    driver: &str,
    speaking: bool,
    listening: bool,
    transcript: &str,
) {
    hud.emit(&HudEvent::Status {
        mode: safety.mode.to_string(),
        state: safety.state.wire_name().to_owned(),
        speaking,
        listening,
        transcript: transcript.to_owned(),
        driver: driver.to_owned(),
    });
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskStep {
    pub step: usize,
    pub tool: String,
    pub args: Value,
    pub result: Value,
    pub is_error: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskReport {
    pub driver: String,
    pub mode: String,
    pub state: String,
    pub steps: Vec<TaskStep>,
    pub final_summary: String,
}

/// Runs a bounded multi-step vision + AT-SPI task loop via the configured
/// `LiveBrain` driver (used by `parasail_task` MCP tool).
pub async fn run_bounded_task(
    runtime: &mut DesktopRuntime,
    prompt: &str,
    max_steps: usize,
) -> Result<TaskReport> {
    let max_steps = max_steps.clamp(1, 30);
    let brain_cfg = build_brain_config(&runtime.config, false);
    let mut brain = connect_brain(brain_cfg).await?;
    let driver = brain.driver_name().to_owned();

    // Send initial screen frame if capture is available.
    if let Ok(frame) = runtime.capture_now(None)
        && let Ok((jpeg, width, height)) = encode_jpeg_async(
            frame,
            Some(runtime.config.max_capture_width),
            runtime.config.jpeg_quality,
        )
        .await
    {
        let _ = brain
            .send(BrainEventIn::VideoFrame {
                jpeg,
                width,
                height,
            })
            .await;
    }

    brain
        .send(BrainEventIn::UserText(prompt.to_owned()))
        .await?;

    let mut steps = Vec::new();
    let mut final_summary = String::new();

    while steps.len() < max_steps {
        let maybe_ev = tokio::time::timeout(Duration::from_secs(60), brain.recv()).await;
        let Ok(Some(ev)) = maybe_ev else {
            break;
        };
        match ev {
            BrainEventOut::Transcript {
                role,
                text,
                final_turn,
            } => {
                if role == "assistant" {
                    if !final_summary.is_empty() {
                        final_summary.push('\n');
                    }
                    final_summary.push_str(&text);
                    if final_turn {
                        break;
                    }
                }
            }
            BrainEventOut::ToolCall { id, name, args } => {
                let outcome = runtime.execute_tool(&name, &args, None).await;
                let (result_val, is_error) = match outcome {
                    ToolOutcome::Executed(v) => (v, false),
                    ToolOutcome::Denied(reason) => (json!({ "error": reason }), true),
                    ToolOutcome::PendingConfirm { pending, .. } => (
                        json!({
                            "error": format!(
                                "local HUD confirmation required for '{}' ({}); MCP cannot confirm destructive actions",
                                pending.action, pending.reason
                            ),
                            "pending_confirm": pending
                        }),
                        true,
                    ),
                };
                steps.push(TaskStep {
                    step: steps.len() + 1,
                    tool: name.clone(),
                    args,
                    result: result_val.clone(),
                    is_error,
                });

                // Refresh frame after mutating actions (with brief paint settle) before returning tool result.
                if !is_error && is_mutating_tool(&name) {
                    tokio::time::sleep(Duration::from_millis(POST_ACTION_SETTLE_MS)).await;
                    if let Ok(frame) = runtime.capture_now(None)
                        && let Ok((jpeg, width, height)) = encode_jpeg_async(
                            frame,
                            Some(runtime.config.max_capture_width),
                            runtime.config.jpeg_quality,
                        )
                        .await
                    {
                        let _ = brain
                            .send(BrainEventIn::VideoFrame {
                                jpeg,
                                width,
                                height,
                            })
                            .await;
                    }
                }

                let _ = brain
                    .send(BrainEventIn::ToolResult {
                        call_id: id,
                        name,
                        output: result_val,
                        is_error,
                    })
                    .await;
            }
            BrainEventOut::Error(err) => {
                final_summary = format!("error: {err}");
                break;
            }
            BrainEventOut::AudioOut(_)
            | BrainEventOut::Interrupt
            | BrainEventOut::StatusNote(_) => {}
        }
    }

    let _ = brain.close().await;
    Ok(TaskReport {
        driver,
        mode: runtime.safety.mode.to_string(),
        state: runtime.safety.state.wire_name().to_owned(),
        steps,
        final_summary,
    })
}
