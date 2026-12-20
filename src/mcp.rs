//! Newline-delimited JSON-RPC 2.0 stdio MCP server (`parasail mcp`).
//! Exposes `parasail_state`, `parasail_capture`, `parasail_atspi_find`,
//! `parasail_action`, `parasail_annotate`, and `parasail_task`.
//!
//! Safety invariant: `parasail_action` and `parasail_task` strictly route
//! through `SafetyKernel` and NEVER expose confirmation or safety-bypass hooks.

use std::path::PathBuf;

use anyhow::Result;
use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

use crate::config::Config;
use crate::hud::{AnnotationItem, HudCommand, send_ctl_command};
use crate::runtime::capture::{CropFormat, ZoomRegion, zoom_region};
use crate::session::{DesktopRuntime, ToolOutcome, run_bounded_task};

const PROTOCOL_VERSION: &str = "2024-11-05";

pub struct McpServer {
    pub runtime: DesktopRuntime,
}

impl McpServer {
    pub fn new(config: Config) -> Self {
        Self {
            runtime: DesktopRuntime::init(config),
        }
    }

    pub fn from_runtime(runtime: DesktopRuntime) -> Self {
        Self { runtime }
    }

    /// Serves newline-delimited JSON-RPC 2.0 messages over stdin/stdout.
    pub async fn serve_stdio(&mut self) -> Result<()> {
        let stdin = tokio::io::stdin();
        let mut stdout = tokio::io::stdout();
        let mut lines = BufReader::new(stdin).lines();

        while let Some(line) = lines.next_line().await? {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let req: Value = match serde_json::from_str(trimmed) {
                Ok(v) => v,
                Err(e) => {
                    let err = json!({
                        "jsonrpc": "2.0",
                        "id": Value::Null,
                        "error": { "code": -32700, "message": format!("parse error: {e}") }
                    });
                    let mut out = serde_json::to_string(&err)?;
                    out.push('\n');
                    stdout.write_all(out.as_bytes()).await?;
                    stdout.flush().await?;
                    continue;
                }
            };

            if let Some(resp) = self.handle_request(req).await {
                let mut out = serde_json::to_string(&resp)?;
                out.push('\n');
                stdout.write_all(out.as_bytes()).await?;
                stdout.flush().await?;
            }
        }
        Ok(())
    }

    /// Processes a single JSON-RPC 2.0 request. Returns `None` for
    /// notifications (messages without an `id`).
    pub async fn handle_request(&mut self, req: Value) -> Option<Value> {
        let id = req.get("id").cloned();
        let method = req
            .get("method")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        // JSON-RPC notifications have no id and expect no response.
        if id.is_none() && method.starts_with("notifications/") {
            return None;
        }
        let resp_id = id.unwrap_or(Value::Null);

        match method {
            "initialize" => Some(json!({
                "jsonrpc": "2.0",
                "id": resp_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": { "listChanged": false }
                    },
                    "serverInfo": {
                        "name": "parasail",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }
            })),
            "ping" => Some(json!({
                "jsonrpc": "2.0",
                "id": resp_id,
                "result": {}
            })),
            "tools/list" => Some(json!({
                "jsonrpc": "2.0",
                "id": resp_id,
                "result": {
                    "tools": mcp_tool_definitions()
                }
            })),
            "tools/call" => {
                let tool_name = params
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let args = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                let call_result = self.call_tool(tool_name, &args).await;
                Some(json!({
                    "jsonrpc": "2.0",
                    "id": resp_id,
                    "result": call_result
                }))
            }
            other => Some(json!({
                "jsonrpc": "2.0",
                "id": resp_id,
                "error": {
                    "code": -32601,
                    "message": format!("method not found: {other}")
                }
            })),
        }
    }

    async fn call_tool(&mut self, name: &str, args: &Value) -> Value {
        match name {
            "parasail_state" => self.tool_state(),
            "parasail_capture" => self.tool_capture(args),
            "parasail_atspi_find" => self.tool_atspi_find(args).await,
            "parasail_action" => self.tool_action(args).await,
            "parasail_annotate" => self.tool_annotate(args).await,
            "parasail_task" => self.tool_task(args).await,
            other => mcp_error(format!("unknown tool '{other}'")),
        }
    }

    fn tool_state(&self) -> Value {
        let compositor = self.runtime.ipc.as_ref().map(|i| i.kind().to_string());
        let outputs = self
            .runtime
            .ipc
            .as_ref()
            .and_then(|i| i.list_outputs().ok())
            .unwrap_or_default();
        let windows = self
            .runtime
            .ipc
            .as_ref()
            .and_then(|i| i.list_windows().ok())
            .unwrap_or_default();
        let active_workspace = self
            .runtime
            .ipc
            .as_ref()
            .and_then(|i| i.active_workspace().ok());
        let cursor_pos = self
            .runtime
            .ipc
            .as_ref()
            .and_then(|i| i.cursor_pos().ok())
            .flatten();

        mcp_json_ok(json!({
            "compositor": compositor,
            "mode": self.runtime.safety.mode.to_string(),
            "state": self.runtime.safety.state.wire_name(),
            "driver": self.runtime.config.driver.to_string(),
            "outputs": outputs,
            "windows": windows,
            "active_workspace": active_workspace,
            "cursor_pos": cursor_pos,
            "annotations_count": self.runtime.annotations.len()
        }))
    }

    fn tool_capture(&mut self, args: &Value) -> Value {
        let output = args.get("output").and_then(Value::as_str);
        let format = args
            .get("format")
            .and_then(Value::as_str)
            .unwrap_or("jpeg")
            .to_ascii_lowercase();
        let save_path = args.get("save_path").and_then(Value::as_str);
        let max_width = args
            .get("max_width")
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .or(Some(self.runtime.config.max_capture_width));

        let frame = match self.runtime.capture_now(output) {
            Ok(f) => f,
            Err(e) => return mcp_error(format!("native Wayland capture failed: {e}")),
        };

        // Optional region zoom
        let (bytes, mime, width, height, crop_rect) = if let Some(reg) = args.get("region") {
            let x = reg.get("x").and_then(Value::as_f64).unwrap_or(0.0);
            let y = reg.get("y").and_then(Value::as_f64).unwrap_or(0.0);
            let w = reg.get("w").and_then(Value::as_f64).unwrap_or(0.25);
            let h = reg.get("h").and_then(Value::as_f64).unwrap_or(0.25);
            let normalized = reg
                .get("normalized")
                .and_then(Value::as_bool)
                .unwrap_or(x <= 1.0 && y <= 1.0 && w <= 1.0 && h <= 1.0);
            let crop_fmt = if format == "png" {
                CropFormat::Png
            } else {
                CropFormat::Jpeg
            };
            match zoom_region(
                &frame,
                ZoomRegion {
                    x,
                    y,
                    w,
                    h,
                    normalized,
                },
                crop_fmt,
                self.runtime.config.jpeg_quality,
            ) {
                Ok(c) => (c.data, c.mime, c.width, c.height, Some(c.rect)),
                Err(e) => return mcp_error(format!("zoom_region failed: {e}")),
            }
        } else if format == "png" {
            match frame.encode_png() {
                Ok(b) => (b, "image/png", frame.width, frame.height, None),
                Err(e) => return mcp_error(format!("PNG encode failed: {e}")),
            }
        } else {
            match frame.encode_jpeg(max_width, self.runtime.config.jpeg_quality) {
                Ok((b, w, h)) => (b, "image/jpeg", w, h, None),
                Err(e) => return mcp_error(format!("JPEG encode failed: {e}")),
            }
        };

        let mut meta = json!({
            "output": frame.output_name,
            "protocol": frame.protocol.to_string(),
            "mime": mime,
            "width": width,
            "height": height,
            "native_width": frame.width,
            "native_height": frame.height,
            "bytes": bytes.len(),
            "crop_rect": crop_rect
        });

        if let Some(path) = save_path {
            let p = PathBuf::from(path);
            if let Err(e) = std::fs::write(&p, &bytes) {
                return mcp_error(format!("failed to save capture to {}: {e}", p.display()));
            }
            meta["saved_path"] = json!(p.display().to_string());
            return mcp_json_ok(meta);
        }

        let b64 = B64.encode(&bytes);
        json!({
            "content": [
                { "type": "text", "text": meta.to_string() },
                { "type": "image", "data": b64, "mimeType": mime }
            ],
            "isError": false
        })
    }

    async fn tool_atspi_find(&mut self, args: &Value) -> Value {
        let query = args.get("query").and_then(Value::as_str);
        let role = args.get("role").and_then(Value::as_str);
        let max_results = args
            .get("max_results")
            .and_then(Value::as_u64)
            .unwrap_or(20) as usize;
        match self
            .runtime
            .find_atspi_elements(query, role, max_results)
            .await
        {
            Ok(elements) => mcp_json_ok(json!({
                "count": elements.len(),
                "elements": elements
            })),
            Err(e) => mcp_error(format!("AT-SPI2 query failed: {e}")),
        }
    }

    async fn tool_action(&mut self, args: &Value) -> Value {
        let action = match args.get("action").and_then(Value::as_str) {
            Some(a) => a,
            None => return mcp_error("parasail_action requires 'action' string".to_owned()),
        };
        const ALLOWED_ACTIONS: &[&str] = &[
            "click",
            "double_click",
            "right_click",
            "drag",
            "scroll",
            "type_text",
            "hotkey",
            "focus_window",
            "click_and_type",
            "click_element",
            "batch",
        ];
        if !ALLOWED_ACTIONS.contains(&action) {
            return mcp_error(format!(
                "unsupported parasail_action '{action}' (expected one of {})",
                ALLOWED_ACTIONS.join(", ")
            ));
        }

        match self.runtime.execute_tool(action, args, None).await {
            ToolOutcome::Executed(val) => mcp_json_ok(val),
            ToolOutcome::Denied(reason) => mcp_error(reason),
            ToolOutcome::PendingConfirm { pending, .. } => mcp_error(format!(
                "blocked: destructive action '{}' requires local HUD confirmation (id={}, reason={}); MCP cannot approve confirmations",
                pending.action, pending.id, pending.reason
            )),
        }
    }

    async fn tool_annotate(&mut self, args: &Value) -> Value {
        let clear = args.get("clear").and_then(Value::as_bool).unwrap_or(false);
        if clear {
            self.runtime.annotations.clear();
            let sock = self.runtime.config.resolved_hud_socket();
            let _ = send_ctl_command(&sock, &HudCommand::ClearAnnotations).await;
            return mcp_json_ok(json!({ "ok": true, "cleared": true }));
        }

        let Some(raw_items) = args.get("items") else {
            return mcp_error(
                "parasail_annotate requires 'items' array or 'clear': true".to_owned(),
            );
        };
        let items: Vec<AnnotationItem> = match serde_json::from_value(raw_items.clone()) {
            Ok(v) => v,
            Err(e) => return mcp_error(format!("invalid annotation items: {e}")),
        };
        self.runtime.annotations = items.clone();
        mcp_json_ok(json!({ "ok": true, "count": items.len(), "items": items }))
    }

    async fn tool_task(&mut self, args: &Value) -> Value {
        let Some(prompt) = args.get("prompt").and_then(Value::as_str) else {
            return mcp_error("parasail_task requires 'prompt'".to_owned());
        };
        let max_steps = args.get("max_steps").and_then(Value::as_u64).unwrap_or(8) as usize;
        match run_bounded_task(&mut self.runtime, prompt, max_steps).await {
            Ok(report) => mcp_json_ok(serde_json::to_value(report).unwrap_or_else(|_| json!({}))),
            Err(e) => mcp_error(format!("parasail_task failed: {e}")),
        }
    }
}

fn mcp_json_ok(payload: Value) -> Value {
    json!({
        "content": [{ "type": "text", "text": payload.to_string() }],
        "isError": false
    })
}

fn mcp_error(msg: String) -> Value {
    json!({
        "content": [{ "type": "text", "text": msg }],
        "isError": true
    })
}

pub fn mcp_tool_definitions() -> Value {
    json!([
        {
            "name": "parasail_state",
            "description": "Inspect Wayland outputs, windows, active workspace, cursor position, and safety mode/state.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        },
        {
            "name": "parasail_capture",
            "description": "Capture a native Wayland screenshot (ext-image-copy-capture-v1 / zwlr_screencopy_manager_v1) as JPEG/PNG base64 or saved file, with optional region zoom.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "output": { "type": "string" },
                    "format": { "type": "string", "enum": ["jpeg", "png"] },
                    "max_width": { "type": "integer" },
                    "save_path": { "type": "string" },
                    "region": {
                        "type": "object",
                        "properties": {
                            "x": { "type": "number" },
                            "y": { "type": "number" },
                            "w": { "type": "number" },
                            "h": { "type": "number" },
                            "normalized": { "type": "boolean" }
                        },
                        "required": ["x", "y", "w", "h"]
                    }
                }
            }
        },
        {
            "name": "parasail_atspi_find",
            "description": "Search AT-SPI2 accessibility elements by text/name and role, returning bounding boxes and center coordinates.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string" },
                    "role": { "type": "string" },
                    "max_results": { "type": "integer" }
                }
            }
        },
        {
            "name": "parasail_action",
            "description": "Perform a Wayland desktop input action (click, double_click, right_click, drag, scroll, type_text, hotkey, focus_window, click_and_type, click_element, batch) strictly enforced by SafetyKernel.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["click", "double_click", "right_click", "drag", "scroll", "type_text", "hotkey", "focus_window", "click_and_type", "click_element", "batch"]
                    },
                    "x": { "type": "number" },
                    "y": { "type": "number" },
                    "x1": { "type": "number" },
                    "y1": { "type": "number" },
                    "x2": { "type": "number" },
                    "y2": { "type": "number" },
                    "normalized": { "type": "boolean" },
                    "delta_x": { "type": "integer" },
                    "delta_y": { "type": "integer" },
                    "text": { "type": "string" },
                    "clear_first": { "type": "boolean" },
                    "press_enter": { "type": "boolean" },
                    "chord": { "type": "string" },
                    "query": { "type": "string" },
                    "role": { "type": "string" },
                    "context": { "type": "string" },
                    "steps": { "type": "array", "items": { "type": "object" } }
                },
                "required": ["action"]
            }
        },
        {
            "name": "parasail_annotate",
            "description": "Draw or clear annotations on the local HUD overlay.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "clear": { "type": "boolean" },
                    "items": { "type": "array", "items": { "type": "object" } }
                }
            }
        },
        {
            "name": "parasail_task",
            "description": "Run a bounded multi-step vision + AT-SPI2 task loop via the configured LiveBrain driver.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "prompt": { "type": "string" },
                    "max_steps": { "type": "integer" }
                },
                "required": ["prompt"]
            }
        }
    ])
}
