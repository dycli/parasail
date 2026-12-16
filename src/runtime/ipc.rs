//! Compositor IPC abstraction supporting Hyprland (`hyprctl -j`) and Sway
//! (`swaymsg -t`) with automatic environment detection.

use std::path::PathBuf;
use std::process::Command;

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::runtime::Rect;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum CompositorKind {
    Hyprland,
    Sway,
}

impl std::fmt::Display for CompositorKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Hyprland => write!(f, "hyprland"),
            Self::Sway => write!(f, "sway"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OutputInfo {
    pub name: String,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub scale: f64,
    pub focused: bool,
    pub active: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WindowInfo {
    pub id: String,
    pub app_id: String,
    pub title: String,
    pub pid: Option<i64>,
    pub focused: bool,
    pub visible: bool,
    pub workspace: String,
    pub rect: Rect,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkspaceInfo {
    pub id: i64,
    pub name: String,
    pub output: String,
    pub focused: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct CursorPos {
    pub x: i32,
    pub y: i32,
}

pub trait CompositorIpc: Send + Sync {
    fn kind(&self) -> CompositorKind;
    fn list_outputs(&self) -> Result<Vec<OutputInfo>>;
    fn list_windows(&self) -> Result<Vec<WindowInfo>>;
    fn focus_window(&self, query_or_id: &str) -> Result<()>;
    fn active_workspace(&self) -> Result<WorkspaceInfo>;
    fn cursor_pos(&self) -> Result<Option<CursorPos>>;

    fn primary_output(&self, preferred: Option<&str>) -> Result<OutputInfo> {
        let outputs = self.list_outputs()?;
        if let Some(name) = preferred
            && let Some(found) = outputs.iter().find(|o| o.name == name)
        {
            return Ok(found.clone());
        }
        outputs
            .iter()
            .find(|o| o.focused)
            .or_else(|| outputs.iter().find(|o| o.active))
            .or_else(|| outputs.first())
            .cloned()
            .ok_or_else(|| anyhow!("no compositor outputs available"))
    }
}

/// Auto-detects Hyprland (`HYPRLAND_INSTANCE_SIGNATURE`) vs Sway (`SWAYSOCK` or
/// `$XDG_RUNTIME_DIR/sway-ipc*.sock`).
pub fn detect_compositor(
    wayland_display: Option<String>,
    sway_sock: Option<PathBuf>,
) -> Result<Box<dyn CompositorIpc>> {
    if let Ok(sig) = std::env::var("HYPRLAND_INSTANCE_SIGNATURE")
        && !sig.trim().is_empty()
    {
        return Ok(Box::new(HyprlandIpc::new(sig, wayland_display)));
    }
    let sway = SwayIpc::new(sway_sock, wayland_display);
    if sway.resolved_sock().is_some() {
        return Ok(Box::new(sway));
    }
    bail!(
        "no supported Wayland compositor IPC found (neither HYPRLAND_INSTANCE_SIGNATURE nor SWAYSOCK / sway-ipc.sock)"
    )
}

#[derive(Debug, Clone)]
pub struct HyprlandIpc {
    pub instance_signature: String,
    pub wayland_display: Option<String>,
}

impl HyprlandIpc {
    pub fn new(instance_signature: String, wayland_display: Option<String>) -> Self {
        Self {
            instance_signature,
            wayland_display,
        }
    }

    fn run_hyprctl(&self, args: &[&str]) -> Result<String> {
        let mut cmd = Command::new("hyprctl");
        cmd.env("HYPRLAND_INSTANCE_SIGNATURE", &self.instance_signature);
        if let Some(ref wd) = self.wayland_display {
            cmd.env("WAYLAND_DISPLAY", wd);
        }
        cmd.args(args);
        let out = cmd.output().context("failed to execute hyprctl")?;
        if !out.status.success() {
            bail!(
                "hyprctl {:?} failed ({}): {}",
                args,
                out.status,
                String::from_utf8_lossy(&out.stderr).trim()
            );
        }
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    }
}

impl CompositorIpc for HyprlandIpc {
    fn kind(&self) -> CompositorKind {
        CompositorKind::Hyprland
    }

    fn list_outputs(&self) -> Result<Vec<OutputInfo>> {
        let raw = self.run_hyprctl(&["-j", "monitors"])?;
        parse_hyprland_outputs(&raw)
    }

    fn list_windows(&self) -> Result<Vec<WindowInfo>> {
        let raw = self.run_hyprctl(&["-j", "clients"])?;
        parse_hyprland_windows(&raw)
    }

    fn focus_window(&self, query_or_id: &str) -> Result<()> {
        let trimmed = query_or_id.trim();
        if trimmed.is_empty() {
            bail!("focus_window requires a non-empty window id or query");
        }
        if trimmed.starts_with("0x") {
            let arg = format!("address:{trimmed}");
            self.run_hyprctl(&["dispatch", "focuswindow", &arg])?;
            return Ok(());
        }
        let windows = self.list_windows()?;
        let lower = trimmed.to_ascii_lowercase();
        let matched = windows
            .iter()
            .find(|w| w.id.eq_ignore_ascii_case(trimmed))
            .or_else(|| {
                windows.iter().find(|w| {
                    w.app_id.to_ascii_lowercase().contains(&lower)
                        || w.title.to_ascii_lowercase().contains(&lower)
                })
            })
            .ok_or_else(|| anyhow!("no Hyprland window matching '{trimmed}'"))?;
        let arg = format!("address:{}", matched.id);
        self.run_hyprctl(&["dispatch", "focuswindow", &arg])?;
        Ok(())
    }

    fn active_workspace(&self) -> Result<WorkspaceInfo> {
        let raw = self.run_hyprctl(&["-j", "activeworkspace"])?;
        parse_hyprland_workspace(&raw)
    }

    fn cursor_pos(&self) -> Result<Option<CursorPos>> {
        let raw = self.run_hyprctl(&["-j", "cursorpos"])?;
        Ok(Some(parse_hyprland_cursorpos(&raw)?))
    }
}

#[derive(Debug, Clone)]
pub struct SwayIpc {
    pub sway_sock: Option<PathBuf>,
    pub wayland_display: Option<String>,
}

impl SwayIpc {
    pub fn new(sway_sock: Option<PathBuf>, wayland_display: Option<String>) -> Self {
        Self {
            sway_sock,
            wayland_display,
        }
    }

    pub fn resolved_sock(&self) -> Option<PathBuf> {
        if let Some(ref p) = self.sway_sock
            && p.exists()
        {
            return Some(p.clone());
        }
        if let Ok(env_sock) = std::env::var("SWAYSOCK") {
            let p = PathBuf::from(env_sock);
            if p.exists() {
                return Some(p);
            }
        }
        let runtime = std::env::var("XDG_RUNTIME_DIR").ok()?;
        let runtime_dir = PathBuf::from(&runtime);
        let stable = runtime_dir.join("sway-ipc.sock");
        if stable.exists() {
            return Some(stable);
        }
        let mut candidates: Vec<(std::time::SystemTime, PathBuf)> = std::fs::read_dir(&runtime_dir)
            .ok()?
            .flatten()
            .filter_map(|e| {
                let name = e.file_name();
                let s = name.to_string_lossy();
                if s.starts_with("sway-ipc.") && s.ends_with(".sock") {
                    let mtime = e.metadata().ok()?.modified().ok()?;
                    Some((mtime, e.path()))
                } else {
                    None
                }
            })
            .collect();
        candidates.sort_by_key(|(t, _)| *t);
        candidates.pop().map(|(_, p)| p)
    }

    fn run_swaymsg(&self, args: &[&str]) -> Result<String> {
        let mut cmd = Command::new("swaymsg");
        if let Some(sock) = self.resolved_sock() {
            cmd.env("SWAYSOCK", sock);
        }
        if let Some(ref wd) = self.wayland_display {
            cmd.env("WAYLAND_DISPLAY", wd);
        }
        cmd.args(args);
        let out = cmd.output().context("failed to execute swaymsg")?;
        if !out.status.success() {
            bail!(
                "swaymsg {:?} failed ({}): {} {}",
                args,
                out.status,
                String::from_utf8_lossy(&out.stderr).trim(),
                String::from_utf8_lossy(&out.stdout).trim()
            );
        }
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    }
}

impl CompositorIpc for SwayIpc {
    fn kind(&self) -> CompositorKind {
        CompositorKind::Sway
    }

    fn list_outputs(&self) -> Result<Vec<OutputInfo>> {
        let raw = self.run_swaymsg(&["-t", "get_outputs"])?;
        parse_sway_outputs(&raw)
    }

    fn list_windows(&self) -> Result<Vec<WindowInfo>> {
        let raw = self.run_swaymsg(&["-t", "get_tree"])?;
        parse_sway_windows(&raw)
    }

    fn focus_window(&self, query_or_id: &str) -> Result<()> {
        let trimmed = query_or_id.trim();
        if trimmed.is_empty() {
            bail!("focus_window requires a non-empty window id or query");
        }
        if let Ok(con_id) = trimmed.parse::<i64>() {
            let criteria = format!("[con_id={con_id}] focus");
            self.run_swaymsg(&[&criteria])?;
            return Ok(());
        }
        let windows = self.list_windows()?;
        let lower = trimmed.to_ascii_lowercase();
        if let Some(matched) = windows.iter().find(|w| {
            w.app_id.to_ascii_lowercase().contains(&lower)
                || w.title.to_ascii_lowercase().contains(&lower)
        }) {
            let criteria = format!("[con_id={}] focus", matched.id);
            self.run_swaymsg(&[&criteria])?;
            return Ok(());
        }
        let safe: String = trimmed
            .chars()
            .filter(|c| !matches!(c, '"' | '\\' | '[' | ']' | ';'))
            .collect();
        if safe.is_empty() {
            bail!("invalid focus query '{trimmed}'");
        }
        let criteria = format!("[app_id=\"{safe}\"] focus");
        self.run_swaymsg(&[&criteria])?;
        Ok(())
    }

    fn active_workspace(&self) -> Result<WorkspaceInfo> {
        let raw = self.run_swaymsg(&["-t", "get_workspaces"])?;
        parse_sway_active_workspace(&raw)
    }

    fn cursor_pos(&self) -> Result<Option<CursorPos>> {
        // Sway exposes pointer position in `swaymsg -t get_seats` when a seat
        // has a pointer, or falls back to None if headless without cursor field.
        let raw = self.run_swaymsg(&["-t", "get_seats"])?;
        Ok(parse_sway_seat_cursor(&raw))
    }
}

pub fn parse_hyprland_outputs(raw: &str) -> Result<Vec<OutputInfo>> {
    let list: Vec<Value> = serde_json::from_str(raw).context("invalid hyprctl monitors JSON")?;
    let mut out = Vec::new();
    for item in list {
        let name = item["name"].as_str().unwrap_or_default().to_owned();
        if name.is_empty() {
            continue;
        }
        out.push(OutputInfo {
            name,
            x: item["x"].as_i64().unwrap_or(0) as i32,
            y: item["y"].as_i64().unwrap_or(0) as i32,
            width: item["width"].as_u64().unwrap_or(0) as u32,
            height: item["height"].as_u64().unwrap_or(0) as u32,
            scale: item["scale"].as_f64().unwrap_or(1.0),
            focused: item["focused"].as_bool().unwrap_or(false),
            active: !item["disabled"].as_bool().unwrap_or(false),
        });
    }
    Ok(out)
}

pub fn parse_hyprland_windows(raw: &str) -> Result<Vec<WindowInfo>> {
    let list: Vec<Value> = serde_json::from_str(raw).context("invalid hyprctl clients JSON")?;
    let mut out = Vec::new();
    for item in list {
        let at = item["at"].as_array();
        let size = item["size"].as_array();
        let x = at
            .and_then(|a| a.first())
            .and_then(Value::as_i64)
            .unwrap_or(0) as i32;
        let y = at
            .and_then(|a| a.get(1))
            .and_then(Value::as_i64)
            .unwrap_or(0) as i32;
        let w = size
            .and_then(|a| a.first())
            .and_then(Value::as_i64)
            .unwrap_or(0) as i32;
        let h = size
            .and_then(|a| a.get(1))
            .and_then(Value::as_i64)
            .unwrap_or(0) as i32;
        let ws = item["workspace"]["name"]
            .as_str()
            .map(str::to_owned)
            .or_else(|| item["workspace"]["id"].as_i64().map(|id| id.to_string()))
            .unwrap_or_default();
        let focused = item["focusHistoryID"].as_i64() == Some(0);
        let mapped = item["mapped"].as_bool().unwrap_or(true);
        let hidden = item["hidden"].as_bool().unwrap_or(false);
        out.push(WindowInfo {
            id: item["address"].as_str().unwrap_or_default().to_owned(),
            app_id: item["class"]
                .as_str()
                .or_else(|| item["initialClass"].as_str())
                .unwrap_or_default()
                .to_owned(),
            title: item["title"].as_str().unwrap_or_default().to_owned(),
            pid: item["pid"].as_i64(),
            focused,
            visible: mapped && !hidden,
            workspace: ws,
            rect: Rect {
                x,
                y,
                width: w,
                height: h,
            },
        });
    }
    Ok(out)
}

pub fn parse_hyprland_workspace(raw: &str) -> Result<WorkspaceInfo> {
    let v: Value = serde_json::from_str(raw).context("invalid hyprctl activeworkspace JSON")?;
    Ok(WorkspaceInfo {
        id: v["id"].as_i64().unwrap_or(0),
        name: v["name"].as_str().unwrap_or_default().to_owned(),
        output: v["monitor"].as_str().unwrap_or_default().to_owned(),
        focused: true,
    })
}

pub fn parse_hyprland_cursorpos(raw: &str) -> Result<CursorPos> {
    let v: Value = serde_json::from_str(raw).context("invalid hyprctl cursorpos JSON")?;
    Ok(CursorPos {
        x: v["x"].as_i64().unwrap_or(0) as i32,
        y: v["y"].as_i64().unwrap_or(0) as i32,
    })
}

pub fn parse_sway_outputs(raw: &str) -> Result<Vec<OutputInfo>> {
    let list: Vec<Value> = serde_json::from_str(raw).context("invalid sway outputs JSON")?;
    let mut out = Vec::new();
    for item in list {
        let name = item["name"].as_str().unwrap_or_default().to_owned();
        if name.is_empty() {
            continue;
        }
        let mode = &item["current_mode"];
        let rect = &item["rect"];
        let width = mode["width"]
            .as_u64()
            .or_else(|| rect["width"].as_u64())
            .unwrap_or(0) as u32;
        let height = mode["height"]
            .as_u64()
            .or_else(|| rect["height"].as_u64())
            .unwrap_or(0) as u32;
        out.push(OutputInfo {
            name,
            x: rect["x"].as_i64().unwrap_or(0) as i32,
            y: rect["y"].as_i64().unwrap_or(0) as i32,
            width,
            height,
            scale: item["scale"].as_f64().unwrap_or(1.0),
            focused: item["focused"].as_bool().unwrap_or(false),
            active: item["active"].as_bool().unwrap_or(true),
        });
    }
    Ok(out)
}

pub fn parse_sway_windows(raw: &str) -> Result<Vec<WindowInfo>> {
    let root: Value = serde_json::from_str(raw).context("invalid sway tree JSON")?;
    let mut out = Vec::new();
    walk_sway_tree(&root, "", &mut out);
    Ok(out)
}

fn walk_sway_tree(node: &Value, current_ws: &str, out: &mut Vec<WindowInfo>) {
    let node_type = node["type"].as_str().unwrap_or_default();
    let ws = if node_type == "workspace" {
        node["name"].as_str().unwrap_or(current_ws)
    } else {
        current_ws
    };

    if ws != "__i3_scratch"
        && matches!(node_type, "con" | "floating_con")
        && node["pid"].as_i64().is_some()
    {
        let rect = &node["rect"];
        let w = rect["width"].as_i64().unwrap_or(0) as i32;
        let h = rect["height"].as_i64().unwrap_or(0) as i32;
        if w > 0 && h > 0 {
            let app_id = node["app_id"]
                .as_str()
                .or_else(|| node["window_properties"]["class"].as_str())
                .unwrap_or_default()
                .to_owned();
            let title = node["name"].as_str().unwrap_or_default().to_owned();
            out.push(WindowInfo {
                id: node["id"].as_i64().unwrap_or(0).to_string(),
                app_id,
                title,
                pid: node["pid"].as_i64(),
                focused: node["focused"].as_bool().unwrap_or(false),
                visible: node["visible"].as_bool().unwrap_or(true),
                workspace: ws.to_owned(),
                rect: Rect {
                    x: rect["x"].as_i64().unwrap_or(0) as i32,
                    y: rect["y"].as_i64().unwrap_or(0) as i32,
                    width: w,
                    height: h,
                },
            });
        }
    }

    for key in ["nodes", "floating_nodes"] {
        if let Some(children) = node[key].as_array() {
            for child in children {
                walk_sway_tree(child, ws, out);
            }
        }
    }
}

pub fn parse_sway_active_workspace(raw: &str) -> Result<WorkspaceInfo> {
    let list: Vec<Value> = serde_json::from_str(raw).context("invalid sway workspaces JSON")?;
    let ws = list
        .iter()
        .find(|w| w["focused"].as_bool().unwrap_or(false))
        .or_else(|| list.first())
        .ok_or_else(|| anyhow!("no Sway workspaces found"))?;
    Ok(WorkspaceInfo {
        id: ws["id"].as_i64().unwrap_or(0),
        name: ws["name"].as_str().unwrap_or_default().to_owned(),
        output: ws["output"].as_str().unwrap_or_default().to_owned(),
        focused: ws["focused"].as_bool().unwrap_or(false),
    })
}

pub fn parse_sway_seat_cursor(raw: &str) -> Option<CursorPos> {
    let list: Vec<Value> = serde_json::from_str(raw).ok()?;
    for seat in list {
        if let Some(cursor) = seat.get("cursor")
            && let (Some(x), Some(y)) = (cursor["x"].as_f64(), cursor["y"].as_f64())
        {
            return Some(CursorPos {
                x: x.round() as i32,
                y: y.round() as i32,
            });
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hyprland_ipc_json() {
        let monitors = r#"[{"name":"DP-1","x":0,"y":0,"width":2560,"height":1440,"scale":1.25,"focused":true,"disabled":false}]"#;
        let outs = parse_hyprland_outputs(monitors).unwrap();
        assert_eq!(outs.len(), 1);
        assert_eq!(outs[0].name, "DP-1");
        assert_eq!(outs[0].width, 2560);
        assert!(outs[0].focused);

        let clients = r#"[{"address":"0xabc","class":"firefox","title":"Docs","pid":42,"at":[10,20],"size":[1200,900],"workspace":{"id":2,"name":"2"},"focusHistoryID":0,"mapped":true,"hidden":false}]"#;
        let wins = parse_hyprland_windows(clients).unwrap();
        assert_eq!(wins.len(), 1);
        assert_eq!(wins[0].id, "0xabc");
        assert_eq!(wins[0].app_id, "firefox");
        assert!(wins[0].focused);

        let ws = parse_hyprland_workspace(r#"{"id":2,"name":"2","monitor":"DP-1"}"#).unwrap();
        assert_eq!(ws.name, "2");
        assert_eq!(ws.output, "DP-1");

        let cur = parse_hyprland_cursorpos(r#"{"x":321,"y":654}"#).unwrap();
        assert_eq!(cur, CursorPos { x: 321, y: 654 });
    }

    #[test]
    fn parses_sway_ipc_json() {
        let outputs = r#"[{"name":"HEADLESS-1","active":true,"focused":true,"scale":1.0,"rect":{"x":0,"y":0,"width":1440,"height":1080},"current_mode":{"width":1440,"height":1080,"refresh":60000}}]"#;
        let outs = parse_sway_outputs(outputs).unwrap();
        assert_eq!(outs.len(), 1);
        assert_eq!(outs[0].name, "HEADLESS-1");
        assert_eq!(outs[0].width, 1440);

        let workspaces = r#"[{"id":10,"name":"10","output":"HEADLESS-1","focused":true}]"#;
        let ws = parse_sway_active_workspace(workspaces).unwrap();
        assert_eq!(ws.name, "10");
        assert!(ws.focused);
    }
}
