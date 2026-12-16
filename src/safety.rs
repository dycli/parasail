//! Hard local safety kernel: enforces Guide/Drive/Autonomous modes, physical
//! evdev takeover & double-Esc emergency stop (with cursor deadband fallback),
//! destructive action classification, and local-HUD-only confirmation gating.

use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::runtime::ipc::CursorPos;

// Linux input event constants (<linux/input-event-codes.h>)
pub const EV_KEY: u16 = 0x01;
pub const EV_REL: u16 = 0x02;
pub const EV_ABS: u16 = 0x03;
pub const KEY_ESC: u16 = 1;
pub const DOUBLE_ESC_WINDOW: Duration = Duration::from_millis(600);
pub const CURSOR_DEADBAND_PX: i32 = 24;

static CONFIRM_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum SafetyMode {
    /// Strictly read-only: rejects ALL pointer and keyboard input actions.
    Guide,
    /// Active cursor/keyboard with physical takeover monitor + local confirm gate.
    Drive,
    /// Headless Sway automation: skips physical evdev takeover, keeps emergency
    /// stop and optional destructive confirmation gate.
    Autonomous,
}

impl std::fmt::Display for SafetyMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Guide => write!(f, "guide"),
            Self::Drive => write!(f, "drive"),
            Self::Autonomous => write!(f, "autonomous"),
        }
    }
}

impl FromStr for SafetyMode {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "guide" => Ok(Self::Guide),
            "drive" => Ok(Self::Drive),
            "autonomous" => Ok(Self::Autonomous),
            other => Err(format!(
                "invalid safety mode '{other}' (expected guide, drive, or autonomous)"
            )),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PendingConfirm {
    pub id: String,
    pub action: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum SafetyState {
    Idle,
    Running,
    Paused,
    Reviewing(PendingConfirm),
    Terminated,
}

impl SafetyState {
    pub fn wire_name(&self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Running => "running",
            Self::Paused => "paused",
            Self::Reviewing(_) => "reviewing",
            Self::Terminated => "terminated",
        }
    }
}

#[derive(Debug, Clone)]
pub enum ActionKind {
    Click {
        x: i32,
        y: i32,
        context: Option<String>,
    },
    DoubleClick {
        x: i32,
        y: i32,
        context: Option<String>,
    },
    RightClick {
        x: i32,
        y: i32,
        context: Option<String>,
    },
    Drag {
        x1: i32,
        y1: i32,
        x2: i32,
        y2: i32,
    },
    Scroll {
        dx: i32,
        dy: i32,
    },
    TypeText {
        text: String,
    },
    Hotkey {
        chord: String,
    },
    FocusWindow {
        query: String,
    },
    ReadOnly {
        name: String,
    },
}

impl ActionKind {
    pub fn is_input_action(&self) -> bool {
        matches!(
            self,
            Self::Click { .. }
                | Self::DoubleClick { .. }
                | Self::RightClick { .. }
                | Self::Drag { .. }
                | Self::Scroll { .. }
                | Self::TypeText { .. }
                | Self::Hotkey { .. }
        )
    }

    pub fn summary(&self) -> String {
        match self {
            Self::Click { x, y, context } => match context {
                Some(ctx) => format!("click ({x},{y}) [{ctx}]"),
                None => format!("click ({x},{y})"),
            },
            Self::DoubleClick { x, y, context } => match context {
                Some(ctx) => format!("double_click ({x},{y}) [{ctx}]"),
                None => format!("double_click ({x},{y})"),
            },
            Self::RightClick { x, y, context } => match context {
                Some(ctx) => format!("right_click ({x},{y}) [{ctx}]"),
                None => format!("right_click ({x},{y})"),
            },
            Self::Drag { x1, y1, x2, y2 } => format!("drag ({x1},{y1})->({x2},{y2})"),
            Self::Scroll { dx, dy } => format!("scroll ({dx},{dy})"),
            Self::TypeText { text } => {
                let preview: String = text.chars().take(48).collect();
                format!("type_text \"{preview}\"")
            }
            Self::Hotkey { chord } => format!("hotkey \"{chord}\""),
            Self::FocusWindow { query } => format!("focus_window \"{query}\""),
            Self::ReadOnly { name } => name.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SafetyDecision {
    Allow,
    Deny(String),
    RequireConfirm(PendingConfirm),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhysicalSignal {
    None,
    Takeover,
    EmergencyStop,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvdevProbe {
    pub readable_devices: usize,
    pub total_devices: usize,
    pub monitor_mode: String,
}

/// Core local safety state machine.
#[derive(Debug, Clone)]
pub struct SafetyKernel {
    pub mode: SafetyMode,
    pub state: SafetyState,
    pub confirm_destructive: bool,
    approved_once: Option<String>,
    last_esc_press: Option<Instant>,
    last_commanded_cursor: Option<(CursorPos, Instant)>,
}

impl SafetyKernel {
    pub fn new(mode: SafetyMode, confirm_destructive: bool) -> Self {
        Self {
            mode,
            state: SafetyState::Running,
            confirm_destructive,
            approved_once: None,
            last_esc_press: None,
            last_commanded_cursor: None,
        }
    }

    pub fn set_mode(&mut self, mode: SafetyMode) {
        self.mode = mode;
    }

    pub fn toggle_mode(&mut self) -> SafetyMode {
        self.mode = match self.mode {
            SafetyMode::Guide => SafetyMode::Drive,
            SafetyMode::Drive => SafetyMode::Guide,
            SafetyMode::Autonomous => SafetyMode::Guide,
        };
        self.mode
    }

    pub fn pause(&mut self) {
        if self.state != SafetyState::Terminated {
            self.state = SafetyState::Paused;
        }
    }

    pub fn resume(&mut self) {
        if matches!(self.state, SafetyState::Paused | SafetyState::Idle) {
            self.state = SafetyState::Running;
        }
    }

    pub fn terminate(&mut self) {
        self.state = SafetyState::Terminated;
        self.approved_once = None;
    }

    pub fn record_commanded_cursor(&mut self, x: i32, y: i32) {
        self.last_commanded_cursor = Some((CursorPos { x, y }, Instant::now()));
    }

    /// Evaluates whether an action is permitted right now under the active
    /// safety mode, state, and destructive-action policy.
    pub fn evaluate(
        &mut self,
        action: &ActionKind,
        focused_window_title: Option<&str>,
        focused_app_id: Option<&str>,
    ) -> SafetyDecision {
        if !action.is_input_action() {
            if self.state == SafetyState::Terminated {
                return SafetyDecision::Deny("session is terminated".to_owned());
            }
            return SafetyDecision::Allow;
        }

        if self.mode == SafetyMode::Guide {
            return SafetyDecision::Deny(
                "guide mode is strictly read-only: all pointer and keyboard actions are blocked"
                    .to_owned(),
            );
        }

        match &self.state {
            SafetyState::Terminated => {
                return SafetyDecision::Deny(
                    "session is terminated (emergency stop active)".to_owned(),
                );
            }
            SafetyState::Paused => {
                return SafetyDecision::Deny(
                    "session is paused (human takeover or manual pause); resume locally to continue"
                        .to_owned(),
                );
            }
            SafetyState::Idle => {
                return SafetyDecision::Deny("session is idle".to_owned());
            }
            SafetyState::Reviewing(pending) => {
                return SafetyDecision::Deny(format!(
                    "awaiting local HUD confirmation for pending action '{}' ({})",
                    pending.id, pending.action
                ));
            }
            SafetyState::Running => {}
        }

        let should_gate = self.mode == SafetyMode::Drive || self.confirm_destructive;
        if should_gate
            && let Some(reason) = classify_destructive(action, focused_window_title, focused_app_id)
        {
            let summary = action.summary();
            if self.approved_once.as_deref() == Some(summary.as_str()) {
                self.approved_once = None;
                return SafetyDecision::Allow;
            }
            let id = format!("cfm-{}", CONFIRM_SEQ.fetch_add(1, Ordering::Relaxed));
            let pending = PendingConfirm {
                id,
                action: summary,
                reason,
            };
            self.state = SafetyState::Reviewing(pending.clone());
            return SafetyDecision::RequireConfirm(pending);
        }

        SafetyDecision::Allow
    }

    /// Local-HUD-only confirmation resolution. NEVER wire this to MCP or model
    /// tool calls!
    pub fn confirm_local(&mut self, id: &str) -> Result<PendingConfirm, String> {
        match &self.state {
            SafetyState::Reviewing(pending) if pending.id == id => {
                let approved = pending.clone();
                self.approved_once = Some(approved.action.clone());
                self.state = SafetyState::Running;
                Ok(approved)
            }
            SafetyState::Reviewing(pending) => Err(format!(
                "confirm id mismatch: expected '{}', got '{id}'",
                pending.id
            )),
            _ => Err("no action is currently awaiting confirmation".to_owned()),
        }
    }

    /// Local-HUD-only cancellation of a pending confirmation.
    pub fn cancel_local(&mut self, id: &str) -> Result<PendingConfirm, String> {
        match &self.state {
            SafetyState::Reviewing(pending) if pending.id == id || id.is_empty() => {
                let cancelled = pending.clone();
                self.approved_once = None;
                self.state = SafetyState::Running;
                Ok(cancelled)
            }
            SafetyState::Reviewing(pending) => Err(format!(
                "cancel id mismatch: expected '{}', got '{id}'",
                pending.id
            )),
            _ => Err("no action is currently awaiting confirmation".to_owned()),
        }
    }

    /// Processes a single physical Linux evdev event (`EV_REL`, `EV_ABS`,
    /// `EV_KEY`). Synthetic Wayland virtual pointer/keyboard events never pass
    /// through kernel `/dev/input/event*`, so zero false positives occur.
    pub fn process_evdev_event(
        &mut self,
        ev_type: u16,
        ev_code: u16,
        ev_value: i32,
        now: Instant,
    ) -> PhysicalSignal {
        // Double-Esc (KEY_ESC press twice within 600 ms) is ALWAYS an emergency stop.
        if ev_type == EV_KEY && ev_code == KEY_ESC && ev_value == 1 {
            if let Some(prev) = self.last_esc_press
                && now.duration_since(prev) <= DOUBLE_ESC_WINDOW
            {
                self.last_esc_press = None;
                self.terminate();
                return PhysicalSignal::EmergencyStop;
            }
            self.last_esc_press = Some(now);
            if self.mode == SafetyMode::Drive && self.state == SafetyState::Running {
                self.pause();
                return PhysicalSignal::Takeover;
            }
            return PhysicalSignal::None;
        }

        // Physical takeover applies in Drive mode when actively running.
        if self.mode != SafetyMode::Drive || self.state != SafetyState::Running {
            return PhysicalSignal::None;
        }

        let is_physical_activity = match ev_type {
            EV_REL | EV_ABS => ev_value != 0,
            EV_KEY => ev_value == 1,
            _ => false,
        };
        if is_physical_activity {
            self.pause();
            PhysicalSignal::Takeover
        } else {
            PhysicalSignal::None
        }
    }

    /// Deadband fallback when `/dev/input/event*` is not readable: compares
    /// observed compositor cursor position against the last commanded position
    /// and pauses if moved > 24 px.
    pub fn check_cursor_deadband(&mut self, observed: CursorPos, now: Instant) -> PhysicalSignal {
        if self.mode != SafetyMode::Drive || self.state != SafetyState::Running {
            return PhysicalSignal::None;
        }
        let Some((last, ts)) = self.last_commanded_cursor else {
            return PhysicalSignal::None;
        };
        // Short settling window right after synthetic motion.
        if now.duration_since(ts) < Duration::from_millis(80) {
            return PhysicalSignal::None;
        }
        let dx = (observed.x - last.x).abs();
        let dy = (observed.y - last.y).abs();
        if dx > CURSOR_DEADBAND_PX || dy > CURSOR_DEADBAND_PX {
            self.pause();
            return PhysicalSignal::Takeover;
        }
        PhysicalSignal::None
    }
}

/// Classifies whether an action is potentially destructive or sensitive based
/// on typed commands, hotkeys, click context, and focused window/app cues.
pub fn classify_destructive(
    action: &ActionKind,
    focused_window_title: Option<&str>,
    focused_app_id: Option<&str>,
) -> Option<String> {
    let win_lower = focused_window_title
        .unwrap_or_default()
        .to_ascii_lowercase();
    let app_lower = focused_app_id.unwrap_or_default().to_ascii_lowercase();

    // Password managers & credential vaults always require confirmation for input.
    const PASSWORD_MANAGERS: &[&str] = &[
        "keepassxc",
        "keepass",
        "bitwarden",
        "1password",
        "lastpass",
        "passbolt",
        "proton pass",
        "gnome-keyring",
        "seahorse",
    ];
    for pm in PASSWORD_MANAGERS {
        if app_lower.contains(pm) || win_lower.contains(pm) {
            return Some(format!("input targeting password manager '{pm}'"));
        }
    }

    match action {
        ActionKind::TypeText { text } => {
            let lower = text.to_ascii_lowercase();
            const DANGEROUS_TEXT: &[(&str, &str)] = &[
                ("rm -rf", "destructive recursive delete command (rm -rf)"),
                ("rm -fr", "destructive recursive delete command (rm -fr)"),
                ("sudo ", "privileged sudo command"),
                ("mkfs", "filesystem formatting command (mkfs)"),
                ("dd if=", "raw disk write command (dd if=)"),
                ("shutdown", "system shutdown command"),
                ("reboot", "system reboot command"),
                ("poweroff", "system poweroff command"),
                ("wipefs", "disk wipe command (wipefs)"),
                ("chmod -r 777", "recursive permissive chmod"),
                ("drop database", "SQL DROP DATABASE statement"),
                ("drop table", "SQL DROP TABLE statement"),
            ];
            for (needle, reason) in DANGEROUS_TEXT {
                if lower.contains(needle) {
                    return Some((*reason).to_owned());
                }
            }
            if lower.contains("curl ") && (lower.contains("| sh") || lower.contains("| bash")) {
                return Some("remote script execution via curl pipe".to_owned());
            }
        }
        ActionKind::Hotkey { chord } => {
            let norm: String = chord
                .to_ascii_lowercase()
                .chars()
                .filter(|c| !c.is_whitespace())
                .collect();
            if norm == "ctrl+shift+del"
                || norm == "ctrl+shift+delete"
                || norm == "control+shift+del"
                || norm == "control+shift+delete"
            {
                return Some("destructive shortcut Ctrl+Shift+Del".to_owned());
            }
            if norm == "ctrl+alt+del" || norm == "ctrl+alt+delete" {
                return Some("system reset shortcut Ctrl+Alt+Del".to_owned());
            }
        }
        ActionKind::Click { context, .. }
        | ActionKind::DoubleClick { context, .. }
        | ActionKind::RightClick { context, .. } => {
            let combined = format!(
                "{} {}",
                context.as_deref().unwrap_or_default().to_ascii_lowercase(),
                win_lower
            );
            const SENSITIVE_CUES: &[(&str, &str)] = &[
                ("checkout", "financial checkout action"),
                ("place order", "purchase confirmation action"),
                ("complete purchase", "purchase confirmation action"),
                ("buy now", "purchase action"),
                ("send money", "money transfer action"),
                ("wire transfer", "wire transfer action"),
                ("confirm payment", "payment confirmation action"),
                ("pay now", "payment action"),
                ("permanently delete", "permanent deletion action"),
                ("delete account", "account deletion action"),
                ("delete repository", "repository deletion action"),
                ("factory reset", "factory reset action"),
            ];
            for (needle, reason) in SENSITIVE_CUES {
                if combined.contains(needle) {
                    return Some((*reason).to_owned());
                }
            }
        }
        _ => {}
    }

    None
}

/// Non-blocking Linux `/dev/input/event*` reader watching raw kernel
/// `libc::input_event` structs.
pub struct EvdevMonitor {
    files: Vec<File>,
}

impl EvdevMonitor {
    pub fn open_all() -> Self {
        let mut files = Vec::new();
        if let Ok(entries) = std::fs::read_dir("/dev/input") {
            for entry in entries.flatten() {
                let name = entry.file_name();
                if !name.to_string_lossy().starts_with("event") {
                    continue;
                }
                let path: PathBuf = entry.path();
                if let Ok(f) = OpenOptions::new()
                    .read(true)
                    .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC)
                    .open(&path)
                {
                    files.push(f);
                }
            }
        }
        Self { files }
    }

    pub fn is_active(&self) -> bool {
        !self.files.is_empty()
    }

    pub fn device_count(&self) -> usize {
        self.files.len()
    }

    /// Drains all available non-blocking kernel `input_event` structs from
    /// open `/dev/input/event*` descriptors and feeds them into `kernel`.
    pub fn poll(&self, kernel: &mut SafetyKernel) -> PhysicalSignal {
        let mut strongest = PhysicalSignal::None;
        let now = Instant::now();
        let ev_size = std::mem::size_of::<libc::input_event>();
        let mut raw = [0u8; 64];

        for file in &self.files {
            let fd = file.as_raw_fd();
            loop {
                let n = unsafe { libc::read(fd, raw.as_mut_ptr().cast(), ev_size) };
                if n != ev_size as isize {
                    break;
                }
                let ev: libc::input_event =
                    unsafe { std::ptr::read_unaligned(raw.as_ptr().cast()) };
                let sig = kernel.process_evdev_event(ev.type_, ev.code, ev.value, now);
                if sig == PhysicalSignal::EmergencyStop {
                    return PhysicalSignal::EmergencyStop;
                }
                if sig == PhysicalSignal::Takeover {
                    strongest = PhysicalSignal::Takeover;
                }
            }
        }
        strongest
    }
}

pub fn probe_evdev() -> EvdevProbe {
    let mut total = 0usize;
    let mut readable = 0usize;
    if let Ok(entries) = std::fs::read_dir("/dev/input") {
        for entry in entries.flatten() {
            let name = entry.file_name();
            if !name.to_string_lossy().starts_with("event") {
                continue;
            }
            total += 1;
            if OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC)
                .open(entry.path())
                .is_ok()
            {
                readable += 1;
            }
        }
    }
    let monitor_mode = if readable > 0 {
        "evdev".to_owned()
    } else {
        "cursor-deadband-fallback".to_owned()
    };
    EvdevProbe {
        readable_devices: readable,
        total_devices: total,
        monitor_mode,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guide_mode_blocks_all_input_actions() {
        let mut kernel = SafetyKernel::new(SafetyMode::Guide, true);
        let actions = [
            ActionKind::Click {
                x: 100,
                y: 100,
                context: None,
            },
            ActionKind::DoubleClick {
                x: 100,
                y: 100,
                context: None,
            },
            ActionKind::RightClick {
                x: 100,
                y: 100,
                context: None,
            },
            ActionKind::Drag {
                x1: 0,
                y1: 0,
                x2: 10,
                y2: 10,
            },
            ActionKind::Scroll { dx: 0, dy: 3 },
            ActionKind::TypeText {
                text: "hello".into(),
            },
            ActionKind::Hotkey {
                chord: "ctrl+c".into(),
            },
        ];
        for action in &actions {
            assert!(
                matches!(kernel.evaluate(action, None, None), SafetyDecision::Deny(_)),
                "guide mode must deny {:?}",
                action
            );
        }
        // Read-only actions remain allowed.
        assert_eq!(
            kernel.evaluate(
                &ActionKind::ReadOnly {
                    name: "annotate".into()
                },
                None,
                None
            ),
            SafetyDecision::Allow
        );
    }

    #[test]
    fn drive_mode_pauses_on_physical_evdev_and_stops_on_double_esc() {
        let mut kernel = SafetyKernel::new(SafetyMode::Drive, true);
        let t0 = Instant::now();
        let sig = kernel.process_evdev_event(EV_REL, 0, 5, t0);
        assert_eq!(sig, PhysicalSignal::Takeover);
        assert_eq!(kernel.state, SafetyState::Paused);

        // Input denied while paused.
        let click = ActionKind::Click {
            x: 50,
            y: 50,
            context: None,
        };
        assert!(matches!(
            kernel.evaluate(&click, None, None),
            SafetyDecision::Deny(_)
        ));

        kernel.resume();
        assert_eq!(kernel.state, SafetyState::Running);

        // Double-Esc within 600ms terminates immediately.
        let t1 = t0 + Duration::from_secs(1);
        let _ = kernel.process_evdev_event(EV_KEY, KEY_ESC, 1, t1);
        let sig2 = kernel.process_evdev_event(EV_KEY, KEY_ESC, 1, t1 + Duration::from_millis(200));
        assert_eq!(sig2, PhysicalSignal::EmergencyStop);
        assert_eq!(kernel.state, SafetyState::Terminated);
        // Resume cannot revive a Terminated session.
        kernel.resume();
        assert_eq!(kernel.state, SafetyState::Terminated);
    }

    #[test]
    fn destructive_action_requires_local_confirm_only() {
        let mut kernel = SafetyKernel::new(SafetyMode::Drive, true);
        let danger = ActionKind::TypeText {
            text: "rm -rf /tmp/data".into(),
        };
        let decision = kernel.evaluate(&danger, Some("Terminal"), Some("foot"));
        let pending = match decision {
            SafetyDecision::RequireConfirm(p) => p,
            other => panic!("expected RequireConfirm, got {other:?}"),
        };
        assert_eq!(kernel.state, SafetyState::Reviewing(pending.clone()));

        // Re-submitting any input action while Reviewing is denied (cannot bypass).
        assert!(matches!(
            kernel.evaluate(&danger, Some("Terminal"), Some("foot")),
            SafetyDecision::Deny(_)
        ));
        assert!(kernel.confirm_local("wrong-id").is_err());

        // Only local HUD confirmation with exact id unlocks the pending action once.
        kernel.confirm_local(&pending.id).unwrap();
        assert_eq!(kernel.state, SafetyState::Running);
        assert_eq!(
            kernel.evaluate(&danger, Some("Terminal"), Some("foot")),
            SafetyDecision::Allow
        );
        // Second execution of same destructive action requires fresh confirmation.
        assert!(matches!(
            kernel.evaluate(&danger, Some("Terminal"), Some("foot")),
            SafetyDecision::RequireConfirm(_)
        ));
    }

    #[test]
    fn classifies_password_managers_hotkeys_and_checkout_cues() {
        let click = ActionKind::Click {
            x: 10,
            y: 10,
            context: Some("Buy Now button".into()),
        };
        assert!(classify_destructive(&click, Some("Store"), Some("firefox")).is_some());

        let harmless_click = ActionKind::Click {
            x: 10,
            y: 10,
            context: Some("Next".into()),
        };
        assert!(
            classify_destructive(&harmless_click, Some("KeePassXC"), Some("keepassxc")).is_some()
        );
        assert!(classify_destructive(&harmless_click, Some("Docs"), Some("firefox")).is_none());

        let hotkey = ActionKind::Hotkey {
            chord: "Ctrl+Shift+Del".into(),
        };
        assert!(classify_destructive(&hotkey, None, None).is_some());
    }

    #[test]
    fn cursor_deadband_fallback_pauses_when_moved_far() {
        let mut kernel = SafetyKernel::new(SafetyMode::Drive, true);
        kernel.record_commanded_cursor(500, 500);
        let later = Instant::now() + Duration::from_millis(200);
        assert_eq!(
            kernel.check_cursor_deadband(CursorPos { x: 510, y: 505 }, later),
            PhysicalSignal::None
        );
        assert_eq!(
            kernel.check_cursor_deadband(CursorPos { x: 600, y: 500 }, later),
            PhysicalSignal::Takeover
        );
        assert_eq!(kernel.state, SafetyState::Paused);
    }
}
