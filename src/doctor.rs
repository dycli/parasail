//! Diagnostics command (`parasail doctor [--json]`): verifies Wayland display,
//! native capture protocol, virtual pointer/keyboard, compositor IPC, AT-SPI2,
//! evdev / cursor-deadband monitor, PipeWire + AEC3 nodes, and brain driver.

use serde::{Deserialize, Serialize};

use crate::brain::{DriverProbe, probe_driver};
use crate::config::Config;
use crate::runtime::atspi::AtspiClient;
use crate::runtime::audio::{PipeWireProbe, probe_pipewire};
use crate::runtime::capture::{CaptureBackend, CaptureProbe};
use crate::runtime::input::{InputBackend, InputProbe};
use crate::runtime::ipc::{CompositorKind, OutputInfo, WorkspaceInfo, detect_compositor};
use crate::safety::{EvdevProbe, probe_evdev};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompositorProbe {
    pub available: bool,
    pub kind: Option<CompositorKind>,
    pub outputs: Vec<OutputInfo>,
    pub active_workspace: Option<WorkspaceInfo>,
    pub window_count: usize,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AtspiProbe {
    pub available: bool,
    pub app_count: usize,
    pub apps: Vec<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoctorReport {
    pub wayland_display: Option<String>,
    pub hud_socket: String,
    pub capture: CaptureProbe,
    pub input: InputProbe,
    pub compositor: CompositorProbe,
    pub atspi: AtspiProbe,
    pub evdev: EvdevProbe,
    pub pipewire: PipeWireProbe,
    pub brain: DriverProbe,
    pub ready_for_headless: bool,
    pub ready_for_voice_drive: bool,
}

pub async fn run_doctor(config: &Config) -> DoctorReport {
    let wayland_display = config
        .wayland_display
        .clone()
        .or_else(|| std::env::var("WAYLAND_DISPLAY").ok());

    let capture = CaptureBackend::probe(wayland_display.as_deref());
    let input = InputBackend::probe(wayland_display.as_deref());

    let compositor = match detect_compositor(wayland_display.clone(), config.sway_sock.clone()) {
        Ok(ipc) => {
            let outputs = ipc.list_outputs().unwrap_or_default();
            let active_workspace = ipc.active_workspace().ok();
            let window_count = ipc.list_windows().map(|w| w.len()).unwrap_or(0);
            CompositorProbe {
                available: true,
                kind: Some(ipc.kind()),
                outputs,
                active_workspace,
                window_count,
                error: None,
            }
        }
        Err(e) => CompositorProbe {
            available: false,
            kind: None,
            outputs: Vec::new(),
            active_workspace: None,
            window_count: 0,
            error: Some(e.to_string()),
        },
    };

    let atspi = match AtspiClient::connect().await {
        Ok(client) => match client.list_apps().await {
            Ok(apps) => AtspiProbe {
                available: true,
                app_count: apps.len(),
                apps: apps.into_iter().map(|a| a.name).collect(),
                error: None,
            },
            Err(e) => AtspiProbe {
                available: true,
                app_count: 0,
                apps: Vec::new(),
                error: Some(e.to_string()),
            },
        },
        Err(e) => AtspiProbe {
            available: false,
            app_count: 0,
            apps: Vec::new(),
            error: Some(e.to_string()),
        },
    };

    let evdev = probe_evdev();
    let pipewire = probe_pipewire(&config.aec_source, &config.aec_sink);
    let brain = probe_driver(
        config.driver,
        config.model.as_deref(),
        config.endpoint.as_deref(),
        config.modular_provider,
    );

    let ready_for_headless = capture.wayland_connected
        && capture.preferred_protocol.is_some()
        && input.virtual_pointer
        && input.virtual_keyboard
        && compositor.available;

    let ready_for_voice_drive =
        ready_for_headless && pipewire.pw_cat_available && brain.credentials_present;

    DoctorReport {
        wayland_display,
        hud_socket: config.resolved_hud_socket().display().to_string(),
        capture,
        input,
        compositor,
        atspi,
        evdev,
        pipewire,
        brain,
        ready_for_headless,
        ready_for_voice_drive,
    }
}

pub fn format_doctor_human(r: &DoctorReport) -> String {
    let mut s = String::new();
    s.push_str("parasail doctor\n");
    s.push_str(&format!(
        "  wayland_display : {}\n",
        r.wayland_display.as_deref().unwrap_or("<unset>")
    ));
    s.push_str(&format!(
        "  capture         : {} (ext={} wlr={} outputs={:?})\n",
        r.capture
            .preferred_protocol
            .map(|p| p.to_string())
            .unwrap_or_else(|| "unavailable".into()),
        r.capture.ext_image_copy_capture,
        r.capture.wlr_screencopy,
        r.capture.outputs
    ));
    s.push_str(&format!(
        "  virtual_input   : pointer={} keyboard={} wtype={}\n",
        r.input.virtual_pointer, r.input.virtual_keyboard, r.input.wtype_available
    ));
    s.push_str(&format!(
        "  compositor_ipc  : {} (outputs={} windows={})\n",
        r.compositor
            .kind
            .map(|k| k.to_string())
            .unwrap_or_else(|| "unavailable".into()),
        r.compositor.outputs.len(),
        r.compositor.window_count
    ));
    s.push_str(&format!(
        "  at-spi2         : available={} apps={}\n",
        r.atspi.available, r.atspi.app_count
    ));
    s.push_str(&format!(
        "  safety_monitor  : {} (readable_evdev={}/{})\n",
        r.evdev.monitor_mode, r.evdev.readable_devices, r.evdev.total_devices
    ));
    s.push_str(&format!(
        "  pipewire        : pw_cat={} aec_source={} ({}) aec_sink={} ({})\n",
        r.pipewire.pw_cat_available,
        r.pipewire.aec_source_detected,
        r.pipewire.aec_source_name,
        r.pipewire.aec_sink_detected,
        r.pipewire.aec_sink_name
    ));
    s.push_str(&format!(
        "  brain_driver    : {} model={} creds={} ({})\n",
        r.brain.driver, r.brain.model, r.brain.credentials_present, r.brain.credential_source
    ));
    s.push_str(&format!("  hud_socket      : {}\n", r.hud_socket));
    s.push_str(&format!(
        "  ready           : headless={} voice_drive={}\n",
        r.ready_for_headless, r.ready_for_voice_drive
    ));
    s
}
