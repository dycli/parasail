//! Native Wayland virtual pointer (`zwlr_virtual_pointer_manager_v1`) and
//! virtual keyboard (`zwp_virtual_keyboard_manager_v1`) with embedded US
//! QWERTY XKB keymap and automatic `wtype` fallback strictly for non-ASCII
//! Unicode text.

use std::collections::HashSet;
use std::ffi::CString;
use std::fs::File;
use std::io::Write;
use std::os::fd::{AsFd, FromRawFd, OwnedFd};
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use wayland_client::globals::{GlobalListContents, registry_queue_init};
use wayland_client::protocol::{wl_output, wl_pointer, wl_registry, wl_seat};
use wayland_client::{Connection, Dispatch, EventQueue, QueueHandle};
use wayland_protocols_misc::zwp_virtual_keyboard_v1::client::{
    zwp_virtual_keyboard_manager_v1, zwp_virtual_keyboard_v1,
};
use wayland_protocols_wlr::virtual_pointer::v1::client::{
    zwlr_virtual_pointer_manager_v1, zwlr_virtual_pointer_v1,
};

use crate::runtime::capture::connect_wayland;

// Linux input-event-codes.h pointer buttons
pub const BTN_LEFT: u32 = 0x110;
pub const BTN_RIGHT: u32 = 0x111;
pub const BTN_MIDDLE: u32 = 0x112;

// XKB modifier masks (matching our embedded US QWERTY keymap)
pub const MOD_SHIFT: u32 = 1 << 0;
pub const MOD_CTRL: u32 = 1 << 2;
pub const MOD_ALT: u32 = 1 << 3;
pub const MOD_SUPER: u32 = 1 << 6;

const KEY_STATE_RELEASED: u32 = 0;
const KEY_STATE_PRESSED: u32 = 1;
const XKB_KEYMAP_FORMAT_V1: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InputProbe {
    pub wayland_connected: bool,
    pub virtual_pointer: bool,
    pub virtual_keyboard: bool,
    pub wtype_available: bool,
    pub error: Option<String>,
}

struct InputState;

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for InputState {
    fn event(
        _state: &mut Self,
        _proxy: &wl_registry::WlRegistry,
        _event: wl_registry::Event,
        _data: &GlobalListContents,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wl_seat::WlSeat, ()> for InputState {
    fn event(
        _state: &mut Self,
        _proxy: &wl_seat::WlSeat,
        _event: wl_seat::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wl_output::WlOutput, ()> for InputState {
    fn event(
        _state: &mut Self,
        _proxy: &wl_output::WlOutput,
        _event: wl_output::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1, ()> for InputState {
    fn event(
        _state: &mut Self,
        _proxy: &zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1,
        _event: zwlr_virtual_pointer_manager_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1, ()> for InputState {
    fn event(
        _state: &mut Self,
        _proxy: &zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1,
        _event: zwlr_virtual_pointer_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<zwp_virtual_keyboard_manager_v1::ZwpVirtualKeyboardManagerV1, ()> for InputState {
    fn event(
        _state: &mut Self,
        _proxy: &zwp_virtual_keyboard_manager_v1::ZwpVirtualKeyboardManagerV1,
        _event: zwp_virtual_keyboard_manager_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1, ()> for InputState {
    fn event(
        _state: &mut Self,
        _proxy: &zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1,
        _event: zwp_virtual_keyboard_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

pub struct InputBackend {
    _conn: Connection,
    queue: EventQueue<InputState>,
    state: InputState,
    pointer: Option<zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1>,
    keyboard: Option<zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1>,
    wayland_display: Option<String>,
    start: Instant,
    pressed_buttons: HashSet<u32>,
    pressed_keys: HashSet<u32>,
    active_mods: u32,
}

impl InputBackend {
    pub fn connect(wayland_display: Option<String>) -> Result<Self> {
        let conn = connect_wayland(wayland_display.as_deref())?;
        let (globals, mut queue) =
            registry_queue_init::<InputState>(&conn).context("Wayland registry init failed")?;
        let qh = queue.handle();
        let mut state = InputState;

        let seat: wl_seat::WlSeat = globals
            .bind(&qh, 1..=7, ())
            .context("compositor does not advertise wl_seat")?;

        let ptr_mgr: Option<zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1> =
            globals.bind(&qh, 1..=2, ()).ok();
        let kbd_mgr: Option<zwp_virtual_keyboard_manager_v1::ZwpVirtualKeyboardManagerV1> =
            globals.bind(&qh, 1..=1, ()).ok();

        let pointer = ptr_mgr.map(|m| m.create_virtual_pointer(Some(&seat), &qh, ()));
        let keyboard = kbd_mgr.map(|m| m.create_virtual_keyboard(&seat, &qh, ()));

        if let Some(ref kb) = keyboard {
            upload_keymap(kb)?;
        }

        queue
            .roundtrip(&mut state)
            .context("Wayland virtual input roundtrip failed")?;

        Ok(Self {
            _conn: conn,
            queue,
            state,
            pointer,
            keyboard,
            wayland_display,
            start: Instant::now(),
            pressed_buttons: HashSet::new(),
            pressed_keys: HashSet::new(),
            active_mods: 0,
        })
    }

    pub fn probe(wayland_display: Option<&str>) -> InputProbe {
        let wtype_available = Command::new("wtype").arg("--help").output().is_ok();
        match Self::connect(wayland_display.map(str::to_owned)) {
            Ok(backend) => InputProbe {
                wayland_connected: true,
                virtual_pointer: backend.pointer.is_some(),
                virtual_keyboard: backend.keyboard.is_some(),
                wtype_available,
                error: None,
            },
            Err(e) => InputProbe {
                wayland_connected: false,
                virtual_pointer: false,
                virtual_keyboard: false,
                wtype_available,
                error: Some(e.to_string()),
            },
        }
    }

    fn timestamp_ms(&self) -> u32 {
        (self.start.elapsed().as_millis() as u64 & 0xffff_ffff) as u32
    }

    fn roundtrip(&mut self) -> Result<()> {
        self.queue
            .roundtrip(&mut self.state)
            .context("Wayland input roundtrip failed")?;
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        self.queue.flush().context("Wayland input flush failed")?;
        Ok(())
    }

    fn ptr(&self) -> Result<&zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1> {
        self.pointer
            .as_ref()
            .ok_or_else(|| anyhow!("zwlr_virtual_pointer_manager_v1 is not available"))
    }

    fn kbd(&self) -> Result<&zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1> {
        self.keyboard
            .as_ref()
            .ok_or_else(|| anyhow!("zwp_virtual_keyboard_manager_v1 is not available"))
    }

    pub fn move_abs(&mut self, x: i32, y: i32, out_w: u32, out_h: u32) -> Result<()> {
        let ts = self.timestamp_ms();
        let cx = x.clamp(0, out_w.saturating_sub(1) as i32) as u32;
        let cy = y.clamp(0, out_h.saturating_sub(1) as i32) as u32;
        let ptr = self.ptr()?;
        ptr.motion_absolute(ts, cx, cy, out_w.max(1), out_h.max(1));
        ptr.frame();
        self.roundtrip()
    }

    fn button(&mut self, button: u32, pressed: bool) -> Result<()> {
        let ts = self.timestamp_ms();
        let state = if pressed {
            wl_pointer::ButtonState::Pressed
        } else {
            wl_pointer::ButtonState::Released
        };
        let ptr = self.ptr()?;
        ptr.button(ts, button, state);
        ptr.frame();
        if pressed {
            self.pressed_buttons.insert(button);
        } else {
            self.pressed_buttons.remove(&button);
        }
        self.roundtrip()
    }

    pub fn click(&mut self, x: i32, y: i32, out_w: u32, out_h: u32) -> Result<()> {
        self.click_button(x, y, out_w, out_h, BTN_LEFT, 1)
    }

    pub fn double_click(&mut self, x: i32, y: i32, out_w: u32, out_h: u32) -> Result<()> {
        self.click_button(x, y, out_w, out_h, BTN_LEFT, 2)
    }

    pub fn right_click(&mut self, x: i32, y: i32, out_w: u32, out_h: u32) -> Result<()> {
        self.click_button(x, y, out_w, out_h, BTN_RIGHT, 1)
    }

    fn click_button(
        &mut self,
        x: i32,
        y: i32,
        out_w: u32,
        out_h: u32,
        button: u32,
        count: u32,
    ) -> Result<()> {
        self.move_abs(x, y, out_w, out_h)?;
        thread::sleep(Duration::from_millis(4));
        for i in 0..count.max(1) {
            if i > 0 {
                thread::sleep(Duration::from_millis(30));
            }
            self.button(button, true)?;
            thread::sleep(Duration::from_millis(6));
            self.button(button, false)?;
        }
        Ok(())
    }

    pub fn drag(
        &mut self,
        x1: i32,
        y1: i32,
        x2: i32,
        y2: i32,
        out_w: u32,
        out_h: u32,
    ) -> Result<()> {
        self.move_abs(x1, y1, out_w, out_h)?;
        self.button(BTN_LEFT, true)?;
        let steps = 6;
        for step in 1..=steps {
            thread::sleep(Duration::from_millis(6));
            let nx = x1 + (x2 - x1) * step / steps;
            let ny = y1 + (y2 - y1) * step / steps;
            self.move_abs(nx, ny, out_w, out_h)?;
        }
        self.button(BTN_LEFT, false)
    }

    pub fn scroll(
        &mut self,
        x: Option<i32>,
        y: Option<i32>,
        out_w: u32,
        out_h: u32,
        delta_x: i32,
        delta_y: i32,
    ) -> Result<()> {
        if let (Some(px), Some(py)) = (x, y) {
            self.move_abs(px, py, out_w, out_h)?;
        }
        let ts = self.timestamp_ms();
        let ptr = self.ptr()?;
        ptr.axis_source(wl_pointer::AxisSource::Wheel);
        if delta_y != 0 {
            ptr.axis_discrete(
                ts,
                wl_pointer::Axis::VerticalScroll,
                f64::from(delta_y * 15),
                delta_y,
            );
        }
        if delta_x != 0 {
            ptr.axis_discrete(
                ts,
                wl_pointer::Axis::HorizontalScroll,
                f64::from(delta_x * 15),
                delta_x,
            );
        }
        ptr.frame();
        self.roundtrip()
    }

    fn send_key_raw(&mut self, keycode: u32, pressed: bool) -> Result<()> {
        let ts = self.timestamp_ms();
        let state = if pressed {
            KEY_STATE_PRESSED
        } else {
            KEY_STATE_RELEASED
        };
        let kb = self.kbd()?;
        kb.key(ts, keycode, state);
        if pressed {
            self.pressed_keys.insert(keycode);
        } else {
            self.pressed_keys.remove(&keycode);
        }
        Ok(())
    }

    fn set_modifiers(&mut self, mods: u32) -> Result<()> {
        if self.active_mods != mods {
            let kb = self.kbd()?;
            kb.modifiers(mods, 0, 0, 0);
            self.active_mods = mods;
        }
        Ok(())
    }

    /// Types text via native `zwp_virtual_keyboard_v1` for pure ASCII,
    /// falling back to `wtype` ONLY when text contains non-ASCII Unicode.
    pub fn type_text(&mut self, text: &str) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        if !text.is_ascii() {
            return self.type_unicode_via_wtype(text);
        }
        let mut emitted = 0usize;
        for ch in text.chars() {
            let Some((keycode, needs_shift)) = ascii_to_evdev(ch) else {
                // Unmappable ASCII control char -> ignore cleanly
                continue;
            };
            let mods = if needs_shift { MOD_SHIFT } else { 0 };
            self.set_modifiers(mods)?;
            self.send_key_raw(keycode, true)?;
            self.flush()?;
            thread::sleep(Duration::from_millis(1));
            self.send_key_raw(keycode, false)?;
            self.flush()?;
            thread::sleep(Duration::from_millis(1));
            emitted += 1;
            if emitted.is_multiple_of(32) {
                self.roundtrip()?;
            }
        }
        self.set_modifiers(0)?;
        self.roundtrip()
    }

    /// Sends a single key or modifier chord such as `"ctrl+c"`, `"alt+tab"`,
    /// `"super+1"`, `"Return"`, `"Escape"`, `"F5"`, `"ctrl+shift+t"`.
    pub fn hotkey(&mut self, chord: &str) -> Result<()> {
        let parsed = parse_hotkey_chord(chord)?;
        self.set_modifiers(parsed.mods)?;
        for &mod_key in &parsed.mod_keycodes {
            self.send_key_raw(mod_key, true)?;
        }
        self.send_key_raw(parsed.keycode, true)?;
        self.flush()?;
        thread::sleep(Duration::from_millis(8));
        self.send_key_raw(parsed.keycode, false)?;
        for &mod_key in parsed.mod_keycodes.iter().rev() {
            self.send_key_raw(mod_key, false)?;
        }
        self.set_modifiers(0)?;
        self.roundtrip()
    }

    /// Immediately releases all currently held virtual pointer buttons, keys,
    /// and modifier states (invoked on pause, takeover, or emergency stop).
    pub fn release_all(&mut self) -> Result<()> {
        let buttons: Vec<u32> = self.pressed_buttons.iter().copied().collect();
        for btn in buttons {
            let _ = self.button(btn, false);
        }
        if self.keyboard.is_some() {
            let keys: Vec<u32> = self.pressed_keys.iter().copied().collect();
            for key in keys {
                let _ = self.send_key_raw(key, false);
            }
            let _ = self.set_modifiers(0);
            let _ = self.roundtrip();
        }
        Ok(())
    }

    fn type_unicode_via_wtype(&self, text: &str) -> Result<()> {
        let mut cmd = Command::new("wtype");
        if let Some(ref wd) = self.wayland_display {
            cmd.env("WAYLAND_DISPLAY", wd);
        }
        cmd.arg("--").arg(text);
        let out = cmd
            .output()
            .context("failed to execute wtype for Unicode text")?;
        if !out.status.success() {
            bail!(
                "wtype failed ({}): {}",
                out.status,
                String::from_utf8_lossy(&out.stderr).trim()
            );
        }
        Ok(())
    }
}

impl Drop for InputBackend {
    fn drop(&mut self) {
        let _ = self.release_all();
        if let Some(ref ptr) = self.pointer {
            ptr.destroy();
        }
        if let Some(ref kb) = self.keyboard {
            kb.destroy();
        }
    }
}

fn upload_keymap(kb: &zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1) -> Result<()> {
    let bytes = US_QWERTY_XKB_KEYMAP.as_bytes();
    let name = CString::new("parasail-xkb-keymap").unwrap();
    let raw_fd = unsafe { libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC) };
    if raw_fd < 0 {
        return Err(std::io::Error::last_os_error()).context("memfd_create failed for XKB keymap");
    }
    let owned_fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
    let mut file = File::from(owned_fd);
    file.write_all(bytes)
        .context("failed to write XKB keymap to memfd")?;
    file.write_all(&[0])
        .context("failed to NUL-terminate XKB keymap")?;
    kb.keymap(XKB_KEYMAP_FORMAT_V1, file.as_fd(), (bytes.len() + 1) as u32);
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedHotkey {
    pub mods: u32,
    pub mod_keycodes: Vec<u32>,
    pub keycode: u32,
}

/// Parses a hotkey chord string (e.g., `"ctrl+shift+t"`, `"alt+tab"`, `"F4"`)
/// into XKB modifier bits and Linux evdev keycodes.
pub fn parse_hotkey_chord(chord: &str) -> Result<ParsedHotkey> {
    let parts: Vec<&str> = chord
        .split('+')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if parts.is_empty() {
        bail!("empty hotkey chord");
    }
    let mut mods = 0u32;
    let mut mod_keycodes = Vec::new();
    for &part in &parts[..parts.len() - 1] {
        match part.to_ascii_lowercase().as_str() {
            "shift" => {
                mods |= MOD_SHIFT;
                mod_keycodes.push(42); // KEY_LEFTSHIFT
            }
            "ctrl" | "control" => {
                mods |= MOD_CTRL;
                mod_keycodes.push(29); // KEY_LEFTCTRL
            }
            "alt" => {
                mods |= MOD_ALT;
                mod_keycodes.push(56); // KEY_LEFTALT
            }
            "super" | "meta" | "logo" | "win" => {
                mods |= MOD_SUPER;
                mod_keycodes.push(125); // KEY_LEFTMETA
            }
            other => bail!("unknown modifier '{other}' in hotkey '{chord}'"),
        }
    }
    let key_part = parts[parts.len() - 1];
    let keycode = named_key_to_evdev(key_part)
        .or_else(|| {
            let mut chars = key_part.chars();
            let ch = chars.next()?;
            if chars.next().is_none() {
                let (kc, needs_shift) = ascii_to_evdev(ch)?;
                if needs_shift && !ch.is_ascii_alphabetic() {
                    mods |= MOD_SHIFT;
                }
                Some(kc)
            } else {
                None
            }
        })
        .ok_or_else(|| anyhow!("unknown key '{key_part}' in hotkey '{chord}'"))?;
    Ok(ParsedHotkey {
        mods,
        mod_keycodes,
        keycode,
    })
}

/// Maps named special keys (Enter/Return, Escape, Tab, arrows, F1-F12, etc.)
/// to Linux evdev keycodes (`input-event-codes.h`).
pub fn named_key_to_evdev(name: &str) -> Option<u32> {
    match name.to_ascii_lowercase().as_str() {
        "esc" | "escape" => Some(1),
        "backspace" | "bksp" => Some(14),
        "tab" => Some(15),
        "enter" | "return" => Some(28),
        "space" => Some(57),
        "f1" => Some(59),
        "f2" => Some(60),
        "f3" => Some(61),
        "f4" => Some(62),
        "f5" => Some(63),
        "f6" => Some(64),
        "f7" => Some(65),
        "f8" => Some(66),
        "f9" => Some(67),
        "f10" => Some(68),
        "f11" => Some(87),
        "f12" => Some(88),
        "home" => Some(102),
        "up" => Some(103),
        "pageup" | "page_up" | "pgup" => Some(104),
        "left" => Some(105),
        "right" => Some(106),
        "end" => Some(107),
        "down" => Some(108),
        "pagedown" | "page_down" | "pgdn" => Some(109),
        "insert" | "ins" => Some(110),
        "delete" | "del" => Some(111),
        _ => None,
    }
}

/// Maps printable ASCII characters (plus `\n` and `\t`) to `(evdev_keycode, shift)`.
pub fn ascii_to_evdev(ch: char) -> Option<(u32, bool)> {
    Some(match ch {
        '\n' | '\r' => (28, false),
        '\t' => (15, false),
        ' ' => (57, false),
        '1' => (2, false),
        '!' => (2, true),
        '2' => (3, false),
        '@' => (3, true),
        '3' => (4, false),
        '#' => (4, true),
        '4' => (5, false),
        '$' => (5, true),
        '5' => (6, false),
        '%' => (6, true),
        '6' => (7, false),
        '^' => (7, true),
        '7' => (8, false),
        '&' => (8, true),
        '8' => (9, false),
        '*' => (9, true),
        '9' => (10, false),
        '(' => (10, true),
        '0' => (11, false),
        ')' => (11, true),
        '-' => (12, false),
        '_' => (12, true),
        '=' => (13, false),
        '+' => (13, true),
        'q' => (16, false),
        'Q' => (16, true),
        'w' => (17, false),
        'W' => (17, true),
        'e' => (18, false),
        'E' => (18, true),
        'r' => (19, false),
        'R' => (19, true),
        't' => (20, false),
        'T' => (20, true),
        'y' => (21, false),
        'Y' => (21, true),
        'u' => (22, false),
        'U' => (22, true),
        'i' => (23, false),
        'I' => (23, true),
        'o' => (24, false),
        'O' => (24, true),
        'p' => (25, false),
        'P' => (25, true),
        '[' => (26, false),
        '{' => (26, true),
        ']' => (27, false),
        '}' => (27, true),
        'a' => (30, false),
        'A' => (30, true),
        's' => (31, false),
        'S' => (31, true),
        'd' => (32, false),
        'D' => (32, true),
        'f' => (33, false),
        'F' => (33, true),
        'g' => (34, false),
        'G' => (34, true),
        'h' => (35, false),
        'H' => (35, true),
        'j' => (36, false),
        'J' => (36, true),
        'k' => (37, false),
        'K' => (37, true),
        'l' => (38, false),
        'L' => (38, true),
        ';' => (39, false),
        ':' => (39, true),
        '\'' => (40, false),
        '"' => (40, true),
        '`' => (41, false),
        '~' => (41, true),
        '\\' => (43, false),
        '|' => (43, true),
        'z' => (44, false),
        'Z' => (44, true),
        'x' => (45, false),
        'X' => (45, true),
        'c' => (46, false),
        'C' => (46, true),
        'v' => (47, false),
        'V' => (47, true),
        'b' => (48, false),
        'B' => (48, true),
        'n' => (49, false),
        'N' => (49, true),
        'm' => (50, false),
        'M' => (50, true),
        ',' => (51, false),
        '<' => (51, true),
        '.' => (52, false),
        '>' => (52, true),
        '/' => (53, false),
        '?' => (53, true),
        _ => return None,
    })
}

/// Complete self-contained US QWERTY XKB keymap string for
/// `zwp_virtual_keyboard_v1.keymap(XkbV1, fd, size)`.
/// XKB keycodes = Linux evdev keycode + 8.
pub const US_QWERTY_XKB_KEYMAP: &str = r#"xkb_keymap {
xkb_keycodes "evdev_us" {
    minimum = 8;
    maximum = 255;
    <ESC>  = 9;
    <AE01> = 10; <AE02> = 11; <AE03> = 12; <AE04> = 13; <AE05> = 14;
    <AE06> = 15; <AE07> = 16; <AE08> = 17; <AE09> = 18; <AE10> = 19;
    <AE11> = 20; <AE12> = 21; <BKSP> = 22;
    <TAB>  = 23;
    <AD01> = 24; <AD02> = 25; <AD03> = 26; <AD04> = 27; <AD05> = 28;
    <AD06> = 29; <AD07> = 30; <AD08> = 31; <AD09> = 32; <AD10> = 33;
    <AD11> = 34; <AD12> = 35; <RTRN> = 36;
    <LCTL> = 37;
    <AC01> = 38; <AC02> = 39; <AC03> = 40; <AC04> = 41; <AC05> = 42;
    <AC06> = 43; <AC07> = 44; <AC08> = 45; <AC09> = 46; <AC10> = 47;
    <AC11> = 48; <TLDE> = 49;
    <LFSH> = 50;
    <BKSL> = 51;
    <AB01> = 52; <AB02> = 53; <AB03> = 54; <AB04> = 55; <AB05> = 56;
    <AB06> = 57; <AB07> = 58; <AB08> = 59; <AB09> = 60; <AB10> = 61;
    <RTSH> = 62;
    <LALT> = 64;
    <SPCE> = 65;
    <CAPS> = 66;
    <FK01> = 67; <FK02> = 68; <FK03> = 69; <FK04> = 70; <FK05> = 71;
    <FK06> = 72; <FK07> = 73; <FK08> = 74; <FK09> = 75; <FK10> = 76;
    <FK11> = 95; <FK12> = 96;
    <HOME> = 110; <UP> = 111; <PGUP> = 112; <LEFT> = 113; <RGHT> = 114;
    <END> = 115; <DOWN> = 116; <PGDN> = 117; <INS> = 118; <DELE> = 119;
    <LWIN> = 133;
    indicator 1 = "Caps Lock";
};

xkb_types "basic" {
    type "ONE_LEVEL" {
        modifiers = none;
        level_name[Level1] = "Any";
    };
    type "TWO_LEVEL" {
        modifiers = Shift;
        map[Shift] = Level2;
        level_name[Level1] = "Base";
        level_name[Level2] = "Shift";
    };
    type "ALPHABETIC" {
        modifiers = Shift+Lock;
        map[Shift] = Level2;
        map[Lock] = Level2;
        level_name[Level1] = "Base";
        level_name[Level2] = "Caps";
    };
};

xkb_compatibility "basic" {
    indicator "Caps Lock" {
        modifiers = Lock;
    };
    interpret Shift_L+AnyOf(all) { action = SetMods(modifiers=Shift); };
    interpret Shift_R+AnyOf(all) { action = SetMods(modifiers=Shift); };
    interpret Control_L+AnyOf(all) { action = SetMods(modifiers=Control); };
    interpret Alt_L+AnyOf(all) { action = SetMods(modifiers=Mod1); };
    interpret Super_L+AnyOf(all) { action = SetMods(modifiers=Mod4); };
    interpret Caps_Lock+AnyOf(all) { action = LockMods(modifiers=Lock); };
    interpret Any+AnyOf(all) { action = SetMods(modifiers=modMapMods); };
};

xkb_symbols "us" {
    name[group1] = "English (US)";
    key <ESC>  { [ Escape ] };
    key <AE01> { [ 1, exclam ] };
    key <AE02> { [ 2, at ] };
    key <AE03> { [ 3, numbersign ] };
    key <AE04> { [ 4, dollar ] };
    key <AE05> { [ 5, percent ] };
    key <AE06> { [ 6, asciicircum ] };
    key <AE07> { [ 7, ampersand ] };
    key <AE08> { [ 8, asterisk ] };
    key <AE09> { [ 9, parenleft ] };
    key <AE10> { [ 0, parenright ] };
    key <AE11> { [ minus, underscore ] };
    key <AE12> { [ equal, plus ] };
    key <BKSP> { [ BackSpace ] };
    key <TAB>  { [ Tab ] };
    key <AD01> { [ q, Q ] };
    key <AD02> { [ w, W ] };
    key <AD03> { [ e, E ] };
    key <AD04> { [ r, R ] };
    key <AD05> { [ t, T ] };
    key <AD06> { [ y, Y ] };
    key <AD07> { [ u, U ] };
    key <AD08> { [ i, I ] };
    key <AD09> { [ o, O ] };
    key <AD10> { [ p, P ] };
    key <AD11> { [ bracketleft, braceleft ] };
    key <AD12> { [ bracketright, braceright ] };
    key <RTRN> { [ Return ] };
    key <LCTL> { [ Control_L ] };
    key <AC01> { [ a, A ] };
    key <AC02> { [ s, S ] };
    key <AC03> { [ d, D ] };
    key <AC04> { [ f, F ] };
    key <AC05> { [ g, G ] };
    key <AC06> { [ h, H ] };
    key <AC07> { [ j, J ] };
    key <AC08> { [ k, K ] };
    key <AC09> { [ l, L ] };
    key <AC10> { [ semicolon, colon ] };
    key <AC11> { [ apostrophe, quotedbl ] };
    key <TLDE> { [ grave, asciitilde ] };
    key <LFSH> { [ Shift_L ] };
    key <BKSL> { [ backslash, bar ] };
    key <AB01> { [ z, Z ] };
    key <AB02> { [ x, X ] };
    key <AB03> { [ c, C ] };
    key <AB04> { [ v, V ] };
    key <AB05> { [ b, B ] };
    key <AB06> { [ n, N ] };
    key <AB07> { [ m, M ] };
    key <AB08> { [ comma, less ] };
    key <AB09> { [ period, greater ] };
    key <AB10> { [ slash, question ] };
    key <RTSH> { [ Shift_R ] };
    key <LALT> { [ Alt_L ] };
    key <SPCE> { [ space ] };
    key <CAPS> { [ Caps_Lock ] };
    key <FK01> { [ F1 ] };
    key <FK02> { [ F2 ] };
    key <FK03> { [ F3 ] };
    key <FK04> { [ F4 ] };
    key <FK05> { [ F5 ] };
    key <FK06> { [ F6 ] };
    key <FK07> { [ F7 ] };
    key <FK08> { [ F8 ] };
    key <FK09> { [ F9 ] };
    key <FK10> { [ F10 ] };
    key <FK11> { [ F11 ] };
    key <FK12> { [ F12 ] };
    key <HOME> { [ Home ] };
    key <UP>   { [ Up ] };
    key <PGUP> { [ Prior ] };
    key <LEFT> { [ Left ] };
    key <RGHT> { [ Right ] };
    key <END>  { [ End ] };
    key <DOWN> { [ Down ] };
    key <PGDN> { [ Next ] };
    key <INS>  { [ Insert ] };
    key <DELE> { [ Delete ] };
    key <LWIN> { [ Super_L ] };

    modifier_map Shift   { <LFSH>, <RTSH> };
    modifier_map Lock    { <CAPS> };
    modifier_map Control { <LCTL> };
    modifier_map Mod1    { <LALT> };
    modifier_map Mod4    { <LWIN> };
};
};
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_ascii_and_hotkeys_to_evdev() {
        assert_eq!(ascii_to_evdev('a'), Some((30, false)));
        assert_eq!(ascii_to_evdev('A'), Some((30, true)));
        assert_eq!(ascii_to_evdev('!'), Some((2, true)));
        assert_eq!(ascii_to_evdev('\n'), Some((28, false)));

        let chord = parse_hotkey_chord("ctrl+shift+t").unwrap();
        assert_eq!(chord.mods, MOD_CTRL | MOD_SHIFT);
        assert_eq!(chord.keycode, 20);

        let f4 = parse_hotkey_chord("alt+F4").unwrap();
        assert_eq!(f4.mods, MOD_ALT);
        assert_eq!(f4.keycode, 62);

        let esc = parse_hotkey_chord("Escape").unwrap();
        assert_eq!(esc.mods, 0);
        assert_eq!(esc.keycode, 1);

        assert!(parse_hotkey_chord("Bogus+a").is_err());
    }
}
