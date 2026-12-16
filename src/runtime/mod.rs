//! Desktop runtime layer: native Wayland capture & input, compositor IPC,
//! pure-Rust AT-SPI2 accessibility search, and PipeWire duplex audio.

pub mod atspi;
pub mod audio;
pub mod capture;
pub mod input;
pub mod ipc;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

impl Rect {
    pub fn contains(self, px: i32, py: i32) -> bool {
        px >= self.x && px < self.x + self.width && py >= self.y && py < self.y + self.height
    }

    pub fn center(self) -> (i32, i32) {
        (self.x + self.width / 2, self.y + self.height / 2)
    }
}

/// Converts normalized coordinates (`0.0..=1.0`) into output pixel coordinates,
/// clamped within `[0, width - 1] x [0, height - 1]`.
pub fn norm_to_pixel(nx: f64, ny: f64, width: u32, height: u32) -> (i32, i32) {
    let max_x = width.saturating_sub(1) as f64;
    let max_y = height.saturating_sub(1) as f64;
    let px = (nx.clamp(0.0, 1.0) * max_x).round() as i32;
    let py = (ny.clamp(0.0, 1.0) * max_y).round() as i32;
    (px, py)
}

/// Converts output pixel coordinates into normalized coordinates (`0.0..=1.0`).
pub fn pixel_to_norm(px: i32, py: i32, width: u32, height: u32) -> (f64, f64) {
    let denom_x = width.saturating_sub(1).max(1) as f64;
    let denom_y = height.saturating_sub(1).max(1) as f64;
    let nx = (f64::from(px) / denom_x).clamp(0.0, 1.0);
    let ny = (f64::from(py) / denom_y).clamp(0.0, 1.0);
    (nx, ny)
}

/// Resolves coordinates that may be either normalized (`0.0..=1.0`) or pixel
/// space into clamped output pixel coordinates.
///
/// When `normalized` is `None`, values where both `x` and `y` lie in `0.0..=1.0`
/// are treated as normalized; otherwise pixel coordinates are assumed.
pub fn resolve_point(
    x: f64,
    y: f64,
    normalized: Option<bool>,
    width: u32,
    height: u32,
) -> (i32, i32) {
    let is_norm = normalized.unwrap_or((0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y));
    if is_norm {
        norm_to_pixel(x, y, width, height)
    } else {
        let max_x = width.saturating_sub(1) as i32;
        let max_y = height.saturating_sub(1) as i32;
        (
            (x.round() as i32).clamp(0, max_x),
            (y.round() as i32).clamp(0, max_y),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coordinate_normalization_round_trip() {
        let (px, py) = norm_to_pixel(0.5, 0.25, 1440, 1080);
        assert_eq!(px, 720);
        assert_eq!(py, 270);

        let (nx, ny) = pixel_to_norm(px, py, 1440, 1080);
        assert!((nx - 0.5).abs() < 0.002);
        assert!((ny - 0.25).abs() < 0.002);

        // Clamping beyond bounds.
        assert_eq!(norm_to_pixel(-0.5, 1.8, 1440, 1080), (0, 1079));
        // Auto-detect pixel vs normalized.
        assert_eq!(resolve_point(0.5, 0.5, None, 1000, 1000), (500, 500));
        assert_eq!(resolve_point(320.0, 240.0, None, 1000, 1000), (320, 240));
        assert_eq!(resolve_point(1.0, 1.0, Some(false), 1000, 1000), (1, 1));
    }
}
