//! Native Wayland screen capture supporting `ext-image-copy-capture-v1`
//! (with `ext-output-image-capture-source-manager-v1`) and automatic fallback
//! to `zwlr_screencopy_manager_v1` v3. Zero `grim` subprocesses on the hot path.

use std::ffi::CString;
use std::fs::File;
use std::os::fd::{AsFd, FromRawFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::ptr::NonNull;

use anyhow::{Context, Result, anyhow, bail};
use image::ImageEncoder;
use serde::{Deserialize, Serialize};
use wayland_client::globals::{GlobalListContents, registry_queue_init};
use wayland_client::protocol::{wl_buffer, wl_output, wl_registry, wl_shm, wl_shm_pool};
use wayland_client::{Connection, Dispatch, EventQueue, QueueHandle, WEnum};
use wayland_protocols::ext::image_capture_source::v1::client::{
    ext_image_capture_source_v1, ext_output_image_capture_source_manager_v1,
};
use wayland_protocols::ext::image_copy_capture::v1::client::{
    ext_image_copy_capture_frame_v1, ext_image_copy_capture_manager_v1,
    ext_image_copy_capture_session_v1,
};
use wayland_protocols_wlr::screencopy::v1::client::{
    zwlr_screencopy_frame_v1, zwlr_screencopy_manager_v1,
};

use crate::runtime::Rect;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum CaptureProtocol {
    ExtImageCopyCapture,
    WlrScreencopy,
}

impl std::fmt::Display for CaptureProtocol {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ExtImageCopyCapture => write!(f, "ext-image-copy-capture-v1"),
            Self::WlrScreencopy => write!(f, "zwlr_screencopy_manager_v1"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaptureProbe {
    pub wayland_connected: bool,
    pub ext_image_copy_capture: bool,
    pub wlr_screencopy: bool,
    pub preferred_protocol: Option<CaptureProtocol>,
    pub outputs: Vec<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub struct CapturedFrame {
    pub width: u32,
    pub height: u32,
    /// Tightly packed RGB24 pixels (`width * height * 3` bytes).
    pub rgb: Vec<u8>,
    pub protocol: CaptureProtocol,
    pub output_name: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ZoomRegion {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    pub normalized: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CropFormat {
    Jpeg,
    Png,
}

#[derive(Debug, Clone)]
pub struct CroppedFrame {
    pub data: Vec<u8>,
    pub mime: &'static str,
    pub rect: Rect,
    pub width: u32,
    pub height: u32,
}

impl CapturedFrame {
    /// Encodes the frame to JPEG with optional bilinear downscaling to
    /// `max_width` (preserving aspect ratio). Returns `(jpeg_bytes, out_w, out_h)`.
    pub fn encode_jpeg(&self, max_width: Option<u32>, quality: u8) -> Result<(Vec<u8>, u32, u32)> {
        let q = quality.clamp(1, 100);
        let scaled;
        let (rgb, w, h): (&[u8], u32, u32) = match max_width {
            Some(mw) if mw > 0 && self.width > mw => {
                let (buf, dw, dh) = downscale_rgb(&self.rgb, self.width, self.height, mw);
                scaled = buf;
                (&scaled, dw, dh)
            }
            _ => (&self.rgb, self.width, self.height),
        };
        let mut buf = Vec::with_capacity((w as usize * h as usize) / 4);
        let encoder = jpeg_encoder::Encoder::new(&mut buf, q);
        encoder
            .encode(
                rgb,
                u16::try_from(w).context("frame width exceeds JPEG u16 limit")?,
                u16::try_from(h).context("frame height exceeds JPEG u16 limit")?,
                jpeg_encoder::ColorType::Rgb,
            )
            .context("JPEG encoding failed")?;
        Ok((buf, w, h))
    }

    pub fn encode_png(&self) -> Result<Vec<u8>> {
        let mut buf = Vec::new();
        let encoder = image::codecs::png::PngEncoder::new(&mut buf);
        encoder
            .write_image(
                &self.rgb,
                self.width,
                self.height,
                image::ExtendedColorType::Rgb8,
            )
            .context("PNG encoding failed")?;
        Ok(buf)
    }
}

/// Fast strided pixel-diff change detector returning normalized mean absolute
/// channel difference in `0.0..=1.0`. Returns `1.0` when frame dimensions
/// change.
pub fn frame_diff_score(prev: &CapturedFrame, curr: &CapturedFrame) -> f32 {
    if prev.width != curr.width || prev.height != curr.height {
        return 1.0;
    }
    if prev.width == 0 || prev.height == 0 {
        return 0.0;
    }
    let w = prev.width as usize;
    let h = prev.height as usize;
    let step_x = 4usize;
    let step_y = 4usize;

    let mut acc: u64 = 0;
    let mut samples: u64 = 0;
    let mut y = 0;
    while y < h {
        let row_off = y * w * 3;
        let mut x = 0;
        while x < w {
            let i = row_off + x * 3;
            let dr = prev.rgb[i].abs_diff(curr.rgb[i]) as u64;
            let dg = prev.rgb[i + 1].abs_diff(curr.rgb[i + 1]) as u64;
            let db = prev.rgb[i + 2].abs_diff(curr.rgb[i + 2]) as u64;
            acc += dr + dg + db;
            samples += 3;
            x += step_x;
        }
        y += step_y;
    }
    if samples == 0 {
        return 0.0;
    }
    (acc as f64 / (samples as f64 * 255.0)) as f32
}

/// Crops a high-resolution region around a target area (in normalized
/// `0.0..=1.0` or pixel coordinates) and encodes it as PNG or JPEG.
pub fn zoom_region(
    frame: &CapturedFrame,
    region: ZoomRegion,
    format: CropFormat,
    jpeg_quality: u8,
) -> Result<CroppedFrame> {
    if frame.width == 0 || frame.height == 0 {
        bail!("cannot zoom into empty frame");
    }
    let (rx, ry, rw, rh) = if region.normalized {
        let x = (region.x.clamp(0.0, 1.0) * f64::from(frame.width)).floor() as i32;
        let y = (region.y.clamp(0.0, 1.0) * f64::from(frame.height)).floor() as i32;
        let w = (region.w.clamp(0.0, 1.0) * f64::from(frame.width)).ceil() as i32;
        let h = (region.h.clamp(0.0, 1.0) * f64::from(frame.height)).ceil() as i32;
        (x, y, w, h)
    } else {
        (
            region.x.floor() as i32,
            region.y.floor() as i32,
            region.w.ceil() as i32,
            region.h.ceil() as i32,
        )
    };

    let fw = frame.width as i32;
    let fh = frame.height as i32;
    let x0 = rx.clamp(0, fw - 1);
    let y0 = ry.clamp(0, fh - 1);
    let x1 = (rx + rw.max(1)).clamp(x0 + 1, fw);
    let y1 = (ry + rh.max(1)).clamp(y0 + 1, fh);
    let cw = (x1 - x0) as u32;
    let ch = (y1 - y0) as u32;

    let mut cropped = Vec::with_capacity(cw as usize * ch as usize * 3);
    let src_stride = frame.width as usize * 3;
    let row_bytes = cw as usize * 3;
    for row in y0..y1 {
        let start = row as usize * src_stride + x0 as usize * 3;
        cropped.extend_from_slice(&frame.rgb[start..start + row_bytes]);
    }

    let (data, mime) = match format {
        CropFormat::Png => {
            let mut buf = Vec::new();
            let enc = image::codecs::png::PngEncoder::new(&mut buf);
            enc.write_image(&cropped, cw, ch, image::ExtendedColorType::Rgb8)
                .context("PNG crop encode failed")?;
            (buf, "image/png")
        }
        CropFormat::Jpeg => {
            let mut buf = Vec::new();
            let enc = jpeg_encoder::Encoder::new(&mut buf, jpeg_quality.clamp(1, 100));
            enc.encode(
                &cropped,
                u16::try_from(cw).context("crop width exceeds JPEG limit")?,
                u16::try_from(ch).context("crop height exceeds JPEG limit")?,
                jpeg_encoder::ColorType::Rgb,
            )
            .context("JPEG crop encode failed")?;
            (buf, "image/jpeg")
        }
    };

    Ok(CroppedFrame {
        data,
        mime,
        rect: Rect {
            x: x0,
            y: y0,
            width: cw as i32,
            height: ch as i32,
        },
        width: cw,
        height: ch,
    })
}

/// Fast fixed-point bilinear RGB24 downscaler preserving aspect ratio.
pub fn downscale_rgb(src: &[u8], src_w: u32, src_h: u32, max_width: u32) -> (Vec<u8>, u32, u32) {
    if src_w <= max_width || max_width == 0 || src_h == 0 {
        return (src.to_vec(), src_w, src_h);
    }
    let dst_w = max_width;
    let dst_h = ((u64::from(src_h) * u64::from(dst_w) + u64::from(src_w) / 2) / u64::from(src_w))
        .max(1) as u32;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let sw = src_w as usize;
    let sh = src_h as usize;
    let mut dst = vec![0u8; dw * dh * 3];

    // Precompute X source byte offsets and 8-bit fixed-point weights (0..=256).
    let x_scale = f64::from(src_w) / f64::from(dst_w);
    let y_scale = f64::from(src_h) / f64::from(dst_h);
    let mut x_lut: Vec<(usize, usize, u32, u32)> = Vec::with_capacity(dw);
    for dx in 0..dw {
        let sx_f = (dx as f64 + 0.5) * x_scale - 0.5;
        let x0 = sx_f.floor().clamp(0.0, (sw - 1) as f64) as usize;
        let x1 = (x0 + 1).min(sw - 1);
        let wx = ((sx_f - x0 as f64).clamp(0.0, 1.0) * 256.0).round() as u32;
        x_lut.push((x0 * 3, x1 * 3, 256 - wx, wx));
    }

    let row_stride = sw * 3;
    for dy in 0..dh {
        let sy_f = (dy as f64 + 0.5) * y_scale - 0.5;
        let y0 = sy_f.floor().clamp(0.0, (sh - 1) as f64) as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = ((sy_f - y0 as f64).clamp(0.0, 1.0) * 256.0).round() as u32;
        let wy0 = 256 - wy;

        let row0 = &src[y0 * row_stride..(y0 + 1) * row_stride];
        let row1 = &src[y1 * row_stride..(y1 + 1) * row_stride];
        let out_row = &mut dst[dy * dw * 3..(dy + 1) * dw * 3];

        for (dx, &(o0, o1, wx0, wx1)) in x_lut.iter().enumerate() {
            let w00 = wx0 * wy0;
            let w10 = wx1 * wy0;
            let w01 = wx0 * wy;
            let w11 = wx1 * wy;
            let out_i = dx * 3;

            let r = u32::from(row0[o0]) * w00
                + u32::from(row0[o1]) * w10
                + u32::from(row1[o0]) * w01
                + u32::from(row1[o1]) * w11;
            let g = u32::from(row0[o0 + 1]) * w00
                + u32::from(row0[o1 + 1]) * w10
                + u32::from(row1[o0 + 1]) * w01
                + u32::from(row1[o1 + 1]) * w11;
            let b = u32::from(row0[o0 + 2]) * w00
                + u32::from(row0[o1 + 2]) * w10
                + u32::from(row1[o0 + 2]) * w01
                + u32::from(row1[o1 + 2]) * w11;

            out_row[out_i] = ((r + 32768) >> 16) as u8;
            out_row[out_i + 1] = ((g + 32768) >> 16) as u8;
            out_row[out_i + 2] = ((b + 32768) >> 16) as u8;
        }
    }
    (dst, dst_w, dst_h)
}

/// Connects to a Wayland display socket without mutating process environment.
pub(crate) fn connect_wayland(wayland_display: Option<&str>) -> Result<Connection> {
    if let Some(display) = wayland_display.filter(|s| !s.trim().is_empty()) {
        let sock_path = if display.starts_with('/') {
            PathBuf::from(display)
        } else {
            let runtime = std::env::var("XDG_RUNTIME_DIR")
                .context("XDG_RUNTIME_DIR is not set for relative WAYLAND_DISPLAY")?;
            PathBuf::from(runtime).join(display)
        };
        let stream = UnixStream::connect(&sock_path).with_context(|| {
            format!(
                "failed to connect to Wayland socket {}",
                sock_path.display()
            )
        })?;
        Connection::from_socket(stream).context("failed to initialize Wayland connection")
    } else {
        Connection::connect_to_env().context("failed to connect to Wayland display from env")
    }
}

struct ShmBuffer {
    width: u32,
    height: u32,
    stride: u32,
    format: wl_shm::Format,
    size: usize,
    ptr: NonNull<u8>,
    _file: File,
    pool: wl_shm_pool::WlShmPool,
    buffer: wl_buffer::WlBuffer,
}

impl ShmBuffer {
    fn new(
        shm: &wl_shm::WlShm,
        qh: &QueueHandle<CaptureState>,
        width: u32,
        height: u32,
        stride: u32,
        format: wl_shm::Format,
    ) -> Result<Self> {
        let size = (stride as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| anyhow!("SHM buffer size overflow"))?;
        if size == 0 {
            bail!("zero-sized SHM buffer");
        }
        let name = CString::new("parasail-capture-shm").unwrap();
        let raw_fd = unsafe { libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC) };
        if raw_fd < 0 {
            return Err(std::io::Error::last_os_error()).context("memfd_create failed");
        }
        let owned_fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        let file = File::from(owned_fd);
        file.set_len(size as u64)
            .context("failed to size capture memfd")?;

        let mapped = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                std::os::fd::AsRawFd::as_raw_fd(&file),
                0,
            )
        };
        if mapped == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error()).context("mmap failed for capture SHM");
        }
        let ptr = NonNull::new(mapped.cast::<u8>())
            .ok_or_else(|| anyhow!("mmap returned null pointer"))?;

        let pool = shm.create_pool(file.as_fd(), size as i32, qh, ());
        let buffer = pool.create_buffer(
            0,
            width as i32,
            height as i32,
            stride as i32,
            format,
            qh,
            (),
        );

        Ok(Self {
            width,
            height,
            stride,
            format,
            size,
            ptr,
            _file: file,
            pool,
            buffer,
        })
    }

    fn matches(&self, width: u32, height: u32, stride: u32, format: wl_shm::Format) -> bool {
        self.width == width
            && self.height == height
            && self.stride == stride
            && self.format == format
    }

    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.size) }
    }
}

impl Drop for ShmBuffer {
    fn drop(&mut self) {
        self.buffer.destroy();
        self.pool.destroy();
        unsafe {
            libc::munmap(self.ptr.as_ptr().cast(), self.size);
        }
    }
}

#[derive(Default)]
struct OutputEntry {
    wl_output: Option<wl_output::WlOutput>,
    name: String,
    width: u32,
    height: u32,
}

#[derive(Default)]
struct ExtSessionState {
    width: u32,
    height: u32,
    shm_formats: Vec<wl_shm::Format>,
    done: bool,
    stopped: bool,
}

#[derive(Default)]
struct ExtFrameState {
    ready: bool,
    failed: Option<String>,
}

#[derive(Default)]
struct WlrFrameState {
    width: u32,
    height: u32,
    stride: u32,
    format: Option<wl_shm::Format>,
    buffer_done: bool,
    y_invert: bool,
    ready: bool,
    failed: bool,
}

#[derive(Default)]
struct CaptureState {
    outputs: Vec<OutputEntry>,
    ext_session: ExtSessionState,
    ext_frame: ExtFrameState,
    wlr_frame: WlrFrameState,
}

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for CaptureState {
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

impl Dispatch<wl_shm::WlShm, ()> for CaptureState {
    fn event(
        _state: &mut Self,
        _proxy: &wl_shm::WlShm,
        _event: wl_shm::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wl_shm_pool::WlShmPool, ()> for CaptureState {
    fn event(
        _state: &mut Self,
        _proxy: &wl_shm_pool::WlShmPool,
        _event: wl_shm_pool::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wl_buffer::WlBuffer, ()> for CaptureState {
    fn event(
        _state: &mut Self,
        _proxy: &wl_buffer::WlBuffer,
        _event: wl_buffer::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wl_output::WlOutput, usize> for CaptureState {
    fn event(
        state: &mut Self,
        _proxy: &wl_output::WlOutput,
        event: wl_output::Event,
        idx: &usize,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let Some(entry) = state.outputs.get_mut(*idx) {
            match event {
                wl_output::Event::Name { name } => {
                    entry.name = name;
                }
                wl_output::Event::Mode { width, height, .. } if width > 0 && height > 0 => {
                    entry.width = width as u32;
                    entry.height = height as u32;
                }
                _ => {}
            }
        }
    }
}

impl Dispatch<ext_output_image_capture_source_manager_v1::ExtOutputImageCaptureSourceManagerV1, ()>
    for CaptureState
{
    fn event(
        _state: &mut Self,
        _proxy: &ext_output_image_capture_source_manager_v1::ExtOutputImageCaptureSourceManagerV1,
        _event: ext_output_image_capture_source_manager_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ext_image_capture_source_v1::ExtImageCaptureSourceV1, ()> for CaptureState {
    fn event(
        _state: &mut Self,
        _proxy: &ext_image_capture_source_v1::ExtImageCaptureSourceV1,
        _event: ext_image_capture_source_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ext_image_copy_capture_manager_v1::ExtImageCopyCaptureManagerV1, ()>
    for CaptureState
{
    fn event(
        _state: &mut Self,
        _proxy: &ext_image_copy_capture_manager_v1::ExtImageCopyCaptureManagerV1,
        _event: ext_image_copy_capture_manager_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ext_image_copy_capture_session_v1::ExtImageCopyCaptureSessionV1, ()>
    for CaptureState
{
    fn event(
        state: &mut Self,
        _proxy: &ext_image_copy_capture_session_v1::ExtImageCopyCaptureSessionV1,
        event: ext_image_copy_capture_session_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            ext_image_copy_capture_session_v1::Event::BufferSize { width, height } => {
                state.ext_session.width = width;
                state.ext_session.height = height;
            }
            ext_image_copy_capture_session_v1::Event::ShmFormat {
                format: WEnum::Value(fmt),
            } => {
                state.ext_session.shm_formats.push(fmt);
            }
            ext_image_copy_capture_session_v1::Event::Done => {
                state.ext_session.done = true;
            }
            ext_image_copy_capture_session_v1::Event::Stopped => {
                state.ext_session.stopped = true;
            }
            _ => {}
        }
    }
}

impl Dispatch<ext_image_copy_capture_frame_v1::ExtImageCopyCaptureFrameV1, ()> for CaptureState {
    fn event(
        state: &mut Self,
        _proxy: &ext_image_copy_capture_frame_v1::ExtImageCopyCaptureFrameV1,
        event: ext_image_copy_capture_frame_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            ext_image_copy_capture_frame_v1::Event::Ready => {
                state.ext_frame.ready = true;
            }
            ext_image_copy_capture_frame_v1::Event::Failed { reason } => {
                state.ext_frame.failed = Some(format!("{reason:?}"));
            }
            _ => {}
        }
    }
}

impl Dispatch<zwlr_screencopy_manager_v1::ZwlrScreencopyManagerV1, ()> for CaptureState {
    fn event(
        _state: &mut Self,
        _proxy: &zwlr_screencopy_manager_v1::ZwlrScreencopyManagerV1,
        _event: zwlr_screencopy_manager_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<zwlr_screencopy_frame_v1::ZwlrScreencopyFrameV1, ()> for CaptureState {
    fn event(
        state: &mut Self,
        _proxy: &zwlr_screencopy_frame_v1::ZwlrScreencopyFrameV1,
        event: zwlr_screencopy_frame_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwlr_screencopy_frame_v1::Event::Buffer {
                format: WEnum::Value(fmt),
                width,
                height,
                stride,
            } => {
                state.wlr_frame.format = Some(fmt);
                state.wlr_frame.width = width;
                state.wlr_frame.height = height;
                state.wlr_frame.stride = stride;
            }
            zwlr_screencopy_frame_v1::Event::BufferDone => {
                state.wlr_frame.buffer_done = true;
            }
            zwlr_screencopy_frame_v1::Event::Flags { flags } => {
                if let WEnum::Value(f) = flags
                    && f.contains(zwlr_screencopy_frame_v1::Flags::YInvert)
                {
                    state.wlr_frame.y_invert = true;
                }
            }
            zwlr_screencopy_frame_v1::Event::Ready { .. } => {
                state.wlr_frame.ready = true;
            }
            zwlr_screencopy_frame_v1::Event::Failed => {
                state.wlr_frame.failed = true;
            }
            _ => {}
        }
    }
}

pub struct CaptureBackend {
    _conn: Connection,
    queue: EventQueue<CaptureState>,
    qh: QueueHandle<CaptureState>,
    state: CaptureState,
    shm: wl_shm::WlShm,
    ext_capture: Option<ext_image_copy_capture_manager_v1::ExtImageCopyCaptureManagerV1>,
    ext_source_mgr:
        Option<ext_output_image_capture_source_manager_v1::ExtOutputImageCaptureSourceManagerV1>,
    wlr_screencopy: Option<zwlr_screencopy_manager_v1::ZwlrScreencopyManagerV1>,
    wlr_version: u32,
    preferred_output: Option<String>,
    cached_shm: Option<ShmBuffer>,
}

impl CaptureBackend {
    pub fn connect(
        wayland_display: Option<&str>,
        preferred_output: Option<String>,
    ) -> Result<Self> {
        let conn = connect_wayland(wayland_display)?;
        let (globals, mut queue) =
            registry_queue_init::<CaptureState>(&conn).context("Wayland registry init failed")?;
        let qh = queue.handle();
        let mut state = CaptureState::default();

        let shm: wl_shm::WlShm = globals
            .bind(&qh, 1..=1, ())
            .context("compositor does not advertise wl_shm")?;

        let ext_capture: Option<ext_image_copy_capture_manager_v1::ExtImageCopyCaptureManagerV1> =
            globals.bind(&qh, 1..=1, ()).ok();
        let ext_source_mgr: Option<
            ext_output_image_capture_source_manager_v1::ExtOutputImageCaptureSourceManagerV1,
        > = globals.bind(&qh, 1..=1, ()).ok();

        let mut wlr_version = 0u32;
        let wlr_screencopy: Option<zwlr_screencopy_manager_v1::ZwlrScreencopyManagerV1> =
            globals.contents().with_list(|list| {
                for g in list {
                    if g.interface == "zwlr_screencopy_manager_v1" {
                        let ver = g.version.min(3);
                        wlr_version = ver;
                        return Some(globals.registry().bind(g.name, ver, &qh, ()));
                    }
                }
                None
            });

        // Bind all wl_output globals so we receive their names and modes.
        globals.contents().with_list(|list| {
            for g in list {
                if g.interface == "wl_output" {
                    let idx = state.outputs.len();
                    let ver = g.version.min(4);
                    let out: wl_output::WlOutput = globals.registry().bind(g.name, ver, &qh, idx);
                    state.outputs.push(OutputEntry {
                        wl_output: Some(out),
                        name: format!("output-{idx}"),
                        width: 0,
                        height: 0,
                    });
                }
            }
        });

        queue
            .roundtrip(&mut state)
            .context("Wayland initial roundtrip failed")?;

        if state.outputs.is_empty() {
            bail!("Wayland compositor advertised zero wl_output globals");
        }
        if (ext_capture.is_none() || ext_source_mgr.is_none()) && wlr_screencopy.is_none() {
            bail!(
                "compositor supports neither ext-image-copy-capture-v1 nor zwlr_screencopy_manager_v1"
            );
        }

        Ok(Self {
            _conn: conn,
            queue,
            qh,
            state,
            shm,
            ext_capture,
            ext_source_mgr,
            wlr_screencopy,
            wlr_version,
            preferred_output,
            cached_shm: None,
        })
    }

    pub fn probe(wayland_display: Option<&str>) -> CaptureProbe {
        match Self::connect(wayland_display, None) {
            Ok(backend) => {
                let has_ext = backend.ext_capture.is_some() && backend.ext_source_mgr.is_some();
                let has_wlr = backend.wlr_screencopy.is_some();
                let preferred = if has_ext {
                    Some(CaptureProtocol::ExtImageCopyCapture)
                } else if has_wlr {
                    Some(CaptureProtocol::WlrScreencopy)
                } else {
                    None
                };
                CaptureProbe {
                    wayland_connected: true,
                    ext_image_copy_capture: has_ext,
                    wlr_screencopy: has_wlr,
                    preferred_protocol: preferred,
                    outputs: backend
                        .state
                        .outputs
                        .iter()
                        .map(|o| o.name.clone())
                        .collect(),
                    error: None,
                }
            }
            Err(e) => CaptureProbe {
                wayland_connected: false,
                ext_image_copy_capture: false,
                wlr_screencopy: false,
                preferred_protocol: None,
                outputs: Vec::new(),
                error: Some(e.to_string()),
            },
        }
    }

    pub fn active_protocol(&self) -> CaptureProtocol {
        if self.ext_capture.is_some() && self.ext_source_mgr.is_some() {
            CaptureProtocol::ExtImageCopyCapture
        } else {
            CaptureProtocol::WlrScreencopy
        }
    }

    pub fn output_names(&self) -> Vec<String> {
        self.state.outputs.iter().map(|o| o.name.clone()).collect()
    }

    fn select_output(
        &self,
        output_override: Option<&str>,
    ) -> Result<(wl_output::WlOutput, String)> {
        let wanted = output_override.or(self.preferred_output.as_deref());
        let entry = if let Some(name) = wanted {
            self.state
                .outputs
                .iter()
                .find(|o| o.name == name)
                .or_else(|| self.state.outputs.first())
        } else {
            self.state.outputs.first()
        }
        .ok_or_else(|| anyhow!("no Wayland output available"))?;
        let wl_out = entry
            .wl_output
            .clone()
            .ok_or_else(|| anyhow!("wl_output handle missing"))?;
        Ok((wl_out, entry.name.clone()))
    }

    /// Captures a frame immediately using `ext-image-copy-capture-v1` when
    /// available, falling back cleanly to `zwlr_screencopy_manager_v1`.
    pub fn capture_frame(&mut self, output_override: Option<&str>) -> Result<CapturedFrame> {
        if self.ext_capture.is_some() && self.ext_source_mgr.is_some() {
            match self.capture_ext(output_override) {
                Ok(frame) => return Ok(frame),
                Err(err) if self.wlr_screencopy.is_some() => {
                    tracing::warn!(
                        "ext-image-copy-capture-v1 failed ({err}), falling back to zwlr_screencopy_manager_v1"
                    );
                }
                Err(err) => return Err(err),
            }
        }
        self.capture_wlr(output_override)
    }

    /// Explicitly captures via `zwlr_screencopy_manager_v1` (useful for
    /// diagnostics and fallback verification).
    pub fn capture_wlr(&mut self, output_override: Option<&str>) -> Result<CapturedFrame> {
        let mgr = self
            .wlr_screencopy
            .clone()
            .ok_or_else(|| anyhow!("zwlr_screencopy_manager_v1 is not available"))?;
        let (output, output_name) = self.select_output(output_override)?;

        self.state.wlr_frame = WlrFrameState::default();
        let frame = mgr.capture_output(1, &output, &self.qh, ());

        while !self.state.wlr_frame.failed {
            self.queue
                .blocking_dispatch(&mut self.state)
                .context("Wayland dispatch failed while waiting for screencopy buffer info")?;
            let ready_for_copy = if self.wlr_version >= 3 {
                self.state.wlr_frame.buffer_done
            } else {
                self.state.wlr_frame.format.is_some()
            };
            if ready_for_copy {
                break;
            }
        }
        if self.state.wlr_frame.failed {
            frame.destroy();
            bail!("zwlr_screencopy frame failed before copy");
        }

        let fmt = self
            .state
            .wlr_frame
            .format
            .ok_or_else(|| anyhow!("compositor did not advertise a supported wl_shm format"))?;
        let width = self.state.wlr_frame.width;
        let height = self.state.wlr_frame.height;
        let stride = self.state.wlr_frame.stride;

        self.ensure_shm(width, height, stride, fmt)?;
        let wl_buf = self
            .cached_shm
            .as_ref()
            .expect("SHM buffer ensured")
            .buffer
            .clone();
        frame.copy(&wl_buf);

        while !self.state.wlr_frame.ready && !self.state.wlr_frame.failed {
            self.queue
                .blocking_dispatch(&mut self.state)
                .context("Wayland dispatch failed waiting for screencopy ready")?;
        }
        frame.destroy();

        if self.state.wlr_frame.failed {
            bail!("zwlr_screencopy copy failed");
        }
        let y_invert = self.state.wlr_frame.y_invert;
        let shm = self.cached_shm.as_ref().expect("SHM buffer ensured");
        let rgb = decode_shm_to_rgb(shm.as_slice(), width, height, stride, fmt, y_invert)?;
        Ok(CapturedFrame {
            width,
            height,
            rgb,
            protocol: CaptureProtocol::WlrScreencopy,
            output_name,
        })
    }

    fn capture_ext(&mut self, output_override: Option<&str>) -> Result<CapturedFrame> {
        let mgr = self
            .ext_capture
            .clone()
            .ok_or_else(|| anyhow!("ext_image_copy_capture_manager_v1 unavailable"))?;
        let src_mgr = self
            .ext_source_mgr
            .clone()
            .ok_or_else(|| anyhow!("ext_output_image_capture_source_manager_v1 unavailable"))?;
        let (output, output_name) = self.select_output(output_override)?;

        self.state.ext_session = ExtSessionState::default();
        self.state.ext_frame = ExtFrameState::default();

        let source = src_mgr.create_source(&output, &self.qh, ());
        let session = mgr.create_session(
            &source,
            ext_image_copy_capture_manager_v1::Options::PaintCursors,
            &self.qh,
            (),
        );

        while !self.state.ext_session.done && !self.state.ext_session.stopped {
            self.queue
                .blocking_dispatch(&mut self.state)
                .context("Wayland dispatch failed waiting for ext capture constraints")?;
        }
        if self.state.ext_session.stopped {
            session.destroy();
            source.destroy();
            bail!("ext_image_copy_capture session stopped before buffer constraints");
        }

        let width = self.state.ext_session.width;
        let height = self.state.ext_session.height;
        let fmt =
            pick_supported_shm_format(&self.state.ext_session.shm_formats).ok_or_else(|| {
                anyhow!(
                    "ext_image_copy_capture advertised no supported SHM format ({:?})",
                    self.state.ext_session.shm_formats
                )
            })?;
        let stride = width
            .checked_mul(4)
            .ok_or_else(|| anyhow!("buffer stride overflow"))?;

        self.ensure_shm(width, height, stride, fmt)?;
        let wl_buf = self
            .cached_shm
            .as_ref()
            .expect("SHM buffer ensured")
            .buffer
            .clone();

        let frame = session.create_frame(&self.qh, ());
        frame.attach_buffer(&wl_buf);
        frame.damage_buffer(0, 0, width as i32, height as i32);
        frame.capture();

        while !self.state.ext_frame.ready
            && self.state.ext_frame.failed.is_none()
            && !self.state.ext_session.stopped
        {
            self.queue
                .blocking_dispatch(&mut self.state)
                .context("Wayland dispatch failed waiting for ext capture ready")?;
        }

        frame.destroy();
        session.destroy();
        source.destroy();

        if let Some(reason) = &self.state.ext_frame.failed {
            bail!("ext_image_copy_capture frame failed: {reason}");
        }
        if !self.state.ext_frame.ready {
            bail!("ext_image_copy_capture session stopped before frame ready");
        }

        let shm = self.cached_shm.as_ref().expect("SHM buffer ensured");
        let rgb = decode_shm_to_rgb(shm.as_slice(), width, height, stride, fmt, false)?;
        Ok(CapturedFrame {
            width,
            height,
            rgb,
            protocol: CaptureProtocol::ExtImageCopyCapture,
            output_name,
        })
    }

    fn ensure_shm(
        &mut self,
        width: u32,
        height: u32,
        stride: u32,
        format: wl_shm::Format,
    ) -> Result<()> {
        if let Some(ref existing) = self.cached_shm
            && existing.matches(width, height, stride, format)
        {
            return Ok(());
        }
        self.cached_shm = None;
        let buf = ShmBuffer::new(&self.shm, &self.qh, width, height, stride, format)?;
        self.cached_shm = Some(buf);
        Ok(())
    }
}

fn pick_supported_shm_format(formats: &[wl_shm::Format]) -> Option<wl_shm::Format> {
    const PREFERRED: &[wl_shm::Format] = &[
        wl_shm::Format::Xrgb8888,
        wl_shm::Format::Argb8888,
        wl_shm::Format::Xbgr8888,
        wl_shm::Format::Abgr8888,
    ];
    for wanted in PREFERRED {
        if formats.contains(wanted) {
            return Some(*wanted);
        }
    }
    None
}

/// Decodes little-endian 32-bit Wayland SHM pixels into tightly packed RGB24.
pub fn decode_shm_to_rgb(
    raw: &[u8],
    width: u32,
    height: u32,
    stride: u32,
    format: wl_shm::Format,
    y_invert: bool,
) -> Result<Vec<u8>> {
    let w = width as usize;
    let h = height as usize;
    let st = stride as usize;
    if st < w * 4 || raw.len() < st * h {
        bail!(
            "SHM buffer too small: len={} need={} (width={w} height={h} stride={st})",
            raw.len(),
            st * h
        );
    }
    let is_bgr_order = match format {
        wl_shm::Format::Xrgb8888 | wl_shm::Format::Argb8888 => true, // LE bytes: B G R X/A
        wl_shm::Format::Xbgr8888 | wl_shm::Format::Abgr8888 => false, // LE bytes: R G B X/A
        other => bail!("unsupported Wayland SHM format: {other:?}"),
    };

    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        let src_y = if y_invert { h - 1 - y } else { y };
        let src_row = &raw[src_y * st..src_y * st + w * 4];
        let dst_row = &mut rgb[y * w * 3..(y + 1) * w * 3];
        if is_bgr_order {
            for x in 0..w {
                let si = x * 4;
                let di = x * 3;
                dst_row[di] = src_row[si + 2];
                dst_row[di + 1] = src_row[si + 1];
                dst_row[di + 2] = src_row[si];
            }
        } else {
            for x in 0..w {
                let si = x * 4;
                let di = x * 3;
                dst_row[di] = src_row[si];
                dst_row[di + 1] = src_row[si + 1];
                dst_row[di + 2] = src_row[si + 2];
            }
        }
    }
    Ok(rgb)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid_frame(w: u32, h: u32, r: u8, g: u8, b: u8) -> CapturedFrame {
        let mut rgb = Vec::with_capacity(w as usize * h as usize * 3);
        for _ in 0..(w * h) {
            rgb.extend_from_slice(&[r, g, b]);
        }
        CapturedFrame {
            width: w,
            height: h,
            rgb,
            protocol: CaptureProtocol::ExtImageCopyCapture,
            output_name: "TEST-1".into(),
        }
    }

    #[test]
    fn pixel_diff_detects_idle_vs_changed_screens() {
        let a = solid_frame(64, 64, 10, 20, 30);
        let b = solid_frame(64, 64, 10, 20, 30);
        assert_eq!(frame_diff_score(&a, &b), 0.0);

        let c = solid_frame(64, 64, 200, 20, 30);
        let score = frame_diff_score(&a, &c);
        assert!(score > 0.2 && score < 0.3, "unexpected score {score}");

        let d = solid_frame(32, 32, 10, 20, 30);
        assert_eq!(frame_diff_score(&a, &d), 1.0);
    }

    #[test]
    fn decodes_xrgb_and_xbgr_formats_with_y_invert() {
        // 2x2 Xrgb8888 (LE: B, G, R, X)
        let raw = vec![
            10, 20, 30, 255, 40, 50, 60, 255, // row 0
            70, 80, 90, 255, 100, 110, 120, 255, // row 1
        ];
        let rgb = decode_shm_to_rgb(&raw, 2, 2, 8, wl_shm::Format::Xrgb8888, false).unwrap();
        assert_eq!(&rgb[0..6], &[30, 20, 10, 60, 50, 40]);

        let rgb_inv = decode_shm_to_rgb(&raw, 2, 2, 8, wl_shm::Format::Xrgb8888, true).unwrap();
        assert_eq!(&rgb_inv[0..6], &[90, 80, 70, 120, 110, 100]);

        let rgb_xbgr = decode_shm_to_rgb(&raw, 2, 2, 8, wl_shm::Format::Xbgr8888, false).unwrap();
        assert_eq!(&rgb_xbgr[0..6], &[10, 20, 30, 40, 50, 60]);
    }

    #[test]
    fn downscale_jpeg_and_zoom_region_work() {
        let frame = solid_frame(200, 100, 50, 120, 210);
        let (jpeg, w, h) = frame.encode_jpeg(Some(100), 80).unwrap();
        assert_eq!((w, h), (100, 50));
        assert!(jpeg.starts_with(&[0xFF, 0xD8]));

        let crop = zoom_region(
            &frame,
            ZoomRegion {
                x: 0.25,
                y: 0.25,
                w: 0.5,
                h: 0.5,
                normalized: true,
            },
            CropFormat::Png,
            80,
        )
        .unwrap();
        assert_eq!(crop.width, 100);
        assert_eq!(crop.height, 50);
        assert_eq!(crop.rect.x, 50);
        assert_eq!(crop.rect.y, 25);
        assert!(crop.data.starts_with(b"\x89PNG"));
    }
}
