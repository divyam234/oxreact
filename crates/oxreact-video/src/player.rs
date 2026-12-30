// SPDX-License-Identifier: MIT
//! Dedicated `libmpv` playback & render thread per `<video>` / `<audio>` element.
//!
//! Threading safety: callbacks (`on_render_update`, `on_mpv_wakeup`) NEVER call
//! into `libmpv` (`mpv_wakeup` etc.). They only set flags and signal a `Condvar`
//! that the dedicated player thread waits on.

#![allow(unsafe_code)]

use std::collections::VecDeque;
use std::ffi::{CStr, c_int, c_void};
use std::ptr;
use std::sync::{
    Arc, Condvar, Mutex,
    atomic::{AtomicBool, AtomicU64, Ordering},
    mpsc,
};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::ffi::{
    MPV_END_FILE_REASON_EOF, MPV_END_FILE_REASON_ERROR, MPV_EVENT_END_FILE, MPV_EVENT_FILE_LOADED,
    MPV_EVENT_NONE, MPV_EVENT_PLAYBACK_RESTART, MPV_EVENT_PROPERTY_CHANGE, MPV_EVENT_SEEK,
    MPV_EVENT_SHUTDOWN, MPV_EVENT_VIDEO_RECONFIG, MPV_FORMAT_DOUBLE, MPV_FORMAT_FLAG,
    MPV_FORMAT_INT64, MPV_RENDER_PARAM_API_TYPE, MPV_RENDER_PARAM_BLOCK_FOR_TARGET_TIME,
    MPV_RENDER_PARAM_DRM_DISPLAY_V2, MPV_RENDER_PARAM_FLIP_Y, MPV_RENDER_PARAM_INVALID,
    MPV_RENDER_PARAM_OPENGL_FBO, MPV_RENDER_PARAM_OPENGL_INIT_PARAMS, MPV_RENDER_PARAM_SW_FORMAT,
    MPV_RENDER_PARAM_SW_POINTER, MPV_RENDER_PARAM_SW_SIZE, MPV_RENDER_PARAM_SW_STRIDE,
    MPV_RENDER_UPDATE_FRAME, MpvLib, mpv_event_end_file, mpv_event_property, mpv_handle,
    mpv_opengl_drm_params_v2, mpv_opengl_fbo, mpv_opengl_init_params, mpv_render_context,
    mpv_render_param,
};
use crate::types::{SubtitleStyle, VideoEvent, VideoFrameData, VideoFrameSnapshot, VideoStats};

pub(crate) enum Command {
    Load(String),
    Play,
    Pause,
    Seek(f64),
    SetVolume(f64),
    SetMuted(bool),
    SetRate(f64),
    SetAudioTrack(i64),
    SetSubtitleTrack(Option<i64>),
    AddExternalSubtitle { url: String, title: String },
    SetSubtitleStyle(SubtitleStyle),
    SetTargetSize([u32; 2]),
    Shutdown,
}

pub(crate) struct FrameSlot {
    pub generation: AtomicU64,
    pub latest: Mutex<Option<VideoFrameSnapshot>>,
}

impl FrameSlot {
    pub fn new() -> Self {
        Self {
            generation: AtomicU64::new(0),
            latest: Mutex::new(None),
        }
    }

    pub fn publish(&self, size: [u32; 2], data: VideoFrameData) -> u64 {
        let next = self.generation.load(Ordering::Relaxed).wrapping_add(1).max(1);
        *self.latest.lock().unwrap() = Some(VideoFrameSnapshot {
            generation: next,
            size,
            data,
        });
        self.generation.store(next, Ordering::Release);
        next
    }

    pub fn snapshot(&self) -> Option<VideoFrameSnapshot> {
        self.latest.lock().unwrap().clone()
    }
}

pub(crate) struct SharedPlayerState {
    pub slot: FrameSlot,
    pub events: Mutex<VecDeque<VideoEvent>>,
    pub stats: Mutex<VideoStats>,
    pub video_size: Mutex<[u32; 2]>,
    pub target_size_packed: AtomicU64,
    pub duration: Mutex<f64>,
    pub current_time: Mutex<f64>,
    pub paused: AtomicBool,
    pub ended: AtomicBool,
}

impl SharedPlayerState {
    fn new() -> Self {
        Self {
            slot: FrameSlot::new(),
            events: Mutex::new(VecDeque::new()),
            stats: Mutex::new(VideoStats::default()),
            video_size: Mutex::new([0, 0]),
            target_size_packed: AtomicU64::new(0),
            duration: Mutex::new(0.0),
            current_time: Mutex::new(0.0),
            paused: AtomicBool::new(true),
            ended: AtomicBool::new(false),
        }
    }

    fn push_event(&self, event: VideoEvent, event_wake: &dyn Fn()) {
        let mut queue = self.events.lock().unwrap();
        if queue.len() > 256 {
            queue.pop_front();
        }
        queue.push_back(event);
        drop(queue);
        event_wake();
    }
}

#[derive(Default)]
struct WakeState {
    render_pending: bool,
    event_pending: bool,
    cmd_pending: bool,
}

struct WakeSignal {
    state: Mutex<WakeState>,
    cond: Condvar,
    render_wake: Arc<dyn Fn() + Send + Sync>,
    event_wake: Arc<dyn Fn() + Send + Sync>,
}

impl WakeSignal {
    fn notify(&self, update: impl FnOnce(&mut WakeState)) {
        let mut state = self.state.lock().unwrap();
        update(&mut state);
        self.cond.notify_one();
    }

    fn wait_and_take(&self, timeout: Duration) -> WakeState {
        let mut state = self.state.lock().unwrap();
        if !state.render_pending && !state.event_pending && !state.cmd_pending {
            let (guard, _) = self.cond.wait_timeout(state, timeout).unwrap();
            state = guard;
        }
        std::mem::take(&mut *state)
    }
}

unsafe extern "C" fn on_render_update(ctx: *mut c_void) {
    if ctx.is_null() {
        return;
    }
    let wake = unsafe { &*(ctx as *const WakeSignal) };
    wake.notify(|s| s.render_pending = true);
}

unsafe extern "C" fn on_mpv_wakeup(ctx: *mut c_void) {
    if ctx.is_null() {
        return;
    }
    let wake = unsafe { &*(ctx as *const WakeSignal) };
    wake.notify(|s| s.event_pending = true);
}

pub struct MpvPlayer {
    commands: mpsc::Sender<Command>,
    pub(crate) state: Arc<SharedPlayerState>,
    worker: Option<JoinHandle<()>>,
    wake: Arc<WakeSignal>,
}

impl MpvPlayer {
    pub fn spawn(
        render_wake: Arc<dyn Fn() + Send + Sync>,
        event_wake: Arc<dyn Fn() + Send + Sync>,
        global_epoch: Arc<AtomicU64>,
        dmabuf_enabled: Arc<AtomicBool>,
        allow_gl: bool,
        is_audio_only: bool,
    ) -> Result<Self, String> {
        let lib = MpvLib::load()?;
        let (tx, rx) = mpsc::channel();
        let state = Arc::new(SharedPlayerState::new());
        let wake = Arc::new(WakeSignal {
            state: Mutex::new(WakeState::default()),
            cond: Condvar::new(),
            render_wake,
            event_wake,
        });

        let state_bg = Arc::clone(&state);
        let wake_bg = Arc::clone(&wake);
        let worker = thread::Builder::new()
            .name("oxreact-video".into())
            .spawn(move || {
                run_player_thread(
                    lib,
                    rx,
                    state_bg,
                    wake_bg,
                    global_epoch,
                    dmabuf_enabled,
                    allow_gl && !is_audio_only,
                    is_audio_only,
                );
            })
            .map_err(|e| format!("failed to spawn oxreact-video thread: {e}"))?;

        Ok(Self {
            commands: tx,
            state,
            worker: Some(worker),
            wake,
        })
    }

    pub(crate) fn send(&self, cmd: Command) {
        let _ = self.commands.send(cmd);
        self.wake.notify(|s| s.cmd_pending = true);
    }

    pub fn drain_events(&self) -> Vec<VideoEvent> {
        self.state.events.lock().unwrap().drain(..).collect()
    }

    pub fn stats(&self) -> VideoStats {
        self.state.stats.lock().unwrap().clone()
    }

    pub fn video_size(&self) -> [u32; 2] {
        *self.state.video_size.lock().unwrap()
    }

    pub fn snapshot(&self) -> Option<VideoFrameSnapshot> {
        self.state.slot.snapshot()
    }
}

impl Drop for MpvPlayer {
    fn drop(&mut self) {
        self.send(Command::Shutdown);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

enum RenderBackend {
    None,
    #[cfg(target_os = "linux")]
    Gl {
        egl: Box<crate::egl_gl::EglGlContext>,
        ctx: *mut mpv_render_context,
        scratch: Vec<u8>,
        active_dmabuf: bool,
    },
    Sw {
        ctx: *mut mpv_render_context,
        buffers: [Vec<u8>; 2],
        front: usize,
    },
}

impl RenderBackend {
    fn name(&self) -> &'static str {
        match self {
            Self::None => "audio-only",
            #[cfg(target_os = "linux")]
            Self::Gl {
                active_dmabuf: true,
                ..
            } => "mpv-egl-dmabuf",
            #[cfg(target_os = "linux")]
            Self::Gl {
                active_dmabuf: false,
                ..
            } => "mpv-egl-pbo",
            Self::Sw { .. } => "mpv-sw",
        }
    }

    fn ctx(&self) -> *mut mpv_render_context {
        match self {
            Self::None => ptr::null_mut(),
            #[cfg(target_os = "linux")]
            Self::Gl { ctx, .. } => *ctx,
            Self::Sw { ctx, .. } => *ctx,
        }
    }
}

fn init_render_backend(
    lib: &'static MpvLib,
    mpv: *mut mpv_handle,
    allow_gl: bool,
    is_audio_only: bool,
) -> RenderBackend {
    if is_audio_only {
        return RenderBackend::None;
    }

    // Tier 1: Headless EGL/GLES 3.0 + double-buffered async PBO.
    #[cfg(target_os = "linux")]
    if allow_gl && std::env::var("OXREACT_VIDEO_SW").as_deref() != Ok("1") {
        match crate::egl_gl::EglGlContext::try_new() {
            Ok(egl) => {
                let mut egl_box = Box::new(egl);
                let init = mpv_opengl_init_params {
                    get_proc_address: Some(crate::egl_gl::EglGlContext::get_proc_address_cb),
                    get_proc_address_ctx: (&mut *egl_box as *mut crate::egl_gl::EglGlContext)
                        .cast(),
                };
                let drm_fd = egl_box.drm_fd();
                let drm_params = mpv_opengl_drm_params_v2 {
                    fd: -1,
                    crtc_id: 0,
                    connector_id: 0,
                    atomic_request_ptr: ptr::null_mut(),
                    render_fd: drm_fd,
                };
                let mut params = if drm_fd >= 0 {
                    vec![
                        mpv_render_param {
                            type_: MPV_RENDER_PARAM_API_TYPE,
                            data: MpvLib::api_gl_ptr(),
                        },
                        mpv_render_param {
                            type_: MPV_RENDER_PARAM_OPENGL_INIT_PARAMS,
                            data: (&init as *const mpv_opengl_init_params) as *mut c_void,
                        },
                        mpv_render_param {
                            type_: MPV_RENDER_PARAM_DRM_DISPLAY_V2,
                            data: (&drm_params as *const mpv_opengl_drm_params_v2) as *mut c_void,
                        },
                        mpv_render_param {
                            type_: MPV_RENDER_PARAM_INVALID,
                            data: ptr::null_mut(),
                        },
                    ]
                } else {
                    vec![
                        mpv_render_param {
                            type_: MPV_RENDER_PARAM_API_TYPE,
                            data: MpvLib::api_gl_ptr(),
                        },
                        mpv_render_param {
                            type_: MPV_RENDER_PARAM_OPENGL_INIT_PARAMS,
                            data: (&init as *const mpv_opengl_init_params) as *mut c_void,
                        },
                        mpv_render_param {
                            type_: MPV_RENDER_PARAM_INVALID,
                            data: ptr::null_mut(),
                        },
                    ]
                };
                let mut ctx: *mut mpv_render_context = ptr::null_mut();
                let rc = unsafe { (lib.render_context_create)(&mut ctx, mpv, params.as_mut_ptr()) };
                if rc >= 0 && !ctx.is_null() {
                    return RenderBackend::Gl {
                        egl: egl_box,
                        ctx,
                        scratch: Vec::new(),
                        active_dmabuf: false,
                    };
                }
                eprintln!(
                    "oxreact-video: EGL/GLES render context failed ({}); falling back to SW",
                    lib.err_msg(rc)
                );
            }
            Err(reason) => {
                if std::env::var("OXREACT_VIDEO_LOG").as_deref() == Ok("1") {
                    eprintln!("oxreact-video: EGL/GLES unavailable ({reason}); using SW fallback");
                }
            }
        }
    }

    #[cfg(not(target_os = "linux"))]
    let _ = allow_gl;

    // Tier 2: Universal software surface fallback (still hardware-decodes via hwdec=auto-copy).
    let mut params = [
        mpv_render_param {
            type_: MPV_RENDER_PARAM_API_TYPE,
            data: MpvLib::api_sw_ptr(),
        },
        mpv_render_param {
            type_: MPV_RENDER_PARAM_INVALID,
            data: ptr::null_mut(),
        },
    ];
    let mut ctx: *mut mpv_render_context = ptr::null_mut();
    let rc = unsafe { (lib.render_context_create)(&mut ctx, mpv, params.as_mut_ptr()) };
    if rc < 0 || ctx.is_null() {
        eprintln!(
            "oxreact-video: SW render context create failed: {}",
            lib.err_msg(rc)
        );
        return RenderBackend::None;
    }
    RenderBackend::Sw {
        ctx,
        buffers: [Vec::new(), Vec::new()],
        front: 0,
    }
}

fn configure_mpv_options(lib: &'static MpvLib, mpv: *mut mpv_handle, is_audio_only: bool) {
    unsafe {
        lib.set_option_str(mpv, "terminal", "no");
        lib.set_option_str(mpv, "msg-level", "all=warn");
        lib.set_option_str(mpv, "config", "no");
        lib.set_option_str(mpv, "load-scripts", "no");
        lib.set_option_str(mpv, "osc", "no");
        lib.set_option_str(mpv, "osd-level", "0");
        lib.set_option_str(mpv, "input-default-bindings", "no");
        lib.set_option_str(mpv, "input-vo-keyboard", "no");
        lib.set_option_str(mpv, "idle", "yes");
        lib.set_option_str(mpv, "keep-open", "yes");
        lib.set_option_str(mpv, "sub-auto", "no");
        lib.set_option_str(mpv, "audio-pitch-correction", "yes");
        lib.set_option_str(mpv, "cache", "yes");
        lib.set_option_str(mpv, "demuxer-max-bytes", "128MiB");
        lib.set_option_str(mpv, "demuxer-max-back-bytes", "32MiB");
        lib.set_option_str(mpv, "user-agent", "AetherDesktop/1.0");
        lib.set_option_str(mpv, "video-timing-offset", "0");
        lib.set_option_str(mpv, "pause", "yes");
        if is_audio_only {
            lib.set_option_str(mpv, "vo", "null");
            lib.set_option_str(mpv, "vid", "no");
        } else {
            lib.set_option_str(mpv, "vo", "libmpv");
            lib.set_option_str(mpv, "hwdec", "vaapi,auto-safe");
            lib.set_option_str(mpv, "gpu-hwdec-interop", "auto");
            // Desktop color-management & HDR tone-mapping matching sRGB/2.2 displays.
            lib.set_option_str(mpv, "target-prim", "bt.709");
            lib.set_option_str(mpv, "target-trc", "gamma2.2");
            lib.set_option_str(mpv, "video-output-levels", "full");
            lib.set_option_str(mpv, "tone-mapping", "bt.2390");
            lib.set_option_str(mpv, "gamut-mapping-mode", "perceptual");
            lib.set_option_str(mpv, "hdr-compute-peak", "auto");
            lib.set_option_str(mpv, "dither-depth", "auto");
            lib.set_option_str(mpv, "background-color", "#000000");
            lib.set_option_str(mpv, "keepaspect", "yes");
            // Crisp full-viewport subtitle rasterization.
            lib.set_option_str(mpv, "sub-hinting", "light");
            lib.set_option_str(mpv, "sub-use-margins", "yes");
            lib.set_option_str(mpv, "blend-subtitles", "no");
            lib.set_option_str(mpv, "sub-scale-by-window", "yes");
            lib.set_option_str(mpv, "sub-scale-with-window", "yes");
        }
    }
}

fn run_player_thread(
    lib: &'static MpvLib,
    rx: mpsc::Receiver<Command>,
    state: Arc<SharedPlayerState>,
    wake: Arc<WakeSignal>,
    global_epoch: Arc<AtomicU64>,
    dmabuf_enabled: Arc<AtomicBool>,
    allow_gl: bool,
    is_audio_only: bool,
) {
    let mpv = unsafe { (lib.create)() };
    if mpv.is_null() {
        state.push_event(
            VideoEvent::Error {
                code: 4,
                message: "mpv_create() returned null".into(),
            },
            &*wake.event_wake,
        );
        return;
    }

    configure_mpv_options(lib, mpv, is_audio_only);
    let init_rc = unsafe { (lib.initialize)(mpv) };
    if init_rc < 0 {
        let msg = lib.err_msg(init_rc);
        unsafe { (lib.terminate_destroy)(mpv) };
        state.push_event(
            VideoEvent::Error {
                code: 4,
                message: format!("mpv_initialize failed: {msg}"),
            },
            &*wake.event_wake,
        );
        return;
    }

    let wake_ptr = Arc::as_ptr(&wake) as *mut c_void;
    unsafe {
        (lib.set_wakeup_callback)(mpv, Some(on_mpv_wakeup), wake_ptr);
        lib.observe(mpv, "duration", MPV_FORMAT_DOUBLE);
        lib.observe(mpv, "pause", MPV_FORMAT_FLAG);
        lib.observe(mpv, "core-idle", MPV_FORMAT_FLAG);
        lib.observe(mpv, "paused-for-cache", MPV_FORMAT_FLAG);
        lib.observe(mpv, "eof-reached", MPV_FORMAT_FLAG);
        lib.observe(mpv, "volume", MPV_FORMAT_DOUBLE);
        lib.observe(mpv, "mute", MPV_FORMAT_FLAG);
        lib.observe(mpv, "track-list/count", MPV_FORMAT_INT64);
        lib.observe(mpv, "video-params/dw", MPV_FORMAT_INT64);
        lib.observe(mpv, "video-params/dh", MPV_FORMAT_INT64);
    }

    let mut backend = init_render_backend(lib, mpv, allow_gl, is_audio_only);
    if matches!(backend, RenderBackend::Sw { .. }) {
        unsafe { lib.set_prop_str(mpv, "hwdec", "auto-copy") };
    }
    let render_ctx = backend.ctx();
    if !render_ctx.is_null() {
        unsafe {
            (lib.render_context_set_update_callback)(render_ctx, Some(on_render_update), wake_ptr);
        }
    }
    state.stats.lock().unwrap().backend = backend.name().to_owned();

    let mut target_size: [u32; 2] = [0, 0];
    let mut force_rerender = false;
    let mut last_time_emit = Instant::now() - Duration::from_secs(1);
    let mut last_stats_refresh = Instant::now() - Duration::from_secs(1);
    let mut last_emitted_pos: Option<(f64, f64)> = None;
    let mut stats_refreshed_while_paused = false;
    let mut metadata_sent = false;
    let mut last_video_size: [u32; 2] = [0, 0];
    let mut running = true;

    while running {
        while let Ok(cmd) = rx.try_recv() {
            match cmd {
                Command::Load(url) => {
                    metadata_sent = false;
                    last_emitted_pos = None;
                    stats_refreshed_while_paused = false;
                    state.ended.store(false, Ordering::Release);
                    unsafe {
                        lib.cmd(mpv, &["loadfile", &url, "replace"]);
                    }
                }
                Command::Play => {
                    stats_refreshed_while_paused = false;
                    state.ended.store(false, Ordering::Release);
                    unsafe { lib.set_prop_flag(mpv, "pause", false) };
                }
                Command::Pause => {
                    unsafe { lib.set_prop_flag(mpv, "pause", true) };
                }
                Command::Seek(seconds) => {
                    last_emitted_pos = None;
                    stats_refreshed_while_paused = false;
                    let s = format!("{:.3}", seconds.max(0.0));
                    unsafe { lib.cmd_async(mpv, &["seek", &s, "absolute", "exact"]) };
                }
                Command::SetVolume(vol) => {
                    let v = (vol.clamp(0.0, 1.0) * 100.0).clamp(0.0, 100.0);
                    unsafe { lib.set_prop_double(mpv, "volume", v) };
                }
                Command::SetMuted(muted) => {
                    unsafe { lib.set_prop_flag(mpv, "mute", muted) };
                }
                Command::SetRate(rate) => {
                    unsafe { lib.set_prop_double(mpv, "speed", rate.clamp(0.25, 4.0)) };
                }
                Command::SetAudioTrack(id) => {
                    unsafe { lib.set_prop_int64(mpv, "aid", id) };
                }
                Command::SetSubtitleTrack(Some(id)) => {
                    unsafe { lib.set_prop_int64(mpv, "sid", id) };
                }
                Command::SetSubtitleTrack(None) => {
                    unsafe { lib.set_prop_str(mpv, "sid", "no") };
                }
                Command::AddExternalSubtitle { url, title } => unsafe {
                    if title.is_empty() {
                        lib.cmd_async(mpv, &["sub-add", &url, "select"]);
                    } else {
                        lib.cmd_async(mpv, &["sub-add", &url, "select", &title]);
                    }
                },
                Command::SetSubtitleStyle(style) => {
                    let size = style.font_size_px.clamp(10.0, 72.0) * 1.6;
                    let opacity = style.bg_opacity.clamp(0.0, 1.0);
                    unsafe {
                        lib.set_prop_double(mpv, "sub-font-size", size);
                        if opacity <= 0.01 {
                            lib.set_prop_str(mpv, "sub-border-style", "outline-and-shadow");
                            lib.set_prop_str(mpv, "sub-border-size", "2.2");
                            lib.set_prop_str(mpv, "sub-back-color", "0/0/0/0.600");
                        } else {
                            let bg = format!("0/0/0/{opacity:.3}");
                            lib.set_prop_str(mpv, "sub-back-color", &bg);
                            lib.set_prop_str(mpv, "sub-border-style", "background-box");
                            lib.set_prop_str(mpv, "sub-border-size", "4");
                        }
                    }
                    if !render_ctx.is_null() && last_video_size[0] > 0 && last_video_size[1] > 0 {
                        force_rerender = true;
                    }
                }
                Command::SetTargetSize(size) => {
                    if size != target_size {
                        target_size = size;
                        force_rerender = true;
                    }
                }
                Command::Shutdown => {
                    running = false;
                    break;
                }
            }
        }
        if !running {
            break;
        }

        // Drain all queued mpv events (non-blocking).
        loop {
            let ev = unsafe { (lib.wait_event)(mpv, 0.0) };
            if ev.is_null() {
                break;
            }
            let event = unsafe { &*ev };
            match event.event_id {
                MPV_EVENT_NONE => break,
                MPV_EVENT_SHUTDOWN => {
                    running = false;
                    break;
                }
                MPV_EVENT_FILE_LOADED => {
                    let duration = unsafe { lib.get_prop_double(mpv, "duration") }.unwrap_or(0.0);
                    let w = unsafe {
                        lib.get_prop_int64(mpv, "width")
                            .or_else(|| lib.get_prop_int64(mpv, "video-params/dw"))
                    }
                    .unwrap_or(0)
                    .max(0) as u32;
                    let h = unsafe {
                        lib.get_prop_int64(mpv, "height")
                            .or_else(|| lib.get_prop_int64(mpv, "video-params/dh"))
                    }
                    .unwrap_or(0)
                    .max(0) as u32;
                    *state.duration.lock().unwrap() = duration;
                    *state.video_size.lock().unwrap() = [w, h];
                    last_video_size = [w, h];
                    let (audio_tracks, text_tracks) = unsafe { lib.read_tracks(mpv) };
                    metadata_sent = true;
                    last_emitted_pos = None;
                    stats_refreshed_while_paused = false;
                    state.push_event(
                        VideoEvent::LoadedMetadata {
                            duration,
                            width: w,
                            height: h,
                            audio_tracks,
                            text_tracks,
                        },
                        &*wake.event_wake,
                    );
                    state.push_event(VideoEvent::CanPlay, &*wake.event_wake);
                }
                MPV_EVENT_VIDEO_RECONFIG => {
                    let w = unsafe {
                        lib.get_prop_int64(mpv, "video-params/dw")
                            .or_else(|| lib.get_prop_int64(mpv, "width"))
                    }
                    .unwrap_or(0)
                    .max(0) as u32;
                    let h = unsafe {
                        lib.get_prop_int64(mpv, "video-params/dh")
                            .or_else(|| lib.get_prop_int64(mpv, "height"))
                    }
                    .unwrap_or(0)
                    .max(0) as u32;
                    if [w, h] != last_video_size && w > 0 && h > 0 {
                        last_video_size = [w, h];
                        *state.video_size.lock().unwrap() = [w, h];
                        if metadata_sent {
                            let duration = *state.duration.lock().unwrap();
                            let (audio_tracks, text_tracks) = unsafe { lib.read_tracks(mpv) };
                            state.push_event(
                                VideoEvent::LoadedMetadata {
                                    duration,
                                    width: w,
                                    height: h,
                                    audio_tracks,
                                    text_tracks,
                                },
                                &*wake.event_wake,
                            );
                        }
                    }
                }
                MPV_EVENT_SEEK => {
                    state.push_event(VideoEvent::Waiting, &*wake.event_wake);
                }
                MPV_EVENT_PLAYBACK_RESTART => {
                    let pos = unsafe { lib.get_prop_double(mpv, "time-pos") }.unwrap_or(0.0);
                    *state.current_time.lock().unwrap() = pos;
                    last_emitted_pos = None;
                    stats_refreshed_while_paused = false;
                    state.push_event(VideoEvent::Seeked { current_time: pos }, &*wake.event_wake);
                    if !state.paused.load(Ordering::Acquire) {
                        state.push_event(VideoEvent::Playing, &*wake.event_wake);
                    }
                }
                MPV_EVENT_END_FILE => {
                    if !event.data.is_null() {
                        let end = unsafe { &*(event.data as *const mpv_event_end_file) };
                        if end.reason == MPV_END_FILE_REASON_ERROR {
                            state.push_event(
                                VideoEvent::Error {
                                    code: 4,
                                    message: lib.err_msg(end.error),
                                },
                                &*wake.event_wake,
                            );
                        } else if end.reason == MPV_END_FILE_REASON_EOF {
                            let dur = *state.duration.lock().unwrap();
                            state.ended.store(true, Ordering::Release);
                            state.push_event(
                                VideoEvent::Ended {
                                    current_time: dur,
                                    duration: dur,
                                },
                                &*wake.event_wake,
                            );
                        }
                    }
                }
                MPV_EVENT_PROPERTY_CHANGE => {
                    if !event.data.is_null() {
                        let prop = unsafe { &*(event.data as *const mpv_event_property) };
                        let name = if prop.name.is_null() {
                            ""
                        } else {
                            unsafe { CStr::from_ptr(prop.name).to_str().unwrap_or("") }
                        };
                        match (name, prop.format) {
                            ("pause", MPV_FORMAT_FLAG) if !prop.data.is_null() => {
                                let paused = unsafe { *(prop.data as *const c_int) } != 0;
                                state.paused.store(paused, Ordering::Release);
                                state.push_event(
                                    if paused {
                                        VideoEvent::Paused
                                    } else {
                                        VideoEvent::Playing
                                    },
                                    &*wake.event_wake,
                                );
                            }
                            ("paused-for-cache", MPV_FORMAT_FLAG) if !prop.data.is_null() => {
                                let buffering = unsafe { *(prop.data as *const c_int) } != 0;
                                state.push_event(
                                    if buffering {
                                        VideoEvent::Waiting
                                    } else if !state.paused.load(Ordering::Acquire) {
                                        VideoEvent::Playing
                                    } else {
                                        VideoEvent::CanPlay
                                    },
                                    &*wake.event_wake,
                                );
                            }
                            ("eof-reached", MPV_FORMAT_FLAG) if !prop.data.is_null() => {
                                let eof = unsafe { *(prop.data as *const c_int) } != 0;
                                if eof && !state.ended.swap(true, Ordering::AcqRel) {
                                    let dur = *state.duration.lock().unwrap();
                                    let pos = unsafe { lib.get_prop_double(mpv, "time-pos") }
                                        .unwrap_or(dur);
                                    state.push_event(
                                        VideoEvent::Ended {
                                            current_time: pos,
                                            duration: dur,
                                        },
                                        &*wake.event_wake,
                                    );
                                }
                            }
                            ("duration", MPV_FORMAT_DOUBLE) if !prop.data.is_null() => {
                                let dur = unsafe { *(prop.data as *const f64) };
                                if dur.is_finite() {
                                    *state.duration.lock().unwrap() = dur;
                                }
                            }
                            ("volume", MPV_FORMAT_DOUBLE) | ("mute", MPV_FORMAT_FLAG) => {
                                let vol = unsafe { lib.get_prop_double(mpv, "volume") }
                                    .unwrap_or(100.0)
                                    / 100.0;
                                let muted =
                                    unsafe { lib.get_prop_flag(mpv, "mute") }.unwrap_or(false);
                                state.push_event(
                                    VideoEvent::VolumeChanged { volume: vol, muted },
                                    &*wake.event_wake,
                                );
                            }
                            ("track-list/count", _) if metadata_sent => {
                                let (audio_tracks, text_tracks) = unsafe { lib.read_tracks(mpv) };
                                state.push_event(
                                    VideoEvent::TracksChanged {
                                        audio_tracks,
                                        text_tracks,
                                    },
                                    &*wake.event_wake,
                                );
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        if !running {
            break;
        }

        // Throttled TimeUpdate (~4 Hz while playing; only on pos/dur change while paused)
        // and Stats (~1 Hz while playing; once while paused).
        let now = Instant::now();
        let is_paused = state.paused.load(Ordering::Acquire);
        if !is_paused {
            stats_refreshed_while_paused = false;
        }
        let check_time_update = metadata_sent
            && (if is_paused {
                last_emitted_pos.is_none()
                    || now.duration_since(last_time_emit) >= Duration::from_millis(250)
            } else {
                now.duration_since(last_time_emit) >= Duration::from_millis(250)
            });
        if check_time_update {
            let pos = unsafe { lib.get_prop_double(mpv, "time-pos") }.unwrap_or(0.0);
            let dur = unsafe { lib.get_prop_double(mpv, "duration") }
                .unwrap_or_else(|| *state.duration.lock().unwrap());
            let changed = last_emitted_pos
                .is_none_or(|(p, d)| (pos - p).abs() > 1e-3 || (dur - d).abs() > 1e-3);
            if !is_paused || changed {
                let cache_end =
                    unsafe { lib.get_prop_double(mpv, "demuxer-cache-time") }.unwrap_or(pos);
                *state.current_time.lock().unwrap() = pos;
                *state.duration.lock().unwrap() = dur;
                state.push_event(
                    VideoEvent::TimeUpdate {
                        current_time: pos,
                        duration: dur,
                        buffered_end: cache_end,
                    },
                    &*wake.event_wake,
                );
                last_emitted_pos = Some((pos, dur));
            }
            last_time_emit = now;
        }
        if metadata_sent
            && now.duration_since(last_stats_refresh) >= Duration::from_secs(1)
            && (!is_paused || !stats_refreshed_while_paused)
        {
            refresh_stats(lib, mpv, &backend, last_video_size, &state);
            last_stats_refresh = now;
            if is_paused {
                stats_refreshed_while_paused = true;
            }
        }

        // Sleep until a callback or command wakes us, or ~250ms while playing for TimeUpdate.
        let timeout = if force_rerender {
            Duration::ZERO
        } else if !state.paused.load(Ordering::Acquire) {
            Duration::from_millis(250)
        } else {
            Duration::from_millis(500)
        };
        let woke = wake.wait_and_take(timeout);

        if (woke.render_pending || force_rerender) && !render_ctx.is_null() {
            let flags = unsafe { (lib.render_context_update)(render_ctx) };
            let need_render = (flags & MPV_RENDER_UPDATE_FRAME) != 0 || force_rerender;
            force_rerender = false;
            if need_render {
                let size = pick_render_size(last_video_size, target_size);
                let use_dmabuf = dmabuf_enabled.load(Ordering::Acquire);
                if size[0] > 0
                    && size[1] > 0
                    && render_one_frame(lib, &mut backend, size, &state, use_dmabuf)
                {
                    global_epoch.fetch_add(1, Ordering::AcqRel);
                    (wake.render_wake)();
                }
            }
        }
    }

    // Teardown in strict libmpv order: clear callbacks and free render context
    // BEFORE mpv_terminate_destroy.
    let ctx = backend.ctx();
    if !ctx.is_null() {
        unsafe {
            (lib.render_context_set_update_callback)(ctx, None, ptr::null_mut());
            (lib.render_context_free)(ctx);
        }
    }
    unsafe {
        (lib.set_wakeup_callback)(mpv, None, ptr::null_mut());
    }
    drop(backend);
    unsafe { (lib.terminate_destroy)(mpv) };
}

fn pick_render_size(video: [u32; 2], target: [u32; 2]) -> [u32; 2] {
    const MAX_W: f64 = 3840.0;
    const MAX_H: f64 = 2160.0;
    let [vw, vh] = video;
    if vw == 0 || vh == 0 {
        return [0, 0];
    }
    let [tw, th] = target;
    if tw == 0 || th == 0 {
        return [vw.min(1920), vh.min(1080)];
    }
    let fw = tw as f64;
    let fh = th as f64;
    if fw > MAX_W || fh > MAX_H {
        let scale = (MAX_W / fw).min(MAX_H / fh);
        return [
            ((fw * scale).round() as u32).max(2),
            ((fh * scale).round() as u32).max(2),
        ];
    }
    [tw.max(2), th.max(2)]
}

fn render_one_frame(
    lib: &'static MpvLib,
    backend: &mut RenderBackend,
    size: [u32; 2],
    state: &SharedPlayerState,
    use_dmabuf: bool,
) -> bool {
    match backend {
        RenderBackend::None => false,
        #[cfg(target_os = "linux")]
        RenderBackend::Gl {
            egl,
            ctx,
            scratch,
            active_dmabuf,
        } => {
            if use_dmabuf && egl.supports_dmabuf() {
                match egl.ensure_target_dmabuf(size) {
                    Ok((fbo, slot)) => {
                        let fbo_param = mpv_opengl_fbo {
                            fbo,
                            w: size[0] as c_int,
                            h: size[1] as c_int,
                            internal_format: crate::egl_gl::GL_RGBA8_INTERNAL_FORMAT,
                        };
                        let mut flip_y: c_int = 0;
                        let mut block: c_int = 0;
                        let mut params = [
                            mpv_render_param {
                                type_: MPV_RENDER_PARAM_OPENGL_FBO,
                                data: (&fbo_param as *const mpv_opengl_fbo) as *mut c_void,
                            },
                            mpv_render_param {
                                type_: MPV_RENDER_PARAM_FLIP_Y,
                                data: (&mut flip_y as *mut c_int).cast(),
                            },
                            mpv_render_param {
                                type_: MPV_RENDER_PARAM_BLOCK_FOR_TARGET_TIME,
                                data: (&mut block as *mut c_int).cast(),
                            },
                            mpv_render_param {
                                type_: MPV_RENDER_PARAM_INVALID,
                                data: ptr::null_mut(),
                            },
                        ];
                        let rc = unsafe { (lib.render_context_render)(*ctx, params.as_mut_ptr()) };
                        if rc < 0 {
                            return false;
                        }
                        let exported = egl.finish_dmabuf_slot(slot);
                        unsafe { (lib.render_context_report_swap)(*ctx) };
                        if let Some(dmabuf) = exported {
                            *active_dmabuf = true;
                            state.slot.publish(size, VideoFrameData::Dmabuf(dmabuf));
                            return true;
                        }
                    }
                    Err(err) => {
                        eprintln!(
                            "oxreact-video: DMA-BUF export unavailable ({err}); falling back to PBO"
                        );
                    }
                }
            }
            *active_dmabuf = false;
            let Ok(fbo) = egl.ensure_target(size) else {
                return false;
            };
            let fbo_param = mpv_opengl_fbo {
                fbo,
                w: size[0] as c_int,
                h: size[1] as c_int,
                internal_format: crate::egl_gl::GL_RGBA8_INTERNAL_FORMAT,
            };
            let mut flip_y: c_int = 0;
            let mut block: c_int = 0;
            let mut params = [
                mpv_render_param {
                    type_: MPV_RENDER_PARAM_OPENGL_FBO,
                    data: (&fbo_param as *const mpv_opengl_fbo) as *mut c_void,
                },
                mpv_render_param {
                    type_: MPV_RENDER_PARAM_FLIP_Y,
                    data: (&mut flip_y as *mut c_int).cast(),
                },
                mpv_render_param {
                    type_: MPV_RENDER_PARAM_BLOCK_FOR_TARGET_TIME,
                    data: (&mut block as *mut c_int).cast(),
                },
                mpv_render_param {
                    type_: MPV_RENDER_PARAM_INVALID,
                    data: ptr::null_mut(),
                },
            ];
            let rc = unsafe { (lib.render_context_render)(*ctx, params.as_mut_ptr()) };
            if rc < 0 {
                return false;
            }
            let ok = egl.read_async_pbo(scratch);
            unsafe { (lib.render_context_report_swap)(*ctx) };
            if ok {
                let pixels: Arc<[u8]> = Arc::from(scratch.as_slice());
                state.slot.publish(
                    size,
                    VideoFrameData::Pixels {
                        stride: size[0] * 4,
                        pixels,
                    },
                );
            }
            ok
        }
        RenderBackend::Sw {
            ctx,
            buffers,
            front,
        } => {
            let [w, h] = size;
            let stride = ((w as usize) * 4).next_multiple_of(64);
            let needed = stride * (h as usize);
            let idx = 1 - *front;
            if buffers[idx].len() != needed {
                buffers[idx].resize(needed, 0);
            }
            let mut sw_size = [w as c_int, h as c_int];
            let mut sw_stride = stride;
            let mut block: c_int = 0;
            let mut params = [
                mpv_render_param {
                    type_: MPV_RENDER_PARAM_SW_SIZE,
                    data: sw_size.as_mut_ptr().cast(),
                },
                mpv_render_param {
                    type_: MPV_RENDER_PARAM_SW_FORMAT,
                    data: MpvLib::format_rgb0_ptr(),
                },
                mpv_render_param {
                    type_: MPV_RENDER_PARAM_SW_STRIDE,
                    data: (&mut sw_stride as *mut usize).cast(),
                },
                mpv_render_param {
                    type_: MPV_RENDER_PARAM_SW_POINTER,
                    data: buffers[idx].as_mut_ptr().cast(),
                },
                mpv_render_param {
                    type_: MPV_RENDER_PARAM_BLOCK_FOR_TARGET_TIME,
                    data: (&mut block as *mut c_int).cast(),
                },
                mpv_render_param {
                    type_: MPV_RENDER_PARAM_INVALID,
                    data: ptr::null_mut(),
                },
            ];
            let rc = unsafe { (lib.render_context_render)(*ctx, params.as_mut_ptr()) };
            if rc < 0 {
                return false;
            }
            unsafe { (lib.render_context_report_swap)(*ctx) };
            *front = idx;
            let pixels: Arc<[u8]> = Arc::from(buffers[idx].as_slice());
            state.slot.publish(
                size,
                VideoFrameData::Pixels {
                    stride: stride as u32,
                    pixels,
                },
            );
            true
        }
    }
}

fn refresh_stats(
    lib: &'static MpvLib,
    mpv: *mut mpv_handle,
    backend: &RenderBackend,
    video_size: [u32; 2],
    state: &SharedPlayerState,
) {
    let stats = unsafe {
        VideoStats {
            backend: backend.name().to_owned(),
            video_codec: lib.get_prop_string(mpv, "video-codec").unwrap_or_default(),
            hwdec_current: lib
                .get_prop_string(mpv, "hwdec-current")
                .unwrap_or_default(),
            audio_codec: lib.get_prop_string(mpv, "audio-codec").unwrap_or_default(),
            audio_channels: lib
                .get_prop_int64(mpv, "audio-params/channel-count")
                .unwrap_or(0),
            audio_sample_rate: lib
                .get_prop_int64(mpv, "audio-params/samplerate")
                .unwrap_or(0),
            width: video_size[0],
            height: video_size[1],
            fps: lib
                .get_prop_double(mpv, "estimated-vf-fps")
                .or_else(|| lib.get_prop_double(mpv, "container-fps"))
                .unwrap_or(0.0),
            dropped_frames: lib.get_prop_int64(mpv, "frame-drop-count").unwrap_or(0),
            video_bitrate: lib.get_prop_double(mpv, "video-bitrate").unwrap_or(0.0),
            audio_bitrate: lib.get_prop_double(mpv, "audio-bitrate").unwrap_or(0.0),
            cache_duration: lib
                .get_prop_double(mpv, "demuxer-cache-duration")
                .unwrap_or(0.0),
        }
    };
    *state.stats.lock().unwrap() = stats;
}

#[cfg(test)]
mod tests {
    use super::pick_render_size;

    #[test]
    fn pick_render_size_handles_zero_dimensions() {
        assert_eq!(pick_render_size([0, 0], [1920, 1080]), [0, 0]);
        assert_eq!(pick_render_size([1920, 800], [0, 0]), [1920, 800]);
        assert_eq!(pick_render_size([3840, 2160], [0, 0]), [1920, 1080]);
    }

    #[test]
    fn pick_render_size_preserves_exact_target_including_odd_and_upscale() {
        assert_eq!(pick_render_size([1280, 534], [1920, 1080]), [1920, 1080]);
        assert_eq!(pick_render_size([1920, 800], [937, 1007]), [937, 1007]);
        assert_eq!(pick_render_size([1920, 1080], [1, 1]), [2, 2]);
    }

    #[test]
    fn pick_render_size_caps_oversized_targets_proportionally() {
        assert_eq!(pick_render_size([1920, 1080], [7680, 4320]), [3840, 2160]);
        assert_eq!(pick_render_size([1920, 1080], [5000, 2000]), [3840, 1536]);
    }
}
