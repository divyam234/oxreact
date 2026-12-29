// SPDX-License-Identifier: MIT
//! Dynamic FFI bindings for `libmpv` client API v2 and render API.
//! Verified against mpv 0.42.0 (`mpv/client.h`, `mpv/render.h`, `mpv/render_gl.h`).

#![allow(unsafe_code, non_camel_case_types, dead_code)]

use std::ffi::{CStr, CString, c_char, c_double, c_int, c_uint, c_ulong, c_void};
use std::ptr;
use std::sync::OnceLock;

use libloading::Library;

pub type mpv_handle = c_void;
pub type mpv_render_context = c_void;

pub const MPV_FORMAT_NONE: c_int = 0;
pub const MPV_FORMAT_STRING: c_int = 1;
pub const MPV_FORMAT_OSD_STRING: c_int = 2;
pub const MPV_FORMAT_FLAG: c_int = 3;
pub const MPV_FORMAT_INT64: c_int = 4;
pub const MPV_FORMAT_DOUBLE: c_int = 5;
pub const MPV_FORMAT_NODE: c_int = 6;
pub const MPV_FORMAT_NODE_ARRAY: c_int = 7;
pub const MPV_FORMAT_NODE_MAP: c_int = 8;

pub const MPV_EVENT_NONE: c_int = 0;
pub const MPV_EVENT_SHUTDOWN: c_int = 1;
pub const MPV_EVENT_LOG_MESSAGE: c_int = 2;
pub const MPV_EVENT_START_FILE: c_int = 6;
pub const MPV_EVENT_END_FILE: c_int = 7;
pub const MPV_EVENT_FILE_LOADED: c_int = 8;
pub const MPV_EVENT_VIDEO_RECONFIG: c_int = 17;
pub const MPV_EVENT_AUDIO_RECONFIG: c_int = 18;
pub const MPV_EVENT_SEEK: c_int = 20;
pub const MPV_EVENT_PLAYBACK_RESTART: c_int = 21;
pub const MPV_EVENT_PROPERTY_CHANGE: c_int = 22;
pub const MPV_EVENT_QUEUE_OVERFLOW: c_int = 24;

pub const MPV_END_FILE_REASON_EOF: c_int = 0;
pub const MPV_END_FILE_REASON_STOP: c_int = 2;
pub const MPV_END_FILE_REASON_QUIT: c_int = 3;
pub const MPV_END_FILE_REASON_ERROR: c_int = 4;

pub const MPV_RENDER_PARAM_INVALID: c_int = 0;
pub const MPV_RENDER_PARAM_API_TYPE: c_int = 1;
pub const MPV_RENDER_PARAM_OPENGL_INIT_PARAMS: c_int = 2;
pub const MPV_RENDER_PARAM_OPENGL_FBO: c_int = 3;
pub const MPV_RENDER_PARAM_FLIP_Y: c_int = 4;
pub const MPV_RENDER_PARAM_ADVANCED_CONTROL: c_int = 10;
pub const MPV_RENDER_PARAM_BLOCK_FOR_TARGET_TIME: c_int = 12;
pub const MPV_RENDER_PARAM_DRM_DISPLAY_V2: c_int = 16;
pub const MPV_RENDER_PARAM_SW_SIZE: c_int = 17;
pub const MPV_RENDER_PARAM_SW_FORMAT: c_int = 18;
pub const MPV_RENDER_PARAM_SW_STRIDE: c_int = 19;
pub const MPV_RENDER_PARAM_SW_POINTER: c_int = 20;

pub const MPV_RENDER_UPDATE_FRAME: u64 = 1 << 0;

pub const MPV_RENDER_API_TYPE_OPENGL: &[u8] = b"opengl\0";
pub const MPV_RENDER_API_TYPE_SW: &[u8] = b"sw\0";
pub const MPV_SW_FORMAT_RGB0: &[u8] = b"rgb0\0";

#[repr(C)]
#[derive(Clone, Copy)]
pub union mpv_node_u {
    pub string: *mut c_char,
    pub flag: c_int,
    pub int64: i64,
    pub double_: c_double,
    pub list: *mut mpv_node_list,
    pub ba: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct mpv_node {
    pub u: mpv_node_u,
    pub format: c_int,
}

#[repr(C)]
pub struct mpv_node_list {
    pub num: c_int,
    pub values: *mut mpv_node,
    pub keys: *mut *mut c_char,
}

#[repr(C)]
pub struct mpv_event {
    pub event_id: c_int,
    pub error: c_int,
    pub reply_userdata: u64,
    pub data: *mut c_void,
}

#[repr(C)]
pub struct mpv_event_property {
    pub name: *const c_char,
    pub format: c_int,
    pub data: *mut c_void,
}

#[repr(C)]
pub struct mpv_event_end_file {
    pub reason: c_int,
    pub error: c_int,
    pub playlist_entry_id: i64,
    pub playlist_insert_id: i64,
    pub playlist_insert_num_entries: c_int,
}

#[repr(C)]
pub struct mpv_event_log_message {
    pub prefix: *const c_char,
    pub level: *const c_char,
    pub text: *const c_char,
    pub log_level: c_int,
}

#[repr(C)]
pub struct mpv_render_param {
    pub type_: c_int,
    pub data: *mut c_void,
}

#[repr(C)]
pub struct mpv_opengl_init_params {
    pub get_proc_address:
        Option<unsafe extern "C" fn(ctx: *mut c_void, name: *const c_char) -> *mut c_void>,
    pub get_proc_address_ctx: *mut c_void,
}

#[repr(C)]
pub struct mpv_opengl_fbo {
    pub fbo: c_int,
    pub w: c_int,
    pub h: c_int,
    pub internal_format: c_int,
}

#[repr(C)]
pub struct mpv_opengl_drm_params_v2 {
    pub fd: c_int,
    pub crtc_id: c_int,
    pub connector_id: c_int,
    pub atomic_request_ptr: *mut c_void,
    pub render_fd: c_int,
}

pub type mpv_render_update_fn = Option<unsafe extern "C" fn(cb_ctx: *mut c_void)>;
pub type mpv_wakeup_fn = Option<unsafe extern "C" fn(cb_ctx: *mut c_void)>;

pub struct MpvLib {
    _lib: Library,
    pub client_api_version: unsafe extern "C" fn() -> c_ulong,
    pub error_string: unsafe extern "C" fn(c_int) -> *const c_char,
    pub free: unsafe extern "C" fn(*mut c_void),
    pub free_node_contents: unsafe extern "C" fn(*mut mpv_node),
    pub create: unsafe extern "C" fn() -> *mut mpv_handle,
    pub initialize: unsafe extern "C" fn(*mut mpv_handle) -> c_int,
    pub terminate_destroy: unsafe extern "C" fn(*mut mpv_handle),
    pub set_option_string:
        unsafe extern "C" fn(*mut mpv_handle, *const c_char, *const c_char) -> c_int,
    pub set_property:
        unsafe extern "C" fn(*mut mpv_handle, *const c_char, c_int, *mut c_void) -> c_int,
    pub set_property_string:
        unsafe extern "C" fn(*mut mpv_handle, *const c_char, *const c_char) -> c_int,
    pub get_property:
        unsafe extern "C" fn(*mut mpv_handle, *const c_char, c_int, *mut c_void) -> c_int,
    pub get_property_string: unsafe extern "C" fn(*mut mpv_handle, *const c_char) -> *mut c_char,
    pub command: unsafe extern "C" fn(*mut mpv_handle, *const *const c_char) -> c_int,
    pub command_async:
        unsafe extern "C" fn(*mut mpv_handle, u64, *const *const c_char) -> c_int,
    pub observe_property:
        unsafe extern "C" fn(*mut mpv_handle, u64, *const c_char, c_int) -> c_int,
    pub wait_event: unsafe extern "C" fn(*mut mpv_handle, c_double) -> *mut mpv_event,
    pub wakeup: unsafe extern "C" fn(*mut mpv_handle),
    pub set_wakeup_callback: unsafe extern "C" fn(*mut mpv_handle, mpv_wakeup_fn, *mut c_void),
    pub render_context_create:
        unsafe extern "C" fn(*mut *mut mpv_render_context, *mut mpv_handle, *mut mpv_render_param)
            -> c_int,
    pub render_context_set_update_callback:
        unsafe extern "C" fn(*mut mpv_render_context, mpv_render_update_fn, *mut c_void),
    pub render_context_update: unsafe extern "C" fn(*mut mpv_render_context) -> u64,
    pub render_context_render:
        unsafe extern "C" fn(*mut mpv_render_context, *mut mpv_render_param) -> c_int,
    pub render_context_report_swap: unsafe extern "C" fn(*mut mpv_render_context),
    pub render_context_free: unsafe extern "C" fn(*mut mpv_render_context),
}

// Function pointers from a loaded shared library remain valid for the process lifetime.
unsafe impl Send for MpvLib {}
unsafe impl Sync for MpvLib {}

impl MpvLib {
    pub fn load() -> Result<&'static Self, String> {
        static LIB: OnceLock<Result<MpvLib, String>> = OnceLock::new();
        LIB.get_or_init(Self::open)
            .as_ref()
            .map_err(Clone::clone)
    }

    fn open() -> Result<Self, String> {
        // libmpv requires LC_NUMERIC=C before mpv_create().
        #[cfg(unix)]
        unsafe {
            let c = b"C\0";
            libc::setlocale(libc::LC_NUMERIC, c.as_ptr().cast());
        }

        let candidates: &[&str] = if cfg!(target_os = "macos") {
            &["libmpv.2.dylib", "libmpv.dylib"]
        } else if cfg!(windows) {
            &["libmpv-2.dll", "mpv-2.dll", "libmpv.dll"]
        } else {
            &["libmpv.so.2", "libmpv.so"]
        };

        let mut last_err = String::new();
        let mut opened = None;
        for name in candidates {
            match unsafe { Library::new(name) } {
                Ok(lib) => {
                    opened = Some(lib);
                    break;
                }
                Err(err) => {
                    last_err = format!("{name}: {err}");
                }
            }
        }
        let lib = opened.ok_or_else(|| format!("could not load libmpv ({last_err})"))?;

        macro_rules! sym {
            ($name:literal) => {
                *unsafe { lib.get($name) }
                    .map_err(|e| format!("missing libmpv symbol {:?}: {e}", $name))?
            };
        }

        Ok(Self {
            client_api_version: sym!(b"mpv_client_api_version\0"),
            error_string: sym!(b"mpv_error_string\0"),
            free: sym!(b"mpv_free\0"),
            free_node_contents: sym!(b"mpv_free_node_contents\0"),
            create: sym!(b"mpv_create\0"),
            initialize: sym!(b"mpv_initialize\0"),
            terminate_destroy: sym!(b"mpv_terminate_destroy\0"),
            set_option_string: sym!(b"mpv_set_option_string\0"),
            set_property: sym!(b"mpv_set_property\0"),
            set_property_string: sym!(b"mpv_set_property_string\0"),
            get_property: sym!(b"mpv_get_property\0"),
            get_property_string: sym!(b"mpv_get_property_string\0"),
            command: sym!(b"mpv_command\0"),
            command_async: sym!(b"mpv_command_async\0"),
            observe_property: sym!(b"mpv_observe_property\0"),
            wait_event: sym!(b"mpv_wait_event\0"),
            wakeup: sym!(b"mpv_wakeup\0"),
            set_wakeup_callback: sym!(b"mpv_set_wakeup_callback\0"),
            render_context_create: sym!(b"mpv_render_context_create\0"),
            render_context_set_update_callback: sym!(b"mpv_render_context_set_update_callback\0"),
            render_context_update: sym!(b"mpv_render_context_update\0"),
            render_context_render: sym!(b"mpv_render_context_render\0"),
            render_context_report_swap: sym!(b"mpv_render_context_report_swap\0"),
            render_context_free: sym!(b"mpv_render_context_free\0"),
            _lib: lib,
        })
    }

    pub fn err_msg(&self, code: c_int) -> String {
        unsafe {
            let ptr = (self.error_string)(code);
            if ptr.is_null() {
                format!("mpv error {code}")
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        }
    }

    pub unsafe fn set_option_str(&self, handle: *mut mpv_handle, name: &str, val: &str) -> c_int {
        let Ok(name) = CString::new(name) else {
            return -4;
        };
        let Ok(val) = CString::new(val) else {
            return -4;
        };
        unsafe { (self.set_option_string)(handle, name.as_ptr(), val.as_ptr()) }
    }

    pub unsafe fn set_prop_str(&self, handle: *mut mpv_handle, name: &str, val: &str) -> c_int {
        let Ok(name) = CString::new(name) else {
            return -4;
        };
        let Ok(val) = CString::new(val) else {
            return -4;
        };
        unsafe { (self.set_property_string)(handle, name.as_ptr(), val.as_ptr()) }
    }

    pub unsafe fn set_prop_flag(&self, handle: *mut mpv_handle, name: &str, flag: bool) -> c_int {
        let Ok(name) = CString::new(name) else {
            return -4;
        };
        let mut v: c_int = if flag { 1 } else { 0 };
        unsafe {
            (self.set_property)(
                handle,
                name.as_ptr(),
                MPV_FORMAT_FLAG,
                (&mut v as *mut c_int).cast(),
            )
        }
    }

    pub unsafe fn set_prop_double(&self, handle: *mut mpv_handle, name: &str, val: f64) -> c_int {
        let Ok(name) = CString::new(name) else {
            return -4;
        };
        let mut v: c_double = val;
        unsafe {
            (self.set_property)(
                handle,
                name.as_ptr(),
                MPV_FORMAT_DOUBLE,
                (&mut v as *mut c_double).cast(),
            )
        }
    }

    pub unsafe fn set_prop_int64(&self, handle: *mut mpv_handle, name: &str, val: i64) -> c_int {
        let Ok(name) = CString::new(name) else {
            return -4;
        };
        let mut v: i64 = val;
        unsafe {
            (self.set_property)(
                handle,
                name.as_ptr(),
                MPV_FORMAT_INT64,
                (&mut v as *mut i64).cast(),
            )
        }
    }

    pub unsafe fn get_prop_double(&self, handle: *mut mpv_handle, name: &str) -> Option<f64> {
        let name = CString::new(name).ok()?;
        let mut v: c_double = 0.0;
        let rc = unsafe {
            (self.get_property)(
                handle,
                name.as_ptr(),
                MPV_FORMAT_DOUBLE,
                (&mut v as *mut c_double).cast(),
            )
        };
        (rc >= 0 && v.is_finite()).then_some(v)
    }

    pub unsafe fn get_prop_int64(&self, handle: *mut mpv_handle, name: &str) -> Option<i64> {
        let name = CString::new(name).ok()?;
        let mut v: i64 = 0;
        let rc = unsafe {
            (self.get_property)(
                handle,
                name.as_ptr(),
                MPV_FORMAT_INT64,
                (&mut v as *mut i64).cast(),
            )
        };
        (rc >= 0).then_some(v)
    }

    pub unsafe fn get_prop_flag(&self, handle: *mut mpv_handle, name: &str) -> Option<bool> {
        let name = CString::new(name).ok()?;
        let mut v: c_int = 0;
        let rc = unsafe {
            (self.get_property)(
                handle,
                name.as_ptr(),
                MPV_FORMAT_FLAG,
                (&mut v as *mut c_int).cast(),
            )
        };
        (rc >= 0).then_some(v != 0)
    }

    pub unsafe fn get_prop_string(&self, handle: *mut mpv_handle, name: &str) -> Option<String> {
        let name = CString::new(name).ok()?;
        let ptr = unsafe { (self.get_property_string)(handle, name.as_ptr()) };
        if ptr.is_null() {
            return None;
        }
        let s = unsafe { CStr::from_ptr(ptr).to_string_lossy().into_owned() };
        unsafe { (self.free)(ptr.cast()) };
        Some(s)
    }

    pub unsafe fn observe(&self, handle: *mut mpv_handle, name: &str, format: c_int) -> c_int {
        let Ok(name) = CString::new(name) else {
            return -4;
        };
        unsafe { (self.observe_property)(handle, 0, name.as_ptr(), format) }
    }

    pub unsafe fn cmd(&self, handle: *mut mpv_handle, args: &[&str]) -> c_int {
        let Ok(cargs): Result<Vec<CString>, _> = args.iter().map(|s| CString::new(*s)).collect()
        else {
            return -4;
        };
        let mut ptrs: Vec<*const c_char> = cargs.iter().map(|s| s.as_ptr()).collect();
        ptrs.push(ptr::null());
        unsafe { (self.command)(handle, ptrs.as_ptr()) }
    }

    pub unsafe fn cmd_async(&self, handle: *mut mpv_handle, args: &[&str]) -> c_int {
        let Ok(cargs): Result<Vec<CString>, _> = args.iter().map(|s| CString::new(*s)).collect()
        else {
            return -4;
        };
        let mut ptrs: Vec<*const c_char> = cargs.iter().map(|s| s.as_ptr()).collect();
        ptrs.push(ptr::null());
        unsafe { (self.command_async)(handle, 0, ptrs.as_ptr()) }
    }

    pub unsafe fn read_tracks(&self, handle: *mut mpv_handle) -> (Vec<crate::VideoTrackInfo>, Vec<crate::VideoTrackInfo>) {
        let mut audio = Vec::new();
        let mut text = Vec::new();
        let Ok(name) = CString::new("track-list") else {
            return (audio, text);
        };
        let mut root = mpv_node {
            u: mpv_node_u { int64: 0 },
            format: MPV_FORMAT_NONE,
        };
        let rc = unsafe {
            (self.get_property)(
                handle,
                name.as_ptr(),
                MPV_FORMAT_NODE,
                (&mut root as *mut mpv_node).cast(),
            )
        };
        if rc < 0 {
            return (audio, text);
        }
        if root.format == MPV_FORMAT_NODE_ARRAY && !unsafe { root.u.list }.is_null() {
            let list = unsafe { &*root.u.list };
            let count = list.num.max(0) as usize;
            for i in 0..count {
                let item = unsafe { *list.values.add(i) };
                if item.format != MPV_FORMAT_NODE_MAP || unsafe { item.u.list }.is_null() {
                    continue;
                }
                let map = unsafe { &*item.u.list };
                let mut id = 0i64;
                let mut track_type = String::new();
                let mut lang = String::new();
                let mut title = String::new();
                let mut codec = String::new();
                let mut selected = false;
                let mut is_default = false;
                let mut is_external = false;
                for j in 0..map.num.max(0) as usize {
                    let key_ptr = unsafe { *map.keys.add(j) };
                    if key_ptr.is_null() {
                        continue;
                    }
                    let key = unsafe { CStr::from_ptr(key_ptr).to_string_lossy() };
                    let val = unsafe { *map.values.add(j) };
                    match (key.as_ref(), val.format) {
                        ("id", MPV_FORMAT_INT64) => id = unsafe { val.u.int64 },
                        ("type", MPV_FORMAT_STRING) => {
                            if !unsafe { val.u.string }.is_null() {
                                track_type = unsafe { CStr::from_ptr(val.u.string).to_string_lossy().into_owned() };
                            }
                        }
                        ("lang", MPV_FORMAT_STRING) => {
                            if !unsafe { val.u.string }.is_null() {
                                lang = unsafe { CStr::from_ptr(val.u.string).to_string_lossy().into_owned() };
                            }
                        }
                        ("title", MPV_FORMAT_STRING) => {
                            if !unsafe { val.u.string }.is_null() {
                                title = unsafe { CStr::from_ptr(val.u.string).to_string_lossy().into_owned() };
                            }
                        }
                        ("codec", MPV_FORMAT_STRING) => {
                            if !unsafe { val.u.string }.is_null() {
                                codec = unsafe { CStr::from_ptr(val.u.string).to_string_lossy().into_owned() };
                            }
                        }
                        ("selected", MPV_FORMAT_FLAG) => selected = unsafe { val.u.flag } != 0,
                        ("default", MPV_FORMAT_FLAG) => is_default = unsafe { val.u.flag } != 0,
                        ("external", MPV_FORMAT_FLAG) => is_external = unsafe { val.u.flag } != 0,
                        _ => {}
                    }
                }
                let info = crate::VideoTrackInfo {
                    id,
                    track_type: track_type.clone(),
                    lang,
                    title,
                    codec,
                    selected,
                    is_default,
                    is_external,
                };
                match track_type.as_str() {
                    "audio" => audio.push(info),
                    "sub" => text.push(info),
                    _ => {}
                }
            }
        }
        unsafe { (self.free_node_contents)(&mut root) };
        (audio, text)
    }

    pub fn format_rgb0_ptr() -> *mut c_void {
        MPV_SW_FORMAT_RGB0.as_ptr() as *mut c_void
    }

    pub fn api_sw_ptr() -> *mut c_void {
        MPV_RENDER_API_TYPE_SW.as_ptr() as *mut c_void
    }

    pub fn api_gl_ptr() -> *mut c_void {
        MPV_RENDER_API_TYPE_OPENGL.as_ptr() as *mut c_void
    }
}

pub const _UNUSED_C_UINT: c_uint = 0;
