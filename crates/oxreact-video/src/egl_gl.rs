// SPDX-License-Identifier: MIT
//! Linux Tier 1 headless EGL/GLES + double-buffered async PBO rendering target
//! for `libmpv` (`MPV_RENDER_API_TYPE_OPENGL`).
//!
//! `libmpv` runs hardware decode (VA-API), scaling, HDR tone-mapping, and
//! `libass` subtitle compositing on the GPU into an offscreen FBO. Frames are
//! transferred via double-buffered `GL_PIXEL_PACK_BUFFER` PBOs so `glReadPixels`
//! never stalls the GPU pipeline. Falls back cleanly (`Err`) to Tier 2 SW when
//! EGL/GLES or a DRM render node is unavailable.

#![cfg(target_os = "linux")]
#![allow(unsafe_code, non_camel_case_types, dead_code)]

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::ptr;

use libloading::Library;

const EGL_NO_DISPLAY: *mut c_void = ptr::null_mut();
const EGL_NO_CONTEXT: *mut c_void = ptr::null_mut();
const EGL_NO_SURFACE: *mut c_void = ptr::null_mut();
const EGL_NONE: c_int = 0x3038;
const EGL_RENDERABLE_TYPE: c_int = 0x3040;
const EGL_OPENGL_ES3_BIT: c_int = 0x0040;
const EGL_SURFACE_TYPE: c_int = 0x3033;
const EGL_RED_SIZE: c_int = 0x3024;
const EGL_GREEN_SIZE: c_int = 0x3023;
const EGL_BLUE_SIZE: c_int = 0x3022;
const EGL_ALPHA_SIZE: c_int = 0x3021;
const EGL_CONTEXT_CLIENT_VERSION: c_int = 0x3098;
const EGL_OPENGL_ES_API: c_uint = 0x30A0;
const EGL_PLATFORM_GBM_KHR: c_uint = 0x31D7;
const EGL_PLATFORM_SURFACELESS_MESA: c_uint = 0x31DD;
const EGL_EXTENSIONS: c_int = 0x3055;

const GL_TEXTURE_2D: c_uint = 0x0DE1;
const GL_RGBA: c_uint = 0x1908;
const GL_RGBA8: c_int = 0x8058;
const GL_UNSIGNED_BYTE: c_uint = 0x1401;
const GL_FRAMEBUFFER: c_uint = 0x8D40;
const GL_COLOR_ATTACHMENT0: c_uint = 0x8CE0;
const GL_FRAMEBUFFER_COMPLETE: c_uint = 0x8CD5;
const GL_TEXTURE_MIN_FILTER: c_uint = 0x2801;
const GL_TEXTURE_MAG_FILTER: c_uint = 0x2800;
const GL_LINEAR: c_int = 0x2601;
const GL_PIXEL_PACK_BUFFER: c_uint = 0x88EB;
const GL_STREAM_READ: c_uint = 0x88E1;
const GL_MAP_READ_BIT: c_uint = 0x0001;
const GL_PACK_ALIGNMENT: c_uint = 0x0D05;

type EGLDisplay = *mut c_void;
type EGLConfig = *mut c_void;
type EGLContext = *mut c_void;
type EGLSurface = *mut c_void;
type gbm_device = c_void;

pub struct EglGlContext {
    _gbm_lib: Option<Library>,
    _egl_lib: Library,
    _gl_lib: Library,
    drm_fd: c_int,
    gbm_dev: *mut gbm_device,
    gbm_device_destroy: Option<unsafe extern "C" fn(*mut gbm_device)>,
    display: EGLDisplay,
    context: EGLContext,
    fbo: c_uint,
    tex: c_uint,
    pbos: [c_uint; 2],
    pbo_filled: [bool; 2],
    pbo_idx: usize,
    size: [u32; 2],
    egl_get_proc_address: unsafe extern "C" fn(*const c_char) -> *mut c_void,
    egl_terminate: unsafe extern "C" fn(EGLDisplay) -> c_uint,
    egl_destroy_context: unsafe extern "C" fn(EGLDisplay, EGLContext) -> c_uint,
    egl_make_current:
        unsafe extern "C" fn(EGLDisplay, EGLSurface, EGLSurface, EGLContext) -> c_uint,
    gl_gen_textures: unsafe extern "C" fn(c_int, *mut c_uint),
    gl_delete_textures: unsafe extern "C" fn(c_int, *const c_uint),
    gl_bind_texture: unsafe extern "C" fn(c_uint, c_uint),
    gl_tex_image_2d:
        unsafe extern "C" fn(c_uint, c_int, c_int, c_int, c_int, c_int, c_uint, c_uint, *const c_void),
    gl_tex_parameter_i: unsafe extern "C" fn(c_uint, c_uint, c_int),
    gl_gen_framebuffers: unsafe extern "C" fn(c_int, *mut c_uint),
    gl_delete_framebuffers: unsafe extern "C" fn(c_int, *const c_uint),
    gl_bind_framebuffer: unsafe extern "C" fn(c_uint, c_uint),
    gl_framebuffer_texture_2d: unsafe extern "C" fn(c_uint, c_uint, c_uint, c_uint, c_int),
    gl_check_framebuffer_status: unsafe extern "C" fn(c_uint) -> c_uint,
    gl_gen_buffers: unsafe extern "C" fn(c_int, *mut c_uint),
    gl_delete_buffers: unsafe extern "C" fn(c_int, *const c_uint),
    gl_bind_buffer: unsafe extern "C" fn(c_uint, c_uint),
    gl_buffer_data: unsafe extern "C" fn(c_uint, isize, *const c_void, c_uint),
    gl_pixel_store_i: unsafe extern "C" fn(c_uint, c_int),
    gl_read_pixels: unsafe extern "C" fn(c_int, c_int, c_int, c_int, c_uint, c_uint, *mut c_void),
    gl_map_buffer_range: unsafe extern "C" fn(c_uint, isize, isize, c_uint) -> *mut c_void,
    gl_unmap_buffer: unsafe extern "C" fn(c_uint) -> u8,
}

// Created, used, and destroyed strictly on the single dedicated mpv video thread.
unsafe impl Send for EglGlContext {}

impl EglGlContext {
    pub fn try_new() -> Result<Self, String> {
        let egl_lib = unsafe { Library::new("libEGL.so.1").or_else(|_| Library::new("libEGL.so")) }
            .map_err(|e| format!("libEGL: {e}"))?;
        let gl_lib =
            unsafe { Library::new("libGLESv2.so.2").or_else(|_| Library::new("libGLESv2.so")) }
                .map_err(|e| format!("libGLESv2: {e}"))?;

        macro_rules! load {
            ($lib:expr, $sym:literal) => {
                *unsafe { $lib.get($sym) }.map_err(|e| format!("missing {:?}: {e}", $sym))?
            };
        }

        let egl_get_proc_address: unsafe extern "C" fn(*const c_char) -> *mut c_void =
            load!(egl_lib, b"eglGetProcAddress\0");
        let egl_initialize: unsafe extern "C" fn(EGLDisplay, *mut c_int, *mut c_int) -> c_uint =
            load!(egl_lib, b"eglInitialize\0");
        let egl_terminate: unsafe extern "C" fn(EGLDisplay) -> c_uint =
            load!(egl_lib, b"eglTerminate\0");
        let egl_bind_api: unsafe extern "C" fn(c_uint) -> c_uint = load!(egl_lib, b"eglBindAPI\0");
        let egl_choose_config: unsafe extern "C" fn(
            EGLDisplay,
            *const c_int,
            *mut EGLConfig,
            c_int,
            *mut c_int,
        ) -> c_uint = load!(egl_lib, b"eglChooseConfig\0");
        let egl_create_context: unsafe extern "C" fn(
            EGLDisplay,
            EGLConfig,
            EGLContext,
            *const c_int,
        ) -> EGLContext = load!(egl_lib, b"eglCreateContext\0");
        let egl_destroy_context: unsafe extern "C" fn(EGLDisplay, EGLContext) -> c_uint =
            load!(egl_lib, b"eglDestroyContext\0");
        let egl_make_current: unsafe extern "C" fn(
            EGLDisplay,
            EGLSurface,
            EGLSurface,
            EGLContext,
        ) -> c_uint = load!(egl_lib, b"eglMakeCurrent\0");
        let egl_query_string: unsafe extern "C" fn(EGLDisplay, c_int) -> *const c_char =
            load!(egl_lib, b"eglQueryString\0");
        let egl_get_platform_display: Option<
            unsafe extern "C" fn(c_uint, *mut c_void, *const isize) -> EGLDisplay,
        > = {
            let p =
                unsafe { egl_get_proc_address(b"eglGetPlatformDisplayEXT\0".as_ptr().cast()) };
            (!p.is_null()).then(|| unsafe { std::mem::transmute(p) })
        };

        // Prefer GBM on /dev/dri/renderD128 for VA-API GPU decode interop; fall
        // back to surfaceless Mesa EGL if render node or libgbm is unavailable.
        let mut drm_fd: c_int = -1;
        let mut gbm_lib: Option<Library> = None;
        let mut gbm_dev: *mut gbm_device = ptr::null_mut();
        let mut gbm_device_destroy: Option<unsafe extern "C" fn(*mut gbm_device)> = None;
        let mut display: EGLDisplay = EGL_NO_DISPLAY;

        if let Some(get_platform) = egl_get_platform_display {
            let node = CString::new("/dev/dri/renderD128").unwrap();
            let fd = unsafe { libc::open(node.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
            if fd >= 0 {
                if let Ok(lib) =
                    unsafe { Library::new("libgbm.so.1").or_else(|_| Library::new("libgbm.so")) }
                {
                    let create: Option<unsafe extern "C" fn(c_int) -> *mut gbm_device> =
                        unsafe { lib.get(b"gbm_create_device\0") }.ok().map(|s| *s);
                    let destroy: Option<unsafe extern "C" fn(*mut gbm_device)> =
                        unsafe { lib.get(b"gbm_device_destroy\0") }.ok().map(|s| *s);
                    if let (Some(create), Some(destroy)) = (create, destroy) {
                        let dev = unsafe { create(fd) };
                        if !dev.is_null() {
                            let d = unsafe { get_platform(EGL_PLATFORM_GBM_KHR, dev, ptr::null()) };
                            if d != EGL_NO_DISPLAY {
                                drm_fd = fd;
                                gbm_dev = dev;
                                gbm_device_destroy = Some(destroy);
                                gbm_lib = Some(lib);
                                display = d;
                            } else {
                                unsafe { destroy(dev) };
                                unsafe { libc::close(fd) };
                            }
                        } else {
                            unsafe { libc::close(fd) };
                        }
                    } else {
                        unsafe { libc::close(fd) };
                    }
                } else {
                    unsafe { libc::close(fd) };
                }
            }
            if display == EGL_NO_DISPLAY {
                display = unsafe {
                    get_platform(EGL_PLATFORM_SURFACELESS_MESA, ptr::null_mut(), ptr::null())
                };
            }
        }
        if display == EGL_NO_DISPLAY {
            return Err("no usable headless EGL display".into());
        }

        let cleanup_display = |drm_fd: c_int,
                               gbm_dev: *mut gbm_device,
                               gbm_device_destroy: Option<unsafe extern "C" fn(*mut gbm_device)>,
                               display: EGLDisplay| {
            unsafe {
                egl_terminate(display);
                if let Some(destroy) = gbm_device_destroy {
                    if !gbm_dev.is_null() {
                        destroy(gbm_dev);
                    }
                }
                if drm_fd >= 0 {
                    libc::close(drm_fd);
                }
            }
        };

        let (mut major, mut minor) = (0, 0);
        if unsafe { egl_initialize(display, &mut major, &mut minor) } == 0 {
            cleanup_display(drm_fd, gbm_dev, gbm_device_destroy, display);
            return Err("eglInitialize failed".into());
        }
        let exts_ptr = unsafe { egl_query_string(display, EGL_EXTENSIONS) };
        let exts = if exts_ptr.is_null() {
            ""
        } else {
            unsafe { CStr::from_ptr(exts_ptr).to_str().unwrap_or("") }
        };
        if !exts.contains("EGL_KHR_surfaceless_context") {
            cleanup_display(drm_fd, gbm_dev, gbm_device_destroy, display);
            return Err("EGL lacks EGL_KHR_surfaceless_context".into());
        }

        unsafe { egl_bind_api(EGL_OPENGL_ES_API) };

        let cfg_attrs = [
            EGL_SURFACE_TYPE,
            0,
            EGL_RENDERABLE_TYPE,
            EGL_OPENGL_ES3_BIT,
            EGL_RED_SIZE,
            8,
            EGL_GREEN_SIZE,
            8,
            EGL_BLUE_SIZE,
            8,
            EGL_ALPHA_SIZE,
            8,
            EGL_NONE,
        ];
        let mut config: EGLConfig = ptr::null_mut();
        let mut num_cfg = 0;
        if unsafe { egl_choose_config(display, cfg_attrs.as_ptr(), &mut config, 1, &mut num_cfg) }
            == 0
            || num_cfg == 0
        {
            cleanup_display(drm_fd, gbm_dev, gbm_device_destroy, display);
            return Err("no OpenGL ES 3.0 surfaceless EGL config".into());
        }

        let ctx_attrs = [EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE];
        let context =
            unsafe { egl_create_context(display, config, EGL_NO_CONTEXT, ctx_attrs.as_ptr()) };
        if context == EGL_NO_CONTEXT {
            cleanup_display(drm_fd, gbm_dev, gbm_device_destroy, display);
            return Err("eglCreateContext(GLES 3.0) failed".into());
        }
        if unsafe { egl_make_current(display, EGL_NO_SURFACE, EGL_NO_SURFACE, context) } == 0 {
            unsafe { egl_destroy_context(display, context) };
            cleanup_display(drm_fd, gbm_dev, gbm_device_destroy, display);
            return Err("eglMakeCurrent(surfaceless) failed".into());
        }

        let gl_gen_textures = load!(gl_lib, b"glGenTextures\0");
        let gl_delete_textures = load!(gl_lib, b"glDeleteTextures\0");
        let gl_bind_texture = load!(gl_lib, b"glBindTexture\0");
        let gl_tex_image_2d = load!(gl_lib, b"glTexImage2D\0");
        let gl_tex_parameter_i = load!(gl_lib, b"glTexParameteri\0");
        let gl_gen_framebuffers = load!(gl_lib, b"glGenFramebuffers\0");
        let gl_delete_framebuffers = load!(gl_lib, b"glDeleteFramebuffers\0");
        let gl_bind_framebuffer = load!(gl_lib, b"glBindFramebuffer\0");
        let gl_framebuffer_texture_2d = load!(gl_lib, b"glFramebufferTexture2D\0");
        let gl_check_framebuffer_status = load!(gl_lib, b"glCheckFramebufferStatus\0");
        let gl_gen_buffers = load!(gl_lib, b"glGenBuffers\0");
        let gl_delete_buffers = load!(gl_lib, b"glDeleteBuffers\0");
        let gl_bind_buffer = load!(gl_lib, b"glBindBuffer\0");
        let gl_buffer_data = load!(gl_lib, b"glBufferData\0");
        let gl_pixel_store_i = load!(gl_lib, b"glPixelStorei\0");
        let gl_read_pixels = load!(gl_lib, b"glReadPixels\0");
        let gl_map_buffer_range = load!(gl_lib, b"glMapBufferRange\0");
        let gl_unmap_buffer = load!(gl_lib, b"glUnmapBuffer\0");

        Ok(Self {
            _gbm_lib: gbm_lib,
            _egl_lib: egl_lib,
            _gl_lib: gl_lib,
            drm_fd,
            gbm_dev,
            gbm_device_destroy,
            display,
            context,
            fbo: 0,
            tex: 0,
            pbos: [0, 0],
            pbo_filled: [false, false],
            pbo_idx: 0,
            size: [0, 0],
            egl_get_proc_address,
            egl_terminate,
            egl_destroy_context,
            egl_make_current,
            gl_gen_textures,
            gl_delete_textures,
            gl_bind_texture,
            gl_tex_image_2d,
            gl_tex_parameter_i,
            gl_gen_framebuffers,
            gl_delete_framebuffers,
            gl_bind_framebuffer,
            gl_framebuffer_texture_2d,
            gl_check_framebuffer_status,
            gl_gen_buffers,
            gl_delete_buffers,
            gl_bind_buffer,
            gl_buffer_data,
            gl_pixel_store_i,
            gl_read_pixels,
            gl_map_buffer_range,
            gl_unmap_buffer,
        })
    }

    pub unsafe extern "C" fn get_proc_address_cb(
        ctx: *mut c_void,
        name: *const c_char,
    ) -> *mut c_void {
        if ctx.is_null() || name.is_null() {
            return ptr::null_mut();
        }
        let this = unsafe { &*(ctx as *const Self) };
        unsafe { (this.egl_get_proc_address)(name) }
    }

    pub fn ensure_target(&mut self, size: [u32; 2]) -> Result<c_int, String> {
        if self.size == size && self.fbo != 0 {
            return Ok(self.fbo as c_int);
        }
        self.destroy_targets();
        let [w, h] = size;
        let bytes = (w as isize) * (h as isize) * 4;
        unsafe {
            (self.gl_gen_textures)(1, &mut self.tex);
            (self.gl_bind_texture)(GL_TEXTURE_2D, self.tex);
            (self.gl_tex_parameter_i)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            (self.gl_tex_parameter_i)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            (self.gl_tex_image_2d)(
                GL_TEXTURE_2D,
                0,
                GL_RGBA8,
                w as c_int,
                h as c_int,
                0,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                ptr::null(),
            );
            (self.gl_gen_framebuffers)(1, &mut self.fbo);
            (self.gl_bind_framebuffer)(GL_FRAMEBUFFER, self.fbo);
            (self.gl_framebuffer_texture_2d)(
                GL_FRAMEBUFFER,
                GL_COLOR_ATTACHMENT0,
                GL_TEXTURE_2D,
                self.tex,
                0,
            );
            let status = (self.gl_check_framebuffer_status)(GL_FRAMEBUFFER);
            (self.gl_bind_framebuffer)(GL_FRAMEBUFFER, 0);
            if status != GL_FRAMEBUFFER_COMPLETE {
                self.destroy_targets();
                return Err(format!("GL FBO incomplete: 0x{status:x}"));
            }
            (self.gl_gen_buffers)(2, self.pbos.as_mut_ptr());
            for &pbo in &self.pbos {
                (self.gl_bind_buffer)(GL_PIXEL_PACK_BUFFER, pbo);
                (self.gl_buffer_data)(GL_PIXEL_PACK_BUFFER, bytes, ptr::null(), GL_STREAM_READ);
            }
            (self.gl_bind_buffer)(GL_PIXEL_PACK_BUFFER, 0);
        }
        self.size = size;
        self.pbo_filled = [false, false];
        self.pbo_idx = 0;
        Ok(self.fbo as c_int)
    }

    /// Issue async `glReadPixels` into PBO[pbo_idx] and map the completed
    /// PBO[1 - pbo_idx] from the previous frame. Zero GPU pipeline stall.
    /// On the very first frame (when no previous PBO exists yet), falls back to
    /// mapping the current PBO immediately so the first frame displays right away.
    pub fn read_async_pbo(&mut self, out: &mut Vec<u8>) -> bool {
        let [w, h] = self.size;
        if w == 0 || h == 0 || self.fbo == 0 {
            return false;
        }
        let byte_len = (w as usize) * (h as usize) * 4;
        if out.len() != byte_len {
            out.resize(byte_len, 0);
        }
        let write_idx = self.pbo_idx;
        let read_idx = 1 - write_idx;
        unsafe {
            (self.gl_bind_framebuffer)(GL_FRAMEBUFFER, self.fbo);
            (self.gl_pixel_store_i)(GL_PACK_ALIGNMENT, 4);
            (self.gl_bind_buffer)(GL_PIXEL_PACK_BUFFER, self.pbos[write_idx]);
            (self.gl_read_pixels)(
                0,
                0,
                w as c_int,
                h as c_int,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                ptr::null_mut(),
            );
            self.pbo_filled[write_idx] = true;

            let map_idx = if self.pbo_filled[read_idx] {
                read_idx
            } else {
                write_idx
            };
            (self.gl_bind_buffer)(GL_PIXEL_PACK_BUFFER, self.pbos[map_idx]);
            let mapped = (self.gl_map_buffer_range)(
                GL_PIXEL_PACK_BUFFER,
                0,
                byte_len as isize,
                GL_MAP_READ_BIT,
            );
            let ok = if !mapped.is_null() {
                ptr::copy_nonoverlapping(mapped.cast::<u8>(), out.as_mut_ptr(), byte_len);
                (self.gl_unmap_buffer)(GL_PIXEL_PACK_BUFFER);
                true
            } else {
                false
            };
            (self.gl_bind_buffer)(GL_PIXEL_PACK_BUFFER, 0);
            (self.gl_bind_framebuffer)(GL_FRAMEBUFFER, 0);
            self.pbo_idx = read_idx;
            ok
        }
    }

    fn destroy_targets(&mut self) {
        unsafe {
            if self.pbos[0] != 0 || self.pbos[1] != 0 {
                (self.gl_delete_buffers)(2, self.pbos.as_ptr());
                self.pbos = [0, 0];
            }
            if self.fbo != 0 {
                (self.gl_delete_framebuffers)(1, &self.fbo);
                self.fbo = 0;
            }
            if self.tex != 0 {
                (self.gl_delete_textures)(1, &self.tex);
                self.tex = 0;
            }
        }
        self.size = [0, 0];
        self.pbo_filled = [false, false];
    }
}

impl Drop for EglGlContext {
    fn drop(&mut self) {
        self.destroy_targets();
        unsafe {
            (self.egl_make_current)(self.display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
            (self.egl_destroy_context)(self.display, self.context);
            (self.egl_terminate)(self.display);
            if let Some(destroy) = self.gbm_device_destroy {
                if !self.gbm_dev.is_null() {
                    destroy(self.gbm_dev);
                }
            }
            if self.drm_fd >= 0 {
                libc::close(self.drm_fd);
            }
        }
    }
}
