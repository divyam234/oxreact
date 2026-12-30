// SPDX-License-Identifier: MIT
//! Linux Tier 1 headless EGL/GLES 3.0 rendering target for `libmpv`
//! (`MPV_RENDER_API_TYPE_OPENGL`).
//!
//! `libmpv` runs hardware decode (VA-API via `MPV_RENDER_PARAM_DRM_DISPLAY_V2`),
//! scaling, HDR tone-mapping, and `libass` subtitle compositing on the GPU into
//! ping-pong offscreen FBOs.
//!
//! When Vulkan DMA-BUF import is active (`EGL_MESA_image_dma_buf_export`), each
//! FBO's `EGLImageKHR` is exported once as a DMA-BUF fd and imported directly
//! as a `wgpu` Vulkan texture — **zero `glReadPixels`, zero CPU pixel copy**.
//! When DMA-BUF is disabled or unavailable, falls back cleanly to double-buffered
//! async `GL_PIXEL_PACK_BUFFER` PBO readback (`mpv-egl-pbo`).

#![cfg(target_os = "linux")]
#![allow(unsafe_code, non_camel_case_types, dead_code)]

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::os::unix::io::{FromRawFd, OwnedFd};
use std::ptr;
use std::sync::Arc;

use libloading::Library;

use crate::types::VideoDmabuf;

const EGL_NO_DISPLAY: *mut c_void = ptr::null_mut();
const EGL_NO_CONTEXT: *mut c_void = ptr::null_mut();
const EGL_NO_SURFACE: *mut c_void = ptr::null_mut();
const EGL_NO_IMAGE_KHR: *mut c_void = ptr::null_mut();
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
const EGL_OPENGL_API: c_uint = 0x30A2;
const EGL_OPENGL_BIT: c_int = 0x0008;
const EGL_CONTEXT_MINOR_VERSION_KHR: c_int = 0x30FB;
const EGL_CONTEXT_OPENGL_PROFILE_MASK_KHR: c_int = 0x30FD;
const EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT_KHR: c_int = 0x0000_0001;
const EGL_PLATFORM_GBM_KHR: c_uint = 0x31D7;
const EGL_PLATFORM_SURFACELESS_MESA: c_uint = 0x31DD;
const EGL_EXTENSIONS: c_int = 0x3055;
const EGL_GL_TEXTURE_2D_KHR: c_uint = 0x30B1;

// Little-endian DRM fourccs matching GL_RGBA8 / VkFormat::R8G8B8A8_UNORM.
const DRM_FORMAT_ABGR8888: c_int = 0x3432_4241;
const DRM_FORMAT_XBGR8888: c_int = 0x3432_4258;

const GL_TEXTURE_2D: c_uint = 0x0DE1;
const GL_RGBA: c_uint = 0x1908;
const GL_RGBA8: c_int = 0x8058;
pub const GL_RGBA8_INTERNAL_FORMAT: c_int = GL_RGBA8;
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
type EGLImageKHR = *mut c_void;
type gbm_device = c_void;

type EglCreateImageKhrFn =
    unsafe extern "C" fn(EGLDisplay, EGLContext, c_uint, *mut c_void, *const c_int) -> EGLImageKHR;
type EglDestroyImageKhrFn = unsafe extern "C" fn(EGLDisplay, EGLImageKHR) -> c_uint;
type EglExportDmabufQueryFn =
    unsafe extern "C" fn(EGLDisplay, EGLImageKHR, *mut c_int, *mut c_int, *mut u64) -> c_uint;
type EglExportDmabufFn =
    unsafe extern "C" fn(EGLDisplay, EGLImageKHR, *mut c_int, *mut c_int, *mut c_int) -> c_uint;

pub struct EglGlContext {
    _gbm_lib: Option<Library>,
    _egl_lib: Library,
    _gl_lib: Option<Library>,
    drm_fd: c_int,
    gbm_dev: *mut gbm_device,
    gbm_device_destroy: Option<unsafe extern "C" fn(*mut gbm_device)>,
    display: EGLDisplay,
    context: EGLContext,
    fbos: [c_uint; 2],
    texs: [c_uint; 2],
    egl_images: [EGLImageKHR; 2],
    dmabufs: [Option<VideoDmabuf>; 2],
    slot_idx: usize,
    next_surface_id: u64,
    dmabuf_capable: bool,
    pbos: [c_uint; 2],
    pbo_filled: [bool; 2],
    pbo_idx: usize,
    size: [u32; 2],
    egl_get_proc_address: unsafe extern "C" fn(*const c_char) -> *mut c_void,
    egl_terminate: unsafe extern "C" fn(EGLDisplay) -> c_uint,
    egl_destroy_context: unsafe extern "C" fn(EGLDisplay, EGLContext) -> c_uint,
    egl_make_current:
        unsafe extern "C" fn(EGLDisplay, EGLSurface, EGLSurface, EGLContext) -> c_uint,
    egl_create_image_khr: Option<EglCreateImageKhrFn>,
    egl_destroy_image_khr: Option<EglDestroyImageKhrFn>,
    egl_export_dmabuf_query: Option<EglExportDmabufQueryFn>,
    egl_export_dmabuf: Option<EglExportDmabufFn>,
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
    gl_finish: unsafe extern "C" fn(),
}

// Created, used, and destroyed strictly on the single dedicated mpv video thread.
unsafe impl Send for EglGlContext {}

impl EglGlContext {
    pub fn try_new() -> Result<Self, String> {
        let egl_lib = unsafe { Library::new("libEGL.so.1").or_else(|_| Library::new("libEGL.so")) }
            .map_err(|e| format!("libEGL: {e}"))?;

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

        type GlGenTexturesFn = unsafe extern "C" fn(c_int, *mut c_uint);
        type GlDeleteTexturesFn = unsafe extern "C" fn(c_int, *const c_uint);
        type GlBindTextureFn = unsafe extern "C" fn(c_uint, c_uint);
        type GlTexImage2dFn = unsafe extern "C" fn(
            c_uint,
            c_int,
            c_int,
            c_int,
            c_int,
            c_int,
            c_uint,
            c_uint,
            *const c_void,
        );
        type GlTexParameteriFn = unsafe extern "C" fn(c_uint, c_uint, c_int);
        type GlGenFramebuffersFn = unsafe extern "C" fn(c_int, *mut c_uint);
        type GlDeleteFramebuffersFn = unsafe extern "C" fn(c_int, *const c_uint);
        type GlBindFramebufferFn = unsafe extern "C" fn(c_uint, c_uint);
        type GlFramebufferTexture2dFn = unsafe extern "C" fn(c_uint, c_uint, c_uint, c_uint, c_int);
        type GlCheckFramebufferStatusFn = unsafe extern "C" fn(c_uint) -> c_uint;
        type GlGenBuffersFn = unsafe extern "C" fn(c_int, *mut c_uint);
        type GlDeleteBuffersFn = unsafe extern "C" fn(c_int, *const c_uint);
        type GlBindBufferFn = unsafe extern "C" fn(c_uint, c_uint);
        type GlBufferDataFn = unsafe extern "C" fn(c_uint, isize, *const c_void, c_uint);
        type GlPixelStoreiFn = unsafe extern "C" fn(c_uint, c_int);
        type GlReadPixelsFn =
            unsafe extern "C" fn(c_int, c_int, c_int, c_int, c_uint, c_uint, *mut c_void);
        type GlMapBufferRangeFn =
            unsafe extern "C" fn(c_uint, isize, isize, c_uint) -> *mut c_void;
        type GlUnmapBufferFn = unsafe extern "C" fn(c_uint) -> u8;
        type GlFinishFn = unsafe extern "C" fn();

        struct GlProcs {
            gen_textures: GlGenTexturesFn,
            delete_textures: GlDeleteTexturesFn,
            bind_texture: GlBindTextureFn,
            tex_image_2d: GlTexImage2dFn,
            tex_parameter_i: GlTexParameteriFn,
            gen_framebuffers: GlGenFramebuffersFn,
            delete_framebuffers: GlDeleteFramebuffersFn,
            bind_framebuffer: GlBindFramebufferFn,
            framebuffer_texture_2d: GlFramebufferTexture2dFn,
            check_framebuffer_status: GlCheckFramebufferStatusFn,
            gen_buffers: GlGenBuffersFn,
            delete_buffers: GlDeleteBuffersFn,
            bind_buffer: GlBindBufferFn,
            buffer_data: GlBufferDataFn,
            pixel_store_i: GlPixelStoreiFn,
            read_pixels: GlReadPixelsFn,
            map_buffer_range: GlMapBufferRangeFn,
            unmap_buffer: GlUnmapBufferFn,
            finish: GlFinishFn,
        }

        let load_gl_proc = |name: &[u8]| -> Option<*mut c_void> {
            let p = unsafe { egl_get_proc_address(name.as_ptr().cast()) };
            (!p.is_null()).then_some(p)
        };

        // Prefer Desktop OpenGL 4.3 Core Profile so libmpv enables compute shaders
        // (HDR peak computation, full libplacebo/tone-mapping path). Fall back to
        // OpenGL ES 3.0 if the driver lacks Desktop GL or any required proc.
        let mut gl_lib: Option<Library> = None;
        let mut context: EGLContext = EGL_NO_CONTEXT;
        let mut procs: Option<GlProcs> = None;

        if unsafe { egl_bind_api(EGL_OPENGL_API) } != 0 {
            let cfg_attrs = [
                EGL_SURFACE_TYPE,
                0,
                EGL_RENDERABLE_TYPE,
                EGL_OPENGL_BIT,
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
                != 0
                && num_cfg > 0
            {
                let ctx_attrs = [
                    EGL_CONTEXT_CLIENT_VERSION,
                    4,
                    EGL_CONTEXT_MINOR_VERSION_KHR,
                    3,
                    EGL_CONTEXT_OPENGL_PROFILE_MASK_KHR,
                    EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT_KHR,
                    EGL_NONE,
                ];
                let gl_ctx = unsafe {
                    egl_create_context(display, config, EGL_NO_CONTEXT, ctx_attrs.as_ptr())
                };
                if gl_ctx != EGL_NO_CONTEXT {
                    if unsafe { egl_make_current(display, EGL_NO_SURFACE, EGL_NO_SURFACE, gl_ctx) }
                        != 0
                    {
                        let loaded = (|| -> Option<GlProcs> {
                            Some(GlProcs {
                                gen_textures: unsafe {
                                    std::mem::transmute(load_gl_proc(b"glGenTextures\0")?)
                                },
                                delete_textures: unsafe {
                                    std::mem::transmute(load_gl_proc(b"glDeleteTextures\0")?)
                                },
                                bind_texture: unsafe {
                                    std::mem::transmute(load_gl_proc(b"glBindTexture\0")?)
                                },
                                tex_image_2d: unsafe {
                                    std::mem::transmute(load_gl_proc(b"glTexImage2D\0")?)
                                },
                                tex_parameter_i: unsafe {
                                    std::mem::transmute(load_gl_proc(b"glTexParameteri\0")?)
                                },
                                gen_framebuffers: unsafe {
                                    std::mem::transmute(load_gl_proc(b"glGenFramebuffers\0")?)
                                },
                                delete_framebuffers: unsafe {
                                    std::mem::transmute(load_gl_proc(b"glDeleteFramebuffers\0")?)
                                },
                                bind_framebuffer: unsafe {
                                    std::mem::transmute(load_gl_proc(b"glBindFramebuffer\0")?)
                                },
                                framebuffer_texture_2d: unsafe {
                                    std::mem::transmute(load_gl_proc(b"glFramebufferTexture2D\0")?)
                                },
                                check_framebuffer_status: unsafe {
                                    std::mem::transmute(load_gl_proc(
                                        b"glCheckFramebufferStatus\0",
                                    )?)
                                },
                                gen_buffers: unsafe {
                                    std::mem::transmute(load_gl_proc(b"glGenBuffers\0")?)
                                },
                                delete_buffers: unsafe {
                                    std::mem::transmute(load_gl_proc(b"glDeleteBuffers\0")?)
                                },
                                bind_buffer: unsafe {
                                    std::mem::transmute(load_gl_proc(b"glBindBuffer\0")?)
                                },
                                buffer_data: unsafe {
                                    std::mem::transmute(load_gl_proc(b"glBufferData\0")?)
                                },
                                pixel_store_i: unsafe {
                                    std::mem::transmute(load_gl_proc(b"glPixelStorei\0")?)
                                },
                                read_pixels: unsafe {
                                    std::mem::transmute(load_gl_proc(b"glReadPixels\0")?)
                                },
                                map_buffer_range: unsafe {
                                    std::mem::transmute(load_gl_proc(b"glMapBufferRange\0")?)
                                },
                                unmap_buffer: unsafe {
                                    std::mem::transmute(load_gl_proc(b"glUnmapBuffer\0")?)
                                },
                                finish: unsafe {
                                    std::mem::transmute(load_gl_proc(b"glFinish\0")?)
                                },
                            })
                        })();
                        if let Some(p) = loaded {
                            context = gl_ctx;
                            procs = Some(p);
                        } else {
                            unsafe {
                                egl_make_current(
                                    display,
                                    EGL_NO_SURFACE,
                                    EGL_NO_SURFACE,
                                    EGL_NO_CONTEXT,
                                );
                                egl_destroy_context(display, gl_ctx);
                            }
                        }
                    } else {
                        unsafe { egl_destroy_context(display, gl_ctx) };
                    }
                }
            }
        }

        let procs = match procs {
            Some(p) => p,
            None => {
                let gles = unsafe {
                    Library::new("libGLESv2.so.2").or_else(|_| Library::new("libGLESv2.so"))
                }
                .map_err(|e| {
                    cleanup_display(drm_fd, gbm_dev, gbm_device_destroy, display);
                    format!("libGLESv2: {e}")
                })?;
                if unsafe { egl_bind_api(EGL_OPENGL_ES_API) } == 0 {
                    cleanup_display(drm_fd, gbm_dev, gbm_device_destroy, display);
                    return Err("eglBindAPI(GLES) failed".into());
                }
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
                if unsafe {
                    egl_choose_config(display, cfg_attrs.as_ptr(), &mut config, 1, &mut num_cfg)
                } == 0
                    || num_cfg == 0
                {
                    cleanup_display(drm_fd, gbm_dev, gbm_device_destroy, display);
                    return Err("no OpenGL ES 3.0 surfaceless EGL config".into());
                }

                let ctx_attrs = [EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE];
                let gles_ctx = unsafe {
                    egl_create_context(display, config, EGL_NO_CONTEXT, ctx_attrs.as_ptr())
                };
                if gles_ctx == EGL_NO_CONTEXT {
                    cleanup_display(drm_fd, gbm_dev, gbm_device_destroy, display);
                    return Err("eglCreateContext(GLES 3.0) failed".into());
                }
                if unsafe { egl_make_current(display, EGL_NO_SURFACE, EGL_NO_SURFACE, gles_ctx) }
                    == 0
                {
                    unsafe { egl_destroy_context(display, gles_ctx) };
                    cleanup_display(drm_fd, gbm_dev, gbm_device_destroy, display);
                    return Err("eglMakeCurrent(surfaceless) failed".into());
                }
                let p = GlProcs {
                    gen_textures: load!(gles, b"glGenTextures\0"),
                    delete_textures: load!(gles, b"glDeleteTextures\0"),
                    bind_texture: load!(gles, b"glBindTexture\0"),
                    tex_image_2d: load!(gles, b"glTexImage2D\0"),
                    tex_parameter_i: load!(gles, b"glTexParameteri\0"),
                    gen_framebuffers: load!(gles, b"glGenFramebuffers\0"),
                    delete_framebuffers: load!(gles, b"glDeleteFramebuffers\0"),
                    bind_framebuffer: load!(gles, b"glBindFramebuffer\0"),
                    framebuffer_texture_2d: load!(gles, b"glFramebufferTexture2D\0"),
                    check_framebuffer_status: load!(gles, b"glCheckFramebufferStatus\0"),
                    gen_buffers: load!(gles, b"glGenBuffers\0"),
                    delete_buffers: load!(gles, b"glDeleteBuffers\0"),
                    bind_buffer: load!(gles, b"glBindBuffer\0"),
                    buffer_data: load!(gles, b"glBufferData\0"),
                    pixel_store_i: load!(gles, b"glPixelStorei\0"),
                    read_pixels: load!(gles, b"glReadPixels\0"),
                    map_buffer_range: load!(gles, b"glMapBufferRange\0"),
                    unmap_buffer: load!(gles, b"glUnmapBuffer\0"),
                    finish: load!(gles, b"glFinish\0"),
                };
                context = gles_ctx;
                gl_lib = Some(gles);
                p
            }
        };

        let opt_proc = |name: &[u8]| -> *mut c_void {
            unsafe { egl_get_proc_address(name.as_ptr().cast()) }
        };
        let egl_create_image_khr: Option<EglCreateImageKhrFn> = {
            let p = opt_proc(b"eglCreateImageKHR\0");
            (!p.is_null()).then(|| unsafe { std::mem::transmute(p) })
        };
        let egl_destroy_image_khr: Option<EglDestroyImageKhrFn> = {
            let p = opt_proc(b"eglDestroyImageKHR\0");
            (!p.is_null()).then(|| unsafe { std::mem::transmute(p) })
        };
        let egl_export_dmabuf_query: Option<EglExportDmabufQueryFn> = {
            let p = opt_proc(b"eglExportDMABUFImageQueryMESA\0");
            (!p.is_null()).then(|| unsafe { std::mem::transmute(p) })
        };
        let egl_export_dmabuf: Option<EglExportDmabufFn> = {
            let p = opt_proc(b"eglExportDMABUFImageMESA\0");
            (!p.is_null()).then(|| unsafe { std::mem::transmute(p) })
        };
        let dmabuf_capable = drm_fd >= 0
            && exts.contains("EGL_KHR_image_base")
            && exts.contains("EGL_KHR_gl_texture_2D_image")
            && exts.contains("EGL_MESA_image_dma_buf_export")
            && egl_create_image_khr.is_some()
            && egl_destroy_image_khr.is_some()
            && egl_export_dmabuf_query.is_some()
            && egl_export_dmabuf.is_some();

        Ok(Self {
            _gbm_lib: gbm_lib,
            _egl_lib: egl_lib,
            _gl_lib: gl_lib,
            drm_fd,
            gbm_dev,
            gbm_device_destroy,
            display,
            context,
            fbos: [0, 0],
            texs: [0, 0],
            egl_images: [EGL_NO_IMAGE_KHR, EGL_NO_IMAGE_KHR],
            dmabufs: [None, None],
            slot_idx: 0,
            next_surface_id: 1,
            dmabuf_capable,
            pbos: [0, 0],
            pbo_filled: [false, false],
            pbo_idx: 0,
            size: [0, 0],
            egl_get_proc_address,
            egl_terminate,
            egl_destroy_context,
            egl_make_current,
            egl_create_image_khr,
            egl_destroy_image_khr,
            egl_export_dmabuf_query,
            egl_export_dmabuf,
            gl_gen_textures: procs.gen_textures,
            gl_delete_textures: procs.delete_textures,
            gl_bind_texture: procs.bind_texture,
            gl_tex_image_2d: procs.tex_image_2d,
            gl_tex_parameter_i: procs.tex_parameter_i,
            gl_gen_framebuffers: procs.gen_framebuffers,
            gl_delete_framebuffers: procs.delete_framebuffers,
            gl_bind_framebuffer: procs.bind_framebuffer,
            gl_framebuffer_texture_2d: procs.framebuffer_texture_2d,
            gl_check_framebuffer_status: procs.check_framebuffer_status,
            gl_gen_buffers: procs.gen_buffers,
            gl_delete_buffers: procs.delete_buffers,
            gl_bind_buffer: procs.bind_buffer,
            gl_buffer_data: procs.buffer_data,
            gl_pixel_store_i: procs.pixel_store_i,
            gl_read_pixels: procs.read_pixels,
            gl_map_buffer_range: procs.map_buffer_range,
            gl_unmap_buffer: procs.unmap_buffer,
            gl_finish: procs.finish,
        })
    }

    pub fn drm_fd(&self) -> c_int {
        self.drm_fd
    }

    pub fn supports_dmabuf(&self) -> bool {
        self.dmabuf_capable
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

    fn alloc_fbos(&mut self, size: [u32; 2], with_pbos: bool) -> Result<(), String> {
        let [w, h] = size;
        let bytes = (w as isize) * (h as isize) * 4;
        unsafe {
            (self.gl_gen_textures)(2, self.texs.as_mut_ptr());
            (self.gl_gen_framebuffers)(2, self.fbos.as_mut_ptr());
            for i in 0..2 {
                (self.gl_bind_texture)(GL_TEXTURE_2D, self.texs[i]);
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
                (self.gl_bind_framebuffer)(GL_FRAMEBUFFER, self.fbos[i]);
                (self.gl_framebuffer_texture_2d)(
                    GL_FRAMEBUFFER,
                    GL_COLOR_ATTACHMENT0,
                    GL_TEXTURE_2D,
                    self.texs[i],
                    0,
                );
                let status = (self.gl_check_framebuffer_status)(GL_FRAMEBUFFER);
                (self.gl_bind_framebuffer)(GL_FRAMEBUFFER, 0);
                if status != GL_FRAMEBUFFER_COMPLETE {
                    self.destroy_targets();
                    return Err(format!("GL FBO incomplete: 0x{status:x}"));
                }
            }
            if with_pbos {
                (self.gl_gen_buffers)(2, self.pbos.as_mut_ptr());
                for &pbo in &self.pbos {
                    (self.gl_bind_buffer)(GL_PIXEL_PACK_BUFFER, pbo);
                    (self.gl_buffer_data)(
                        GL_PIXEL_PACK_BUFFER,
                        bytes,
                        ptr::null(),
                        GL_STREAM_READ,
                    );
                }
                (self.gl_bind_buffer)(GL_PIXEL_PACK_BUFFER, 0);
            }
        }
        self.size = size;
        self.pbo_filled = [false, false];
        self.pbo_idx = 0;
        self.slot_idx = 0;
        Ok(())
    }

    pub fn ensure_target(&mut self, size: [u32; 2]) -> Result<c_int, String> {
        if self.size != size || self.fbos[0] == 0 {
            self.destroy_targets();
            self.alloc_fbos(size, true)?;
        } else if self.pbos[0] == 0 {
            let [w, h] = size;
            let bytes = (w as isize) * (h as isize) * 4;
            unsafe {
                (self.gl_gen_buffers)(2, self.pbos.as_mut_ptr());
                for &pbo in &self.pbos {
                    (self.gl_bind_buffer)(GL_PIXEL_PACK_BUFFER, pbo);
                    (self.gl_buffer_data)(
                        GL_PIXEL_PACK_BUFFER,
                        bytes,
                        ptr::null(),
                        GL_STREAM_READ,
                    );
                }
                (self.gl_bind_buffer)(GL_PIXEL_PACK_BUFFER, 0);
            }
            self.pbo_filled = [false, false];
            self.pbo_idx = 0;
        }
        Ok(self.fbos[0] as c_int)
    }

    /// Ensure ping-pong FBOs backed by exported DMA-BUF fds (`ABGR8888`/`XBGR8888`,
    /// single plane). Returns `(fbo, slot_index)` for the next render.
    pub fn ensure_target_dmabuf(&mut self, size: [u32; 2]) -> Result<(c_int, usize), String> {
        if !self.dmabuf_capable {
            return Err("EGL DMA-BUF export not supported".into());
        }
        if self.size != size || self.fbos[0] == 0 {
            self.destroy_targets();
            self.alloc_fbos(size, false)?;
        }
        if self.dmabufs[0].is_none() || self.dmabufs[1].is_none() {
            let create_image = self.egl_create_image_khr.unwrap();
            let export_query = self.egl_export_dmabuf_query.unwrap();
            let export_dmabuf = self.egl_export_dmabuf.unwrap();
            let attribs = [EGL_NONE];
            for i in 0..2 {
                if self.dmabufs[i].is_some() {
                    continue;
                }
                let img = unsafe {
                    create_image(
                        self.display,
                        self.context,
                        EGL_GL_TEXTURE_2D_KHR,
                        self.texs[i] as usize as *mut c_void,
                        attribs.as_ptr(),
                    )
                };
                if img == EGL_NO_IMAGE_KHR {
                    self.dmabuf_capable = false;
                    return Err("eglCreateImageKHR failed".into());
                }
                self.egl_images[i] = img;
                let mut fourcc: c_int = 0;
                let mut num_planes: c_int = 0;
                let mut modifier: u64 = 0;
                if unsafe {
                    export_query(
                        self.display,
                        img,
                        &mut fourcc,
                        &mut num_planes,
                        &mut modifier,
                    )
                } == 0
                {
                    self.dmabuf_capable = false;
                    return Err("eglExportDMABUFImageQueryMESA failed".into());
                }
                if num_planes != 1
                    || (fourcc != DRM_FORMAT_ABGR8888 && fourcc != DRM_FORMAT_XBGR8888)
                {
                    self.dmabuf_capable = false;
                    return Err(format!(
                        "unsupported DMA-BUF format fourcc=0x{fourcc:x} planes={num_planes}"
                    ));
                }
                let mut fd: c_int = -1;
                let mut stride: c_int = 0;
                let mut offset: c_int = 0;
                if unsafe { export_dmabuf(self.display, img, &mut fd, &mut stride, &mut offset) }
                    == 0
                    || fd < 0
                    || stride <= 0
                    || offset < 0
                {
                    if fd >= 0 {
                        unsafe { libc::close(fd) };
                    }
                    self.dmabuf_capable = false;
                    return Err("eglExportDMABUFImageMESA failed".into());
                }
                let owned_fd = unsafe { OwnedFd::from_raw_fd(fd) };
                let surface_id = self.next_surface_id;
                self.next_surface_id = self.next_surface_id.wrapping_add(1).max(1);
                self.dmabufs[i] = Some(VideoDmabuf {
                    surface_id,
                    fd: Arc::new(owned_fd),
                    modifier,
                    stride: stride as u64,
                    offset: offset as u64,
                });
            }
        }
        let slot = self.slot_idx;
        Ok((self.fbos[slot] as c_int, slot))
    }

    pub fn finish_dmabuf_slot(&mut self, slot: usize) -> Option<VideoDmabuf> {
        unsafe { (self.gl_finish)() };
        self.slot_idx = 1 - slot;
        self.dmabufs[slot].clone()
    }

    /// Issue async `glReadPixels` into PBO[pbo_idx] and map the completed
    /// PBO[1 - pbo_idx] from the previous frame. Zero GPU pipeline stall.
    pub fn read_async_pbo(&mut self, out: &mut Vec<u8>) -> bool {
        let [w, h] = self.size;
        if w == 0 || h == 0 || self.fbos[0] == 0 || self.pbos[0] == 0 {
            return false;
        }
        let byte_len = (w as usize) * (h as usize) * 4;
        if out.len() != byte_len {
            out.resize(byte_len, 0);
        }
        let write_idx = self.pbo_idx;
        let read_idx = 1 - write_idx;
        unsafe {
            (self.gl_bind_framebuffer)(GL_FRAMEBUFFER, self.fbos[0]);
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
            self.dmabufs = [None, None];
            if let Some(destroy_image) = self.egl_destroy_image_khr {
                for img in &mut self.egl_images {
                    if *img != EGL_NO_IMAGE_KHR {
                        destroy_image(self.display, *img);
                        *img = EGL_NO_IMAGE_KHR;
                    }
                }
            }
            if self.pbos[0] != 0 || self.pbos[1] != 0 {
                (self.gl_delete_buffers)(2, self.pbos.as_ptr());
                self.pbos = [0, 0];
            }
            if self.fbos[0] != 0 || self.fbos[1] != 0 {
                (self.gl_delete_framebuffers)(2, self.fbos.as_ptr());
                self.fbos = [0, 0];
            }
            if self.texs[0] != 0 || self.texs[1] != 0 {
                (self.gl_delete_textures)(2, self.texs.as_ptr());
                self.texs = [0, 0];
            }
        }
        self.size = [0, 0];
        self.pbo_filled = [false, false];
        self.slot_idx = 0;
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
