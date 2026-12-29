// SPDX-License-Identifier: MIT
//! Native GPU-accelerated video playback engine (`libmpv`) for Oxreact.

#[cfg(target_os = "linux")]
mod egl_gl;
mod ffi;
mod player;
mod registry;
mod types;

pub use registry::VideoSurfaceRegistry;
#[cfg(unix)]
pub use types::VideoDmabuf;
pub use types::{
    SubtitleStyle, VideoEvent, VideoFrameData, VideoFrameSnapshot, VideoStats, VideoTrackInfo,
};

/// Returns whether `libmpv` can be dynamically loaded on this machine.
pub fn is_available() -> bool {
    VideoSurfaceRegistry::available()
}
