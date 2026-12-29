// SPDX-License-Identifier: MIT
//! Public types exchanged between `oxreact-video`, `oxreact-js`, `oxreact-gpu`, and `oxreact-host`.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VideoTrackInfo {
    pub id: i64,
    pub track_type: String,
    pub lang: String,
    pub title: String,
    pub codec: String,
    pub selected: bool,
    pub is_default: bool,
    pub is_external: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VideoStats {
    pub backend: String,
    pub video_codec: String,
    pub hwdec_current: String,
    pub audio_codec: String,
    pub audio_channels: i64,
    pub audio_sample_rate: i64,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub dropped_frames: i64,
    pub video_bitrate: f64,
    pub audio_bitrate: f64,
    pub cache_duration: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum VideoEvent {
    LoadedMetadata {
        duration: f64,
        width: u32,
        height: u32,
        audio_tracks: Vec<VideoTrackInfo>,
        text_tracks: Vec<VideoTrackInfo>,
    },
    TracksChanged {
        audio_tracks: Vec<VideoTrackInfo>,
        text_tracks: Vec<VideoTrackInfo>,
    },
    CanPlay,
    Playing,
    Paused,
    Waiting,
    Seeked {
        current_time: f64,
    },
    TimeUpdate {
        current_time: f64,
        duration: f64,
        buffered_end: f64,
    },
    VolumeChanged {
        volume: f64,
        muted: bool,
    },
    Ended {
        current_time: f64,
        duration: f64,
    },
    Error {
        code: u32,
        message: String,
    },
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SubtitleStyle {
    pub font_size_px: f64,
    pub bg_opacity: f64,
}

/// Unified RGB0/RGBA8 frame snapshot produced by both Tier 1 (GPU OpenGL ES +
/// async double-buffered PBO) and Tier 2 (`MPV_RENDER_API_TYPE_SW` fallback).
/// Alpha byte is ignored by the GPU shader so zero CPU alpha-fill pass runs.
#[derive(Clone, Debug)]
pub struct VideoFrameSnapshot {
    pub generation: u64,
    pub size: [u32; 2],
    pub stride: u32,
    pub pixels: Arc<[u8]>,
}
