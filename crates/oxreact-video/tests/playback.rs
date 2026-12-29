// SPDX-License-Identifier: MIT
//! End-to-end playback test using a real FFmpeg-generated MKV (H.264 + AC3 + ASS).
//! Skips cleanly on compile-only hosts that do not ship `libmpv.so.2`.

use std::process::Command;
use std::time::{Duration, Instant};

use oxreact_types::{DocumentId, NodeId};
use oxreact_video::{VideoEvent, VideoSurfaceRegistry};

#[test]
fn decodes_mkv_h264_ac3_ass_when_libmpv_present() {
    if !oxreact_video::is_available() {
        eprintln!("skipping playback test: libmpv not available on this host");
        return;
    }

    let tmp_dir = std::env::temp_dir().join(format!("oxreact-video-test-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);
    let ass_path = tmp_dir.join("sub.ass");
    let mkv_path = tmp_dir.join("sample.mkv");

    std::fs::write(
        &ass_path,
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 320\nPlayResY: 180\n\n\
         [V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n\
         Style: Default,Sans,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,1,0,2,10,10,10,1\n\n\
         [Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n\
         Dialogue: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,Hello Oxreact\n",
    )
    .expect("write ASS file");

    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=1.5:size=320x180:rate=24",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1.5",
            "-i",
            ass_path.to_str().unwrap(),
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-map",
            "2:s",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "ac3",
            "-c:s",
            "ass",
            mkv_path.to_str().unwrap(),
        ])
        .status()
        .expect("run ffmpeg");
    assert!(status.success(), "ffmpeg failed to create synthetic MKV");

    let registry = VideoSurfaceRegistry::new(true);
    let doc = DocumentId::ROOT;
    let node = NodeId::from_raw(42);
    registry.create(doc, node, false).expect("create mpv player");
    registry.set_target_size(doc, node, [320, 180]);
    registry.set_muted(doc, node, true);
    registry.set_src(doc, node, mkv_path.to_str().unwrap().to_owned());
    registry.play(doc, node);

    let deadline = Instant::now() + Duration::from_secs(10);
    let mut got_meta = false;
    let mut audio_count = 0usize;
    let mut text_count = 0usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut non_black = false;

    while Instant::now() < deadline && !(got_meta && non_black) {
        for (_, ev) in registry.drain_events_for(doc) {
            if let VideoEvent::LoadedMetadata {
                width: w,
                height: h,
                audio_tracks,
                text_tracks,
                ..
            } = ev
            {
                got_meta = true;
                width = w;
                height = h;
                audio_count = audio_tracks.len();
                text_count = text_tracks.len();
            }
        }
        if let Some(snap) = registry.frame_snapshot(doc, node) {
            if snap.size[0] > 0 && snap.size[1] > 0 {
                if let oxreact_video::VideoFrameData::Pixels { pixels, .. } = &snap.data {
                    if pixels.iter().any(|&b| b > 16) {
                        non_black = true;
                    }
                }
            }
        }
        std::thread::sleep(Duration::from_millis(25));
    }

    registry.destroy(doc, node);
    let _ = std::fs::remove_dir_all(&tmp_dir);

    assert!(got_meta, "did not receive LoadedMetadata");
    assert!(width > 0 && height > 0, "expected positive video dimensions, got {width}x{height}");
    assert!(audio_count >= 1, "expected >= 1 AC3 audio track, got {audio_count}");
    assert!(text_count >= 1, "expected >= 1 ASS subtitle track, got {text_count}");
    assert!(non_black, "expected decoded non-black RGB pixels");
}
