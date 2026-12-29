// SPDX-License-Identifier: MIT

//! V8 bindings connecting `@oxreact/dom`'s `HTMLVideoElement` / `HTMLAudioElement`
//! to `oxreact-video`'s `VideoSurfaceRegistry`.

use std::sync::Arc;

use oxreact_types::{DocumentId, NodeId};
use oxreact_video::{SubtitleStyle, VideoSurfaceRegistry};
use v8::{Function, FunctionCallbackArguments, Local, Object, PinScope, ReturnValue};

use crate::{
    bindings::{set, string, unsigned},
    context_slots::ContextSlots,
};

struct VideoSlot {
    document: DocumentId,
    registry: Option<Arc<VideoSurfaceRegistry>>,
}

pub(crate) fn install(
    scope: &mut PinScope<'_, '_>,
    host: Local<'_, Object>,
    document: DocumentId,
    registry: Option<Arc<VideoSurfaceRegistry>>,
) -> Option<()> {
    scope.set_context_slot(VideoSlot { document, registry });
    for (name, callback) in [
        ("videoAvailable", Function::new(scope, video_available)),
        ("videoCreate", Function::new(scope, video_create)),
        ("videoDestroy", Function::new(scope, video_destroy)),
        ("videoSetSrc", Function::new(scope, video_set_src)),
        ("videoPlay", Function::new(scope, video_play)),
        ("videoPause", Function::new(scope, video_pause)),
        ("videoSeek", Function::new(scope, video_seek)),
        ("videoSetVolume", Function::new(scope, video_set_volume)),
        ("videoSetMuted", Function::new(scope, video_set_muted)),
        (
            "videoSetPlaybackRate",
            Function::new(scope, video_set_playback_rate),
        ),
        (
            "videoSetAudioTrack",
            Function::new(scope, video_set_audio_track),
        ),
        (
            "videoSetSubtitleTrack",
            Function::new(scope, video_set_subtitle_track),
        ),
        (
            "videoAddExternalSubtitle",
            Function::new(scope, video_add_external_subtitle),
        ),
        (
            "videoSetSubtitleStyle",
            Function::new(scope, video_set_subtitle_style),
        ),
        (
            "videoSetTargetSize",
            Function::new(scope, video_set_target_size),
        ),
        ("videoGetStats", Function::new(scope, video_get_stats)),
        ("videoDrainEvents", Function::new(scope, video_drain_events)),
    ] {
        set(scope, host, name, callback?.into())?;
    }
    Some(())
}

fn slot<'a>(scope: &'a PinScope<'_, '_>) -> &'a VideoSlot {
    scope.context_slot::<VideoSlot>().expect("video bindings installed")
}

fn video_available(
    scope: &mut PinScope<'_, '_>,
    _: FunctionCallbackArguments<'_>,
    mut result: ReturnValue<'_>,
) {
    let available = slot(scope).registry.is_some() && oxreact_video::is_available();
    result.set_bool(available);
}

fn video_create(
    scope: &mut PinScope<'_, '_>,
    args: FunctionCallbackArguments<'_>,
    mut result: ReturnValue<'_>,
) {
    let Some(id) = unsigned(args.get(0)).map(NodeId::from_raw) else {
        result.set_bool(false);
        return;
    };
    let audio_only = args.get(1).boolean_value(scope);
    let s = slot(scope);
    let Some(registry) = s.registry.clone() else {
        result.set_bool(false);
        return;
    };
    let doc = s.document;
    match registry.create(doc, id, audio_only) {
        Ok(()) => result.set_bool(true),
        Err(err) => {
            eprintln!("oxreact-video: create failed: {err}");
            result.set_bool(false);
        }
    }
}

fn video_destroy(
    scope: &mut PinScope<'_, '_>,
    args: FunctionCallbackArguments<'_>,
    _: ReturnValue<'_>,
) {
    let Some(id) = unsigned(args.get(0)).map(NodeId::from_raw) else {
        return;
    };
    let s = slot(scope);
    if let Some(registry) = &s.registry {
        registry.destroy(s.document, id);
    }
}

fn video_set_src(
    scope: &mut PinScope<'_, '_>,
    args: FunctionCallbackArguments<'_>,
    _: ReturnValue<'_>,
) {
    let (Some(id), Some(url)) = (
        unsigned(args.get(0)).map(NodeId::from_raw),
        string(scope, args.get(1)),
    ) else {
        return;
    };
    let s = slot(scope);
    if let Some(registry) = &s.registry {
        registry.set_src(s.document, id, url);
    }
}

fn video_play(
    scope: &mut PinScope<'_, '_>,
    args: FunctionCallbackArguments<'_>,
    _: ReturnValue<'_>,
) {
    let Some(id) = unsigned(args.get(0)).map(NodeId::from_raw) else {
        return;
    };
    let s = slot(scope);
    if let Some(registry) = &s.registry {
        registry.play(s.document, id);
    }
}

fn video_pause(
    scope: &mut PinScope<'_, '_>,
    args: FunctionCallbackArguments<'_>,
    _: ReturnValue<'_>,
) {
    let Some(id) = unsigned(args.get(0)).map(NodeId::from_raw) else {
        return;
    };
    let s = slot(scope);
    if let Some(registry) = &s.registry {
        registry.pause(s.document, id);
    }
}

fn video_seek(
    scope: &mut PinScope<'_, '_>,
    args: FunctionCallbackArguments<'_>,
    _: ReturnValue<'_>,
) {
    let Some(id) = unsigned(args.get(0)).map(NodeId::from_raw) else {
        return;
    };
    let Some(seconds) = args.get(1).number_value(scope) else {
        return;
    };
    let s = slot(scope);
    if let Some(registry) = &s.registry {
        registry.seek(s.document, id, seconds);
    }
}

fn video_set_volume(
    scope: &mut PinScope<'_, '_>,
    args: FunctionCallbackArguments<'_>,
    _: ReturnValue<'_>,
) {
    let Some(id) = unsigned(args.get(0)).map(NodeId::from_raw) else {
        return;
    };
    let Some(volume) = args.get(1).number_value(scope) else {
        return;
    };
    let s = slot(scope);
    if let Some(registry) = &s.registry {
        registry.set_volume(s.document, id, volume);
    }
}

fn video_set_muted(
    scope: &mut PinScope<'_, '_>,
    args: FunctionCallbackArguments<'_>,
    _: ReturnValue<'_>,
) {
    let Some(id) = unsigned(args.get(0)).map(NodeId::from_raw) else {
        return;
    };
    let muted = args.get(1).boolean_value(scope);
    let s = slot(scope);
    if let Some(registry) = &s.registry {
        registry.set_muted(s.document, id, muted);
    }
}

fn video_set_playback_rate(
    scope: &mut PinScope<'_, '_>,
    args: FunctionCallbackArguments<'_>,
    _: ReturnValue<'_>,
) {
    let Some(id) = unsigned(args.get(0)).map(NodeId::from_raw) else {
        return;
    };
    let Some(rate) = args.get(1).number_value(scope) else {
        return;
    };
    let s = slot(scope);
    if let Some(registry) = &s.registry {
        registry.set_playback_rate(s.document, id, rate);
    }
}

fn video_set_audio_track(
    scope: &mut PinScope<'_, '_>,
    args: FunctionCallbackArguments<'_>,
    _: ReturnValue<'_>,
) {
    let Some(id) = unsigned(args.get(0)).map(NodeId::from_raw) else {
        return;
    };
    let Some(track_id) = args.get(1).integer_value(scope) else {
        return;
    };
    let s = slot(scope);
    if let Some(registry) = &s.registry {
        registry.set_audio_track(s.document, id, track_id);
    }
}

fn video_set_subtitle_track(
    scope: &mut PinScope<'_, '_>,
    args: FunctionCallbackArguments<'_>,
    _: ReturnValue<'_>,
) {
    let Some(id) = unsigned(args.get(0)).map(NodeId::from_raw) else {
        return;
    };
    let arg = args.get(1);
    let track_id = if arg.is_null_or_undefined() {
        None
    } else {
        arg.integer_value(scope)
    };
    let s = slot(scope);
    if let Some(registry) = &s.registry {
        registry.set_subtitle_track(s.document, id, track_id);
    }
}

fn video_add_external_subtitle(
    scope: &mut PinScope<'_, '_>,
    args: FunctionCallbackArguments<'_>,
    _: ReturnValue<'_>,
) {
    let (Some(id), Some(url)) = (
        unsigned(args.get(0)).map(NodeId::from_raw),
        string(scope, args.get(1)),
    ) else {
        return;
    };
    let title = string(scope, args.get(2)).unwrap_or_default();
    let s = slot(scope);
    if let Some(registry) = &s.registry {
        registry.add_external_subtitle(s.document, id, url, title);
    }
}

fn video_set_subtitle_style(
    scope: &mut PinScope<'_, '_>,
    args: FunctionCallbackArguments<'_>,
    _: ReturnValue<'_>,
) {
    let Some(id) = unsigned(args.get(0)).map(NodeId::from_raw) else {
        return;
    };
    let font_size_px = args.get(1).number_value(scope).unwrap_or(18.0);
    let bg_opacity = args.get(2).number_value(scope).unwrap_or(0.65);
    let s = slot(scope);
    if let Some(registry) = &s.registry {
        registry.set_subtitle_style(
            s.document,
            id,
            SubtitleStyle {
                font_size_px,
                bg_opacity,
            },
        );
    }
}

fn video_set_target_size(
    scope: &mut PinScope<'_, '_>,
    args: FunctionCallbackArguments<'_>,
    _: ReturnValue<'_>,
) {
    let (Some(id), Some(w), Some(h)) = (
        unsigned(args.get(0)).map(NodeId::from_raw),
        unsigned(args.get(1)),
        unsigned(args.get(2)),
    ) else {
        return;
    };
    let s = slot(scope);
    if let Some(registry) = &s.registry {
        registry.set_target_size(s.document, id, [w, h]);
    }
}

fn video_get_stats(
    scope: &mut PinScope<'_, '_>,
    args: FunctionCallbackArguments<'_>,
    mut result: ReturnValue<'_>,
) {
    let Some(id) = unsigned(args.get(0)).map(NodeId::from_raw) else {
        result.set(v8::null(scope).into());
        return;
    };
    let s = slot(scope);
    let stats = s
        .registry
        .as_ref()
        .and_then(|r| r.stats(s.document, id));
    let Some(stats) = stats else {
        result.set(v8::null(scope).into());
        return;
    };
    let Ok(json) = serde_json::to_string(&stats) else {
        result.set(v8::null(scope).into());
        return;
    };
    if let Some(json_str) = v8::String::new(scope, &json)
        && let Some(parsed) = v8::json::parse(scope, json_str)
    {
        result.set(parsed);
    } else {
        result.set(v8::null(scope).into());
    }
}

fn video_drain_events(
    scope: &mut PinScope<'_, '_>,
    _: FunctionCallbackArguments<'_>,
    mut result: ReturnValue<'_>,
) {
    let s = slot(scope);
    let doc = s.document;
    let Some(registry) = s.registry.clone() else {
        result.set(v8::Array::new(scope, 0).into());
        return;
    };
    let events: Vec<_> = registry
        .drain_events_for(doc)
        .into_iter()
        .map(|(node, ev)| (node.raw(), ev))
        .collect();
    if events.is_empty() {
        result.set(v8::Array::new(scope, 0).into());
        return;
    }
    let Ok(json) = serde_json::to_string(&events) else {
        result.set(v8::Array::new(scope, 0).into());
        return;
    };
    if let Some(json_str) = v8::String::new(scope, &json)
        && let Some(parsed) = v8::json::parse(scope, json_str)
    {
        result.set(parsed);
    } else {
        result.set(v8::Array::new(scope, 0).into());
    }
}
