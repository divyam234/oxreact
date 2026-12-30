// SPDX-License-Identifier: MIT
//! Thread-safe registry of live native video/audio players keyed by `(DocumentId, NodeId)`.

use std::collections::HashMap;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

use oxreact_types::{DocumentId, NodeId};

use crate::player::{Command, MpvPlayer};
use crate::types::{SubtitleStyle, VideoEvent, VideoFrameSnapshot, VideoStats};

pub struct VideoSurfaceRegistry {
    players: Mutex<HashMap<(DocumentId, NodeId), Arc<MpvPlayer>>>,
    epoch: Arc<AtomicU64>,
    dmabuf_enabled: Arc<AtomicBool>,
    render_wake: Mutex<Arc<dyn Fn() + Send + Sync>>,
    event_wake: Mutex<Arc<dyn Fn() + Send + Sync>>,
    allow_dmabuf: bool,
}

impl std::fmt::Debug for VideoSurfaceRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VideoSurfaceRegistry")
            .field("epoch", &self.epoch.load(Ordering::Relaxed))
            .field("players", &self.players.lock().unwrap().len())
            .finish_non_exhaustive()
    }
}

impl Default for VideoSurfaceRegistry {
    fn default() -> Self {
        Self::new(true)
    }
}

impl VideoSurfaceRegistry {
    pub fn new(allow_dmabuf: bool) -> Self {
        Self {
            players: Mutex::new(HashMap::new()),
            epoch: Arc::new(AtomicU64::new(0)),
            dmabuf_enabled: Arc::new(AtomicBool::new(false)),
            render_wake: Mutex::new(Arc::new(|| {})),
            event_wake: Mutex::new(Arc::new(|| {})),
            allow_dmabuf,
        }
    }

    pub fn set_dmabuf_enabled(&self, enabled: bool) {
        self.dmabuf_enabled.store(enabled, Ordering::Release);
    }

    pub fn disable_dmabuf(&self) {
        self.dmabuf_enabled.store(false, Ordering::Release);
    }

    pub fn set_render_wake(&self, wake: Arc<dyn Fn() + Send + Sync>) {
        *self.render_wake.lock().unwrap() = wake;
    }

    pub fn set_event_wake(&self, wake: Arc<dyn Fn() + Send + Sync>) {
        *self.event_wake.lock().unwrap() = wake;
    }

    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    pub fn available() -> bool {
        crate::ffi::MpvLib::load().is_ok()
    }

    pub fn create(
        &self,
        document: DocumentId,
        node: NodeId,
        is_audio_only: bool,
    ) -> Result<(), String> {
        let mut map = self.players.lock().unwrap();
        if map.contains_key(&(document, node)) {
            return Ok(());
        }
        let render_wake = Arc::clone(&self.render_wake.lock().unwrap());
        let event_wake = Arc::clone(&self.event_wake.lock().unwrap());
        let player = MpvPlayer::spawn(
            render_wake,
            event_wake,
            Arc::clone(&self.epoch),
            Arc::clone(&self.dmabuf_enabled),
            self.allow_dmabuf,
            is_audio_only,
        )?;
        map.insert((document, node), Arc::new(player));
        Ok(())
    }

    pub fn destroy(&self, document: DocumentId, node: NodeId) {
        let removed = self.players.lock().unwrap().remove(&(document, node));
        drop(removed);
        self.epoch.fetch_add(1, Ordering::AcqRel);
    }

    pub fn retire_document(&self, document: DocumentId) {
        let mut map = self.players.lock().unwrap();
        let keys: Vec<_> = map
            .keys()
            .filter(|(doc, _)| *doc == document)
            .copied()
            .collect();
        let mut removed = Vec::with_capacity(keys.len());
        for key in keys {
            if let Some(p) = map.remove(&key) {
                removed.push(p);
            }
        }
        drop(map);
        drop(removed);
        self.epoch.fetch_add(1, Ordering::AcqRel);
    }

    fn get(&self, document: DocumentId, node: NodeId) -> Option<Arc<MpvPlayer>> {
        self.players.lock().unwrap().get(&(document, node)).cloned()
    }

    pub fn set_src(&self, document: DocumentId, node: NodeId, url: String) {
        if let Some(p) = self.get(document, node) {
            p.send(Command::Load(url));
        }
    }

    pub fn play(&self, document: DocumentId, node: NodeId) {
        if let Some(p) = self.get(document, node) {
            p.send(Command::Play);
        }
    }

    pub fn pause(&self, document: DocumentId, node: NodeId) {
        if let Some(p) = self.get(document, node) {
            p.send(Command::Pause);
        }
    }

    pub fn seek(&self, document: DocumentId, node: NodeId, seconds: f64) {
        if let Some(p) = self.get(document, node) {
            p.send(Command::Seek(seconds));
        }
    }

    pub fn set_volume(&self, document: DocumentId, node: NodeId, volume: f64) {
        if let Some(p) = self.get(document, node) {
            p.send(Command::SetVolume(volume));
        }
    }

    pub fn set_muted(&self, document: DocumentId, node: NodeId, muted: bool) {
        if let Some(p) = self.get(document, node) {
            p.send(Command::SetMuted(muted));
        }
    }

    pub fn set_playback_rate(&self, document: DocumentId, node: NodeId, rate: f64) {
        if let Some(p) = self.get(document, node) {
            p.send(Command::SetRate(rate));
        }
    }

    pub fn set_audio_track(&self, document: DocumentId, node: NodeId, id: i64) {
        if let Some(p) = self.get(document, node) {
            p.send(Command::SetAudioTrack(id));
        }
    }

    pub fn set_subtitle_track(&self, document: DocumentId, node: NodeId, id: Option<i64>) {
        if let Some(p) = self.get(document, node) {
            p.send(Command::SetSubtitleTrack(id));
        }
    }

    pub fn add_external_subtitle(
        &self,
        document: DocumentId,
        node: NodeId,
        url: String,
        title: String,
    ) {
        if let Some(p) = self.get(document, node) {
            p.send(Command::AddExternalSubtitle { url, title });
        }
    }

    pub fn set_subtitle_style(&self, document: DocumentId, node: NodeId, style: SubtitleStyle) {
        if let Some(p) = self.get(document, node) {
            p.send(Command::SetSubtitleStyle(style));
        }
    }

    pub fn set_target_size(&self, document: DocumentId, node: NodeId, size: [u32; 2]) {
        if let Some(p) = self.get(document, node) {
            let packed = ((size[0] as u64) << 32) | (size[1] as u64);
            p.state.target_size_packed.store(packed, Ordering::Release);
            p.send(Command::SetTargetSize(size));
        }
    }

    pub fn set_target_size_if_changed(&self, document: DocumentId, node: NodeId, size: [u32; 2]) {
        if let Some(p) = self.get(document, node) {
            let packed = ((size[0] as u64) << 32) | (size[1] as u64);
            if p.state.target_size_packed.swap(packed, Ordering::AcqRel) != packed {
                p.send(Command::SetTargetSize(size));
            }
        }
    }

    pub fn stats(&self, document: DocumentId, node: NodeId) -> Option<VideoStats> {
        self.get(document, node).map(|p| p.stats())
    }

    pub fn video_size(&self, document: DocumentId, node: NodeId) -> Option<[u32; 2]> {
        self.get(document, node)
            .map(|p| p.video_size())
            .filter(|&[w, h]| w > 0 && h > 0)
    }

    pub fn frame_generation(&self, document: DocumentId, node: NodeId) -> u64 {
        self.get(document, node)
            .map_or(0, |p| p.state.slot.generation.load(Ordering::Acquire))
    }

    pub fn frame_snapshot(&self, document: DocumentId, node: NodeId) -> Option<VideoFrameSnapshot> {
        self.get(document, node).and_then(|p| p.snapshot())
    }

    pub fn drain_events_for(&self, document: DocumentId) -> Vec<(NodeId, VideoEvent)> {
        let entries: Vec<_> = self
            .players
            .lock()
            .unwrap()
            .iter()
            .filter(|((doc, _), _)| *doc == document)
            .map(|(&(_, node), v)| (node, Arc::clone(v)))
            .collect();
        let mut out = Vec::new();
        for (node, player) in entries {
            for ev in player.drain_events() {
                out.push((node, ev));
            }
        }
        out
    }

    pub fn drain_events(&self) -> Vec<(DocumentId, NodeId, VideoEvent)> {
        let entries: Vec<_> = self
            .players
            .lock()
            .unwrap()
            .iter()
            .map(|(&k, v)| (k, Arc::clone(v)))
            .collect();
        let mut out = Vec::new();
        for ((doc, node), player) in entries {
            for ev in player.drain_events() {
                out.push((doc, node, ev));
            }
        }
        out
    }

    pub fn has_players(&self) -> bool {
        !self.players.lock().unwrap().is_empty()
    }
}
