// SPDX-License-Identifier: MIT

// HTMLMediaElement, HTMLVideoElement, and HTMLAudioElement backed by Oxreact's
// native libmpv playback engine (`oxreact-video`). When the native host bindings
// are absent, elements remain inert (readyState = 0) without throwing.

import { defineElementInterface, Document, HTMLElement, journalFor, nodeId, reflect, registerMediaDisconnectHook } from "./document.js";
import { dispatchTrustedEvent, Event, EventTarget } from "./events.js";
import { Opcode } from "./journal.js";

export type VideoTrackInfo = {
  id: number;
  trackType: string;
  lang: string;
  title: string;
  codec: string;
  selected: boolean;
  isDefault: boolean;
  isExternal: boolean;
};

export type NativeVideoStats = {
  backend: string;
  videoCodec: string;
  hwdecCurrent: string;
  audioCodec: string;
  audioChannels: number;
  audioSampleRate: number;
  width: number;
  height: number;
  fps: number;
  droppedFrames: number;
  videoBitrate: number;
  audioBitrate: number;
  cacheDuration: number;
};

type VideoEventPayload =
  | { type: "loadedMetadata"; duration: number; width: number; height: number; audioTracks: VideoTrackInfo[]; textTracks: VideoTrackInfo[] }
  | { type: "tracksChanged"; audioTracks: VideoTrackInfo[]; textTracks: VideoTrackInfo[] }
  | { type: "canPlay" }
  | { type: "playing" }
  | { type: "paused" }
  | { type: "waiting" }
  | { type: "seeked"; currentTime: number }
  | { type: "timeUpdate"; currentTime: number; duration: number; bufferedEnd: number }
  | { type: "volumeChanged"; volume: number; muted: boolean }
  | { type: "ended"; currentTime: number; duration: number }
  | { type: "error"; code: number; message: string };

type VideoHost = {
  videoAvailable(): boolean;
  videoCreate(id: number, audioOnly: boolean): boolean;
  videoDestroy(id: number): void;
  videoSetSrc(id: number, url: string): void;
  videoPlay(id: number): void;
  videoPause(id: number): void;
  videoSeek(id: number, seconds: number): void;
  videoSetVolume(id: number, volume: number): void;
  videoSetMuted(id: number, muted: boolean): void;
  videoSetPlaybackRate(id: number, rate: number): void;
  videoSetAudioTrack(id: number, trackId: number): void;
  videoSetSubtitleTrack(id: number, trackId: number | null): void;
  videoAddExternalSubtitle(id: number, url: string, title: string): void;
  videoSetSubtitleStyle(id: number, fontSizePx: number, bgOpacity: number): void;
  videoSetTargetSize(id: number, width: number, height: number): void;
  videoGetStats(id: number): NativeVideoStats | null;
  videoDrainEvents(): Array<[number, VideoEventPayload]>;
};

export class MediaError {
  static readonly MEDIA_ERR_ABORTED = 1;
  static readonly MEDIA_ERR_NETWORK = 2;
  static readonly MEDIA_ERR_DECODE = 3;
  static readonly MEDIA_ERR_SRC_NOT_SUPPORTED = 4;
  readonly MEDIA_ERR_ABORTED = 1;
  readonly MEDIA_ERR_NETWORK = 2;
  readonly MEDIA_ERR_DECODE = 3;
  readonly MEDIA_ERR_SRC_NOT_SUPPORTED = 4;
  readonly code: number;
  readonly message: string;
  constructor(code: number, message = "") {
    this.code = code;
    this.message = message;
  }
}

export class TimeRanges {
  #ranges: Array<[number, number]>;
  constructor(ranges: Array<[number, number]> = []) {
    this.#ranges = ranges;
  }
  get length(): number { return this.#ranges.length; }
  start(index: number): number {
    const r = this.#ranges[index];
    if (!r) throw new RangeError("TimeRanges index out of bounds");
    return r[0];
  }
  end(index: number): number {
    const r = this.#ranges[index];
    if (!r) throw new RangeError("TimeRanges index out of bounds");
    return r[1];
  }
}

export class AudioTrack {
  readonly id: string;
  readonly kind: string;
  readonly label: string;
  readonly language: string;
  readonly codec: string;
  #enabled: boolean;
  #onChange: (trackId: number, enabled: boolean) => void;
  #numericId: number;
  constructor(info: VideoTrackInfo, onChange: (trackId: number, enabled: boolean) => void) {
    this.#numericId = info.id;
    this.id = String(info.id);
    this.kind = info.isDefault ? "main" : "alternative";
    this.label = info.title || info.lang || `Audio ${info.id}`;
    this.language = info.lang;
    this.codec = info.codec;
    this.#enabled = info.selected;
    this.#onChange = onChange;
  }
  get enabled(): boolean { return this.#enabled; }
  set enabled(val: boolean) {
    const next = Boolean(val);
    if (this.#enabled === next) return;
    this.#enabled = next;
    this.#onChange(this.#numericId, next);
  }
  _setEnabledInternal(val: boolean): void { this.#enabled = val; }
}

export class AudioTrackList extends EventTarget {
  #tracks: AudioTrack[] = [];
  onchange: ((ev: Event) => void) | null = null;
  onaddtrack: ((ev: Event) => void) | null = null;
  onremovetrack: ((ev: Event) => void) | null = null;
  get length(): number { return this.#tracks.length; }
  [index: number]: AudioTrack;
  getTrackById(id: string): AudioTrack | null {
    return this.#tracks.find(t => t.id === id) ?? null;
  }
  [Symbol.iterator](): IterableIterator<AudioTrack> { return this.#tracks[Symbol.iterator](); }
  _replace(tracks: AudioTrack[]): void {
    for (let i = 0; i < this.#tracks.length; i++) delete this[i];
    this.#tracks = tracks;
    for (let i = 0; i < tracks.length; i++) this[i] = tracks[i];
    const ev = new Event("change");
    dispatchTrustedEvent(this, ev);
    this.onchange?.(ev);
  }
}

export class TextTrack extends EventTarget {
  readonly id: string;
  readonly kind: string;
  readonly label: string;
  readonly language: string;
  readonly codec: string;
  readonly isExternal: boolean;
  #mode: "disabled" | "hidden" | "showing";
  #numericId: number;
  #onMode: (trackId: number, mode: "disabled" | "hidden" | "showing") => void;
  constructor(info: VideoTrackInfo, onMode: (trackId: number, mode: "disabled" | "hidden" | "showing") => void) {
    super();
    this.#numericId = info.id;
    this.id = String(info.id);
    this.kind = "subtitles";
    this.label = info.title || info.lang || `Subtitle ${info.id}`;
    this.language = info.lang;
    this.codec = info.codec;
    this.isExternal = info.isExternal;
    this.#mode = info.selected ? "showing" : "disabled";
    this.#onMode = onMode;
  }
  get mode(): "disabled" | "hidden" | "showing" { return this.#mode; }
  set mode(val: "disabled" | "hidden" | "showing") {
    if (this.#mode === val) return;
    this.#mode = val;
    this.#onMode(this.#numericId, val);
  }
  _setModeInternal(val: "disabled" | "hidden" | "showing"): void { this.#mode = val; }
  get cues(): null { return null; }
  get activeCues(): null { return null; }
}

export class TextTrackList extends EventTarget {
  #tracks: TextTrack[] = [];
  onchange: ((ev: Event) => void) | null = null;
  onaddtrack: ((ev: Event) => void) | null = null;
  onremovetrack: ((ev: Event) => void) | null = null;
  get length(): number { return this.#tracks.length; }
  [index: number]: TextTrack;
  getTrackById(id: string): TextTrack | null {
    return this.#tracks.find(t => t.id === id) ?? null;
  }
  [Symbol.iterator](): IterableIterator<TextTrack> { return this.#tracks[Symbol.iterator](); }
  _replace(tracks: TextTrack[]): void {
    for (let i = 0; i < this.#tracks.length; i++) delete this[i];
    this.#tracks = tracks;
    for (let i = 0; i < tracks.length; i++) this[i] = tracks[i];
    const ev = new Event("change");
    dispatchTrustedEvent(this, ev);
    this.onchange?.(ev);
  }
}

type MediaState = {
  created: boolean;
  audioOnly: boolean;
  src: string;
  paused: boolean;
  ended: boolean;
  muted: boolean;
  volume: number;
  playbackRate: number;
  currentTime: number;
  duration: number;
  bufferedEnd: number;
  readyState: number;
  networkState: number;
  videoWidth: number;
  videoHeight: number;
  error: MediaError | null;
  autoplay: boolean;
  loop: boolean;
  seeking: boolean;
  audioTracks: AudioTrackList;
  textTracks: TextTrackList;
};

type Installation = { host: VideoHost; byId: Map<number, HTMLMediaElement> };
const installs = new WeakMap<Document, Installation>();
const states = new WeakMap<HTMLMediaElement, MediaState>();

function mediaState(el: HTMLMediaElement, audioOnly: boolean): MediaState {
  let state = states.get(el);
  if (state === undefined) {
    state = {
      created: false,
      audioOnly,
      src: "",
      paused: true,
      ended: false,
      muted: false,
      volume: 1,
      playbackRate: 1,
      currentTime: 0,
      duration: NaN,
      bufferedEnd: 0,
      readyState: 0,
      networkState: 0,
      videoWidth: 0,
      videoHeight: 0,
      error: null,
      autoplay: false,
      loop: false,
      seeking: false,
      audioTracks: new AudioTrackList(),
      textTracks: new TextTrackList(),
    };
    states.set(el, state);
  }
  return state;
}

function ensurePlayer(el: HTMLMediaElement): { host: VideoHost; id: number; state: MediaState } | null {
  const doc = el.ownerDocument as Document | null;
  if (!doc) return null;
  const install = installs.get(doc);
  if (!install) return null;
  const state = mediaState(el, el instanceof HTMLAudioElement);
  const id = nodeId(el);
  if (!state.created) {
    if (!install.host.videoCreate(id, state.audioOnly)) return null;
    state.created = true;
    install.byId.set(id, el);
    install.host.videoSetVolume(id, state.volume);
    install.host.videoSetMuted(id, state.muted);
    install.host.videoSetPlaybackRate(id, state.playbackRate);
  }
  return { host: install.host, id, state };
}

function destroyMediaPlayer(el: HTMLMediaElement): void {
  const state = states.get(el);
  if (!state || !state.created) return;
  const doc = el.ownerDocument as Document | null;
  const install = doc ? installs.get(doc) : undefined;
  if (install) {
    install.host.videoDestroy(nodeId(el));
    install.byId.delete(nodeId(el));
  }
  state.created = false;
}

function loadMediaSource(el: HTMLMediaElement, value: string): void {
  const str = String(value ?? "");
  const state = mediaState(el, el instanceof HTMLAudioElement);
  const resolved = resolveMediaUrl(el, str);
  if (state.src === resolved && (str === "" || state.created)) return;
  state.src = resolved;
  state.error = null;
  state.readyState = 0;
  state.networkState = str ? 2 : 0;
  state.ended = false;
  state.currentTime = 0;
  state.duration = NaN;
  if (!str) {
    destroyMediaPlayer(el);
    return;
  }
  const handle = ensurePlayer(el);
  if (!handle) {
    state.error = new MediaError(4, "Native video engine (libmpv) is unavailable");
    emit(el, "error");
    return;
  }
  emit(el, "loadstart");
  handle.host.videoSetSrc(handle.id, state.src);
  if (el.hasAttribute("autoplay") || state.autoplay) {
    state.paused = false;
    handle.host.videoPlay(handle.id);
  }
}

function emit(el: HTMLMediaElement, type: string): void {
  dispatchTrustedEvent(el, new Event(type, { bubbles: false, cancelable: false }));
}

function syncTracks(el: HTMLMediaElement, state: MediaState, audio: VideoTrackInfo[], text: VideoTrackInfo[]): void {
  const handle = ensurePlayer(el);
  const audioList = audio.map(info => new AudioTrack(info, (trackId, enabled) => {
    if (enabled && handle) {
      handle.host.videoSetAudioTrack(handle.id, trackId);
      for (const other of audioList) other._setEnabledInternal(other.id === String(trackId));
    }
  }));
  const textList = text.map(info => new TextTrack(info, (trackId, mode) => {
    if (!handle) return;
    if (mode === "showing") {
      handle.host.videoSetSubtitleTrack(handle.id, trackId);
      for (const other of textList) other._setModeInternal(other.id === String(trackId) ? "showing" : "disabled");
    } else {
      const anyShowing = textList.some(t => t.id !== String(trackId) && t.mode === "showing");
      if (!anyShowing) handle.host.videoSetSubtitleTrack(handle.id, null);
    }
  }));
  state.audioTracks._replace(audioList);
  state.textTracks._replace(textList);
}

function resolveMediaUrl(el: HTMLMediaElement, raw: string): string {
  if (!raw) return "";
  if (/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(raw)) return raw;
  const doc = el.ownerDocument as Document | null;
  const base = doc?.baseURI || "http://oxreact.invalid/";
  const URLCtor = (globalThis as { URL?: new (url: string, base: string) => { href: string } }).URL;
  if (URLCtor === undefined) return raw;
  try {
    return new URLCtor(raw, base).href;
  } catch {
    return raw;
  }
}

export class HTMLMediaElement extends HTMLElement {
  static readonly HAVE_NOTHING = 0;
  static readonly HAVE_METADATA = 1;
  static readonly HAVE_CURRENT_DATA = 2;
  static readonly HAVE_FUTURE_DATA = 3;
  static readonly HAVE_ENOUGH_DATA = 4;
  static readonly NETWORK_EMPTY = 0;
  static readonly NETWORK_IDLE = 1;
  static readonly NETWORK_LOADING = 2;
  static readonly NETWORK_NO_SOURCE = 3;

  readonly HAVE_NOTHING = 0;
  readonly HAVE_METADATA = 1;
  readonly HAVE_CURRENT_DATA = 2;
  readonly HAVE_FUTURE_DATA = 3;
  readonly HAVE_ENOUGH_DATA = 4;

  override setAttribute(name: string, value: string): void {
    super.setAttribute(name, value);
    const lower = String(name).toLowerCase();
    if (lower === "src") {
      loadMediaSource(this, value);
    } else if (lower === "autoplay") {
      const state = mediaState(this, this instanceof HTMLAudioElement);
      state.autoplay = true;
      if (state.created && state.src) {
        state.paused = false;
        ensurePlayer(this)?.host.videoPlay(nodeId(this));
      }
    } else if (lower === "muted") {
      const state = mediaState(this, this instanceof HTMLAudioElement);
      state.muted = true;
      if (state.created) ensurePlayer(this)?.host.videoSetMuted(nodeId(this), true);
    } else if (lower === "loop") {
      mediaState(this, this instanceof HTMLAudioElement).loop = true;
    }
  }

  override removeAttribute(name: string): void {
    super.removeAttribute(name);
    const lower = String(name).toLowerCase();
    if (lower === "src") {
      loadMediaSource(this, "");
    } else if (lower === "autoplay") {
      mediaState(this, this instanceof HTMLAudioElement).autoplay = false;
    } else if (lower === "muted") {
      const state = mediaState(this, this instanceof HTMLAudioElement);
      state.muted = false;
      if (state.created) ensurePlayer(this)?.host.videoSetMuted(nodeId(this), false);
    } else if (lower === "loop") {
      mediaState(this, this instanceof HTMLAudioElement).loop = false;
    }
  }

  get src(): string { return this.getAttribute("src") ?? ""; }
  set src(value: string) {
    const str = String(value ?? "");
    super.setAttribute("src", str);
    loadMediaSource(this, str);
  }

  get currentSrc(): string { return mediaState(this, this instanceof HTMLAudioElement).src; }
  get readyState(): number { return mediaState(this, this instanceof HTMLAudioElement).readyState; }
  get networkState(): number { return mediaState(this, this instanceof HTMLAudioElement).networkState; }
  get paused(): boolean { return mediaState(this, this instanceof HTMLAudioElement).paused; }
  get ended(): boolean { return mediaState(this, this instanceof HTMLAudioElement).ended; }
  get seeking(): boolean { return mediaState(this, this instanceof HTMLAudioElement).seeking; }
  get error(): MediaError | null { return mediaState(this, this instanceof HTMLAudioElement).error; }

  get autoplay(): boolean {
    return mediaState(this, this instanceof HTMLAudioElement).autoplay || this.hasAttribute("autoplay");
  }
  set autoplay(v: boolean) {
    const next = Boolean(v);
    mediaState(this, this instanceof HTMLAudioElement).autoplay = next;
    if (next) this.setAttribute("autoplay", "");
    else this.removeAttribute("autoplay");
  }

  get loop(): boolean { return mediaState(this, this instanceof HTMLAudioElement).loop || this.hasAttribute("loop"); }
  set loop(v: boolean) {
    mediaState(this, this instanceof HTMLAudioElement).loop = Boolean(v);
  }

  get muted(): boolean { return mediaState(this, this instanceof HTMLAudioElement).muted; }
  set muted(v: boolean) {
    const next = Boolean(v);
    const state = mediaState(this, this instanceof HTMLAudioElement);
    state.muted = next;
    if (state.created) {
      const handle = ensurePlayer(this);
      handle?.host.videoSetMuted(handle.id, next);
    }
    emit(this, "volumechange");
  }

  get volume(): number { return mediaState(this, this instanceof HTMLAudioElement).volume; }
  set volume(v: number) {
    const next = Math.max(0, Math.min(1, Number(v)));
    const state = mediaState(this, this instanceof HTMLAudioElement);
    state.volume = Number.isFinite(next) ? next : 1;
    if (state.created) {
      const handle = ensurePlayer(this);
      handle?.host.videoSetVolume(handle.id, state.volume);
    }
    emit(this, "volumechange");
  }

  get playbackRate(): number { return mediaState(this, this instanceof HTMLAudioElement).playbackRate; }
  set playbackRate(v: number) {
    const next = Math.max(0.25, Math.min(4, Number(v) || 1));
    const state = mediaState(this, this instanceof HTMLAudioElement);
    state.playbackRate = next;
    if (state.created) {
      const handle = ensurePlayer(this);
      handle?.host.videoSetPlaybackRate(handle.id, next);
    }
    emit(this, "ratechange");
  }

  get currentTime(): number { return mediaState(this, this instanceof HTMLAudioElement).currentTime; }
  set currentTime(v: number) {
    const next = Math.max(0, Number(v) || 0);
    const state = mediaState(this, this instanceof HTMLAudioElement);
    state.currentTime = next;
    state.seeking = true;
    const handle = ensurePlayer(this);
    handle?.host.videoSeek(handle.id, next);
  }

  get duration(): number { return mediaState(this, this instanceof HTMLAudioElement).duration; }
  get buffered(): TimeRanges {
    const state = mediaState(this, this instanceof HTMLAudioElement);
    return state.bufferedEnd > 0 ? new TimeRanges([[0, state.bufferedEnd]]) : new TimeRanges([]);
  }
  get audioTracks(): AudioTrackList { return mediaState(this, this instanceof HTMLAudioElement).audioTracks; }
  get textTracks(): TextTrackList { return mediaState(this, this instanceof HTMLAudioElement).textTracks; }

  play(): Promise<void> {
    const state = mediaState(this, this instanceof HTMLAudioElement);
    const handle = ensurePlayer(this);
    if (!handle) {
      return Promise.reject(new Error("Native video engine unavailable"));
    }
    if (state.src === "" && this.hasAttribute("src")) {
      this.src = this.getAttribute("src") ?? "";
    }
    state.paused = false;
    state.ended = false;
    handle.host.videoPlay(handle.id);
    return Promise.resolve();
  }

  pause(): void {
    const state = mediaState(this, this instanceof HTMLAudioElement);
    state.paused = true;
    if (state.created) {
      ensurePlayer(this)?.host.videoPause(nodeId(this));
    }
  }

  load(): void {
    const attr = this.getAttribute("src");
    if (attr) this.src = attr;
  }

  canPlayType(mime: string): string {
    const m = String(mime ?? "").toLowerCase();
    if (!m) return "";
    if (
      m.includes("mp4") ||
      m.includes("webm") ||
      m.includes("mkv") ||
      m.includes("matroska") ||
      m.includes("mpegurl") ||
      m.includes("ogg") ||
      m.includes("flac") ||
      m.includes("mpeg") ||
      m.includes("wav") ||
      m.includes("aac") ||
      m.includes("opus")
    ) {
      return "probably";
    }
    return "maybe";
  }
}

export class HTMLVideoElement extends HTMLMediaElement {
  get videoWidth(): number { return mediaState(this, false).videoWidth; }
  get videoHeight(): number { return mediaState(this, false).videoHeight; }

  oxreactAddExternalSubtitle(url: string, title = "Subtitle"): void {
    const handle = ensurePlayer(this);
    if (!handle) return;
    handle.host.videoAddExternalSubtitle(handle.id, resolveMediaUrl(this, url), title);
  }

  oxreactSetSubtitleStyle(style: { fontSizePx: number; bgOpacity: number }): void {
    const handle = ensurePlayer(this);
    if (!handle) return;
    handle.host.videoSetSubtitleStyle(handle.id, style.fontSizePx, style.bgOpacity);
  }

  oxreactSetTargetSize(width: number, height: number): void {
    const handle = ensurePlayer(this);
    if (!handle) return;
    handle.host.videoSetTargetSize(handle.id, width | 0, height | 0);
  }

  oxreactGetStats(): NativeVideoStats | null {
    const state = mediaState(this, false);
    if (!state.created) return null;
    const handle = ensurePlayer(this);
    return handle ? handle.host.videoGetStats(handle.id) : null;
  }

  override remove(): void {
    destroyMediaPlayer(this);
    super.remove();
  }
}

reflect(HTMLVideoElement.prototype, { poster: "poster" });
defineElementInterface(HTMLVideoElement, "video");

export class HTMLAudioElement extends HTMLMediaElement {}
defineElementInterface(HTMLAudioElement, "audio");

registerMediaDisconnectHook((node) => {
  if (node instanceof HTMLMediaElement) destroyMediaPlayer(node);
});

export function installVideo(global: Record<PropertyKey, unknown>, document: Document, host: VideoHost): () => void {
  const byId = new Map<number, HTMLMediaElement>();
  installs.set(document, { host, byId });
  Object.assign(global, {
    MediaError,
    TimeRanges,
    AudioTrack,
    AudioTrackList,
    TextTrack,
    TextTrackList,
    HTMLMediaElement,
    HTMLVideoElement,
    HTMLAudioElement,
  });

  // Honest feature detection: only expose oxreactNativeVideo when libmpv is available.
  if (host.videoAvailable()) {
    Object.defineProperty(HTMLVideoElement.prototype, "oxreactNativeVideo", {
      configurable: true,
      enumerable: true,
      value: true,
    });
  }

  return function dispatchVideoEvents(): void {
    const events = host.videoDrainEvents();
    for (const [id, ev] of events) {
      const el = byId.get(id);
      if (!el) continue;
      const state = mediaState(el, el instanceof HTMLAudioElement);
      switch (ev.type) {
        case "loadedMetadata":
          state.duration = ev.duration > 0 ? ev.duration : NaN;
          state.videoWidth = ev.width;
          state.videoHeight = ev.height;
          state.readyState = 1;
          state.networkState = 1;
          if (ev.width > 0 && ev.height > 0) {
            journalFor(el)?.record(Opcode.VideoSize, nodeId(el), ev.width, ev.height);
          }
          syncTracks(el, state, ev.audioTracks, ev.textTracks);
          emit(el, "durationchange");
          emit(el, "loadedmetadata");
          break;
        case "tracksChanged":
          syncTracks(el, state, ev.audioTracks, ev.textTracks);
          break;
        case "canPlay":
          state.readyState = 4;
          emit(el, "canplay");
          break;
        case "playing":
          state.paused = false;
          state.ended = false;
          state.readyState = 4;
          emit(el, "play");
          emit(el, "playing");
          break;
        case "paused":
          state.paused = true;
          emit(el, "pause");
          break;
        case "waiting":
          emit(el, "waiting");
          break;
        case "seeked":
          state.currentTime = ev.currentTime;
          state.seeking = false;
          emit(el, "seeked");
          emit(el, "timeupdate");
          break;
        case "timeUpdate":
          state.currentTime = ev.currentTime;
          if (ev.duration > 0) state.duration = ev.duration;
          state.bufferedEnd = ev.bufferedEnd;
          emit(el, "timeupdate");
          break;
        case "volumeChanged":
          state.volume = ev.volume;
          state.muted = ev.muted;
          emit(el, "volumechange");
          break;
        case "ended":
          state.currentTime = ev.currentTime;
          if (ev.duration > 0) state.duration = ev.duration;
          state.paused = true;
          state.ended = true;
          emit(el, "ended");
          break;
        case "error":
          state.error = new MediaError(ev.code, ev.message);
          emit(el, "error");
          break;
      }
    }
  };
}
