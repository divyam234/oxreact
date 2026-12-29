// The Fullscreen API. The host window goes fullscreen while the requested
// element is tracked as `document.fullscreenElement`. Event order and
// rejection types follow the pinned Chromium: a request's promise settles
// first, then `fullscreenchange` (or `fullscreenerror`) fires at the element
// in a later task, bubbling to the document and the window.

import { consumeUserActivation } from "./activation.js";
import { Document, Element, reflectedEvent, ShadowRoot } from "./document.js";
import { dispatchTrustedEvent, Event } from "./events.js";

type FullscreenHost = {
  /** Sends `HostRequest::Fullscreen`; settles with the host's reply. */
  send(enter: boolean): Promise<unknown>;
  postTask(callback: () => void): void;
};

type FullscreenState = {
  host: FullscreenHost;
  /** The element currently fullscreen, or null when windowed. */
  element: Element | null;
  /** Requests sent to the host and not yet answered. */
  pending: number;
};

const states = new WeakMap<Document, FullscreenState>();

function fire(document: Document, type: "fullscreenchange" | "fullscreenerror", target: Element | null): void {
  dispatchTrustedEvent(target?.isConnected ? target : document,
    new Event(type, { bubbles: true, composed: true, cancelable: false }));
}

/** Records a confirmed state; fires `fullscreenchange` in a later task when it changed. */
function settle(document: Document, state: FullscreenState, fullscreen: boolean, element: Element | null): void {
  if (fullscreen) {
    const next = element?.isConnected ? element : document.documentElement;
    if (state.element === next) return;
    state.element = next;
    state.host.postTask(() => fire(document, "fullscreenchange", next));
  } else {
    if (state.element === null) return;
    const previous = state.element;
    state.element = null;
    state.host.postTask(() => fire(document, "fullscreenchange", previous));
  }
}

function send(document: Document, state: FullscreenState, enter: boolean, target: Element | null): Promise<void> {
  state.pending++;
  return state.host.send(enter).then(() => {
    state.pending--;
    settle(document, state, enter, target);
  }, (error: unknown) => {
    state.pending--;
    if (enter) state.host.postTask(() => fire(document, "fullscreenerror", target));
    throw new TypeError(error instanceof Error ? error.message : String(error));
  });
}

function requestFullscreen(this: Element, _options?: unknown): Promise<void> {
  const document = this.ownerDocument as Document | null;
  const state = document === null ? undefined : states.get(document);
  if (document === null || state === undefined) {
    return Promise.reject(new TypeError("Failed to execute 'requestFullscreen' on 'Element': Document not active"));
  }
  const reject = (message: string): Promise<void> => {
    state.host.postTask(() => fire(document, "fullscreenerror", this));
    return Promise.reject(new TypeError(message));
  };
  if (!this.isConnected) {
    return reject("Element is not connected");
  }
  // Chromium requires transient user activation, and consumes it.
  if (!consumeUserActivation(document)) return reject("Permissions check failed");
  if (state.element === this && state.pending === 0) return Promise.resolve();
  return send(document, state, true, this);
}

function exitFullscreen(this: Document): Promise<void> {
  const state = states.get(this);
  if (state === undefined || (state.element === null && state.pending === 0)) {
    return Promise.reject(new TypeError("Failed to execute 'exitFullscreen' on 'Document': Document not active"));
  }
  return send(this, state, false, state.element ?? this.documentElement);
}

/** Installs the Fullscreen API when the host can change the window's fullscreen state. */
export function installFullscreen(document: Document, host: FullscreenHost): void {
  states.set(document, { host, element: null, pending: 0 });
  const define = (target: object, name: string, descriptor: PropertyDescriptor) =>
    Object.defineProperty(target, name, { configurable: true, ...descriptor });
  define(Element.prototype, "requestFullscreen", { writable: true, value: requestFullscreen });
  define(Document.prototype, "exitFullscreen", { writable: true, value: exitFullscreen });
  define(Document.prototype, "fullscreenEnabled", {
    enumerable: true,
    get(this: Document): boolean { return states.has(this); },
  });
  define(Document.prototype, "fullscreenElement", {
    enumerable: true,
    get(this: Document): Element | null {
      const element = states.get(this)?.element ?? null;
      return element?.isConnected ? element : null;
    },
  });
  define(ShadowRoot.prototype, "fullscreenElement", {
    enumerable: true,
    get(this: ShadowRoot): Element | null {
      const doc = this.ownerDocument as Document | null;
      const element = doc ? (states.get(doc)?.element ?? null) : null;
      return element?.isConnected && element.getRootNode() === this ? element : null;
    },
  });
  define(Document.prototype, "fullscreen", {
    enumerable: true,
    get(this: Document): boolean {
      const element = states.get(this)?.element ?? null;
      return Boolean(element?.isConnected);
    },
  });
  for (const type of ["fullscreenchange", "fullscreenerror"]) {
    reflectedEvent(Document.prototype, type);
    reflectedEvent(Element.prototype, type);
  }
}

/** Applies a host task: the window changed fullscreen state without a document request. */
export function dispatchFullscreenChange(document: Document, fullscreen: boolean): void {
  const state = states.get(document);
  if (state !== undefined) {
    settle(document, state, Boolean(fullscreen), fullscreen ? document.documentElement : state.element);
  }
}
