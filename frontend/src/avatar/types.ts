import type { ComponentType } from "react";
import type { AppMode, AudioDelivery } from "../chat/types";
import type { AvatarState, Framing, LightingPreset, Quality, VrmPresentation } from "./AvatarEngine";
import type { VisemeCue } from "./lipsync";

export interface Speech {
  audioUrl: string;
  delivery?: AudioDelivery;
  visemes: VisemeCue[];
}

/**
 * Renderer backend identifier.
 * Built-in adapters: "vrm" (Three.js + @pixiv/three-vrm) and "layered2d" (2D illustration stage).
 * Reserved for future extensions: "live2d" (Cubism), "custom" (e.g. Spine 2D / hybrid).
 */
export type AvatarRendererKind = "vrm" | "live2d" | "layered2d" | "custom";

/** Semantic emotion channel shared across VRM, Live2D, and 2D stage renderers (includes all 6+1 Xiaoxun states). */
export type AvatarEmotion =
  | "neutral"
  | "happy"
  | "thinking"
  | "strict"
  | "flustered"
  | "eureka"
  | "busy"
  | "grateful"
  | "relaxed"
  | "sad"
  | "angry"
  | "surprised";

/** Canonical action dictionary keys aligned with AVT-DESIGN-01. */
export type AvatarActionId =
  | "pausePen"
  | "pointCondition"
  | "correctLine"
  | "offerPen"
  | "openSlot"
  | "sipTea"
  | "raiseWaitSign"
  | "closeBook"
  | (string & {});

/** Optional choreographed action / prop cue forwarded to the active renderer. */
export interface AvatarActionCue {
  id: AvatarActionId;
  eventId?: string;
  turnId?: string;
  sentenceId?: string;
  timing?: "now" | "sentenceStart" | "sentenceEnd";
  priority?: "low" | "normal" | "high";
  prop?: "book" | "pen" | "pouch" | "cup" | "sign" | (string & {});
  durationMs?: number;
  loop?: boolean;
}

/** Replayable stable prop snapshot for stateful prop storytelling (e.g. Xiaoxun's notebook, pen, pouch, cup). */
export interface AvatarPropState {
  book?: {
    pose: "closed" | "open" | "offered";
    tab?: "condition" | "verify" | "conclusion";
    pageId?: string;
    blueNoteRef?: string;
    amberNoteRef?: string;
  };
  pen?: {
    pose: "held" | "spinning" | "hovering" | "offered" | "resting";
  };
  pouch?: {
    openSlots: Array<1 | 2 | 3 | 4>;
  };
  cup?: {
    pose: "onTable" | "held" | "sipping";
  };
  waitSign?: boolean;
}

export interface AvatarCapabilities {
  fullBody: boolean;
  lipSync: boolean;
  expressions: boolean;
  props: boolean;
  danceReady: boolean;
  supportedActions?: string[];
  supportedProps?: string[];
  missingFrames?: string[];
}

export interface Layered2DAssets {
  manifestV2Url?: string;
  fullBodyUrl: string;
  bustByState: Partial<Record<AvatarState, string>>;
  bustDefaultUrl: string;
}

export interface AvatarModeVariant {
  renderer: AvatarRendererKind;
  modelUrl?: string;
  layered2d?: Layered2DAssets;
}

export interface AvatarProfile {
  id: string;
  name: string;
  nickname: string;
  tagline: string;
  renderer: AvatarRendererKind;
  rendererLabel: string;
  source: "builtin" | "local";
  availability?: "ready" | "coming-soon";
  /** Primary 3D/Live2D model URL (e.g. /vrm/avatar.vrm or blob:...). */
  modelUrl?: string;
  /** Preview thumbnail shown in the avatar switcher. */
  thumbnailUrl?: string;
  /** Optional 2D layered sprite assets for renderer === "layered2d". */
  layered2d?: Layered2DAssets;
  /** Optional per-mode renderer/asset override (enables Hybrid 2D close-up + VRM full-body under one identity). */
  variants?: Partial<Record<AppMode, AvatarModeVariant>>;
  vrmPresentation?: VrmPresentation;
  defaultLighting?: LightingPreset;
  accentColor: string;
  voiceId?: string;
  voiceHint?: string;
  personaId?: string;
  capabilities: AvatarCapabilities;
}

export interface AvatarRendererProps {
  profile: AvatarProfile;
  mode?: AppMode;
  loadGeneration?: number;
  previewControls?: {
    dock: HTMLElement | null;
    available: boolean;
    playing: boolean;
    importedFolder?: File[];
    onFolderLoaded?: (folder: File[]) => void;
  };
  bodyPerformance?: { reset: number; line: string };
  onPreviewSpeech?: (text: string) => Promise<void>;
  onStopPreview?: () => void;
  onLoaded?: () => void;
  onReady?: (capabilities: AvatarCapabilities) => void;
  onError?: (reason: string) => void;
  speech?: Speech | null;
  getSpeechTime?: () => number | null;
  onAudioEnd?: () => void;
  state?: AvatarState;
  quality?: Quality;
  framing?: Framing;
  emotion?: AvatarEmotion;
  emotionIntensity?: number;
  emotionDurationMs?: number;
  propState?: AvatarPropState;
  actionCue?: AvatarActionCue | null;
  onActionEnd?: (eventId?: string) => void;
}

export type AvatarRendererComponent = ComponentType<AvatarRendererProps>;
