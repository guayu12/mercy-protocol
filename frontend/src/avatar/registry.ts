import { bundledPilot } from "./xiaoxun/useLayerPack";
import xiaoxunActivityUrl from "../../../assets/xiaoxun-workshop/3d/vrm-knee-v1/xiaoxun-knee.vrm?url";
import { VISEMES } from "./lipsync";
import type { PublicAction } from "./publicMotionCatalog";
import { companionActions } from "./humanoidActions";
import { VRMAvatar } from "../VRMAvatar";
import {
  XIAOXUN_M1_CAPABILITIES,
  XiaoxunLayered2DAdapter,
} from "./xiaoxun";
import type {
  AvatarProfile,
  AvatarRendererComponent,
  AvatarRendererKind,
} from "./types";

const rendererRegistry = new Map<AvatarRendererKind, AvatarRendererComponent>([
  ["vrm", VRMAvatar as AvatarRendererComponent],
  ["layered2d", XiaoxunLayered2DAdapter],
]);

/**
 * Register or override a renderer adapter (e.g. "live2d", "spine2d", custom "vrm").
 * Allows multiple rendering routes to coexist behind the same AvatarHost & AvatarSwitcher UI.
 */
export function registerAvatarRenderer(
  kind: AvatarRendererKind,
  component: AvatarRendererComponent,
) {
  rendererRegistry.set(kind, component);
}

export function getAvatarRenderer(
  kind: AvatarRendererKind,
): AvatarRendererComponent | undefined {
  return rendererRegistry.get(kind);
}

export const DEFAULT_AVATAR_ID = "aura";

// The released c4 rig is optional in checkouts without workshop assets.
const route1Models = import.meta.glob<string>(
  "../../../assets/xiaoxun-workshop/3d/route1-c4/r2/performance/xiaoxun-route1-r2.vrm",
  { eager: true, query: "?url", import: "default" },
);
const route1Url = Object.values(route1Models)[0];
// 02C reviewed these clips on the frozen R2 model. The shared catalog limits dance to chat.
const route1Actions: PublicAction[] = ["quietIdle", "talkGesture", "dance"];
const route1Study = ["takeNotes", "checkSources"] as const;

export const BUILTIN_AVATARS: AvatarProfile[] = [
  {
    id: "aura",
    name: "3D Aura",
    nickname: "Aura",
    tagline: "默认 VRM 1.0 3D 虚拟助理",
    renderer: "vrm",
    rendererLabel: "VRM 3D",
    source: "builtin",
    modelUrl: "/vrm/avatar.vrm",
    vrmPresentation: { fullBodyWidthRatio: 0.48, publicMotions: true },
    defaultLighting: "studio",
    accentColor: "#e5a96d",
    personaId: "aura",
    voiceId: "aura",
    capabilities: {
      fullBody: true,
      lipSync: true,
      expressions: true,
      props: false,
      danceReady: false,
    },
  },
  {
    id: "xiaoxun",
    name: "2.5D 小寻",
    nickname: "小寻",
    tagline: "温和有主见的研究搭档（分层动态立绘）",
    renderer: "layered2d",
    rendererLabel: "分层立绘",
    source: "builtin",
    availability: "ready",
    thumbnailUrl: "/avatars/xiaoxun/thumb.png",
    layered2d: {
      manifestV2Url: bundledPilot,
      fullBodyUrl: "/avatars/xiaoxun/full-body.png",
      bustDefaultUrl: "/avatars/xiaoxun/expr-idle.png",
      bustByState: {
        idle: "/avatars/xiaoxun/expr-idle.png",
        thinking: "/avatars/xiaoxun/expr-thinking.png",
        listening: "/avatars/xiaoxun/expr-listening.png",
        speaking: "/avatars/xiaoxun/expr-speaking.png",
      },
    },
    defaultLighting: "cool",
    accentColor: "#4d6bfe",
    voiceHint: "清晰自然青年女声",
    personaId: "xiaoxun",
    voiceId: "xiaoxun",
    capabilities: XIAOXUN_M1_CAPABILITIES,
  },
  {
    id: "xiaoxun-3d",
    name: "3D 小寻",
    nickname: "小寻",
    tagline: "温和有主见的研究搭档，全身立体形象",
    renderer: "vrm",
    rendererLabel: "VRM 3D",
    source: "builtin",
    availability: "ready",
    modelUrl: xiaoxunActivityUrl,
    vrmPresentation: { preserveRestArms: true, humanoidActions: true, fullBodyWidthRatio: 0.42 },
    defaultLighting: "basic",
    accentColor: "#4d6bfe",
    personaId: "xiaoxun",
    voiceId: "xiaoxun",
    capabilities: { fullBody: true, lipSync: true, expressions: true, props: true, danceReady: true,
      supportedProps: ["book","pen"], supportedActions: companionActions },
  },
  {
    id: "xiaoxun-3d-v2",
    name: "3D 小寻（新版）",
    nickname: "小寻",
    tagline: "小寻语音 · 记笔记与翻页",
    renderer: "vrm",
    rendererLabel: "VRM 3D",
    source: "builtin",
    availability: route1Url ? "ready" : "coming-soon",
    modelUrl: route1Url,
    vrmPresentation: { preserveRestArms: true, fullBodyWidthRatio: 0.48,
      publicMotions: route1Actions, route1StudyActions: route1Study,
      allowedExpressions: ["blink", ...VISEMES] },
    defaultLighting: "basic",
    accentColor: "#4d6bfe",
    personaId: "xiaoxun",
    voiceId: "xiaoxun",
    capabilities: { fullBody: true, lipSync: true, expressions: true, props: true,
      danceReady: true, supportedActions: [...route1Actions, ...route1Study], supportedProps: ["book", "pen"] },
  },
];

export function createLocalVrmAvatar(file: File): AvatarProfile {
  const baseName = file.name.replace(/\.vrm$/i, "").trim() || "本地模型";
  const blobUrl = URL.createObjectURL(file);
  return {
    id: `local_vrm_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
    name: baseName,
    nickname: baseName,
    tagline: `本地导入 · ${(file.size / (1024 * 1024)).toFixed(1)} MB`,
    renderer: "vrm",
    rendererLabel: "本地 VRM",
    source: "local",
    modelUrl: blobUrl,
    vrmPresentation: { publicMotions: true },
    defaultLighting: "studio",
    accentColor: "#8b9cf4",
    capabilities: {
      fullBody: true,
      lipSync: false,
      expressions: false,
      props: false,
      danceReady: false,
    },
  };
}
