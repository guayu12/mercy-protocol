import type { AvatarCapabilities } from "../types";
import { VISEMES } from "../lipsync.ts";
import { XIAOXUN_REPLAY_ACTION, XIAOXUN_REPLAY_BEATS } from "./performance.ts";

export const ANCHORS = "root chest head eye_l eye_r shoulder_l shoulder_r elbow_l elbow_r hand_l hand_r mouth hip_l desk".split(" ");
export const LEAVES = `
hair_back thigh_l thigh_r shin_l shin_r shoe_l shoe_r skirt torso coat_back coat_front hem_l hem_r neck
face ear_l ear_r ear_blush_l ear_blush_r hair_side_l hair_side_r hair_front clip_whale_r
eye_white_l eye_white_r iris_l iris_r lash_l lash_r lid_half_l lid_half_r lid_closed_l lid_closed_r brow_l brow_r
mouth_closed mouth_aa mouth_ih mouth_ou mouth_ee mouth_oh lip_upper lip_lower oral_cavity teeth_upper tongue
upper_arm_l upper_arm_r forearm_l forearm_r palm_l palm_r fingers_l fingers_r fingers_point_r fingers_cup_r fingers_sign_l
book_closed book_cover book_paper book_rings book_tab_condition book_tab_verify book_tab_conclusion ink_blue ink_blue_strike ink_amber pen_blue guest_hand_amber
pouch_base pouch_flap_1 pouch_flap_2 pouch_flap_3 pouch_flap_4 pouch_inner_1 pouch_inner_2 pouch_inner_3 pouch_inner_4 cup sign_wait papers_busy
`.trim().split(/\s+/);
export const CORE = ["torso", "face", "mouth_closed"];
export type Point = [number, number];
export type Rect = [number, number, number, number];
export interface LayerSpec { rect: Rect; anchor: string; z: number }
export interface ManifestV2 {
  characterId: "xiaoxun"; version: 2; tier: "pilot" | "full"; revision: string;
  canvas: [2048, 3072]; anchors: Record<string, Point>; layers: Record<string, LayerSpec>;
}

function object(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === "object" && !Array.isArray(value);
}
function keys(value: Record<string, unknown>, allowed: string[]) {
  return Object.keys(value).every(key => allowed.includes(key));
}
function integers(value: unknown, n: number): value is number[] {
  return Array.isArray(value) && value.length === n && value.every(Number.isInteger);
}
function invalid(field: string): never { throw new Error("manifest.v2 无效：" + field); }

export function parseManifestV2(raw: unknown, workshop = false): ManifestV2 {
  if (!object(raw) || !keys(raw, ["version","characterId","tier","revision","canvas","anchors","layers"]) ||
      raw.version !== 2 || raw.characterId !== "xiaoxun" || (raw.tier !== "full" && raw.tier !== "pilot") ||
      typeof raw.revision !== "string" || !/^[a-z0-9][a-z0-9._-]{0,47}$/.test(raw.revision)) invalid("角色、版本或修订号");
  if (!integers(raw.canvas, 2) || raw.canvas[0] !== 2048 || raw.canvas[1] !== 3072) invalid("画布");
  if (!object(raw.anchors) || !keys(raw.anchors, ANCHORS)) invalid("锚点");
  for (const key of ANCHORS) {
    const p = raw.anchors[key];
    if (!integers(p, 2) || p[0] < 0 || p[0] >= 2048 || p[1] < 0 || p[1] >= 3072) invalid(key);
  }
  if (!object(raw.layers) || !keys(raw.layers, LEAVES)) invalid("图层名称");
  for (const id of raw.tier === "full" ? LEAVES : CORE) {
    if (!Object.prototype.hasOwnProperty.call(raw.layers, id)) invalid("缺少 " + id);
  }
  const z = new Set<number>();
  for (const [id, spec] of Object.entries(raw.layers)) {
    if (!object(spec) || !keys(spec, ["anchor","rect","z"]) || typeof spec.anchor !== "string" ||
        !ANCHORS.includes(spec.anchor) || !integers(spec.rect, 4) || typeof spec.z !== "number" ||
        !Number.isInteger(spec.z) || spec.z < 0 || spec.z > 1023 || z.has(spec.z)) invalid(id);
    const [x,y,w,h] = spec.rect;
    if (x < 0 || x >= 2048 || y < 0 || y >= 3072 || w < 1 || w > 2048 || h < 1 || h > 3072) invalid(id + ".rect");
    // Pilot exports can retain transparent bleed at the right/bottom trim line.
    // The renderer clips to the master. Production packs require fully contained crops.
    if (!(workshop && raw.tier === "pilot") && (x+w > 2048 || y+h > 3072)) invalid(id + ".rect");
    z.add(spec.z);
  }
  return raw as unknown as ManifestV2;
}

export function layeredCapabilities(has: (id: string) => boolean): AvatarCapabilities {
  const all = (ids: string) => ids.split(" ").every(has);
  const supportedProps = [];
  if (all("book_cover book_paper book_rings ink_blue")) supportedProps.push("book");
  if (has("pen_blue")) supportedProps.push("pen");
  if (all("pouch_base pouch_flap_1 pouch_flap_2 pouch_flap_3 pouch_flap_4 pouch_inner_1 pouch_inner_2 pouch_inner_3 pouch_inner_4")) supportedProps.push("pouch");
  if (has("cup")) supportedProps.push("cup");
  if (has("sign_wait")) supportedProps.push("sign");
  const supportedActions: string[] = [];
  if (all("sign_wait papers_busy palm_l fingers_sign_l")) supportedActions.push("raiseWaitSign");
  if (all("pen_blue palm_r fingers_r upper_arm_r forearm_r")) supportedActions.push("offerPen");
  if (has("book_closed") && supportedProps.includes("book")) supportedActions.push("closeBook");
  if (supportedProps.includes("pouch")) supportedActions.push("openSlot");
  // Reserve the comic as a unit. A missing annotation must never split its three beats.
  if (supportedProps.includes("book") && all("pen_blue cup guest_hand_amber ink_amber ink_blue_strike palm_l palm_r fingers_l fingers_r book_tab_condition book_tab_verify book_tab_conclusion")) {
    supportedActions.push(XIAOXUN_REPLAY_ACTION, ...XIAOXUN_REPLAY_BEATS.map(b => b.action));
  }
  return {
    lipSync: VISEMES.every(v => has("mouth_" + v)) && has("mouth_closed"),
    fullBody: all("torso face skirt thigh_l thigh_r shin_l shin_r shoe_l shoe_r"),
    expressions: ["brow_l","brow_r","ear_blush_l","ear_blush_r","lid_closed_l","lid_closed_r"].some(has),
    props: supportedProps.length > 0, danceReady: false, supportedActions, supportedProps,
  };
}
