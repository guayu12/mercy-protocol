import type { AvatarEmotion, AvatarPropState } from "../types";
import { VISEMES, visemeTargets, type Viseme, type VisemeCue } from "../lipsync.ts";
import type { Point } from "./manifestV2.ts";

export function orderedCues(cues: VisemeCue[]) {
  return cues.filter(c => c && VISEMES.includes(c.v) && Number.isFinite(c.start) && Number.isFinite(c.end)
    && c.start >= 0 && c.end > c.start).sort((a,b) => a.start - b.start);
}

export function mouthWeights(cues: VisemeCue[], time: number | null, enabled: boolean) {
  const weights: Record<Viseme | "closed", number> = { closed: 1, aa: 0, ih: 0, ou: 0, ee: 0, oh: 0 };
  if (!enabled || time === null || !Number.isFinite(time) || time < 0) return weights;
  const values = visemeTargets(cues, time);
  const [a,b] = [...VISEMES].sort((x,y) => values[y] - values[x]);
  const sum = values[a] + values[b];
  weights[a] = values[a] / Math.max(1, sum);
  weights[b] = values[b] / Math.max(1, sum);
  weights.closed = Math.max(0, 1 - weights[a] - weights[b]);
  return weights;
}

function random01(index: number, seed: number) {
  let n = Math.imul((index + 1) ^ seed, 0x45d9f3b);
  n = Math.imul(n ^ (n >>> 16), 0x45d9f3b);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

export function blinkPhase(ms: number, seed: number, side: "l" | "r") {
  const index = Math.floor(ms / 4000);
  const start = index * 4000 + 2950 + (random01(index, seed) - 0.5) * 1300;
  const elapsed = ms - start - (side === "l" ? random01(index, seed + 7) * 20 : 0);
  if (elapsed < 0 || elapsed >= 180) return { phase: "open", closure: 0 };
  if (elapsed < 55) return { phase: "closing", closure: elapsed / 55 };
  if (elapsed < 90) return { phase: "shut", closure: 1 };
  return { phase: "opening", closure: 1 - (elapsed - 90) / 90 };
}

function clamp(v: number, min: number, max: number) { return Math.min(max, Math.max(min, v)); }

export interface MotionState { gaze: Point; blush: number }
export const REST: MotionState = { gaze: [0,0], blush: 0 };
export interface SampleInput {
  ms: number; dtMs: number; seed: number; pointer: Point; reducedMotion: boolean;
  speechTime: number | null; cues: VisemeCue[]; lipSync: boolean;
  emotion?: AvatarEmotion; intensity?: number;
}
export function sampleLayers(input: SampleInput, previous: MotionState = REST) {
  const { ms, seed, reducedMotion, emotion, speechTime } = input;
  const dt = clamp(input.dtMs, 0, 1000);
  const strength = clamp(input.intensity ?? 1, 0, 1);
  const talk = speechTime !== null ? 0.45 : 1;
  const blend = 1 - Math.exp(-dt / 100);
  const gaze = input.pointer.map((p,i) => reducedMotion ? 0 : previous.gaze[i] +
    (clamp(p,-1,1) * talk - previous.gaze[i]) * blend) as Point;
  const target = emotion === "flustered" ? 0.45 * strength : 0;
  const blush = previous.blush + clamp(target - previous.blush, -0.45 * dt / 380, 0.45 * dt / 220);
  const brow = (side: "l" | "r"): Point => {
    if (emotion === "strict" && side === "r") return [0, -7 * strength];
    if (emotion === "thinking" || emotion === "strict") return [(side === "l" ? -2 : 2) * strength, strength];
    return [0, emotion === "flustered" || emotion === "eureka" ? -4 * strength : 0];
  };
  return {
    gaze, blush, breath: reducedMotion ? 0 : Math.sin(ms * Math.PI * 2 / 3800) * 3,
    brow_l: brow("l"), brow_r: brow("r"), eye_l: blinkPhase(ms, seed, "l"), eye_r: blinkPhase(ms, seed, "r"),
    mouth: mouthWeights(input.cues, speechTime, input.lipSync),
  };
}
export type Sample = ReturnType<typeof sampleLayers>;

export function sceneForFrame(frame: string | null, stable?: AvatarPropState): {
  props: AvatarPropState; emotion?: AvatarEmotion;
} {
  const props: AvatarPropState = { book: { pose: "open" }, pen: { pose: "held" }, ...stable };
  switch (frame) {
    case "note-pause":
    case "note-missing-condition":
    case "note-retain-annotation": {
      const first = frame === "note-pause", last = frame === "note-retain-annotation";
      return { emotion: first ? "thinking" : last ? "grateful" : "flustered", props: {
        ...props, pen: { pose: first ? "hovering" : "held" }, cup: { pose: "onTable" },
        book: { pose: last ? "offered" : "open", tab: first ? "conclusion" : last ? "verify" : "condition",
          pageId: "your-annotation", blueNoteRef: last ? "crossed-out-conclusion" : "original-derivation",
          amberNoteRef: first ? undefined : "boundary-condition" },
      } };
    }
    case "offer-pen": return { props: { ...props, pen: { pose: "offered" } } };
    case "close-book": return { props: { ...props, book: { pose: "closed" } } };
    case "open-slot": return { props: { ...props, pouch: { openSlots: props.pouch?.openSlots.length ? props.pouch.openSlots : [1] } } };
    case "busy": return { emotion: "busy", props: { ...props, waitSign: true } };
    default: return { props };
  }
}

export function propVisible(id: string, props: AvatarPropState, frame: string | null) {
  const sign = Boolean(props.waitSign);
  const holdingCup = props.cup?.pose === "sipping" || props.cup?.pose === "held";
  if (id === "papers_busy" || id === "sign_wait" || id === "fingers_sign_l") return sign;
  if (id === "fingers_l") return !sign;
  if (id === "fingers_r") return !holdingCup && frame !== "strict";
  if (id === "fingers_point_r") return frame === "strict";
  if (id === "fingers_cup_r") return holdingCup;
  if (id === "pen_blue") return !holdingCup && !sign;
  if (id === "cup") return !!props.cup;
  if (id === "guest_hand_amber") return frame === "note-missing-condition";
  if (id === "book_closed") return !sign && props.book?.pose === "closed";
  if (id.startsWith("book_") || id.startsWith("ink_")) {
    if (sign || props.book?.pose === "closed") return false;
    if (id === "ink_amber") return !!props.book?.amberNoteRef;
    if (id === "ink_blue_strike") return props.book?.blueNoteRef === "crossed-out-conclusion";
  }
  if (id.startsWith("pouch_inner_")) return props.pouch?.openSlots.some(n => String(n) === id.slice(-1)) ?? false;
  return true;
}
