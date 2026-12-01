export const BODY_ACTIONS = ["listenNod", "offerPen", "showNotes"] as const;
export type BodyAction = typeof BODY_ACTIONS[number];
export type MotionId = "idle" | BodyAction;
export const BODY_LABELS: Record<BodyAction, string> = {
  listenNod: "点头倾听", offerPen: "递笔", showNotes: "展示笔记",
};

export interface Transform { rotation: number; x: number; y: number; scaleY: number }
export interface Key extends Transform { t: number }
export interface Clip { durationMs: number; loop: boolean; tracks: Record<string, Key[]> }
export type Motions = Partial<Record<MotionId, Clip>>;
const rest: Transform = { rotation: 0, x: 0, y: 0, scaleY: 1 };

export function isBodyAction(id?: string): id is BodyAction {
  return BODY_ACTIONS.some(action => action === id);
}

export function parseMotions(raw: unknown): Motions {
  const data = raw as { version?: number; motions?: Record<string, Clip> } | null;
  if (data?.version !== 1 || !data.motions) throw new Error("无法读取身体动作清单");
  const result: Motions = {};
  for (const id of ["idle", ...BODY_ACTIONS] as const) {
    const clip = data.motions[id];
    if (!clip) continue;
    if (!Number.isFinite(clip.durationMs) || clip.durationMs <= 0 || typeof clip.loop !== "boolean" || !clip.tracks) {
      throw new Error("无效的身体动作：" + id);
    }
    const tracks: Clip["tracks"] = {};
    for (const [joint, keys] of Object.entries(clip.tracks)) {
      if (!Array.isArray(keys) || !keys.length) throw new Error("缺少动作关键帧：" + joint);
      let last: Key = { ...rest, t: -1 };
      tracks[joint] = keys.map(key => {
        if (!key || !Number.isFinite(key.t) || key.t <= last.t || key.t > clip.durationMs || key.t < 0) {
          throw new Error("无效的动作时间：" + joint);
        }
        const next = { ...last, ...key, scaleY: key.scaleY === undefined ? 1 : key.scaleY };
        if (![next.rotation, next.x, next.y].every(Number.isFinite)) throw new Error("无效的关节姿态：" + joint);
        if (!Number.isFinite(next.scaleY) || next.scaleY <= 0) throw new Error("无效的关节纵向缩放：" + joint);
        last = next;
        return next;
      });
    }
    result[id] = { durationMs: clip.durationMs, loop: clip.loop, tracks };
  }
  return result;
}

export function sampleJoint(clip: Clip | undefined, joint: string, ms: number): Transform {
  const keys = clip?.tracks[joint];
  if (!clip || !keys?.length) return rest;
  const t = clip.loop ? ms % clip.durationMs : Math.min(ms, clip.durationMs);
  const i = keys.findIndex(key => key.t > t);
  if (i < 0) return keys[keys.length - 1];
  const from = i ? keys[i - 1] : { ...rest, t: 0 };
  const to = keys[i];
  const u = (t - from.t) / (to.t - from.t);
  const k = u * u * (3 - 2 * u);
  return {
    rotation: from.rotation + k * (to.rotation - from.rotation),
    x: from.x + k * (to.x - from.x),
    y: from.y + k * (to.y - from.y),
    scaleY: from.scaleY + k * (to.scaleY - from.scaleY),
  };
}
