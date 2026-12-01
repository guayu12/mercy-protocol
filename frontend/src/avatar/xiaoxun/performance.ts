import type {
  AvatarActionCue,
  AvatarCapabilities,
  AvatarEmotion,
  AvatarPropState,
  AvatarRendererProps,
} from "../types";

export const XIAOXUN_REPLAY_ACTION = "replayYourAnnotation";

export const XIAOXUN_REPLAY_BEATS = [
  { action: "pausePen", frame: "note-pause", durationMs: 800, line: "这一步可以省掉。" },
  {
    action: "noticeMissingCondition",
    frame: "note-missing-condition",
    durationMs: 1000,
    line: "这个条件呢？",
  },
  {
    action: "correctLine",
    frame: "note-retain-annotation",
    durationMs: 1800,
    line: "对，是我漏了。你的这笔留着。",
  },
] as const;

const actions = {
  pausePen: XIAOXUN_REPLAY_BEATS[0],
  noticeMissingCondition: XIAOXUN_REPLAY_BEATS[1],
  correctLine: XIAOXUN_REPLAY_BEATS[2],
  pointCondition: { frame: "strict", durationMs: 1000 },
  raiseWaitSign: { frame: "busy", durationMs: 1600 },
} as const;

export const XIAOXUN_M1_CAPABILITIES: AvatarCapabilities = {
  fullBody: true, // Existing static full-body illustration.
  lipSync: false,
  expressions: true, // Discrete poses. Grateful uses the neutral portrait outside the comic.
  props: true, // Props painted into the poses, without independent transforms.
  danceReady: false,
  supportedActions: [XIAOXUN_REPLAY_ACTION, ...Object.keys(actions)],
  supportedProps: ["book", "pen", "sign", "cup"],
};

export function loadedXiaoxunCapabilities(
  fullBody: boolean,
  manifest: XiaoxunManifest | null,
  isFrameLoaded: (id: string) => boolean,
): AvatarCapabilities {
  const supportedActions = XIAOXUN_M1_CAPABILITIES.supportedActions?.filter((id) =>
    stepsFor({ id }).every((step) => isFrameLoaded(step.frame)),
  );
  const props = new Set<string>();
  for (const [id, frame] of Object.entries(manifest?.frames ?? {})) {
    if (!frame || !isFrameLoaded(id)) continue;
    for (const prop of Object.keys(frame.props)) props.add(prop === "waitSign" ? "sign" : prop);
  }
  return {
    ...XIAOXUN_M1_CAPABILITIES,
    fullBody,
    props: props.size > 0,
    supportedActions,
    supportedProps: [...props],
    missingFrames: [...XIAOXUN_REPLAY_BEATS.map(beat => beat.frame), "busy", "strict", "flustered"]
      .filter(id => !isFrameLoaded(id)),
  };
}

export const XIAOXUN_STABLE_PROPS: AvatarPropState = {
  book: { pose: "closed" },
  pen: { pose: "held" },
  pouch: { openSlots: [] },
  cup: { pose: "onTable" },
  waitSign: false,
};

type AvatarState = NonNullable<AvatarRendererProps["state"]>;

const portraits: Record<AvatarEmotion, string> = {
  neutral: "listening",
  thinking: "thinking",
  strict: "strict",
  flustered: "flustered",
  eureka: "speaking",
  busy: "busy",
  grateful: "listening",
  happy: "speaking",
  relaxed: "listening",
  sad: "listening",
  angry: "strict",
  surprised: "flustered",
};

export function xiaoxunPortrait(state: AvatarState, emotion?: AvatarEmotion): string {
  return emotion ? portraits[emotion] : state;
}

export interface XiaoxunFrame {
  path: string;
  emotion: AvatarEmotion;
  shot: "portrait" | "comic";
  alt: string;
  props: AvatarPropState;
}

export interface XiaoxunManifest {
  version: 1;
  frames: Record<string, XiaoxunFrame | undefined>;
}

export function pickXiaoxunImage({
  pose,
  fullBody,
  portrait,
  stablePortrait,
  defaultPortrait,
  thumbnail,
  preferFullBody,
}: {
  pose?: string;
  fullBody?: string;
  portrait?: string;
  stablePortrait?: string;
  defaultPortrait?: string;
  thumbnail?: string;
  preferFullBody: boolean;
}, isLoaded: (url: string) => boolean) {
  return [
    pose, preferFullBody ? fullBody : undefined, portrait, stablePortrait,
    defaultPortrait, fullBody, thumbnail,
  ].find((url) => url !== undefined && isLoaded(url));
}

export interface XiaoxunPlaybackState {
  frame: string | null;
  action: string | null;
  cancelled: boolean;
}

export const XIAOXUN_IDLE_PLAYBACK: XiaoxunPlaybackState = {
  frame: null,
  action: null,
  cancelled: false,
};

type Schedule = (ms: number, callback: () => void) => () => void;
const scheduleTimeout: Schedule = (ms, callback) => {
  const timer = setTimeout(callback, ms);
  return () => clearTimeout(timer);
};

const priorities = { low: 0, normal: 1, high: 2 };

export const layeredPropSteps = {
  offerPen: { frame: "offer-pen", durationMs: 1100 },
  closeBook: { frame: "close-book", durationMs: 900 },
  openSlot: { frame: "open-slot", durationMs: 1100 },
} as const;

function stepsFor(cue: AvatarActionCue) {
  if (Object.prototype.hasOwnProperty.call(layeredPropSteps, cue.id)) {
    return [layeredPropSteps[cue.id as keyof typeof layeredPropSteps]];
  }
  if (cue.id === XIAOXUN_REPLAY_ACTION) return XIAOXUN_REPLAY_BEATS;
  if (!Object.prototype.hasOwnProperty.call(actions, cue.id)) return [];
  return [actions[cue.id as keyof typeof actions]];
}

/**
 * Runs resolved cues. The host resolves sentence cues against actual playback boundaries.
 * Cancellation restores a listening view synchronously and does not emit completion.
 */
export function createXiaoxunPerformance({
  onChange,
  onEnd,
  schedule = scheduleTimeout,
}: {
  onChange: (state: XiaoxunPlaybackState) => void;
  onEnd?: (eventId?: string) => void;
  schedule?: Schedule;
}) {
  const seen = new Set<string>();
  const seenLocal = new WeakSet<AvatarActionCue>();
  let clearTimer: (() => void) | undefined;
  let active: AvatarActionCue | undefined;
  let cancelled = false;

  function stop() {
    clearTimer?.();
    clearTimer = undefined;
    active = undefined;
  }

  return {
    start(cue: AvatarActionCue) {
      if (cue.timing && cue.timing !== "now") return false;
      const steps = stepsFor(cue);
      if (!steps.length) return false;

      if (cue.eventId) {
        const key = JSON.stringify([cue.turnId, cue.eventId]);
        if (seen.has(key)) return false;
        seen.add(key);
        if (seen.size > 128) {
          const oldest = seen.values().next().value;
          if (oldest !== undefined) seen.delete(oldest);
        }
      } else {
        if (seenLocal.has(cue)) return false;
        seenLocal.add(cue);
      }

      if (active && priorities[cue.priority ?? "normal"] < priorities[active.priority ?? "normal"]) {
        return false;
      }
      stop();
      active = cue;
      cancelled = false;
      const totalMs = steps.reduce((sum, step) => sum + step.durationMs, 0);
      const durationMs = cue.durationMs;
      const scale = durationMs !== undefined && Number.isFinite(durationMs) && durationMs > 0
        ? Math.min(durationMs, 60_000) / totalMs
        : 1;

      function show(index: number) {
        if (active !== cue) return;
        const step = steps[index];
        onChange({ frame: step.frame, action: cue.id, cancelled: false });
        if (active !== cue) return;
        // A held single frame can be preempted by the next sentence or cancelled.
        if (cue.loop && steps.length === 1) return;
        clearTimer = schedule(Math.max(1, step.durationMs * scale), () => {
          if (active !== cue) return;
          if (index + 1 < steps.length) show(index + 1);
          else if (cue.loop) show(0);
          else {
            stop();
            onChange(XIAOXUN_IDLE_PLAYBACK);
            onEnd?.(cue.eventId);
          }
        });
      }

      show(0);
      return true;
    },
    isActive: () => active !== undefined,
    cancel() {
      stop();
      cancelled = true;
      onChange({ ...XIAOXUN_IDLE_PLAYBACK, cancelled: true });
    },
    resume() {
      if (!cancelled) return;
      cancelled = false;
      onChange(XIAOXUN_IDLE_PLAYBACK);
    },
    dispose: stop,
  };
}

export interface XiaoxunSentenceBoundary {
  turnId: string;
  sentenceId: string;
  timing: "sentenceStart" | "sentenceEnd";
}

export function resolveXiaoxunSentenceCue(cue: AvatarActionCue, boundary: XiaoxunSentenceBoundary) {
  if (
    cue.sentenceId !== boundary.sentenceId ||
    (cue.turnId !== undefined && cue.turnId !== boundary.turnId) ||
    cue.timing !== boundary.timing
  ) return undefined;
  return { ...cue, turnId: boundary.turnId, timing: "now" } satisfies AvatarActionCue;
}

/**
 * Emits one beat per matching playback boundary and holds the first two poses until the next.
 * Pass the returned cue to the renderer only when defined. On interruption apply cancel()'s null.
 */
export function createXiaoxunSentenceReplay(
  turnId: string,
  eventId: string,
  anchors: readonly [
    Omit<XiaoxunSentenceBoundary, "turnId">,
    Omit<XiaoxunSentenceBoundary, "turnId">,
    Omit<XiaoxunSentenceBoundary, "turnId">,
  ],
) {
  let next = 0;

  return {
    advance(boundary: XiaoxunSentenceBoundary): AvatarActionCue | undefined {
      const beat = XIAOXUN_REPLAY_BEATS[next];
      if (!beat) return;
      const cue = resolveXiaoxunSentenceCue({
        ...anchors[next],
        turnId,
        eventId: `${eventId}:${next + 1}`,
        id: beat.action,
        priority: "high",
        loop: next < XIAOXUN_REPLAY_BEATS.length - 1,
      }, boundary);
      if (cue) next++;
      return cue;
    },
    cancel() {
      next = XIAOXUN_REPLAY_BEATS.length;
      return null;
    },
  };
}
