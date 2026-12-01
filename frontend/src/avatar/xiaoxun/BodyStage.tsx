import { useLayoutEffect, useRef } from "react";
import type { AvatarRendererProps } from "../types";
import { sampleJoint, isBodyAction, type BodyAction, type Transform } from "./bodyMotion";
import type { BodyRig } from "./bodyRig";
import { mouthWeights, orderedCues } from "./sampleLayers";

type Props = Pick<AvatarRendererProps, "speech" | "getSpeechTime" | "state" | "actionCue" | "onActionEnd"> & {
  rig?: BodyRig; fallback?: string; frame: string | null; reset: number; line: string; onFailure(): void;
};
type Gesture = { id: BodyAction; since: number; completion?: string };
const beatGestures: Record<string, BodyAction> = {
  "note-pause": "listenNod", "note-missing-condition": "showNotes", "note-retain-annotation": "offerPen",
  strict: "showNotes", busy: "showNotes",
};

function drawGroundContact(ctx: CanvasRenderingContext2D) {
  // The two sole edges in the sheet-2 master sit at different heights.
  for (const [x,y] of [[620,1978], [860,1974]]) {
    ctx.save();
    ctx.translate(x,y);
    ctx.scale(80,12);
    const shade = ctx.createRadialGradient(0,0,0,0,0,1);
    shade.addColorStop(0, "rgba(1,3,8,.58)");
    shade.addColorStop(1, "rgba(1,3,8,0)");
    ctx.fillStyle = shade;
    ctx.fillRect(-1,-1,2,2);
    ctx.restore();
  }
}

function drawMouth(ctx: CanvasRenderingContext2D, weights: ReturnType<typeof mouthWeights>) {
  const open = 1 - weights.closed;
  if (open < 0.025) return;
  // Sheet 2 lip corners, in the body master, share the head's complete transform.
  ctx.save();
  ctx.translate(757, 279);
  ctx.rotate(-0.27);
  const width = 15 * open + weights.ee * 3 - weights.ou * 6;
  const height = weights.aa * 10 + weights.oh * 8 + weights.ou * 6 + weights.ih * 3 + weights.ee * 2;
  ctx.beginPath();
  ctx.moveTo(-width, 0);
  ctx.quadraticCurveTo(0, -height * .32, width, -1);
  ctx.quadraticCurveTo(0, height * 1.65, -width, 0);
  ctx.fillStyle = "#995d5a";
  ctx.fill();
  ctx.restore();
}

export function BodyStage(props: Props) {
  const spaceRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const latest = useRef(props);
  useLayoutEffect(() => { latest.current = props; });

  // The composer can grow for multiline drafts and attachments. Keep its entire row clear.
  useLayoutEffect(() => {
    const card = spaceRef.current?.closest<HTMLElement>("#avatar-card");
    if (!card) return;
    let composer: HTMLElement | null = null;
    let history: HTMLElement | null = null;
    const resize = () => {
      if (composer) card.style.setProperty("--body-composer", composer.offsetHeight + "px");
      const top = history ? history.offsetTop + history.offsetHeight + 8 : 50;
      card.style.setProperty("--body-history-bottom", top + "px");
    };
    const observer = new ResizeObserver(resize);
    const bindPanels = () => {
      observer.disconnect();
      composer = card.querySelector(".chat-stage-composer");
      history = card.querySelector(".chat-stage-history");
      if (composer) observer.observe(composer);
      if (history) observer.observe(history);
      resize();
    };
    const panels = new MutationObserver(bindPanels);
    panels.observe(card, { childList: true });
    bindPanels();
    return () => {
      panels.disconnect();
      observer.disconnect();
      card.style.removeProperty("--body-composer");
      card.style.removeProperty("--body-history-bottom");
    };
  }, []);

  useLayoutEffect(() => {
    const canvas = canvasRef.current, rig = props.rig;
    if (!canvas || !rig) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) { latest.current.onFailure(); return; }
    const reduced = matchMedia("(prefers-reduced-motion: reduce)");
    let width = canvas.clientWidth, height = canvas.clientHeight;
    const observer = new ResizeObserver(([entry]) => {
      width = entry.contentRect.width;
      height = entry.contentRect.height;
    });
    observer.observe(canvas);
    let raf = 0, last = 0, elapsed = 0;
    let previous: Props | undefined;
    let heard: Props["speech"], cueSheet: Props["speech"];
    let vowels = orderedCues([]);
    let gesture: Gesture | undefined;
    const poses = new Map<string, Transform>();
    const matrices = new Map<string, DOMMatrix>();
    const start = (id: BodyAction, completion?: string) => {
      if (rig.motions[id]) gesture = { id, since: elapsed, completion };
    };
    const paint = (now: number) => {
      const p = latest.current;
      const dt = last ? Math.max(0, now - last) : 16;
      elapsed += dt;
      last = now;
      const time = p.speech ? p.getSpeechTime?.() ?? null : null;
      if (p.speech !== cueSheet) {
        cueSheet = p.speech;
        vowels = orderedCues(p.speech?.visemes ?? []);
      }
      const reset = previous && p.reset !== previous.reset;
      const ongoingListening = !previous?.actionCue && previous?.state === "listening" &&
        p.state === "listening" && gesture?.id === "listenNod";
      if ((reset && !ongoingListening) || (previous?.actionCue && !p.actionCue)) gesture = undefined;
      if (p.actionCue && p.actionCue !== previous?.actionCue && isBodyAction(p.actionCue.id)) {
        start(p.actionCue.id, p.actionCue.eventId);
      } else if (p.frame && p.frame !== previous?.frame && beatGestures[p.frame]) {
        start(beatGestures[p.frame]);
      } else if (!p.actionCue && p.state !== previous?.state && !(reset && previous?.actionCue)) {
        if (p.state === "listening") start("listenNod");
        if (p.state === "thinking") start("showNotes");
      }
      if (time !== null && p.speech && p.speech !== heard) {
        heard = p.speech;
        if (!p.actionCue) {
          const id = /递笔|这支笔|你的这一笔/.test(p.line) ? "offerPen" :
            /笔记|条件|批注|结论/.test(p.line) ? "showNotes" : "listenNod";
          start(id);
        }
      }
      previous = p;
      if (gesture && elapsed - gesture.since >= rig.motions[gesture.id]!.durationMs) {
        const event = gesture.completion;
        gesture = undefined;
        if (event) p.onActionEnd?.(event);
      }

      const ratio = Math.min(devicePixelRatio || 1, 2, Math.sqrt(2_500_000 / Math.max(1,width * height)));
      const w = Math.max(1, Math.round(width * ratio)), h = Math.max(1, Math.round(height * ratio));
      if (canvas.width !== w) canvas.width = w;
      if (canvas.height !== h) canvas.height = h;
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, w, h);
      const [left, top, bw, bh] = rig.bounds;
      // Extra horizontal room accommodates the authored pen reach and notebook lift.
      const scale = Math.min(w / (bw + 210), h / (bh + 40));
      const ox = (w - bw * scale) / 2 - left * scale, oy = (h - bh * scale) / 2 - top * scale;
      const gestureClip = gesture && rig.motions[gesture.id];
      const blend = 1 - Math.exp(-dt / 38);
      for (const joint of rig.skeleton) {
        const idle = sampleJoint(reduced.matches ? undefined : rig.motions.idle, joint.id, elapsed);
        const g = sampleJoint(gestureClip, joint.id, gesture ? elapsed - gesture.since : 0);
        const amount = reduced.matches ? .55 : 1;
        const target = { x: idle.x + g.x * amount, y: idle.y + g.y * amount,
          rotation: idle.rotation + g.rotation * amount,
          scaleY: idle.scaleY * (1 + (g.scaleY - 1) * amount) };
        const pose = poses.get(joint.id) ?? { ...target };
        pose.x += (target.x - pose.x) * blend;
        pose.y += (target.y - pose.y) * blend;
        pose.rotation += (target.rotation - pose.rotation) * blend;
        pose.scaleY += (target.scaleY - pose.scaleY) * blend;
        poses.set(joint.id, pose);
        const [x,y] = joint.pivot;
        const matrix = joint.parent ? DOMMatrix.fromMatrix(matrices.get(joint.parent)) : new DOMMatrix();
        matrix.translateSelf(x + pose.x, y + pose.y).rotateSelf(pose.rotation);
        if (pose.scaleY !== 1) matrix.scaleSelf(1, pose.scaleY);
        matrix.translateSelf(-x,-y);
        matrices.set(joint.id, matrix);
      }
      const weights = mouthWeights(vowels, time, true);
      for (const layer of rig.layers) {
        const m = matrices.get(layer.id)!;
        ctx.setTransform(scale*m.a, scale*m.b, scale*m.c, scale*m.d, ox+scale*m.e, oy+scale*m.f);
        if (layer.id === "ground") drawGroundContact(ctx);
        ctx.drawImage(layer.image, layer.rect[0], layer.rect[1]);
        if (layer.id === "head") drawMouth(ctx, weights);
        if (layer.id === "notebook" && p.frame === "busy") {
          const [x,y,w,h] = layer.rect;
          ctx.fillStyle = "#fff2d3"; ctx.fillRect(x + w*.1, y + h*.28, w*.78, h*.43);
          ctx.fillStyle = "#333c55"; ctx.font = "bold 48px sans-serif"; ctx.textAlign = "center";
          ctx.fillText("稍等一下", x + w*.49, y + h*.55, w*.72);
        }
      }
      const active = gesture?.id ?? "idle";
      if (canvas.dataset.motion !== active) canvas.dataset.motion = active;
      const mouth = time !== null && weights.closed < .98 ? "open" : "closed";
      if (canvas.dataset.mouth !== mouth) canvas.dataset.mouth = mouth;
      raf = requestAnimationFrame(paint);
    };
    const visibility = () => {
      cancelAnimationFrame(raf); last = 0;
      if (!document.hidden) raf = requestAnimationFrame(paint);
    };
    const lost = () => latest.current.onFailure();
    canvas.addEventListener("contextlost", lost);
    document.addEventListener("visibilitychange", visibility);
    visibility();
    return () => {
      cancelAnimationFrame(raf);
      observer.disconnect();
      document.removeEventListener("visibilitychange", visibility);
      canvas.removeEventListener("contextlost", lost);
    };
  }, [props.rig]);
  return (
    <div className="xiaoxun-body-space" ref={spaceRef}>
      {props.rig
        ? <canvas ref={canvasRef} className="xiaoxun-body-canvas" data-body-revision={props.rig.revision} />
        : <img className="xiaoxun-body-fallback" src={props.fallback} alt="" />}
    </div>
  );
}
