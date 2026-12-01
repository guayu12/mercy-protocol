import { useLayoutEffect, useRef } from "react";
import type { AvatarEmotion, AvatarPropState, AvatarRendererProps } from "../types";
import type { Point } from "./manifestV2.ts";
import type { Pack } from "./loadLayerPack.ts";
import { orderedCues, REST, sampleLayers } from "./sampleLayers.ts";
import { createLayerPainter, viewport } from "./paintLayers.ts";

type CanvasProps = Pick<AvatarRendererProps,"speech"|"getSpeechTime"|"quality"|"emotionIntensity"> & {
  pack: Pack; emotion?: AvatarEmotion; props: AvatarPropState; frame: string | null;
  full: boolean; onFailure(reason: string): void;
};

export function LayerCanvas(props: CanvasProps) {
  const ref = useRef<HTMLCanvasElement>(null);
  const latest = useRef(props);
  useLayoutEffect(() => { latest.current = props; });
  useLayoutEffect(() => {
    const canvas = ref.current!;
    const pack = props.pack;
    let painter: ReturnType<typeof createLayerPainter>;
    try { painter = createLayerPainter(canvas,pack); }
    catch (error) { latest.current.onFailure(String(error)); return; }
    let width = canvas.clientWidth, height = canvas.clientHeight;
    const observer = new ResizeObserver(([entry]) => {
      width = entry.contentRect.width;
      height = entry.contentRect.height;
    });
    observer.observe(canvas);
    const motion = matchMedia("(prefers-reduced-motion: reduce)");
    let pointer: Point = [0,0];
    const move = (event: PointerEvent) => {
      if (event.pointerType === "touch") { pointer = [0,0]; return; }
      const bounds = canvas.getBoundingClientRect();
      pointer = [2*(event.clientX-bounds.left)/Math.max(1,bounds.width)-1,
        2*(event.clientY-bounds.top)/Math.max(1,bounds.height)-1];
    };
    const leave = () => { pointer = [0,0]; };
    canvas.addEventListener("pointermove",move);
    canvas.addEventListener("pointerleave",leave);
    let previous = REST, elapsed = 0, last: number | null = null, raf = 0, stopped = false;
    let speech = latest.current.speech, cues = orderedCues(speech?.visemes ?? []);
    const seed = [...pack.manifest.revision].reduce((value,ch) => Math.imul(value,31)+ch.charCodeAt(0),1);
    function tick(now: number) {
      if (stopped || document.hidden) return;
      try {
        const p = latest.current;
        const dt = last === null ? 0 : Math.min(100,Math.max(0,now-last));
        elapsed += dt;
        last = now;
        if (speech !== p.speech) { speech = p.speech; cues = orderedCues(speech?.visemes ?? []); }
        const sample = sampleLayers({ ms: elapsed, dtMs: dt, seed, pointer, reducedMotion: motion.matches,
          speechTime: speech ? p.getSpeechTime?.() ?? null : null, cues, lipSync: pack.caps.lipSync,
          emotion: p.emotion, intensity: p.emotionIntensity },previous);
        previous = sample;
        if (width > 0 && height > 0) {
          painter.paint(viewport(width,height,window.devicePixelRatio,p.quality,p.full),sample,p.props,p.frame,elapsed);
        }
        raf = requestAnimationFrame(tick);
      } catch (error) { stopped = true; latest.current.onFailure(String(error)); }
    }
    function visibility() {
      cancelAnimationFrame(raf);
      last = null;
      if (!document.hidden && !stopped) tick(performance.now());
    }
    const lost = () => { stopped = true; cancelAnimationFrame(raf); latest.current.onFailure("Canvas 2D 上下文丢失"); };
    canvas.addEventListener("contextlost",lost);
    document.addEventListener("visibilitychange",visibility);
    visibility();
    return () => {
      stopped = true;
      cancelAnimationFrame(raf);
      observer.disconnect();
      document.removeEventListener("visibilitychange",visibility);
      canvas.removeEventListener("contextlost",lost);
      canvas.removeEventListener("pointermove",move);
      canvas.removeEventListener("pointerleave",leave);
      painter.dispose();
    };
  }, [props.pack]);
  return <canvas className="xiaoxun-layer-canvas" ref={ref} aria-hidden="true" />;
}
