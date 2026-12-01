import type { AvatarPropState, AvatarRendererProps } from "../types";
import type { Rect } from "./manifestV2.ts";
import type { Pack } from "./loadLayerPack.ts";
import { propVisible, type Sample } from "./sampleLayers.ts";

export function viewport(width: number, height: number, dpr: number, quality: AvatarRendererProps["quality"], full: boolean) {
  const ratio = Math.min(dpr || 1, quality === "high" ? 2 : quality === "low" ? 1 : 1.5,
    Math.sqrt(2_500_000 / Math.max(1, width * height)));
  const w = Math.max(1, Math.floor(width * ratio)), h = Math.max(1, Math.floor(height * ratio));
  const [x,y,cw,ch] = full ? [0,0,2048,3072] : [304,128,1440,1584];
  const scale = Math.min(w / cw, h / ch);
  return { w,h,scale,x: Math.round((w - cw * scale) / 2 - x * scale),
    y: Math.round((h - ch * scale) / 2 - y * scale), crop: [x,y,cw,ch] as Rect };
}
type View = ReturnType<typeof viewport>;
const auxiliary = new Set(["lip_upper","lip_lower","oral_cavity","teeth_upper","tongue"]);

function surface(w: number, h: number) {
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.ceil(w));
  canvas.height = Math.max(1, Math.ceil(h));
  const ctx = canvas.getContext("2d", { alpha: true, colorSpace: "srgb" });
  if (!ctx) throw new Error("无法创建分层绘图表面");
  return ctx;
}

export function createLayerPainter(canvas: HTMLCanvasElement, pack: Pack) {
  const ctx = canvas.getContext("2d", { alpha: true, colorSpace: "srgb" });
  if (!ctx) throw new Error("Canvas 2D 不可用");
  const { manifest, layers, resolution } = pack;
  const { anchors } = manifest;
  const rect = (id: string) => manifest.layers[id].rect;
  const draw = (c: CanvasRenderingContext2D, id: string, x = 0, y = 0) => {
    const layer = layers.get(id);
    if (!layer) return;
    const [lx,ly,w,h] = rect(id);
    c.drawImage(layer.image, lx + x, ly + y, w, h);
  };
  const scratch: HTMLCanvasElement[] = [];
  // Capped scratch resolution also bounds malformed widely separated mouth rectangles.
  function group(bounds: Rect) {
    const [x,y,w,h] = bounds;
    const r = Math.min(resolution, Math.sqrt(512_000 / (w*h)));
    const c = surface(w*r,h*r);
    scratch.push(c.canvas);
    return {
      c, bounds,
      clear() {
        c.setTransform(c.canvas.width/w, 0, 0, c.canvas.height/h, -x*c.canvas.width/w, -y*c.canvas.height/h);
        c.clearRect(x,y,w,h);
      },
    };
  }
  const eyes = (["l","r"] as const).map(side => {
    const white = "eye_white_" + side;
    return layers.has(white) && layers.has("iris_" + side) ? group(rect(white)) : null;
  });
  const mouths = pack.order.filter(id => id.startsWith("mouth_"));
  const xs = mouths.map(id => rect(id)[0]), ys = mouths.map(id => rect(id)[1]);
  const x0 = Math.min(...xs), y0 = Math.min(...ys);
  const mouth = group([x0,y0, Math.max(...mouths.map(id => rect(id)[0]+rect(id)[2]))-x0,
    Math.max(...mouths.map(id => rect(id)[1]+rect(id)[3]))-y0]);
  // Keep blush under foreground hair even when an export put the effect at the top.
  const order = [...pack.order];
  for (const id of ["ear_blush_l","ear_blush_r"]) {
    const index = order.indexOf(id);
    const hair = order.findIndex(key => key.startsWith("hair_side_") || key === "hair_front");
    if (hair >= 0 && index > hair) { order.splice(index, 1); order.splice(hair, 0, id); }
  }

  function paint(view: View, sample: Sample, props: AvatarPropState, frame: string | null, ms: number) {
    if (!ctx) return;
    if (canvas.width !== view.w) canvas.width = view.w;
    if (canvas.height !== view.h) canvas.height = view.h;
    ctx.setTransform(1,0,0,1,0,0);
    ctx.clearRect(0,0,view.w,view.h);
    ctx.save();
    ctx.setTransform(view.scale,0,0,view.scale,view.x,view.y);
    ctx.beginPath();
    ctx.rect(...view.crop);
    ctx.clip();
    for (const id of order) {
      if (auxiliary.has(id) || !propVisible(id, props, frame)) continue;
      if (id.startsWith("mouth_") && id !== "mouth_closed") continue;
      const side = id.endsWith("_l") ? "l" : "r";
      const eye = side === "l" ? sample.eye_l : sample.eye_r;
      const lid = eye.closure > 0.78 ? "closed" : eye.closure > 0.2 ? "half" : "open";
      const lidId = "lid_" + lid + "_" + side;
      const hasLid = lid !== "open" && layers.has(lidId);
      if (id.startsWith("lid_") && id !== lidId) continue;
      if (hasLid && (id.startsWith("lash_") || (lid === "closed" && (id.startsWith("iris_") || id.startsWith("eye_white_"))))) continue;
      ctx.save();
      const base = manifest.layers[id].anchor;
      let anchor = base;
      if (id === "cup") anchor = props.cup?.pose === "onTable" ? "desk" : "hand_r";
      if (id === "pen_blue") anchor = props.pen?.pose === "resting" ? "desk" : "hand_r";
      // Master pixels are in root coordinates. Relocate the grip exactly once when reparenting.
      const from = anchors[base], to = anchors[anchor];
      ctx.translate(to[0]-from[0], to[1]-from[1]);
      if (!["root","hip_l","desk"].includes(anchor)) ctx.translate(0,sample.breath);
      if (["head","eye_l","eye_r","mouth"].includes(anchor)) ctx.translate(3*sample.gaze[0],2*sample.gaze[1]);
      if (anchor === "hand_r" && props.cup?.pose === "sipping") {
        ctx.translate((anchors.mouth[0]-to[0])*0.8, (anchors.mouth[1]-to[1])*0.8);
      }
      if (anchor === "hand_r" && props.pen?.pose === "offered") ctx.translate(-6,-12);
      if (anchor === "hand_l" && props.book?.pose === "offered") ctx.translate(0,-10);
      if (id.startsWith("brow_")) ctx.translate(...(side === "l" ? sample.brow_l : sample.brow_r));
      if (id.startsWith("ear_blush_")) ctx.globalAlpha = sample.blush;
      if (id === "book_tab_" + props.book?.tab) ctx.translate(0,-3);
      if (id === "pen_blue" && props.pen?.pose === "spinning") {
        ctx.translate(...from); ctx.rotate(ms * 0.006); ctx.translate(-from[0],-from[1]);
      }
      if (id.startsWith("pouch_flap_") && props.pouch?.openSlots.some(n => String(n) === id.slice(-1))) {
        const [x,y] = rect(id);
        ctx.translate(x,y); ctx.scale(1,-0.45); ctx.translate(-x,-y);
      }
      if (id.startsWith("iris_")) {
        const mask = eyes[side === "l" ? 0 : 1];
        if (mask) {
          mask.clear();
          draw(mask.c, id, sample.gaze[0]*5,sample.gaze[1]*3);
          mask.c.globalCompositeOperation = "destination-in";
          draw(mask.c,"eye_white_"+side);
          mask.c.globalCompositeOperation = "source-over";
          ctx.drawImage(mask.c.canvas,...mask.bounds);
        }
      } else if (id === "mouth_closed") {
        mouth.clear();
        mouth.c.globalCompositeOperation = "lighter";
        for (const [shape,weight] of Object.entries(sample.mouth)) {
          if (!weight) continue;
          mouth.c.globalAlpha = weight;
          draw(mouth.c,"mouth_"+shape);
        }
        mouth.c.globalAlpha = 1;
        ctx.drawImage(mouth.c.canvas,...mouth.bounds);
      } else draw(ctx,id);
      ctx.restore();
    }
    ctx.restore();
  }
  return { paint, dispose() { for (const c of scratch) c.width = c.height = 0; canvas.width = canvas.height = 0; } };
}
