import { useCallback, useEffect, useState } from "react";
import manifest from "../../../../assets/xiaoxun-workshop/body-v1/manifest.json";
import { parseMotions, type Motions } from "./bodyMotion";

const urls = import.meta.glob<string>("../../../../assets/xiaoxun-workshop/body-v1/layers/*.png", {
  eager: true, import: "default", query: "?url&no-inline",
});
const root = "../../../../assets/xiaoxun-workshop/body-v1/";
type Spec = typeof manifest.layers[number];
export interface BodyRig {
  revision: string;
  skeleton: Spec[];
  layers: Array<Spec & { image: HTMLImageElement }>;
  bounds: [number, number, number, number];
  motions: Motions;
  notice?: string;
}

async function loadBodyLayer(spec: Spec, signal: AbortSignal) {
  const url = urls[root + spec.src];
  if (!url) throw new Error("缺少身体图层：" + spec.src);
  const response = await fetch(url, { signal, priority: "high" });
  if (!response.ok) throw new Error(spec.src + " HTTP " + response.status);
  const blob = await response.blob();
  signal.throwIfAborted();

  const image = new Image();
  const objectUrl = URL.createObjectURL(blob);
  try {
    // Retain the exported layer name for inspection of the decoded draw source.
    image.src = objectUrl + "#" + spec.src;
    await image.decode();
    signal.throwIfAborted();
    if (image.naturalWidth !== spec.rect[2] || image.naturalHeight !== spec.rect[3]) {
      throw new Error("身体贴图尺寸与清单不符：" + spec.src);
    }
    return { ...spec, image };
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

async function loadBody(signal: AbortSignal): Promise<BodyRig> {
  const specs = new Map(manifest.layers.map(spec => [spec.id, spec]));
  const ordered = new Set<Spec>();
  const visiting = new Set<string>();
  function visit(spec: Spec) {
    if (ordered.has(spec)) return;
    if (visiting.has(spec.id)) throw new Error("身体图层存在父子循环");
    visiting.add(spec.id);
    if (spec.parent !== null) {
      const parent = specs.get(spec.parent);
      if (!parent) throw new Error("找不到父关节：" + spec.parent);
      visit(parent);
    }
    visiting.delete(spec.id);
    ordered.add(spec);
  }
  if (manifest.version !== 1 || !specs.has("head") || !specs.has("root") || specs.size !== manifest.layers.length) {
    throw new Error("身体图层清单不完整");
  }
  for (const spec of manifest.layers) {
    if (spec.rect.length !== 4 || spec.pivot.length !== 2 || ![...spec.rect,...spec.pivot,spec.z].every(Number.isFinite)) {
      throw new Error("无效的身体图层：" + spec.id);
    }
    visit(spec);
  }
  const motionFile = fetch(import.meta.env.BASE_URL + "avatars/xiaoxun/body-motion/motions.json", { signal })
    .then(async response => {
      if (!response.ok) throw new Error("身体动作 HTTP " + response.status);
      return { motions: parseMotions(await response.json()), notice: undefined };
    }).catch(() => ({ motions: {}, notice: "身体动作暂不可用" }));
  const [layers, library] = await Promise.all([
    Promise.all(manifest.layers.map(spec => loadBodyLayer(spec, signal))),
    motionFile,
  ]);
  signal.throwIfAborted();
  const xs = layers.map(l => l.rect[0]), ys = layers.map(l => l.rect[1]);
  const left = Math.min(...xs), top = Math.min(...ys);
  const right = Math.max(...layers.map(l => l.rect[0] + l.rect[2]));
  const bottom = Math.max(...layers.map(l => l.rect[1] + l.rect[3]));
  return { revision: manifest.revision, skeleton: [...ordered], layers: layers.sort((a,b) => a.z - b.z),
    bounds: [left, top, right - left, bottom - top], ...library };
}

export function useBodyRig(enabled: boolean) {
  const [result, setResult] = useState<{ rig?: BodyRig; error?: string }>({});
  useEffect(() => {
    setResult({});
    if (!enabled) return;
    const owner = new AbortController();
    // A slow, valid body remains loadable until this mount actually loses ownership.
    // Skip the discarded StrictMode mount before it can issue duplicate requests.
    Promise.resolve().then(() => {
      owner.signal.throwIfAborted();
      return loadBody(owner.signal);
    }).then(rig => {
      if (!owner.signal.aborted) setResult({ rig });
    }, error => {
      if (owner.signal.aborted) return;
      owner.abort();
      setResult({ error: "已使用全身静态图：" + String(error) });
    });
    return () => owner.abort();
  }, [enabled]);
  const canvasFailed = useCallback(() => setResult({ error: "画布不可用，已使用全身静态图" }), []);
  return { ...result, canvasFailed };
}
