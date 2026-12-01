import { CORE, layeredCapabilities, parseManifestV2, type LayerSpec, type ManifestV2 } from "./manifestV2.ts";

export interface DecodedLayer { image: CanvasImageSource; release(): void }
export interface Pack {
  manifest: ManifestV2;
  layers: Map<string, DecodedLayer>;
  order: string[];
  missing: string[];
  caps: ReturnType<typeof layeredCapabilities>;
  resolution: number;
  dispose(): void;
}

function abortError(signal: AbortSignal) {
  return signal.reason ?? new DOMException("取消分层资源加载", "AbortError");
}

// Browser image decoders can finish after abort. Return immediately and free that late bitmap.
function interruptible<T>(work: Promise<T>, signal: AbortSignal, discard?: (value: T) => void) {
  return new Promise<T>((resolve, reject) => {
    const abort = () => reject(abortError(signal));
    signal.addEventListener("abort", abort, { once: true });
    if (signal.aborted) abort();
    work.then(value => {
      if (signal.aborted) discard?.(value);
      else resolve(value);
    }, reject).finally(() => signal.removeEventListener("abort", abort));
  });
}

export async function decodeLayer(url: URL, spec: LayerSpec, signal: AbortSignal, scale: number): Promise<DecodedLayer> {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error("HTTP " + response.status);
  return decodeLayerBlob(await response.blob(),spec,signal,scale);
}

export async function decodeLayerBlob(blob: Blob, spec: LayerSpec, signal: AbortSignal, scale: number): Promise<DecodedLayer> {
  const bytes = new DataView(await blob.slice(0, 24).arrayBuffer());
  const [, , w, h] = spec.rect;
  if (bytes.byteLength < 24 || bytes.getUint32(0) !== 0x89504e47 ||
      bytes.getUint32(16) !== w || bytes.getUint32(20) !== h) throw new Error("PNG 尺寸或文件头不匹配");
  const width = Math.max(1, Math.round(w * scale)), height = Math.max(1, Math.round(h * scale));
  if (typeof createImageBitmap === "function") {
    try {
      const bitmap = await createImageBitmap(blob, { resizeWidth: width, resizeHeight: height, resizeQuality: "high" });
      return { image: bitmap, release: () => bitmap.close() };
    } catch (error) { if (signal.aborted) throw error; }
  }
  const image = new Image();
  const objectUrl = URL.createObjectURL(blob);
  const abort = () => { image.removeAttribute("src"); };
  signal.addEventListener("abort", abort, { once: true });
  try {
    signal.throwIfAborted();
    image.src = objectUrl;
    await interruptible(image.decode(), signal);
    if (scale === 1) return { image, release: abort };
    const surface = document.createElement("canvas");
    surface.width = width;
    surface.height = height;
    const ctx = surface.getContext("2d");
    if (!ctx) throw new Error("Canvas 2D 不可用");
    ctx.drawImage(image, 0, 0, width, height);
    abort();
    return { image: surface, release: () => { surface.width = surface.height = 0; } };
  } finally {
    signal.removeEventListener("abort", abort);
    URL.revokeObjectURL(objectUrl);
  }
}

async function fetchManifest(url: URL, signal: AbortSignal) {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error("manifest.v2 HTTP " + response.status);
  return response.json() as Promise<unknown>;
}

export async function loadLayerPack(url: URL, outer: AbortSignal, {
  allowPilot = false, timeoutMs = 5000, read = fetchManifest, decode = decodeLayer,
} = {}): Promise<Pack> {
  outer.throwIfAborted();
  const controller = new AbortController();
  const { signal } = controller;
  const abort = () => controller.abort(abortError(outer));
  outer.addEventListener("abort", abort, { once: true });
  const timer = setTimeout(() => controller.abort(new Error("分层资源加载或解码超时")), timeoutMs);
  const layers = new Map<string, DecodedLayer>();
  const dispose = () => {
    layers.forEach(layer => layer.release());
    layers.clear();
  };
  try {
    const manifest = parseManifestV2(await interruptible(read(url, signal), signal), allowPilot);
    if (manifest.tier === "pilot" && !allowPilot) throw new Error("pilot 仅用于工坊预览");
    const ids = Object.keys(manifest.layers).sort((a,b) => manifest.layers[a].z - manifest.layers[b].z);
    const area = ids.reduce((sum,id) => sum + manifest.layers[id].rect[2] * manifest.layers[id].rect[3], 0);
    // Reserve space for the visible canvas and small eye/mouth composites.
    const resolution = Math.min(1, Math.sqrt((40 * 1024 * 1024) / (4 * area)));
    const missing: string[] = [];
    let next = 0;
    async function worker() {
      while (!signal.aborted && next < ids.length) {
        const id = ids[next++];
        try {
          const decoded = await interruptible(decode(new URL("layers/" + id + ".png", url),
            manifest.layers[id], signal, resolution), signal, layer => layer.release());
          if (signal.aborted) { decoded.release(); throw abortError(signal); }
          layers.set(id, decoded);
        } catch (error) {
          if (signal.aborted) throw abortError(signal);
          if (CORE.includes(id)) throw new Error(id + " 加载失败：" + String(error));
          missing.push(id);
        }
      }
    }
    await Promise.all(Array.from({ length: Math.min(ids.length, 4) }, worker));
    signal.throwIfAborted();
    return { manifest, layers, missing: missing.sort(), caps: layeredCapabilities(id => layers.has(id)),
      order: ids.filter(id => layers.has(id)), resolution, dispose };
  } catch (error) {
    controller.abort(error);
    dispose();
    throw error;
  } finally {
    clearTimeout(timer);
    outer.removeEventListener("abort", abort);
  }
}
