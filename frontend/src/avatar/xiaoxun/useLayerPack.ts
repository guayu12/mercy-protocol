import { useEffect, useState } from "react";
import { decodeLayer, decodeLayerBlob, loadLayerPack, type Pack } from "./loadLayerPack.ts";

// Build-time asset URLs work in both Vite and the packaged preview, including hashed PNG names.
const pilotFiles = import.meta.glob<string>(
  "../../../../assets/xiaoxun-workshop/pilot-face-v2/{manifest.v2.json,layers/*.png}",
  { eager: true, import: "default", query: "?url&no-inline" },
);
const pilotRoot = "../../../../assets/xiaoxun-workshop/pilot-face-v2/";
export const bundledPilot = pilotFiles[pilotRoot + "manifest.v2.json"];

interface Result { source?: string | File[]; pack?: Pack; reason?: string }

export function useLayerPack(configured: string | undefined, busy: boolean, generation?: number,
  importedFolder?: File[], onFolderLoaded?: (folder: File[]) => void) {
  const preview = new URLSearchParams(location.search).get("xiaoxunManifest");
  const workshop = !!preview || new URLSearchParams(location.search).get("xiaoxunPilot") === "1";
  const [selectedFolder, setFolder] = useState<File[]>();
  const folder = workshop ? selectedFolder ?? importedFolder : undefined;
  const useBundled = !folder && !preview && !!bundledPilot
    && (configured === bundledPilot || (!configured && workshop));
  const source = folder ?? (preview || configured || (useBundled ? bundledPilot : undefined));
  const [result, setResult] = useState<Result>({});
  const [visible, setVisible] = useState<Pack>();
  const [failedPack, setFailedPack] = useState<{ pack: Pack; reason: string }>();
  useEffect(() => {
    setResult({});
    setVisible(undefined);
    setFailedPack(undefined);
    if (!source) return;
    const controller = new AbortController();
    let owned: Pack | undefined;
    async function prepare() {
      try {
        const url = new URL(typeof source === "string" ? source : "./manifest.v2.json", document.baseURI);
        const files = new Map(folder?.map(file => [file.webkitRelativePath.split("/").slice(1).join("/"), file]));
        const pack = await loadLayerPack(url, controller.signal, {
          allowPilot: useBundled || workshop || import.meta.env.DEV,
          ...(folder ? {
            read: async () => {
              const manifest = files.get("manifest.v2.json");
              if (!manifest) throw new Error("所选目录缺少 manifest.v2.json");
              return JSON.parse(await manifest.text());
            },
            decode: async (path, spec, signal, scale) => {
              const name = "layers/" + path.pathname.split("/").pop();
              const file = files.get(name);
              if (!file) throw new Error("缺少 " + name);
              return decodeLayerBlob(file,spec,signal,scale);
            },
          } : useBundled ? {
            decode: async (path, spec, signal, scale) => {
              const leaf = path.pathname.split("/").pop();
              const asset = pilotFiles[pilotRoot + "layers/" + leaf];
              if (!asset) throw new Error("缺少 " + leaf);
              return decodeLayer(new URL(asset, document.baseURI), spec, signal, scale);
            },
          } : {}),
        });
        if (controller.signal.aborted) { pack.dispose(); return; }
        owned = pack;
        setResult({ source, pack });
        if (folder) onFolderLoaded?.(folder);
      } catch (error) {
        if (!controller.signal.aborted) setResult({ source, reason: error instanceof Error ? error.message : String(error) });
      }
    }
    void prepare();
    return () => { controller.abort(); owned?.dispose(); };
  }, [source,folder,workshop,generation,useBundled,onFolderLoaded]);
  const candidate = result.source === source ? result.pack : undefined;
  useEffect(() => {
    if (!busy && candidate && candidate !== failedPack?.pack) setVisible(candidate);
  }, [candidate,busy,failedPack]);
  const pack = visible === candidate && visible !== failedPack?.pack ? visible : undefined;
  const fail = (reason: string) => {
    if (pack) { setFailedPack({ pack, reason }); pack.dispose(); }
  };
  const reason = !source ? "未配置 manifestV2Url" : failedPack?.reason ?? (result.source === source ? result.reason : undefined);
  return { pack, fail, reason, workshop, setFolder, configured: !!source, pending: !!source && !reason && !pack };
}
