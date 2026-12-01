import { useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import { createPortal } from "react-dom";
import { FolderOpen, Play, Square } from "lucide-react";
import type {
  AvatarRendererComponent,
  AvatarRendererProps,
  AvatarPropState,
} from "../types";
import {
  createXiaoxunPerformance,
  layeredPropSteps,
  XIAOXUN_REPLAY_BEATS,
  XIAOXUN_REPLAY_ACTION,
  loadedXiaoxunCapabilities,
  pickXiaoxunImage,
  xiaoxunPortrait,
  XIAOXUN_IDLE_PLAYBACK,
  XIAOXUN_STABLE_PROPS,
  type XiaoxunManifest,
} from "./performance";
import { BodyStage } from "./BodyStage";
import { BODY_ACTIONS, isBodyAction } from "./bodyMotion";
import { useBodyRig } from "./bodyRig";
import { LayerCanvas } from "./LayerCanvas";
import { useLayerPack } from "./useLayerPack";
import { sceneForFrame } from "./sampleLayers";
import "./stage.css";

const assetBase = `${import.meta.env.BASE_URL}avatars/xiaoxun/performance/`;

function publicUrl(path: string | undefined) {
  return path?.startsWith("/") && !path.startsWith("//")
    ? `${import.meta.env.BASE_URL}${path.slice(1)}`
    : path;
}

function present(urls: Array<string | undefined>): string[] {
  return urls.filter((url): url is string => Boolean(url));
}

function loadManifest(signal: AbortSignal): Promise<XiaoxunManifest> {
  return fetch(`${assetBase}manifest.json`, { signal }).then(async (response) => {
    if (!response.ok) throw new Error(`Xiaoxun manifest HTTP ${response.status}`);
    const manifest: XiaoxunManifest = await response.json();
    if (manifest?.version !== 1 || !manifest.frames) throw new Error("Invalid Xiaoxun manifest");
    return manifest;
  });
}

type ImageStatus = "loaded" | "failed";

function usePreloadedImages(urls: string[]) {
  const [statuses, setStatuses] = useState<Partial<Record<string, ImageStatus>>>({});
  const cached = useRef<Partial<Record<string, ImageStatus>>>({});

  function mark(url: string, status: ImageStatus) {
    cached.current[url] = status;
    setStatuses((previous) => ({ ...previous, [url]: status }));
  }

  useEffect(() => {
    const pending = new Map<string, () => void>();
    for (const url of urls) {
      if (cached.current[url]) continue;
      const image = new Image();
      const detach = () => {
        image.onload = null;
        image.onerror = null;
        window.clearTimeout(timer);
      };
      const finish = (status: ImageStatus) => {
        detach();
        pending.delete(url);
        mark(url, status);
      };
      const timer = window.setTimeout(() => finish("failed"), 5000);
      pending.set(url, detach);
      image.onload = () => finish("loaded");
      image.onerror = () => finish("failed");
      image.src = url;
    }
    return () => pending.forEach((detach) => detach());
  }, [urls]);

  return { statuses, mark };
}

function XiaoxunStage({
  profile, loadGeneration, speech, quality, bodyPerformance, previewControls, onPreviewSpeech, onStopPreview,
  onLoaded,
  onReady,
  onError,
  getSpeechTime,
  state = "idle",
  framing = "auto",
  emotion,
  emotionIntensity,
  emotionDurationMs,
  propState,
  actionCue,
  onActionEnd,
}: AvatarRendererProps) {
  const bodyStage = framing === "full-body";
  const { rig, error: bodyError, canvasFailed } = useBodyRig(bodyStage);
  const v2 = useLayerPack(publicUrl(profile.layered2d?.manifestV2Url), !!actionCue, loadGeneration,
    previewControls?.importedFolder, previewControls?.onFolderLoaded);
  const callbacks = useRef({ onLoaded, onReady, onError, onActionEnd });
  useEffect(() => {
    callbacks.current = { onLoaded, onReady, onError, onActionEnd };
  }, [onLoaded, onReady, onError, onActionEnd]);

  const [playback, setPlayback] = useState(XIAOXUN_IDLE_PLAYBACK);
  const performanceRef = useRef<ReturnType<typeof createXiaoxunPerformance> | null>(null);
  useEffect(() => {
    const performance = createXiaoxunPerformance({
      onChange: setPlayback,
      onEnd: (eventId) => callbacks.current.onActionEnd?.(eventId),
    });
    performanceRef.current = performance;
    return () => {
      performance.dispose();
      performanceRef.current = null;
    };
  }, []);

  useEffect(() => {
    performanceRef.current?.resume();
  }, [state, emotion]);

  useEffect(() => {
    const timeline = performanceRef.current;
    if (!actionCue) {
      if (actionCue === null && timeline?.isActive()) timeline.cancel();
      return;
    }
    if (bodyStage && isBodyAction(actionCue.id)) {
      if (timeline?.isActive()) timeline.cancel();
      return;
    }
    if (Object.prototype.hasOwnProperty.call(layeredPropSteps, actionCue.id) && !v2.pack?.caps.supportedActions?.includes(actionCue.id)) return;
    if (actionCue.timing !== "sentenceStart" || !getSpeechTime || !actionCue.sentenceId) {
      timeline?.start(actionCue);
      return;
    }
    let raf = 0;
    const atBoundary = () => {
      if (getSpeechTime() !== null) timeline?.start({ ...actionCue, timing: "now" });
      else raf = requestAnimationFrame(atBoundary);
    };
    atBoundary();
    return () => cancelAnimationFrame(raf);
  }, [actionCue, getSpeechTime, v2.pack, bodyStage]);

  const [expiredEmotion, setExpiredEmotion] = useState<AvatarRendererProps["emotion"]>();
  useEffect(() => {
    setExpiredEmotion(undefined);
    if (!emotion || !emotionDurationMs || !Number.isFinite(emotionDurationMs) || emotionDurationMs <= 0) return;
    const timer = window.setTimeout(() => setExpiredEmotion(emotion), emotionDurationMs);
    return () => window.clearTimeout(timer);
  }, [emotion, emotionDurationMs]);

  const [manifest, setManifest] = useState<XiaoxunManifest | null>();
  useEffect(() => {
    if (bodyStage || manifest !== undefined) return;
    const request = new AbortController();
    void loadManifest(AbortSignal.any([request.signal, AbortSignal.timeout(8000)])).then(
      (data) => { if (!request.signal.aborted) setManifest(data); },
      () => { if (!request.signal.aborted) setManifest(null); },
    );
    return () => request.abort();
  }, [bodyStage, manifest]);

  const assets = profile.layered2d;
  const thumbnail = publicUrl(profile.thumbnailUrl);
  const fullBody = publicUrl(assets?.fullBodyUrl);
  const portraitDefault = publicUrl(assets?.bustDefaultUrl);
  const baselineUrls = useMemo(() => bodyStage ? present([fullBody]) : present([
    portraitDefault, fullBody, thumbnail,
    ...Object.values(assets?.bustByState ?? {}).map(publicUrl),
  ]), [assets, portraitDefault, fullBody, thumbnail, bodyStage]);
  const performanceUrls = useMemo(() => bodyStage ? [] :
    Object.values(manifest?.frames ?? {}).flatMap((frame) => frame ? [assetBase + frame.path] : []),
  [manifest, bodyStage]);
  const urls = useMemo(() => [...new Set([...baselineUrls, ...performanceUrls])], [
    baselineUrls, performanceUrls,
  ]);
  const { statuses, mark } = usePreloadedImages(urls);
  const available = (url: string) => statuses[url] === "loaded";

  const reportedBaseline = useRef<"loaded" | "failed" | undefined>(undefined);
  const lastCapabilities = useRef("");
  const baselineLoaded = baselineUrls.some(available);
  const baselineFailed = baselineUrls.every((url) => statuses[url] === "failed");
  const pack = v2.pack;
  const nativeActions = pack?.caps.supportedActions;
  const frameId = playback.frame;
  const beat = XIAOXUN_REPLAY_BEATS.find(item => item.frame === frameId);
  const frameAction = beat?.action ?? (frameId === "busy" ? "raiseWaitSign" : playback.action);
  const useCanvas = !bodyStage && !!pack && (!frameAction || nativeActions?.includes(frameAction));
  const fullBodyLoaded = Boolean(fullBody && available(fullBody));
  const usable = bodyStage ? !!rig || fullBodyLoaded : !!pack || baselineLoaded;
  const unavailable = bodyStage ? !!bodyError && (!fullBody || statuses[fullBody] === "failed") :
    !pack && !v2.pending && baselineFailed;
  useEffect(() => {
    if (unavailable && reportedBaseline.current !== "failed") {
      reportedBaseline.current = "failed";
      callbacks.current.onError?.("小寻的角色资源加载失败");
    } else if (usable && reportedBaseline.current !== "loaded") {
      reportedBaseline.current = "loaded";
      callbacks.current.onLoaded?.();
    }
  }, [usable, unavailable]);
  useEffect(() => {
    if (!usable || (!bodyStage && !pack && (manifest === undefined ||
      performanceUrls.some((url) => statuses[url] === undefined) ||
      (fullBody !== undefined && statuses[fullBody] === undefined)))) return;
    const caps = loadedXiaoxunCapabilities(
      fullBody !== undefined && statuses[fullBody] === "loaded",
      manifest ?? null,
      (id) => {
        const frame = manifest?.frames[id];
        return frame !== undefined && statuses[assetBase + frame.path] === "loaded";
      },
    );
    // An unrequested/in-flight PNG is not a failed frame.
    caps.missingFrames = caps.missingFrames?.filter(id => {
      const frame = manifest?.frames[id];
      return manifest !== undefined && (!frame || statuses[assetBase + frame.path] === "failed");
    });
    if (pack && !bodyStage) {
      const native = pack.caps;
      caps.fullBody ||= native.fullBody;
      caps.lipSync = !!useCanvas && native.lipSync;
      caps.expressions = useCanvas ? native.expressions : baselineLoaded;
      caps.supportedActions = [...new Set([...native.supportedActions ?? [], ...caps.supportedActions ?? []])];
      caps.supportedProps = [...new Set([...native.supportedProps ?? [], ...caps.supportedProps ?? []])];
      caps.props = caps.supportedProps.length > 0;
      caps.missingFrames = caps.missingFrames?.filter(id => {
        const action = XIAOXUN_REPLAY_BEATS.find(b => b.frame === id)?.action;
        if (action) return !native.supportedActions?.includes(action);
        if (id === "busy") return !native.supportedActions?.includes("raiseWaitSign");
        return id !== "flustered" || !native.expressions;
      });
    }
    if (bodyStage) {
      caps.lipSync = !!rig;
      caps.fullBody = !!rig || Boolean(fullBody && statuses[fullBody] === "loaded");
      caps.expressions = false;
      caps.supportedProps = rig ? ["book", "pen", "sign"] : [];
      caps.props = !!rig;
      caps.missingFrames = [];
      const gestures = BODY_ACTIONS.filter(id => rig?.motions[id]);
      caps.supportedActions = [...gestures];
      if (rig?.motions.showNotes) caps.supportedActions.push("raiseWaitSign", "pointCondition");
      if (gestures.length === BODY_ACTIONS.length) {
        caps.supportedActions.push(XIAOXUN_REPLAY_ACTION, ...XIAOXUN_REPLAY_BEATS.map(beat => beat.action));
      }
    }
    const key = JSON.stringify(caps);
    if (key !== lastCapabilities.current) {
      lastCapabilities.current = key;
      callbacks.current.onReady?.(caps);
    }
  }, [usable, baselineLoaded, fullBody, manifest, performanceUrls, statuses, pack, useCanvas, bodyStage, rig]);

  const stableState = playback.cancelled ? "listening" : state;
  const effectiveEmotion = playback.cancelled
    ? "neutral"
    : emotion === expiredEmotion || (emotionIntensity !== undefined && emotionIntensity <= 0)
      ? undefined
      : emotion;
  const portrait = xiaoxunPortrait(stableState, effectiveEmotion);
  const frame = manifest?.frames[playback.frame ?? portrait];
  const frameUrl = frame ? assetBase + frame.path : undefined;
  const fallbackPortrait = publicUrl(assets?.bustByState[stableState]);
  const portraitAssets: Partial<Record<string, string>> | undefined = assets?.bustByState;
  const image = pickXiaoxunImage({
    pose: frameUrl,
    fullBody,
    portrait: publicUrl(portraitAssets?.[portrait]),
    stablePortrait: fallbackPortrait,
    defaultPortrait: portraitDefault,
    thumbnail,
    preferFullBody: false,
  }, available);
  const appliedFrame = !bodyStage && !useCanvas && image !== undefined && image === frameUrl ? frame : undefined;
  const scene = sceneForFrame(frameId, propState);
  const shownProps: AvatarPropState = bodyStage || useCanvas ? scene.props : appliedFrame?.props ?? propState ?? XIAOXUN_STABLE_PROPS;
  const showFullBody = bodyStage || (!useCanvas && image !== undefined && image === fullBody);
  const shot = bodyStage ? "full-body" : appliedFrame?.shot ?? (showFullBody ? "full-body" : "portrait");

  return (
    <div
      className={`xiaoxun-stage layered2d-stage ${showFullBody ? "is-full-body" : "is-portrait"}`}
      data-renderer="layered2d"
      data-art-path={bodyStage ? "body" : useCanvas ? "v2" : "m1"}
      data-v2-revision={pack?.manifest.revision}
      data-v2-fallback={v2.reason}
      data-v2-missing={pack?.missing.join(",") || undefined}
      data-avatar-state={stableState}
      data-avatar-emotion={(useCanvas ? scene.emotion : appliedFrame?.emotion) ?? effectiveEmotion ?? "neutral"}
      data-avatar-action={bodyStage && isBodyAction(actionCue?.id) ? actionCue?.id : playback.action ?? undefined}
      data-avatar-frame={bodyStage || useCanvas ? frameId ?? undefined : appliedFrame ? playback.frame ?? portrait : undefined}
      data-avatar-props={JSON.stringify(shownProps)}
      data-shot={shot}
      style={{ "--avatar-accent": profile.accentColor } as CSSProperties}
      role="img"
      aria-label={appliedFrame?.alt ?? `${profile.name}（${profile.nickname}）虚拟形象`}
    >
      <div className="layered2d-ambient" aria-hidden="true" />
      {!bodyStage && <div className="layered2d-floor-glow" aria-hidden="true" />}
      {v2.configured && (v2.reason || !!pack?.missing.length) && (
        <span className="avatar-resource-notice" role="status">
          {v2.reason ? "分层立绘回退 M1：" + v2.reason : "部分分层立绘缺失：" + pack?.missing.join("、")}
        </span>
      )}
      {bodyStage && (bodyError || rig?.notice) && <span className="avatar-resource-notice" role="status">{bodyError || rig?.notice}</span>}
      {!bodyStage && !v2.workshop && !pack && !v2.pending && previewControls?.dock && createPortal(
        <div className="xiaoxun-preview-link">
          <a className="pilot-audition" href="?xiaoxunPilot=1" target="_blank" rel="noopener"
            title="在新标签页打开动态小寻"><Play size={12} />预览动态小寻</a>
        </div>, previewControls.dock)}
      {(v2.workshop || bodyStage || pack) && previewControls?.dock && createPortal(
        <div className="xiaoxun-pilot-controls" role="group" aria-label="小寻样机">
          {v2.workshop && pack && <span className="pilot-revision" title={bodyStage ? "专注模式使用的脸包" : "脸包版本"}>{bodyStage && "专注脸包 · "}{pack.manifest.revision}</span>}
          {onPreviewSpeech && (
            <button type="button" className="pilot-audition"
              disabled={!previewControls.playing && (!(bodyStage ? rig : pack?.caps.lipSync) || !previewControls.available)}
              data-testid={previewControls.playing ? "xiaoxun-demo-cancel" : "xiaoxun-pilot-preview"}
              onClick={() => previewControls.playing ? onStopPreview?.() : void onPreviewSpeech("这里得再想一下。对，是我漏了。")}>
              {previewControls.playing ? <Square size={12} /> : <Play size={12} />}
              {previewControls.playing ? "打断试听" : "试听口型"}
            </button>
          )}
          {!v2.workshop && !bodyStage && <a className="pilot-import" href="?xiaoxunPilot=1" target="_blank"
            rel="noopener" aria-label="打开小寻工坊" title="打开小寻工坊"><FolderOpen size={15} /></a>}
          {v2.workshop && <label className="pilot-import" title="导入专注模式脸部样机">
            <FolderOpen size={15} aria-hidden="true" />
            <input type="file" multiple {...{ webkitdirectory: "" }}
              aria-label="导入脸部样机文件夹" onChange={event => {
                if (event.target.files?.length) v2.setFolder(Array.from(event.target.files));
                event.target.value = "";
              }} />
          </label>}
        </div>, previewControls.dock)}
      <div className="layered2d-figure-frame">
        {bodyStage ? (
          <BodyStage rig={rig} onFailure={canvasFailed} fallback={fullBody} state={state} actionCue={actionCue} frame={frameId}
            onActionEnd={onActionEnd} reset={bodyPerformance?.reset ?? 0} line={bodyPerformance?.line ?? ""}
            speech={speech} getSpeechTime={getSpeechTime} />
        ) : useCanvas && pack ? (
          <LayerCanvas pack={pack} full={showFullBody} frame={frameId} props={shownProps}
            emotion={scene.emotion ?? effectiveEmotion} emotionIntensity={emotionIntensity}
            speech={speech} getSpeechTime={getSpeechTime} quality={quality} onFailure={v2.fail} />
        ) : image ? (
          <img
            src={image}
            alt=""
            className="layered2d-figure"
            draggable={false}
            onError={() => mark(image, "failed")}
          />
        ) : baselineFailed ? (
          <span className="xiaoxun-stage-placeholder">{profile.nickname}</span>
        ) : null}
      </div>
    </div>
  );
}

export const XiaoxunStageAvatar: AvatarRendererComponent = XiaoxunStage;
