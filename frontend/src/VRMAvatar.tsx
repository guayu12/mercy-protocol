import { useEffect, useRef, useState } from "react";
import { AvatarEngine, type LightingPreset, type Quality } from "./avatar/AvatarEngine";
import { researchActions, type HumanoidActionId } from "./avatar/humanoidActions";
import { DebugPanel } from "./avatar/DebugPanel";
import type { AvatarProfile, AvatarRendererProps } from "./avatar/types";

export type { Viseme, VisemeCue } from "./avatar/lipsync";
export type { AvatarState, Framing, LightingPreset, Quality } from "./avatar/AvatarEngine";
export type { Speech } from "./avatar/types";

// See public/vrm/LICENSE.md for the default model's licence
const DEFAULT_MODEL_URL = "/vrm/avatar.vrm";
const DEBUG_ENABLED = import.meta.env.DEV || new URLSearchParams(location.search).has("debug");
const URL_QUALITY: Quality | null = (() => {
    const q = new URLSearchParams(location.search);
    return q.get("quality") === "high" || q.get("bloom") === "1" ? "high" : null;
})();

interface VRMAvatarProps extends Partial<Omit<AvatarRendererProps, "profile">> {
    profile?: AvatarProfile;
    modelUrl?: string;
    lighting?: LightingPreset;
}

export function VRMAvatar({
    profile,
    modelUrl,
    lighting,
    mode,
    onLoaded,
    speech, actionCue, onActionEnd,
    onReady, onError, loadGeneration, getSpeechTime, onPreviewSpeech, onStopPreview,
    state = "idle",
    quality = "balanced",
    framing = "auto",
}: VRMAvatarProps) {
    const actionEnded = useRef(onActionEnd);
    actionEnded.current = onActionEnd;
    const resolvedUrl = profile ? profile.modelUrl : modelUrl ?? DEFAULT_MODEL_URL;
    const resolvedLighting = profile?.defaultLighting ?? lighting ?? "studio";

    const [error, setError] = useState<string | null>(null);
    const [loadingModel, setLoadingModel] = useState(true);
    const [engine, setEngine] = useState<AvatarEngine | null>(null);
    const [showDebug, setShowDebug] = useState(false);
    const containerRef = useRef<HTMLDivElement>(null);

    const initError = useRef<string | null>(null);
    // Initialize WebGLRenderer once; subsequent model changes hot-swap inside the same engine.
    useEffect(() => {
        const container = containerRef.current;
        if (!container) return;
        let eng: AvatarEngine;
        try {
            eng = new AvatarEngine(container);
            if (DEBUG_ENABLED) (window as unknown as { __avatar?: AvatarEngine }).__avatar = eng;
        } catch (err: any) {
            console.error("[VRM] WebGL init failed:", err);
            setError(String(err?.message || err));
            setLoadingModel(false);
            initError.current = String(err?.message || err);
            return;
        }
        setEngine(eng);
        return () => {
            setEngine(null);
            eng.dispose();
        };
    }, []);

    // Hot-swap VRM model whenever resolvedUrl changes.
    useEffect(() => {
        if (!engine) {
            if (initError.current) onError?.(initError.current);
            return;
        }
        if (!resolvedUrl) {
            const reason = "角色尚未提供 VRM 模型";
            setError(reason);
            setLoadingModel(false);
            onError?.(reason);
            return;
        }
        let cancelled = false;
        setError(null);
        setLoadingModel(true);
        setShowDebug(false);
        engine.load(resolvedUrl, profile?.vrmPresentation).then(() => {
            if (cancelled) return;
            setLoadingModel(false);
            const names = engine.expressionNames.filter(name => engine.vrm?.expressionManager?.getExpression(name)?.binds.length);
            onLoaded?.();
            onReady?.({
                fullBody: true, props: engine.supportedActions.some(id => researchActions.includes(id)),
                supportedActions: engine.supportedActions,
                supportedProps: engine.supportedActions.includes("takeNotes") ? ["book","pen"] : engine.supportedActions.includes("checkSources") ? ["book"] : [],
                danceReady: engine.supportedActions.includes("dance"),
                expressions: names.length > 0,
                lipSync: ["aa","ih","ou","ee","oh"].every(name => names.includes(name)),
            });
        }).catch(err => {
            console.error("[VRM] Load failed:", err);
            if (!cancelled) {
                setError(String(err?.message || err));
                setLoadingModel(false);
                onError?.(String(err?.message || err));
            }
        });
        return () => { cancelled = true; };
    }, [engine, resolvedUrl, loadGeneration, profile?.vrmPresentation]);

    useEffect(() => {
        if (!engine || loadingModel || !actionCue || !profile || !engine.supportedActions.length) return;
        const finish = () => actionEnded.current?.(actionCue.eventId);
        if (!engine.playAction(actionCue.id as HumanoidActionId, finish)) finish();
        return () => engine.stopAction();
    }, [engine, actionCue, loadingModel, profile, mode, loadGeneration]);

    useEffect(() => { engine?.setState(state); }, [engine, state]);

    useEffect(() => {
        if (engine && engine.getLighting() !== resolvedLighting) {
            engine.setLighting(resolvedLighting);
        }
    }, [engine, resolvedLighting]);

    useEffect(() => {
        if (engine && engine.getQuality() !== (URL_QUALITY ?? quality)) {
            engine.setQuality(URL_QUALITY ?? quality);
        }
    }, [engine, quality]);

    useEffect(() => {
        if (engine && engine.getFraming() !== framing) engine.setFraming(framing);
    }, [engine, framing]);

    useEffect(() => {
        if (!engine) return;
        if (speech && getSpeechTime) engine.syncSpeech(speech.visemes, getSpeechTime);
        else engine.stopSpeech();
        return () => engine.stopSpeech();
    }, [engine, speech, getSpeechTime, resolvedUrl, mode]);

    return (
        <div
            ref={containerRef}
            className="absolute inset-0 w-full h-full overflow-hidden"
            data-renderer="vrm"
            data-loading={loadingModel}
            style={{ zIndex: 5 }}
        >
            {error && (
                <div className="avatar-error-banner">
                    <strong>Avatar Error:</strong><br />{error}
                </div>
            )}
            {DEBUG_ENABLED && engine && (
                showDebug
                    ? <DebugPanel engine={engine} onPreviewSpeech={onPreviewSpeech} onStopPreview={onStopPreview} onClose={() => setShowDebug(false)} />
                    : <button className="avatar-debug-toggle" aria-label="打开角色调试面板" title="角色调试"
                        onClick={() => setShowDebug(true)} data-testid="avatar-debug-toggle">DBG</button>
            )}
        </div>
    );
}
