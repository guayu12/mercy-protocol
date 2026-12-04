import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import { VRM, VRMLoaderPlugin, VRMUtils, type VRMHumanBoneName } from "@pixiv/three-vrm";
import { VISEMES, visemeTargets, type Viseme, type VisemeCue } from "./lipsync";
import { LOOKS, applyMToonLook, createBackdrop, type LightingPreset } from "./look";

import type { PublicAction } from "./publicMotionCatalog";
import { HumanoidActions, type HumanoidActionId } from "./humanoidActions";

export { LIGHTING_PRESETS, type LightingPreset } from "./look";

export type AvatarState = "idle" | "listening" | "thinking" | "speaking";
export const AVATAR_STATES: AvatarState[] = ["idle", "listening", "thinking", "speaking"];

export type Quality = "low" | "balanced" | "high";
export const QUALITIES: Quality[] = ["low", "balanced", "high"];

/** face: thumbnail head shot; bust: head + shoulders; upper: waist up; full-body: full stage view with dance headroom; auto picks from container size. */
export type Framing = "auto" | "face" | "bust" | "upper" | "study" | "full-body";
export const FRAMINGS: Framing[] = ["auto", "face", "bust", "upper", "full-body"];
const PORTRAIT_FRAMES = {
    face: { viewH: 0.34, viewW: 0.3, faceFromTop: 0.5 },
    bust: { viewH: 0.62, viewW: 0.62, faceFromTop: 0.36 },
    study: { viewH: 1.05, viewW: 0.75, faceFromTop: 0.24 },
    upper: { viewH: 1.05, viewW: 0.75, faceFromTop: 0.24 },
};
/** Vertical/horizontal stage multipliers for full-body framing (headroom, footroom, lateral dance margin). */
const FULL_BODY_STAGE = {
    heightScale: 1.62,
    minWidth: 2.35,
    widthHeightRatio: 1.48,
    verticalLift: 0.065,
    backdropDepth: 3.0,
};

export interface AvatarStats { fps: number; targetFps: number; drawCalls: number; triangles: number; textures: number; geometries: number }

/** Body-language parameters blended per state (radians / normalized offsets). */
interface Pose { lean: number; headTilt: number; headPitch: number; lookX: number; lookY: number; pointerFollow: number }
const POSES: Record<AvatarState, Pose> = {
    idle: { lean: 0, headTilt: 0, headPitch: 0, lookX: 0, lookY: 0, pointerFollow: 1 },
    listening: { lean: 0.06, headTilt: 0.1, headPitch: 0.04, lookX: 0, lookY: 0, pointerFollow: 0.3 },
    thinking: { lean: -0.02, headTilt: -0.08, headPitch: -0.1, lookX: -0.5, lookY: 0.45, pointerFollow: 0 },
    speaking: { lean: 0.03, headTilt: 0, headPitch: 0, lookX: 0, lookY: 0, pointerFollow: 0.4 },
};

export interface VrmPresentation {
    preserveRestArms?: boolean;
    humanoidActions?: boolean;
    route1StudyActions?: readonly ("takeNotes" | "checkSources")[];
    /** A list limits this rig to independently verified public clips. */
    publicMotions?: boolean | readonly PublicAction[];
    /** Omitted for rigs whose facial channels are discovered at runtime. */
    allowedExpressions?: readonly string[];
    /** Horizontal room in the displayed stance (normalized by body height). */
    fullBodyWidthRatio?: number;
}

/** Optional local Lab overlay. Applied after normal animation, before VRM propagation. */
export interface LabPerformance {
    seconds(): number;
    apply(vrm: VRM, camera: THREE.PerspectiveCamera, dt: number): void;
}

export class AvatarEngine {
    private actions?: HumanoidActions;
    private presentation: VrmPresentation = {};
    vrm: VRM | null = null;
    readonly renderer: THREE.WebGLRenderer;
    readonly scene = new THREE.Scene();
    readonly camera = new THREE.PerspectiveCamera(20, 1, 0.1, 30);

    private container: HTMLElement;
    private timer = new THREE.Timer();
    private ro: ResizeObserver;
    private resizeRaf: number | null = null;
    private loadToken = 0;
    private isDisposed = false;
    private face = new THREE.Vector3(0, 1.4, 0);
    private bodyBottomY = 0;
    private bodyTopY = 1.62;
    private bodyCenterX = 0;
    /** -1 for VRM0: rotateVRM0 turns the model 180deg, flipping x/z on normalized bones. */
    private axis = 1;
    private camBase = new THREE.Vector3();
    private camAim = new THREE.Vector3();
    private camBaseTarget = new THREE.Vector3();
    private camAimTarget = new THREE.Vector3();
    private viewH = 1;
    private viewHTarget = 1;
    private backdropOffset = 1.2;
    private backdropOffsetTarget = 1.2;
    private stageFactor = 0;
    private stageFactorTarget = 0;
    private hasCameraInit = false;
    private camLerpActive = false;
    private framing: Framing = "auto";
    private quality: Quality = "balanced";
    private onScreen = true;
    private io: IntersectionObserver;
    private lastFrame = 0;
    private lighting: LightingPreset = "studio";
    private composer: EffectComposer | null = null;
    private bloom: UnrealBloomPass | null = null;
    private backdrop = createBackdrop();
    private lookTarget = new THREE.Object3D();
    private pointer = new THREE.Vector2();
    private lights: THREE.Light[] = [];

    private state: AvatarState = "idle";
    private pose: Pose = { ...POSES.idle };
    private reactUntil = 0;
    private happy = 0;
    private nextBlink = 2;
    private blinkStart = -1;

    private audio?: HTMLAudioElement; // Created only for standalone avatar-lab playback.
    private cues: VisemeCue[] = [];
    private clock: (() => number | null) | null = null;
    private onSpeechEnd: (() => void) | null = null;
    private mouth: Record<Viseme, number> = { aa: 0, ih: 0, ou: 0, ee: 0, oh: 0 };
    private overrides = new Map<string, number>();

    private frames = 0;
    private fpsWindowStart = 0;
    readonly stats: AvatarStats = { fps: 0, targetFps: 30, drawCalls: 0, triangles: 0, textures: 0, geometries: 0 };

    /** Throws if WebGL is unavailable. */
    constructor(container: HTMLElement, private readonly previewPose?: (vrm: VRM, now: number) => void, private readonly labPerformance?: LabPerformance) {
        this.container = container;
        this.renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true, powerPreference: "low-power" });
        this.renderer.info.autoReset = false;
        const s = this.renderer.domElement.style;
        s.position = "absolute"; s.inset = "0"; s.width = "100%"; s.height = "100%";
        container.appendChild(this.renderer.domElement);

        this.scene.add(this.lookTarget);
        this.scene.add(this.backdrop.mesh);
        this.setLighting(this.lighting);
        this.setQuality(this.quality);

        this.ro = new ResizeObserver(this.scheduleResize);
        this.ro.observe(container);
        this.resize();

        window.addEventListener("pointermove", this.onPointerMove);
        this.renderer.domElement.addEventListener("pointerdown", this.react);


        this.timer.connect(document);
        this.io = new IntersectionObserver(([e]) => { this.onScreen = e.isIntersecting; this.updateLoop(); });
        this.io.observe(container);
        document.addEventListener("visibilitychange", this.updateLoop);
        this.updateLoop();
    }

    async load(url: string, presentation: VrmPresentation = {}) {
        const token = ++this.loadToken;
        const loader = new GLTFLoader();
        loader.register(parser => new VRMLoaderPlugin(parser));
        const gltf = await loader.loadAsync(url);
        const vrm = gltf.userData.vrm as VRM | undefined;
        if (!vrm) {
            VRMUtils.deepDispose(gltf.scene);
            throw new Error("Loaded file does not contain a valid VRM model.");
        }
        const actions = (presentation.humanoidActions || presentation.publicMotions || presentation.route1StudyActions?.length)
            && vrm.meta.metaVersion === "1" ? await HumanoidActions.load(vrm, presentation).catch(error => {
            console.warn("小寻动作资源加载失败", error);
            return undefined;
        }) : undefined;
        if (this.isDisposed || token !== this.loadToken) {
            actions?.dispose();
            VRMUtils.deepDispose(vrm.scene);
            return;
        }

        VRMUtils.removeUnnecessaryVertices(gltf.scene);
        VRMUtils.combineSkeletons(gltf.scene);
        VRMUtils.rotateVRM0(vrm);

        this.actions?.dispose();
        this.actions = undefined;
        if (this.vrm) {
            this.scene.remove(this.vrm.scene);
            VRMUtils.deepDispose(this.vrm.scene);
            this.vrm = null;
        }
        this.overrides.clear();
        this.presentation = presentation;
        this.reactUntil = 0;
        this.blinkStart = -1;
        this.nextBlink = this.timer.getElapsed() + 2;
        this.happy = 0;
        this.pose = { ...POSES[this.state] };
        for (const v of VISEMES) this.mouth[v] = 0;

        this.axis = vrm.meta.metaVersion === "0" ? -1 : 1;
        vrm.scene.traverse(o => { o.frustumCulled = false; });
        this.scene.add(vrm.scene);
        if (vrm.lookAt && !this.previewPose && presentation.allowedExpressions === undefined) vrm.lookAt.target = this.lookTarget;
        this.vrm = vrm;

        applyMToonLook(vrm, LOOKS[this.lighting]);
        const head = vrm.humanoid.getNormalizedBoneNode("head");
        vrm.scene.updateMatrixWorld(true);
        if (head) {
            head.getWorldPosition(this.face);
            this.face.y += 0.06;
        }
        const bounds = new THREE.Box3().setFromObject(vrm.scene);
        if (!bounds.isEmpty() && Number.isFinite(bounds.min.y) && bounds.max.y - bounds.min.y > 0.3) {
            this.bodyBottomY = bounds.min.y;
            this.bodyTopY = bounds.max.y;
            this.bodyCenterX = (bounds.min.x + bounds.max.x) * 0.5;
        } else {
            this.bodyBottomY = Math.max(0, this.face.y - 1.45);
            this.bodyTopY = this.face.y + 0.18;
            this.bodyCenterX = this.face.x;
        }
        this.actions = actions;
        actions?.attachProps();
        this.placeLights();
        this.hasCameraInit = false;
        this.camLerpActive = false;
        this.resize();
    }

    // ---- public controls ----

    get supportedActions() { return this.actions?.supported ?? []; }
    playAction(id: HumanoidActionId, end: () => void) { return this.actions?.start(id, end) ?? false; }
    stopAction() { this.actions?.stop(); }

    setState(state: AvatarState) { this.state = state; }
    getState() { return this.state; }

    react = () => { this.reactUntil = this.timer.getElapsed() + 1.6; };

    /** Play audio with a timed viseme track; resolves when playback ends or is interrupted. */
    speak(audioUrl: string, cues: VisemeCue[], onEnd?: () => void) {
        this.stopSpeech();
        this.cues = cues;
        this.onSpeechEnd = onEnd ?? null;
        const audio = this.audio ??= new Audio();
        audio.onended = this.endSpeech;
        audio.src = audioUrl;
        this.clock = () => (!audio.paused && !audio.ended ? audio.currentTime : null);
        audio.play().catch(e => console.warn("[TTS] autoplay blocked:", e));
    }

    /** Drive the mouth from a viseme track on a silent clock (no audio). */
    speakSilent(cues: VisemeCue[], duration: number, onEnd?: () => void) {
        this.stopSpeech();
        this.cues = cues;
        this.onSpeechEnd = onEnd ?? null;
        const t0 = performance.now();
        this.clock = () => {
            const t = (performance.now() - t0) / 1000;
            if (t > duration) { queueMicrotask(this.endSpeech); return null; }
            return t;
        };
    }

    syncSpeech(cues: VisemeCue[], clock: () => number | null) {
        this.stopSpeech();
        this.cues = cues;
        this.clock = clock;
    }

    stopSpeech() {
        this.audio?.pause();
        this.audio?.removeAttribute("src");
        this.cues = [];
        this.clock = null;
        this.onSpeechEnd = null;
    }

    isSpeaking() { return this.clock !== null; }

    get expressionNames(): string[] {
        const allowed = this.presentation.allowedExpressions;
        return this.vrm?.expressionManager?.expressions.map(e => e.expressionName)
            .filter(name => !allowed || allowed.includes(name)) ?? [];
    }

    /** Pin an expression weight (debug); null releases it. */
    setExpressionOverride(name: string, value: number | null) {
        if (value !== null) { this.overrides.set(name, value); return; }
        this.overrides.delete(name);
        this.vrm?.expressionManager?.setValue(name, 0);
    }

    getLighting() { return this.lighting; }
    getQuality() { return this.quality; }
    getFraming() { return this.framing; }

    setLighting(preset: LightingPreset) {
        this.lighting = preset;
        const look = LOOKS[preset];
        for (const l of this.lights) { this.scene.remove(l); l.dispose(); }
        this.lights = [new THREE.HemisphereLight(look.hemi.sky, look.hemi.ground, look.hemi.intensity)];
        for (const spec of look.lights) {
            const l = new THREE.DirectionalLight(spec.color, spec.intensity);
            l.userData.offset = new THREE.Vector3(...spec.pos);
            this.lights.push(l);
        }
        for (const l of this.lights) this.scene.add(l);
        this.placeLights();
        this.renderer.toneMapping = look.toneMapping;
        this.renderer.toneMappingExposure = look.exposure;
        this.backdrop.set(look.backdrop);
        if (this.vrm) applyMToonLook(this.vrm, look);
        this.updateBloom();
    }

    /**
     * low: direct render, 1x pixel ratio, 30 fps always.
     * balanced (default, tablet-friendly): direct render, <=1.5x pixel ratio, 30 fps unless speaking.
     * high: HalfFloat MSAA target + bloom, <=2x pixel ratio, 60 fps always.
     */
    setQuality(quality: Quality) {
        this.quality = quality;
        this.disposeComposer();
        if (quality === "high") {
            this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
            const rt = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 4 });
            const composer = new EffectComposer(this.renderer, rt);
            composer.addPass(new RenderPass(this.scene, this.camera));
            this.bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0, 0, 1);
            composer.addPass(this.bloom);
            composer.addPass(new OutputPass());
            this.composer = composer;
            this.updateBloom();
        } else {
            this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, quality === "low" ? 1 : 1.5));
        }
        this.resize();
    }

    setFraming(framing: Framing) {
        if (this.framing === framing) return;
        const reducedMotion = typeof window !== "undefined"
            && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
        this.framing = framing;
        if (this.hasCameraInit && !reducedMotion) this.camLerpActive = true;
        this.resize();
    }

    dispose() {
        this.actions?.dispose();
        this.actions = undefined;
        this.isDisposed = true;
        this.loadToken++;
        this.renderer.setAnimationLoop(null);
        if (this.resizeRaf !== null) {
            cancelAnimationFrame(this.resizeRaf);
            this.resizeRaf = null;
        }
        this.io.disconnect();
        document.removeEventListener("visibilitychange", this.updateLoop);
        this.stopSpeech();
        if (this.audio) this.audio.onended = null;
        this.timer.dispose();
        this.disposeComposer();
        this.backdrop.mesh.geometry.dispose();
        (this.backdrop.mesh.material as THREE.Material).dispose();
        this.ro.disconnect();
        window.removeEventListener("pointermove", this.onPointerMove);
        this.renderer.domElement.removeEventListener("pointerdown", this.react);
        if (this.vrm) VRMUtils.deepDispose(this.vrm.scene);
        this.renderer.dispose();
        this.renderer.domElement.remove();
    }

    // ---- internals ----

    private endSpeech = () => {
        const cb = this.onSpeechEnd;
        this.cues = [];
        this.clock = null;
        this.onSpeechEnd = null;
        cb?.();
    };

    /** EffectComposer.dispose() only frees its own targets, not the passes' (bloom mips, materials). */
    private disposeComposer() {
        if (!this.composer) return;
        for (const pass of this.composer.passes) pass.dispose();
        this.composer.dispose();
        this.composer = null;
        this.bloom = null;
    }

    /** Render loop only runs while the tab is visible and the canvas is on screen. */
    private updateLoop = () => {
        const run = this.onScreen && !document.hidden;
        this.renderer.setAnimationLoop(run ? this.tick : null);
    };

    private updateBloom() {
        const b = LOOKS[this.lighting].bloom;
        if (!this.bloom) return;
        this.bloom.enabled = !!b;
        if (b) { this.bloom.strength = b.strength; this.bloom.radius = b.radius; this.bloom.threshold = b.threshold; }
    }

    private placeLights() {
        for (const l of this.lights) {
            const off = l.userData.offset as THREE.Vector3 | undefined;
            if (!off || !(l instanceof THREE.DirectionalLight)) continue;
            l.position.copy(this.face).add(off);
            l.target.position.copy(this.face);
            l.target.updateMatrixWorld();
        }
    }

    private scheduleResize = () => {
        if (this.resizeRaf !== null) return;
        this.resizeRaf = requestAnimationFrame(() => {
            this.resizeRaf = null;
            this.resize();
        });
    };

    private resolveFraming(w: number, h: number): Exclude<Framing, "auto"> {
        if (this.framing !== "auto") return this.framing;
        if (h < 160) return "face";
        return w / h >= 0.6 ? "bust" : "upper";
    }

    private updateBackdropLayout() {
        const cam = this.camera;
        const tanV = Math.tan(THREE.MathUtils.degToRad(cam.fov / 2));
        const depth = Math.max(0.5, this.camBase.z - (this.face.z - this.backdropOffset));
        const bh = 2 * depth * tanV * 1.15;
        this.backdrop.mesh.scale.set(bh * cam.aspect, bh, 1);
        this.backdrop.uniforms.uAspect.value = cam.aspect;
        this.backdrop.uniforms.uStage.value = this.stageFactor;
        this.backdrop.mesh.position.set(this.camAim.x, this.camAim.y, this.face.z - this.backdropOffset);
    }

    private resize = () => {
        const w = this.container.clientWidth, h = this.container.clientHeight;
        if (!w || !h) return;
        this.renderer.setSize(w, h, false);
        this.composer?.setPixelRatio(this.renderer.getPixelRatio());
        this.composer?.setSize(w, h);
        const cam = this.camera;
        cam.aspect = w / h;
        cam.updateProjectionMatrix();

        const resolved = this.resolveFraming(w, h);
        const tanV = Math.tan(THREE.MathUtils.degToRad(cam.fov / 2));

        if (resolved === "full-body") {
            const bodyH = Math.max(0.8, this.bodyTopY - this.bodyBottomY);
            const bodyMidY = (this.bodyBottomY + this.bodyTopY) * 0.5;
            const minStageW = Math.max(FULL_BODY_STAGE.minWidth, bodyH * FULL_BODY_STAGE.widthHeightRatio);
            const widthRatio = this.presentation.fullBodyWidthRatio;
            const viewH = widthRatio
                ? 1.10 * Math.max(bodyH, bodyH * widthRatio / cam.aspect)
                : Math.max(bodyH * FULL_BODY_STAGE.heightScale, minStageW / cam.aspect);
            const centerY = widthRatio ? bodyMidY : bodyMidY - FULL_BODY_STAGE.verticalLift * viewH;
            this.viewHTarget = viewH;
            this.camAimTarget.set(this.bodyCenterX, centerY, this.face.z);
            this.camBaseTarget.set(this.bodyCenterX, centerY, this.face.z + viewH / 2 / tanV);
            this.backdropOffsetTarget = FULL_BODY_STAGE.backdropDepth;
            this.stageFactorTarget = 1;
        } else {
            const f = PORTRAIT_FRAMES[resolved];
            const viewH = Math.max(f.viewH, f.viewW / cam.aspect);
            const centerY = this.face.y - (0.5 - f.faceFromTop) * viewH;
            this.viewHTarget = viewH;
            this.camAimTarget.set(this.face.x, centerY, this.face.z);
            this.camBaseTarget.set(this.face.x, centerY + (resolved === "study" ? .22 : 0), this.face.z + viewH / 2 / tanV);
            this.backdropOffsetTarget = 1.2;
            this.stageFactorTarget = 0;
        }

        if (!this.hasCameraInit || !this.camLerpActive) {
            this.camBase.copy(this.camBaseTarget);
            this.camAim.copy(this.camAimTarget);
            this.viewH = this.viewHTarget;
            this.backdropOffset = this.backdropOffsetTarget;
            this.stageFactor = this.stageFactorTarget;
            this.hasCameraInit = true;
        }

        this.updateBackdropLayout();
        this.updateCamera(this.timer.getElapsed());
    };

    private stepCameraTransition(dt: number) {
        if (!this.camLerpActive) return;
        const k = 1 - Math.exp(-9 * dt);
        this.camBase.lerp(this.camBaseTarget, k);
        this.camAim.lerp(this.camAimTarget, k);
        this.viewH += (this.viewHTarget - this.viewH) * k;
        this.backdropOffset += (this.backdropOffsetTarget - this.backdropOffset) * k;
        this.stageFactor += (this.stageFactorTarget - this.stageFactor) * k;
        const settled =
            this.camBase.distanceToSquared(this.camBaseTarget) < 1e-5
            && this.camAim.distanceToSquared(this.camAimTarget) < 1e-5
            && Math.abs(this.viewH - this.viewHTarget) < 1e-3
            && Math.abs(this.stageFactor - this.stageFactorTarget) < 1e-3;
        if (settled) {
            this.camBase.copy(this.camBaseTarget);
            this.camAim.copy(this.camAimTarget);
            this.viewH = this.viewHTarget;
            this.backdropOffset = this.backdropOffsetTarget;
            this.stageFactor = this.stageFactorTarget;
            this.camLerpActive = false;
        }
        this.updateBackdropLayout();
    }

    /** Slow, sub-centimetre drift so the shot breathes without drawing attention. */
    private updateCamera(t: number) {
        const v = this.viewH;
        this.camera.position.set(
            this.camBase.x + Math.sin(t * 0.23) * 0.015 * v,
            this.camBase.y + Math.sin(t * 0.31 + 1) * 0.008 * v,
            this.camBase.z + Math.sin(t * 0.17 + 2) * 0.025 * v,
        );
        this.camera.lookAt(this.camAim);
    }

    private onPointerMove = (e: PointerEvent) => {
        const r = this.container.getBoundingClientRect();
        if (!r.width || !r.height) return;
        this.pointer.set(((e.clientX - r.left) / r.width) * 2 - 1, -(((e.clientY - r.top) / r.height) * 2 - 1));
    };

    private tick = (now: number) => {
        const target = this.quality === "high"
            || (this.quality === "balanced" && (this.state === "speaking" || this.clock || this.camLerpActive)) ? 60 : 30;
        this.stats.targetFps = target;
        // rAF runs at display rate; skip frames to hit the target (small slack for vsync jitter).
        if (target < 60 && now - this.lastFrame < 1000 / target - 4) return;
        this.lastFrame = now;
        this.timer.update(now);
        const dt = Math.min(this.timer.getDelta(), 0.1);
        const t = this.labPerformance?.seconds() ?? this.timer.getElapsed();
        this.renderer.info.reset();
        this.stepCameraTransition(dt);
        this.updateCamera(this.previewPose || this.labPerformance ? 0 : t);
        this.backdrop.uniforms.uTime.value = t;
        if (this.vrm) {
            // A Lab pose owns the rig for the entire take, including the neutral frames.
            if (this.previewPose) this.previewPose(this.vrm, now);
            else {
                this.actions?.restoreBase();
                this.animate(this.vrm, t, dt);
                this.actions?.apply(now);
                this.labPerformance?.apply(this.vrm, this.camera, dt);
            }
            this.vrm.update(dt);
        }
        if (this.composer) this.composer.render(dt);
        else this.renderer.render(this.scene, this.camera);
        this.sampleStats(t);
    };

    private animate(vrm: VRM, t: number, dt: number) {
        const target = POSES[this.state];
        const k = Math.min(1, dt * 4);
        for (const key of Object.keys(this.pose) as (keyof Pose)[]) this.pose[key] += (target[key] - this.pose[key]) * k;
        const pose = this.pose;

        const bone = (name: VRMHumanBoneName) => vrm.humanoid.getNormalizedBoneNode(name);
        const reacting = t < this.reactUntil;
        const talk = this.mouth.aa + this.mouth.oh + this.mouth.ee * 0.6 + this.mouth.ih * 0.4 + this.mouth.ou * 0.5;

        const breath = Math.sin(t * 1.6);
        const s = this.axis;
        if (!this.presentation.preserveRestArms) {
            const lu = bone("leftUpperArm"), ru = bone("rightUpperArm");
            const ll = bone("leftLowerArm"), rl = bone("rightLowerArm");
            if (lu) lu.rotation.set(0, 0, s * (-1.2 - breath * 0.02));
            if (ru) ru.rotation.set(0, 0, s * (1.2 + breath * 0.02));
            if (ll) ll.rotation.set(0, -0.25, 0);
            if (rl) rl.rotation.set(0, 0.25, 0);
        }
        const chest = bone("chest") ?? bone("spine");
        if (chest) chest.rotation.x = s * (breath * 0.015 + pose.lean);
        const spine = bone("spine");
        if (spine) spine.rotation.y = Math.sin(t * 0.5) * 0.04;

        const neck = bone("neck");
        if (neck) {
            const nod = reacting ? Math.sin((this.reactUntil - t) * 7) * 0.08 : Math.sin(t * 0.7) * 0.02;
            neck.rotation.x = s * (nod + pose.headPitch + talk * 0.03);
            neck.rotation.z = s * (Math.sin(t * 0.43) * 0.04 + pose.headTilt);
        }

        const cam = this.camera.position;
        const gazeScale = Math.max(1, this.viewH * 0.65);
        this.lookTarget.position.set(
            cam.x + this.pointer.x * 0.6 * gazeScale * pose.pointerFollow + pose.lookX * gazeScale,
            cam.y + this.pointer.y * 0.4 * gazeScale * pose.pointerFollow + pose.lookY * gazeScale,
            cam.z,
        );

        const em = vrm.expressionManager;
        if (em) {
            const blinkTime = this.timer.getElapsed();
            if (this.blinkStart < 0 && blinkTime > this.nextBlink) this.blinkStart = blinkTime;
            let blink = 0;
            if (this.blinkStart >= 0) {
                const p = (blinkTime - this.blinkStart) / 0.16;
                blink = p < 1 ? Math.sin(p * Math.PI) : 0;
                if (p >= 1) { this.blinkStart = -1; this.nextBlink = blinkTime + 2 + Math.random() * 4; }
            }
            this.happy += ((reacting ? 1 : 0) - this.happy) * Math.min(1, dt * 8);
            const allowed = this.presentation.allowedExpressions;
            if (!allowed || allowed.includes("happy")) em.setValue("happy", this.happy * 0.8);
            if (!allowed || allowed.includes("blink")) em.setValue("blink", Math.max(blink, this.happy * 0.6));

            const at = this.clock?.() ?? null;
            const targets = at !== null ? visemeTargets(this.cues, at) : null;
            for (const v of VISEMES) {
                this.mouth[v] += ((targets ? targets[v] : 0) - this.mouth[v]) * Math.min(1, dt * 30);
                if (!allowed || allowed.includes(v)) em.setValue(v, this.mouth[v]);
            }
            for (const [name, value] of this.overrides) em.setValue(name, value);
        }
    }

    private sampleStats(t: number) {
        this.frames++;
        if (t - this.fpsWindowStart >= 0.5) {
            this.stats.fps = Math.round(this.frames / (t - this.fpsWindowStart));
            this.frames = 0;
            this.fpsWindowStart = t;
        }
        const info = this.renderer.info;
        this.stats.drawCalls = info.render.calls;
        this.stats.triangles = info.render.triangles;
        this.stats.textures = info.memory.textures;
        this.stats.geometries = info.memory.geometries;
    }
}
