import * as THREE from "three";
import type { VRM, VRMHumanBoneName } from "@pixiv/three-vrm";
import type { VrmPresentation } from "./AvatarEngine";
import { publicLabels } from "./publicMotionCatalog";
import { publicMotions } from "./publicMotions";
import { ResearchProps } from "./researchProps";


export const actionLabels = {
    ...publicLabels,
    takeNotes: "记笔记", checkSources: "查资料", spin: "转圈圈", doze: "打瞌睡", cheer: "欢呼",
} as const;
export type HumanoidActionId = keyof typeof actionLabels;
export const researchActions: HumanoidActionId[] = ["takeNotes","checkSources"];
export const companionActions = Object.keys(actionLabels) as HumanoidActionId[];

export interface Motion {
    duration: number;
    rotations: Record<string,number[][]>;
    hipsTranslation?: number[][];
    expressions: Record<string,number[][]>;
    props?: number[][];
}
interface Activities { sampleRate: number; motions: Partial<Record<HumanoidActionId,Motion>> }
const gazeNames = ["lookUp","lookDown","lookLeft","lookRight"];

interface BoundTrack { node: THREE.Object3D; keys: number[][]; base: THREE.Quaternion }
interface Take {
    clip: Motion;
    start: number;
    tracks: BoundTrack[];
    hipsBase: THREE.Vector3;
    gaze: boolean;
    autoLook?: boolean;
    end: () => void;
}

/** Normalized Humanoid rotations, sampled at uniform intervals in seconds.
 * Body tracks own only their named joints. The media clock still owns all vowels. */
export class HumanoidActions {
    readonly supported: HumanoidActionId[];
    private take?: Take;
    private readonly qa = new THREE.Quaternion();
    private readonly qb = new THREE.Quaternion();
    private readonly hips: THREE.Object3D | null;

    static async load(vrm: VRM, presentation: VrmPresentation) {
        const approved = typeof presentation.publicMotions === "object" ? presentation.publicMotions : undefined;
        const [common, privatePack] = await Promise.all([
            publicMotions(vrm, approved),
            this.loadStudyPack(presentation).catch(error => {
                console.warn("研究动作资源不可用",error);
                return undefined;
            }),
        ]);
        return new HumanoidActions(vrm, privatePack?.props, {
            sampleRate: privatePack?.data.sampleRate ?? 30,
            motions: {...privatePack?.data.motions, ...common},
        });
    }

    private static async loadStudyPack(presentation: VrmPresentation) {
        const selected = presentation.route1StudyActions;
        if (selected?.length) {
            const [{default: data}, {default: anchors}] = await Promise.all([
                import("../../../assets/xiaoxun-workshop/3d/route1-c4/r2/performance/activities.json"),
                import("../../../assets/xiaoxun-workshop/3d/route1-c4/r2/performance/props.json"),
            ]);
            const motions = Object.fromEntries(selected.map(id => [id, data.motions[id]]));
            return {data: {sampleRate: data.sampleRate, motions}, props: await ResearchProps.load(anchors)};
        }
        if (presentation.humanoidActions) {
            const {default: data} = await import("../../../assets/xiaoxun-workshop/3d/vrm-activity-v1/activities.json");
            return {data, props: await ResearchProps.load()};
        }
    }

    private constructor(private vrm: VRM, private props: ResearchProps | undefined, private data: Activities) {
        this.hips = vrm.humanoid.getNormalizedBoneNode("hips");
        this.supported = companionActions.filter(id => {
            const clip = data.motions[id];
            if (!clip) return false;
            if (id === "takeNotes" && !(props?.book && props.pen)) return false;
            if (id === "checkSources" && !props?.canTurnPage) return false;
            return Object.keys(clip.rotations).every(name => vrm.humanoid.getNormalizedBoneNode(name as VRMHumanBoneName));
        });
    }

    attachProps() { this.props?.attach(this.vrm); }

    start(id: HumanoidActionId, end: () => void) {
        this.stop();
        if (!this.supported.includes(id) || !this.hips) return false;
        const clip = this.data.motions[id]!;
        const tracks = Object.entries(clip.rotations).map(([name,keys]) => {
            const node = this.vrm.humanoid.getNormalizedBoneNode(name as VRMHumanBoneName)!;
            return {node, keys, base: node.quaternion.clone()};
        });
        const gaze = gazeNames.some(name => clip.expressions[name]);
        const look = this.vrm.lookAt;
        this.take = {clip, tracks, gaze, autoLook: look?.autoUpdate, start: performance.now(),
            hipsBase: this.hips.position.clone(), end};
        if (gaze && look) look.autoUpdate = false;
        return true;
    }

    restoreBase() {
        const take = this.take;
        if (!take) return;
        for (const {node,base} of take.tracks) node.quaternion.copy(base);
        this.hips?.position.copy(take.hipsBase);
    }

    apply(now: number) {
        const take = this.take;
        if (!take) return;
        const {clip} = take;
        const seconds = Math.max(0,(now-take.start)/1000);
        if (seconds >= clip.duration) {
            this.finish(take);
            take.end();
            return;
        }
        const frame = seconds * this.data.sampleRate;
        const lo = Math.floor(frame);
        const u = frame-lo;
        function value(track: number[][], component: number) {
            const a = track[Math.min(lo,track.length-1)];
            const b = track[Math.min(lo+1,track.length-1)];
            return THREE.MathUtils.lerp(a[component],b[component],u);
        }
        // Only the brief lead-in/out blends the idle rig. The authored FK remains exact
        // during planted steps and pen contact.
        const weight = Math.min(1,seconds/.14,(clip.duration-seconds)/.14);
        for (const {node,base,keys} of take.tracks) {
            base.copy(node.quaternion);
            this.qa.fromArray(keys[Math.min(lo,keys.length-1)],1);
            this.qb.fromArray(keys[Math.min(lo+1,keys.length-1)],1);
            node.quaternion.slerp(this.qa.slerp(this.qb,u).normalize(),weight);
        }
        if (this.hips && clip.hipsTranslation) this.hips.position.set(
            take.hipsBase.x + value(clip.hipsTranslation,1),
            take.hipsBase.y + value(clip.hipsTranslation,2),
            take.hipsBase.z + value(clip.hipsTranslation,3));
        const em = this.vrm.expressionManager;
        if (em) {
            if (take.gaze) for (const name of gazeNames) em.setValue(name,0);
            for (const [name,keys] of Object.entries(clip.expressions)) {
                const v = value(keys,1);
                if (name === "blink") em.setValue(name,Math.max(v,em.getValue(name) ?? 0));
                else if (gazeNames.includes(name) || name === "rightGrip") em.setValue(name,v);
            }
        }
        if (clip.props) this.props?.sample(value(clip.props,1),value(clip.props,2),value(clip.props,3));
    }

    private finish(take: Take) {
        this.take = undefined;
        this.props?.sample(0,0,0);
        if (take.gaze) {
            for (const name of gazeNames) this.vrm.expressionManager?.setValue(name,0);
            if (this.vrm.lookAt) this.vrm.lookAt.autoUpdate = take.autoLook ?? true;
        }
        for (const name of ["blink","rightGrip"]) {
            if (take.clip.expressions[name]) this.vrm.expressionManager?.setValue(name,0);
        }
    }
    stop() {
        if (!this.take) return;
        this.restoreBase();
        this.finish(this.take);
    }
    dispose() {
        this.stop();
        this.props?.dispose();
    }
}
