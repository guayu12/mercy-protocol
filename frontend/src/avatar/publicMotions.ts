import * as THREE from "three";
import { GLTFLoader, type GLTF } from "three/examples/jsm/loaders/GLTFLoader.js";
import type { VRM, VRMHumanBoneName } from "@pixiv/three-vrm";
import type { Motion } from "./humanoidActions";

import { publicCatalog, publicIds, type PublicAction } from "./publicMotionCatalog";

const sources = new Map<string, Promise<GLTF>>();
const upperBody: VRMHumanBoneName[] = ["spine","chest","upperChest","neck","head",
    "leftShoulder","leftUpperArm","leftLowerArm","leftHand",
    "rightShoulder","rightUpperArm","rightLowerArm","rightHand"];

const lowerBody: VRMHumanBoneName[] = ["hips","leftUpperLeg","leftLowerLeg","leftFoot","leftToes",
    "rightUpperLeg","rightLowerLeg","rightFoot","rightToes"];

// Both converters store local 30 Hz rotations in normalized rest axes. The catalog
// chooses the mask; expressions and speech always remain with the primary rig.
async function bind(vrm: VRM, id: PublicAction): Promise<Motion> {
    const file = publicCatalog[id].file;
    let source = sources.get(file);
    if (!source) {
        source = new GLTFLoader().loadAsync(import.meta.env.BASE_URL + "vrm/motions/" + file)
            .catch(error => { sources.delete(file); throw error; });
        sources.set(file, source);
    }
    const gltf = await source;
    const mapping = gltf.parser.json.extensions?.VRMC_vrm_animation?.humanoid?.humanBones;
    const clip = gltf.animations[0];
    if (!mapping || !clip) throw new Error("VRMA 缺少人形映射或动画");
    const sourceNodes = new Map<VRMHumanBoneName, THREE.Object3D>();
    const scope = publicCatalog[id].bodyScope;
    if (scope !== "upper" && scope !== "full") throw new Error("未知身体范围");
    const bones = scope === "full" ? [...upperBody,...lowerBody] : upperBody;
    for (const name of bones) {
        if (mapping[name]) sourceNodes.set(name, await gltf.parser.getDependency("node", mapping[name].node));
    }

    // Convert the source T-pose limb axes into each target's actual bind pose.
    const basis = new Map<string, THREE.Quaternion>();
    const parent = new Map<string,string>();
    function calibrate(chain: VRMHumanBoneName[]) {
        let srcLength = 0, dstLength = 0;
        for (let i=1; i<chain.length; i++) {
            const from = sourceNodes.get(chain[i])?.position;
            const to = vrm.humanoid.getNormalizedBoneNode(chain[i])?.position;
            if (!from?.lengthSq() || !to?.lengthSq()) throw new Error("缺少动作所需骨骼：" + chain[i]);
            srcLength += from.length();
            dstLength += to.length();
            basis.set(chain[i-1], new THREE.Quaternion().setFromUnitVectors(from.clone().normalize(),to.clone().normalize()));
            parent.set(chain[i],chain[i-1]);
        }
        basis.set(chain[chain.length-1],basis.get(chain[chain.length-2])!);
        return dstLength / srcLength;
    }
    let legScale = 0;
    for (const side of ["left","right"] as const) {
        calibrate([`${side}UpperArm`,`${side}LowerArm`,`${side}Hand`]);
        if (scope === "full") legScale += .5 * calibrate([`${side}UpperLeg`,`${side}LowerLeg`,`${side}Foot`]);
    }
    const rotations: Motion["rotations"] = {};
    const identity = new THREE.Quaternion();
    for (const [name,node] of sourceNodes) {
        if (!vrm.humanoid.getNormalizedBoneNode(name)) continue;
        const track = clip.tracks.find(t => t.name === node.name + ".quaternion");
        if (!track) continue;
        if (node.quaternion.angleTo(identity) > .0001 || track.getValueSize() !== 4 ||
            !track.times.every((t,i) => Math.abs(t-i/30) < .001)) {
            throw new Error("请先转换为标准中立轴、30 Hz 的动作片段");
        }
        const before = basis.get(parent.get(name) ?? "") ?? identity;
        const after = (basis.get(name) ?? identity).clone().invert();
        const q = new THREE.Quaternion();
        rotations[name] = Array.from(track.times,(time,i) => {
            q.fromArray(track.values,4*i).premultiply(before).multiply(after).normalize();
            return [time,q.x,q.y,q.z,q.w];
        });
    }
    if (!rotations.leftUpperArm || !rotations.rightUpperArm || !rotations.leftLowerArm || !rotations.rightLowerArm)
        throw new Error("公共动作缺少双臂旋转轨道");
    const motion: Motion = {duration:clip.duration, rotations, expressions:{}};
    if (scope === "full") {
        const hips = sourceNodes.get("hips");
        if (!hips || !vrm.humanoid.getNormalizedBoneNode("hips") ||
            !["leftUpperLeg","leftLowerLeg","rightUpperLeg","rightLowerLeg"].every(name => rotations[name]))
            throw new Error("全身动作缺少髋腿轨道");
        // The VRMA contains absolute source hip positions. Transfer displacement only.
        const pos = clip.tracks.find(t => t.name === hips.name + ".position");
        if (pos) {
            if (pos.getValueSize() !== 3 || !pos.times.every((t,i) => Math.abs(t-i/30) < .001))
                throw new Error("髋位移采样不兼容");
            const v = new THREE.Vector3();
            motion.hipsTranslation = Array.from(pos.times,(t,i) =>
                [t,...v.fromArray(pos.values,3*i).sub(hips.position).multiplyScalar(legScale).toArray()]);
        }
    }
    return motion;
}

export async function publicMotions(vrm: VRM, ids: readonly PublicAction[] = publicIds) {
    const result: Partial<Record<PublicAction,Motion>> = {};
    await Promise.all(ids.map(async id => {
        try { result[id] = await bind(vrm,id); }
        catch (error) { console.warn("通用动作不可用", id, error); }
    }));
    return result;
}
