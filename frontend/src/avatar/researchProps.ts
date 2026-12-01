import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { VRMUtils, type VRM, type VRMHumanBoneName } from "@pixiv/three-vrm";
import anchors from "../../../assets/xiaoxun-workshop/3d/vrm-activity-v1/props.json";

const urls = import.meta.glob<string>("../../../assets/xiaoxun-workshop/3d/vrm-activity-v1/*.glb",
    {eager: true, import: "default", query: "?url&no-inline"});

type PropAnchors = Pick<typeof anchors, "version" | "pen"> & { book: Omit<typeof anchors.book,"readPageAngle"> };

async function loadProp(name: "book" | "pen", spec: PropAnchors["pen"]) {
    const url = Object.entries(urls).find(([path]) => path.endsWith("/" + spec.url))?.[1];
    if (!url) return;
    try {
        const {scene} = await new GLTFLoader().loadAsync(url);
        scene.name = "xiaoxun-" + name;
        scene.position.fromArray(spec.position);
        scene.quaternion.fromArray(spec.quaternion).normalize();
        scene.visible = false;
        return scene;
    } catch (error) {
        console.warn("小寻道具加载失败", name, error);
    }
}

export class ResearchProps {
    private readonly page?: THREE.Object3D;
    private readonly pageRest?: THREE.Quaternion;
    private readonly axis: THREE.Vector3;
    private readonly turn = new THREE.Quaternion();

    private constructor(private spec: PropAnchors, readonly book?: THREE.Object3D, readonly pen?: THREE.Object3D) {
        this.axis = new THREE.Vector3().fromArray(spec.book.pageAxis).normalize();
        this.page = book?.getObjectByName(spec.book.pageNode);
        this.pageRest = this.page?.quaternion.clone();
    }
    static async load(spec: PropAnchors = anchors) {
        const [book,pen] = await Promise.all([loadProp("book",spec.book), loadProp("pen",spec.pen)]);
        return new ResearchProps(spec,book,pen);
    }
    attach(vrm: VRM) {
        for (const name of ["book","pen"] as const) {
            const prop = this[name];
            if (prop) vrm.humanoid.getNormalizedBoneNode(this.spec[name].bone as VRMHumanBoneName)?.add(prop);
        }
    }

    get canTurnPage() { return !!this.page; }

    sample(book: number, pen: number, page: number) {
        if (this.book) {
            this.book.visible = book > .004;
            this.book.scale.setScalar(book);
        }
        if (this.pen) {
            this.pen.visible = pen > .004;
            this.pen.scale.setScalar(pen);
        }
        if (this.page && this.pageRest) {
            this.page.quaternion.copy(this.pageRest).multiply(this.turn.setFromAxisAngle(this.axis, page * this.spec.book.pageAngle));
        }
    }
    dispose() {
        for (const object of [this.book,this.pen]) {
            if (!object) continue;
            object.removeFromParent();
            VRMUtils.deepDispose(object);
        }
    }
}
