import type { AppMode } from "../chat/types";
import { publicIds, publicIdsForMode } from "./publicMotionCatalog";
import { companionActions, researchActions, type HumanoidActionId } from "./humanoidActions";
import type { AvatarCapabilities, AvatarRendererKind } from "./types";

export function vrmMenu(mode: AppMode, supported: readonly string[]): HumanoidActionId[] {
    const privateIds: HumanoidActionId[] = mode === "chat" ? companionActions.filter(id => !publicIds.some(key => key === id)) : researchActions;
    const menu = [...publicIdsForMode(mode), ...privateIds];
    return menu.filter(id => supported.includes(id));
}

export function spokenActions(renderer: AvatarRendererKind, mode: AppMode, caps?: AvatarCapabilities) {
    const supported = caps?.supportedActions ?? [];
    if (renderer === "vrm") return vrmMenu(mode,supported);
    // Fixed three-beat replays and the service-overload sign have independent triggers.
    const candidates = mode === "chat" ? ["listenNod","offerPen","showNotes","pointCondition"]
        : ["pausePen","noticeMissingCondition","correctLine","pointCondition"];
    return candidates.filter(id => supported.includes(id));
}
