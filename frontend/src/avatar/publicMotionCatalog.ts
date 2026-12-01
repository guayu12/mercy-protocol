import catalog from "../../../backend/core/public_motions.json";
import type { AppMode } from "../chat/types";

export const publicCatalog = catalog;
export type PublicAction = keyof typeof catalog;
export const publicIds = Object.keys(catalog) as PublicAction[];
export const publicIdsForMode = (mode: AppMode) => publicIds.filter(id => catalog[id].modes.includes(mode));
export const publicLabels = Object.fromEntries(publicIds.map(id => [id,catalog[id].label])) as Record<PublicAction,string>;
export function showsHands(id: string) {
    return publicIds.some(key => id === key && catalog[key].focusCamera === "hands");
}
