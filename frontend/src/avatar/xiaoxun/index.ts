import { createElement } from "react";
import { Layered2DAvatar } from "../../components/Layered2DAvatar";
import type { AvatarRendererComponent } from "../types";
import { XiaoxunStageAvatar } from "./XiaoxunStageAvatar";

export { XiaoxunStageAvatar } from "./XiaoxunStageAvatar";
export {
  createXiaoxunPerformance,
  createXiaoxunSentenceReplay,
  resolveXiaoxunSentenceCue,
  XIAOXUN_M1_CAPABILITIES,
  XIAOXUN_REPLAY_ACTION,
  XIAOXUN_REPLAY_BEATS,
} from "./performance";
export type { XiaoxunSentenceBoundary } from "./performance";

/** Register for layered2d to give Xiaoxun M1 behavior while keeping the generic 2D adapter. */
export const XiaoxunLayered2DAdapter: AvatarRendererComponent = (props) =>
  createElement(props.profile.id === "xiaoxun" ? XiaoxunStageAvatar : Layered2DAvatar, props);
