import { useEffect, useMemo } from "react";
import type { AppMode } from "../chat/types";
import { getAvatarRenderer } from "../avatar/registry";
import type { AvatarRendererProps } from "../avatar/types";

export function AvatarHost({ profile, mode, variantMode = mode, ...props }: AvatarRendererProps & { variantMode?: AppMode }) {
  const variant = variantMode && profile.variants?.[variantMode];
  const effective = useMemo(() => variant ? { ...profile, ...variant } : profile, [profile, variant]);
  const Renderer = getAvatarRenderer(effective.renderer);
  const error = props.onError;
  useEffect(() => {
    if (!Renderer) error?.(`未注册渲染器：${effective.renderer}`);
  }, [Renderer, effective, error]);

  if (!Renderer) return <div className="avatar-unsupported">未注册渲染器：{effective.renderer}</div>;
  // Keep the VRM canvas across model swaps. A 2D asset load owns its preloader and callbacks.
  const key = effective.renderer === "vrm" ? "vrm" : `${effective.renderer}:${effective.id}:${props.loadGeneration}`;
  return <div key={key} className="avatar-host-layer"><Renderer {...props} profile={effective} mode={mode} /></div>;
}
