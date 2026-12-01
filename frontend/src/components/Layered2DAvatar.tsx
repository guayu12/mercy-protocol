import { AnimatePresence, motion } from "framer-motion";
import { useEffect, useRef, useState } from "react";
import type { AvatarRendererProps } from "../avatar/types";

/**
 * Interactive 2D layered illustration renderer adapter.
 * Proves renderer-agnostic multi-avatar compatibility alongside VRM 3D and serves
 * as a clean, immediately usable preview host for 2D character designs (e.g. 深寻·小寻)
 * until a full Live2D / custom VRM implementation lands.
 */
export function Layered2DAvatar({
  profile,
  onLoaded,
  onReady,
  onError,
  state = "idle",
  framing = "auto",
}: AvatarRendererProps) {
  const [reacting, setReacting] = useState(false);
  const reactTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (reactTimerRef.current !== null) window.clearTimeout(reactTimerRef.current);
    };
  }, []);

  const assets = profile.layered2d;
  const isFullBody = framing === "full-body";
  const imageSrc = isFullBody
    ? assets?.fullBodyUrl ?? profile.thumbnailUrl ?? ""
    : assets?.bustByState[state] ?? assets?.bustDefaultUrl ?? assets?.fullBodyUrl ?? "";

  const handleReact = () => {
    setReacting(true);
    if (reactTimerRef.current !== null) window.clearTimeout(reactTimerRef.current);
    reactTimerRef.current = window.setTimeout(() => {
      setReacting(false);
      reactTimerRef.current = null;
    }, 900);
  };

  return (
    <div
      className={`layered2d-stage ${isFullBody ? "is-full-body" : "is-portrait"} ${reacting ? "is-reacting" : ""}`}
      data-renderer="layered2d"
      data-avatar-state={state}
      style={{ ["--avatar-accent" as string]: profile.accentColor }}
      onClick={handleReact}
      role="img"
      aria-label={`${profile.name}（${profile.nickname}）虚拟形象`}
    >
      <div className="layered2d-ambient" aria-hidden="true" />
      <div className="layered2d-floor-glow" aria-hidden="true" />
      <div className="layered2d-figure-frame">
        <AnimatePresence mode="wait">
          <motion.img
            key={imageSrc}
            src={imageSrc}
            alt={profile.name}
            className="layered2d-figure"
            initial={{ opacity: 0.4, scale: 0.985 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={{ opacity: 0.3 }}
            transition={{ duration: 0.22 }}
            draggable={false}
            onLoad={() => { onLoaded?.(); onReady?.(profile.capabilities); }}
            onError={() => onError?.("角色立绘加载失败")}
          />
        </AnimatePresence>
      </div>
    </div>
  );
}
