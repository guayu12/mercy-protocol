import { useEffect, useRef, useState } from "react";
import type { AppMode } from "../chat/types";
import { BUILTIN_AVATARS, DEFAULT_AVATAR_ID } from "./registry";
import type { AvatarCapabilities, AvatarProfile } from "./types";

type Selection = { profile: AvatarProfile; mode: AppMode; generation: number; restoring?: boolean; previewOnly?: boolean };

export function useAvatarSelection(initialMode: AppMode, localCompanion = false) {
  const defaultProfile = BUILTIN_AVATARS.find(p => p.id === (localCompanion ? "xiaoxun" : DEFAULT_AVATAR_ID))!;
  const [request, setRequest] = useState<Selection>(() => {
    const params = new URLSearchParams(location.search);
    const preview = params.get("xiaoxunPilot") === "1" || !!params.get("xiaoxunManifest");
    const saved = localCompanion || preview ? "xiaoxun" : localStorage.getItem("mercy.avatarId");
    const profile = BUILTIN_AVATARS.find(p => p.id === saved && p.availability !== "coming-soon")
      ?? defaultProfile;
    return { profile, mode: initialMode, generation: 0, previewOnly: localCompanion || preview };
  });
  const initial = useRef(request);
  const current = useRef(request);
  const committed = useRef<Selection | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [capabilities, setCapabilities] = useState<AvatarCapabilities>();
  const [error, setError] = useState("");

  function begin(profile: AvatarProfile, mode: AppMode, restoring = false) {
    const previous = current.current;
    const next = { profile, mode, generation: previous.generation + 1, restoring,
      previewOnly: restoring ? (committed.current ?? initial.current).previewOnly :
        profile === previous.profile && previous.previewOnly };
    current.current = next;
    setRequest(next);
    setLoaded(false);
    setCapabilities(undefined);
  }

  function select(profile: AvatarProfile, mode: AppMode) {
    if (profile.availability === "coming-soon" || (localCompanion && profile.personaId !== "xiaoxun")) return;
    const pending = current.current;
    if (profile === pending.profile && profile.variants?.[mode] === profile.variants?.[pending.mode] && !error) return;
    setError("");
    begin(profile, mode);
  }

  useEffect(() => {
    // A general build can discover a dedicated pilot from its capabilities response.
    if (localCompanion && current.current.profile.personaId !== "xiaoxun") begin(defaultProfile, initialMode);
  }, [localCompanion, initialMode, defaultProfile]);

  // Callbacks belong to the request that mounted the asset, including during rollback.
  function onReady(caps: AvatarCapabilities) {
    if (current.current !== request) return;
    committed.current = request;
    setLoaded(true);
    setCapabilities(caps);
    if (!localCompanion && !request.previewOnly && request.profile.source === "builtin") localStorage.setItem("mercy.avatarId", request.profile.id);
  }

  function onError(reason: string) {
    if (current.current !== request) return;
    setError(`${request.profile.name} 加载失败：${reason}`);
    setLoaded(false);
    setCapabilities(undefined);
    if (request.restoring) return;
    const previous = committed.current ?? initial.current;
    if (previous.profile !== request.profile ||
        previous.profile.variants?.[previous.mode] !== request.profile.variants?.[request.mode]) {
      begin(previous.profile, previous.mode, true);
    } else if (request.profile !== defaultProfile) {
      begin(defaultProfile, request.mode, true);
    }
  }

  return {
    request, active: committed.current?.profile ?? initial.current.profile, committed,
    loaded, capabilities, error, select, onReady, onError,
  };
}
