import { Check, Trash2, Upload } from "lucide-react";
import { useEffect, useRef, type ChangeEvent } from "react";
import type { AvatarProfile } from "../avatar/types";

interface AvatarSwitcherProps {
  avatars: AvatarProfile[];
  activeId: string;
  onSelect: (id: string) => void;
  onImportVrm?: (file: File) => void;
  onRemoveLocal: (id: string) => void;
  onClose?: () => void;
  variant?: "popover" | "inline";
}

export function AvatarSwitcher({
  avatars,
  activeId,
  onSelect,
  onImportVrm,
  onRemoveLocal,
  onClose,
  variant = "popover",
}: AvatarSwitcherProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const rootRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (variant !== "popover" || !onClose) return;
    const onPointerDown = (event: PointerEvent) => {
      const target = event.target as Node | null;
      if (!target || rootRef.current?.contains(target)) return;
      if ((target as Element).closest?.('[data-testid="avatar-switcher-trigger"]')) return;
      onClose();
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.stopPropagation();
        onClose();
      }
    };
    window.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("keydown", onKeyDown, true);
    return () => {
      window.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown, true);
    };
  }, [onClose, variant]);

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    onImportVrm?.(file);
    onClose?.();
  };

  return (
    <div
      ref={rootRef}
      className={`avatar-switcher ${variant === "popover" ? "is-popover" : "is-inline"}`}
      role={variant === "popover" ? "menu" : "group"}
      aria-label="切换虚拟角色模型"
      data-testid={variant === "popover" ? "avatar-switcher-popover" : "avatar-switcher-inline"}
    >
      {variant === "popover" && (
        <div className="avatar-switcher-head">
          <span>虚拟角色切换</span>
          <span className="avatar-switcher-count">{avatars.length} 个模型</span>
        </div>
      )}

      <div className="avatar-switcher-list">
        {avatars.map((avatar) => {
          const isActive = avatar.id === activeId;
          return (
            <div
              key={avatar.id}
              className={`avatar-option-row ${isActive ? "active" : ""}`}
            >
              <button
                type="button"
                className="avatar-option-btn"
                role={variant === "popover" ? "menuitemradio" : undefined}
                aria-checked={isActive}
                disabled={avatar.availability === "coming-soon"}
                onClick={() => {
                  onSelect(avatar.id);
                  onClose?.();
                }}
                data-testid={`${variant}-avatar-option-${avatar.id}`}
              >
                <span
                  className="avatar-option-thumb"
                  style={{ ["--opt-accent" as string]: avatar.accentColor }}
                >
                  {avatar.thumbnailUrl ? (
                    <img src={avatar.thumbnailUrl} alt="" />
                  ) : (
                    <span>{avatar.nickname.slice(0, 1).toUpperCase()}</span>
                  )}
                </span>
                <span className="avatar-option-info">
                  <span className="avatar-option-title">
                    <strong>{avatar.name}</strong>
                    {!avatar.name.includes(avatar.nickname) && (
                      <small>· {avatar.nickname}</small>
                    )}
                    <em className="avatar-renderer-tag">{avatar.rendererLabel}</em>
                  </span>
                  <span className="avatar-option-tagline">{avatar.availability === "coming-soon" ? "尚未开放" : avatar.tagline}</span>
                </span>
                {isActive && (
                  <span className="avatar-option-check" aria-hidden="true">
                    <Check size={14} />
                  </span>
                )}
              </button>
              {avatar.source === "local" && (
                <button
                  type="button"
                  className="avatar-option-remove"
                  aria-label={`移除本地模型 ${avatar.name}`}
                  title="移除本地模型"
                  onClick={() => onRemoveLocal(avatar.id)}
                >
                  <Trash2 size={13} />
                </button>
              )}
            </div>
          );
        })}
      </div>

      {onImportVrm && <div className="avatar-switcher-footer">
        <input
          ref={fileInputRef}
          type="file"
          accept=".vrm,model/gltf-binary"
          onChange={handleFileChange}
          hidden
        />
        <button
          type="button"
          className="avatar-import-btn"
          onClick={() => fileInputRef.current?.click()}
          data-testid="avatar-import-vrm-btn"
        >
          <Upload size={13} aria-hidden="true" />
          <span>导入本地 .vrm 模型</span>
        </button>
      </div>}
    </div>
  );
}
