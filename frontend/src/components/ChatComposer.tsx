import { FileText, Image as ImageIcon, Mic, Send, X } from "lucide-react";
import type { ChangeEvent, KeyboardEvent, RefObject } from "react";
import type { UploadedAttachment } from "../chat/types";

export const COMPANION_INPUT_LIMIT = 8000;

interface ChatComposerProps {
  inputLimit?: number;
  assistantName: string;
  query: string;
  attachments: UploadedAttachment[];
  imageInputAvailable: boolean | null;
  isListening: boolean;
  isLoading: boolean;
  switchingAvatar: boolean;
  placeholder: string;
  fileInputRef: RefObject<HTMLInputElement | null>;
  onFileSelect: (event: ChangeEvent<HTMLInputElement>) => void;
  onRemoveAttachment: (mediaId: string) => void;
  onChange: (event: ChangeEvent<HTMLTextAreaElement>) => void;
  onKeyDown: (event: KeyboardEvent<HTMLTextAreaElement>) => void;
  onMicToggle: () => void;
  onSend: () => void;
  variant?: "investigation" | "chat";
}

export function ChatComposer({
  inputLimit,
  assistantName,
  query,
  attachments,
  imageInputAvailable,
  isListening,
  isLoading,
  switchingAvatar,
  placeholder,
  fileInputRef,
  onFileSelect,
  onRemoveAttachment,
  onChange,
  onKeyDown,
  onMicToggle,
  onSend,
  variant = "investigation",
}: ChatComposerProps) {
  const count = inputLimit ? Array.from(query).length : 0;
  const overLimit = inputLimit !== undefined && count > inputLimit;
  return (
    <div className={`composer-shell ${variant === "chat" ? "is-floating" : ""}`}>
      {attachments.length > 0 && (
        <div className="attachment-list" aria-label="待发送附件">
          {attachments.map((attachment) => (
            <div className="image-preview-chip" key={attachment.media_id}>
              {attachment.kind === "image" && attachment.previewUrl ? (
                <img src={attachment.previewUrl} alt="" />
              ) : attachment.kind === "document" ? (
                <span className="document-chip-icon">
                  <FileText size={14} />
                  文档
                </span>
              ) : (
                <span className="video-chip-icon">视频</span>
              )}
              <span>{attachment.filename}</span>
              <button
                type="button"
                aria-label={`移除${attachment.filename}`}
                onClick={() => onRemoveAttachment(attachment.media_id)}
              >
                <X size={14} />
              </button>
            </div>
          ))}
        </div>
      )}

      {imageInputAvailable === false &&
        attachments.some((attachment) => attachment.kind === "image") && (
          <div className="composer-capability-hint">
            当前对话模型看不到图片内容
          </div>
        )}

      <div id={variant === "investigation" ? "input-bar" : undefined} className="input-bar-box">
        <input
          type="file"
          accept=".jpg,.jpeg,.png,.webp,.gif,.mp4,.webm,.pdf,image/jpeg,image/png,image/webp,image/gif,video/mp4,video/webm,application/pdf"
          multiple
          ref={fileInputRef}
          onChange={onFileSelect}
          hidden
        />
        <button
          className="composer-icon-btn"
          type="button"
          aria-label="上传图片、视频或文档"
          title="上传图片、视频或文档"
          onClick={() => fileInputRef.current?.click()}
        >
          <ImageIcon size={19} />
        </button>
        <textarea
          id={variant === "investigation" ? "chat-input" : "chat-stage-input"}
          className="chat-input-field"
          aria-invalid={overLimit || undefined}
          aria-describedby={inputLimit ? `input-count-${variant}` : undefined}
          value={query}
          rows={1}
          aria-label={`给 ${assistantName} 发送消息`}
          placeholder={isListening ? "正在倾听…" : placeholder}
          onChange={onChange}
          onKeyDown={onKeyDown}
          onInput={(event) => {
            const element = event.currentTarget;
            element.style.height = "auto";
            element.style.height = `${Math.min(element.scrollHeight, 120)}px`;
          }}
        />
        <button
          className={`composer-icon-btn mic-btn ${isListening ? "active" : ""}`}
          type="button"
          aria-label={isListening ? "停止语音输入" : "语音输入"}
          title={isListening ? "停止语音输入" : "语音输入"}
          onClick={onMicToggle}
        >
          <Mic size={19} />
        </button>
        <button
          id={variant === "investigation" ? "send-btn" : undefined}
          className="send-btn-box"
          type="button"
          disabled={switchingAvatar || overLimit || (!query.trim() && attachments.length === 0)}
          onClick={onSend}
        >
          <span>{isLoading ? "发送" : "发送"}</span>
          <Send size={15} />
        </button>
      </div>
      {inputLimit !== undefined && <small id={`input-count-${variant}`}>
        {count} / {inputLimit} 字符{overLimit ? "，超过上限，请缩短后发送。" : ""}
      </small>}
    </div>
  );
}
