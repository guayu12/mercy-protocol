import { API_BASE } from "../api";
import type {
  ChatEvent,
  ChatSendPayload,
  ChatTransport,
  ChatTransportHandlers,
} from "./types";

export async function consumeSseChatStream(
  response: Response,
  handlers: ChatTransportHandlers,
  signal: AbortSignal,
  requireTerminalEvent = false,
): Promise<void> {
  if (!response.body) {
    throw new Error("Chat response did not include a stream.");
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let terminal = false;

  const dispatch = (chunk: string) => {
    const data = chunk
      .split("\n")
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trim())
      .join("\n");
    if (!data || signal.aborted) return;
    try {
      const event = JSON.parse(data) as ChatEvent;
      terminal ||= event.type === "done" || event.type === "error";
      handlers.onEvent(event);
    } catch {
      handlers.onMalformedEvent?.();
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let separator = buffer.indexOf("\n\n");
    while (separator !== -1) {
      dispatch(buffer.slice(0, separator));
      buffer = buffer.slice(separator + 2);
      separator = buffer.indexOf("\n\n");
    }
  }
  buffer += decoder.decode();
  if (buffer.trim()) dispatch(buffer);
  if (requireTerminalEvent && !terminal && !signal.aborted) {
    throw new Error("连接中断，回复尚未结束。可以重试这条消息。");
  }
}

/**
 * Investigation mode SSE transport — preserves the exact /api/chat request body
 * and event protocol without modification.
 */
export const investigationSseTransport: ChatTransport = {
  id: "investigation-sse",
  async send(
    payload: ChatSendPayload,
    handlers: ChatTransportHandlers,
    signal: AbortSignal,
  ) {
    const response = await fetch(`${API_BASE}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal,
      body: JSON.stringify({
        message: payload.message,
        ...(payload.localRequestId ? {local_request_id: payload.localRequestId} : {}),
        mode: payload.mode,
        avatar_action_ids: payload.avatarActionIds,
        persona_id: payload.personaId,
        voice_id: payload.voiceId,
        thread_id: payload.threadId,
        attachments: payload.attachments,
        screen_state: payload.screenState,
        model_tier: payload.modelTier,
        interrupted: payload.interrupted,
      }),
    });
    if (!response.ok) {
      const body = await response.json().catch(() => null);
      const detail: unknown = body?.detail;
      let reason = "";
      if (detail === "this_instance_requires_xiaoxun_chat") {
        reason = "此实例只接受小寻的聊天请求。";
      } else if (detail === "local_chat_requires_text_and_registered_images") {
        reason = "小寻接受 1 至 8000 字的消息，最多可附 20 项已登记的附件。";
      } else if (typeof detail === "string") {
        reason = detail.slice(0, 400);
      } else if (Array.isArray(detail)) {
        reason = detail.slice(0, 3).filter(issue => issue && typeof issue.msg === "string")
          .map(issue => `${Array.isArray(issue.loc) ? issue.loc.slice(1).join(".") : ""} ${issue.msg}`.trim())
          .join("；").slice(0, 400);
      }
      throw new Error(`发送失败（HTTP ${response.status}）${reason ? "：" + reason : "，请稍后重试。"}`);
    }
    await consumeSseChatStream(response, handlers, signal, Boolean(payload.localRequestId));
  },
};
