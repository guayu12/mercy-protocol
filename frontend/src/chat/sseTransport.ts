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
): Promise<void> {
  if (!response.body) {
    throw new Error("Chat response did not include a stream.");
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const dispatch = (chunk: string) => {
    const data = chunk
      .split("\n")
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trim())
      .join("\n");
    if (!data || signal.aborted) return;
    try {
      handlers.onEvent(JSON.parse(data) as ChatEvent);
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
      throw new Error(`Chat request failed: ${response.status}`);
    }
    await consumeSseChatStream(response, handlers, signal);
  },
};
