import { investigationSseTransport } from "./sseTransport";
import type {
  AppMode,
  ChatSendPayload,
  ChatTransport,
  ChatTransportHandlers,
} from "./types";

/**
 * Default chat-mode transport.
 * Currently delegates to /api/chat SSE so casual conversation works out of the box
 * without modifying any backend code. Replace via registerChatModeTransport() once
 * the dedicated casual-chat backend pipeline is introduced.
 */
const defaultChatModeTransport: ChatTransport = {
  id: "chat-mode-via-sse",
  send(
    payload: ChatSendPayload,
    handlers: ChatTransportHandlers,
    signal: AbortSignal,
  ) {
    return investigationSseTransport.send(
      {
        ...payload,
        // Casual chat runs on the standard tier rather than deep research tier.
        modelTier: "normal",
      },
      handlers,
      signal,
    );
  },
};

let activeChatModeTransport: ChatTransport = defaultChatModeTransport;

export function registerChatModeTransport(transport: ChatTransport | null) {
  activeChatModeTransport = transport ?? defaultChatModeTransport;
}

export function getChatTransport(mode: AppMode): ChatTransport {
  return mode === "chat" ? activeChatModeTransport : investigationSseTransport;
}
