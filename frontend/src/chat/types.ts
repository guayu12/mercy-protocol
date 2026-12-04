import type { MediaStageData } from "../Stage";

export type AppMode = "investigation" | "chat";

export type DialogueAttachment = {
  media_id: string;
  kind: "image" | "video" | "document";
  filename: string;
};

export type OutputIdentity = {
  output_id: string;
  turn_id: string;
  thread_id: string;
  task_id: string;
  revision: number;
  control_version: number;
  run_epoch: number;
  result_hash: string;
};

export type DisplayDelivery = OutputIdentity & {
  receipt_key: string;
  corrections: Array<{
    output_id: string;
    questions: Array<{ subject: string; question: string }>;
    facts: { displayed?: object; audio_progress?: object; audio_ended?: object };
  }>;
};

export type AudioDelivery = OutputIdentity & { audio_sha256: string; sentence_id: string };

export type DialogueMessage = {
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
  createdAt: number;
  turnId?: string;
  speakerName?: string;
  delivery?: DisplayDelivery;
  attachments?: DialogueAttachment[];
  interrupted?: boolean;
};

export type UploadedAttachment = {
  media_id: string;
  kind: "image" | "video" | "document";
  mime: string;
  src: string;
  caption: string;
  filename: string;
  previewUrl: string | null;
};

export type ReportSource = {
  number: number;
  title: string;
  url: string;
};

export type Report = {
  report_id: string;
  title: string;
  query: string;
  markdown: string;
  created_at: number;
  complete?: boolean;
  link_policy?: "open" | "sources_only";
  sources?: ReportSource[];
};

export type SpeechSentence = {
  parts?: { id: string; text: string }[];
  partNumber?: number;
  turn_id: string;
  id: string;
  text: string;
};

export type BackendState = "idle" | "thinking" | "working";

export type ChatEvent =
  | ({ type: "chat.audio" } & SpeechSentence)
  | { type: "chat.text"; turn_id: string; text: string; task_pending?: boolean; hidden_turns?: string[]; delivery?: DisplayDelivery }
  | { type: "avatar_action"; turn_id: string; sentence_id: string; action_id: string }
  | { type: "turn"; turn_id: string; preserve_playback?: boolean }
  | { type: "playback.stop"; turn_id: string; reason: "safeword" | "request" }
  | { type: "status"; state: string; label?: string }
  | { type: "tool"; name: string; status: string }
  | ({ type: "speech.sentence" } & SpeechSentence)
  | {
      type: "report.open";
      report_id: string;
      title: string;
      query: string;
      link_policy?: "open" | "sources_only";
      sources?: ReportSource[];
    }
  | { type: "report.delta"; report_id: string; markdown: string }
  | { type: "report.done"; report_id: string }
  | { type: "report.highlight"; report_id: string; anchor: string }
  | ({ type: "stage.show" } & MediaStageData)
  | { type: "stage.clear" }
  | { type: "done"; turn_id: string; spoken_text: string }
  | { type: "error"; message: string; reason?: "service_overload" };

export type ChatScreenState = {
  viewing_report_id: string | null;
  stage_media_ids: string[];
  stage_current_media_id: string | null;
};

export type InterruptedTurn = {
  turn_id: string;
  spoken_sentence_ids: string[];
};

export interface ChatSendPayload {
  localRequestId?: string;
  mode: AppMode;
  avatarActionIds?: string[];
  personaId?: string;
  voiceId?: string;
  message: string;
  threadId: string;
  attachments: string[];
  screenState: ChatScreenState;
  modelTier: "normal" | "max";
  interrupted?: InterruptedTurn;
}

export interface ChatTransportHandlers {
  onEvent: (event: ChatEvent) => void;
  onMalformedEvent?: () => void;
}

/**
 * Decoupled transport contract between UI message flow and backend pipeline.
 * Investigation mode uses /api/chat SSE; chat mode can swap to a dedicated
 * casual-chat pipeline without changing App state or UI rendering.
 */
export interface ChatTransport {
  readonly id: string;
  send(
    payload: ChatSendPayload,
    handlers: ChatTransportHandlers,
    signal: AbortSignal,
  ): Promise<void>;
}
