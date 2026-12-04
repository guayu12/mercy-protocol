import {
  ChevronDown,
  FileText,
  LayoutGrid,
  MessageSquare,
  Settings,
  Sparkles,
  X,
} from "lucide-react";
import { useCallback, useEffect, useLayoutEffect, useRef, useState, type ChangeEvent, type KeyboardEvent, type MouseEvent as ReactMouseEvent } from "react";
import { AnimatePresence, MotionConfig, motion } from "framer-motion";
import { type AvatarState, type Quality, type Speech } from "./VRMAvatar";
import {
  BUILTIN_AVATARS,
  DEFAULT_AVATAR_ID,
  createLocalVrmAvatar,
} from "./avatar/registry";
import type {
  AvatarActionCue,
  AvatarEmotion,
  AvatarProfile,
} from "./avatar/types";
import { XIAOXUN_REPLAY_ACTION, XIAOXUN_REPLAY_BEATS } from "./avatar/xiaoxun";
import { holdFrame, readSpeech, SpeechPlayer, synthesizeLine } from "./avatar/speechPlayer";
import { listeningLine, listeningSpeech } from "./avatar/xiaoxun3d";
import { useAvatarSelection } from "./avatar/useAvatarSelection";
import { Stage, type MediaStageData } from "./Stage";
import { API_BASE } from "./api";
import { ModelSettings, type EditableConfig } from "./ModelSettings";
import { startCompanionVoiceInput } from "./chat/voice-turn";
import { getChatTransport } from "./chat/chatModeTransport";
import type {
  AppMode,
  BackendState,
  ChatEvent,
  DialogueMessage,
  DisplayDelivery,
  Report,
  SpeechSentence,
  UploadedAttachment,
} from "./chat/types";
import { PresentedReply, sendDelivery } from "./chat/PresentedReply";
import { SentenceActions } from "./chat/sentenceActions";
import { showsHands } from "./avatar/publicMotionCatalog";
import { spokenActions, vrmMenu } from "./avatar/actionMenu";
import { actionLabels, researchActions, type HumanoidActionId } from "./avatar/humanoidActions";
import { BODY_ACTIONS, BODY_LABELS, isBodyAction } from "./avatar/xiaoxun/bodyMotion";
import { AvatarHost } from "./components/AvatarHost";
import { AvatarSwitcher } from "./components/AvatarSwitcher";
import { ChatComposer, COMPANION_INPUT_LIMIT } from "./components/ChatComposer";
import { ReportFeed } from "./components/ReportFeed";
import { ReportModal } from "./components/ReportModal";
import "./App.css";

const QUALITY_OPTIONS: { value: Quality; label: string }[] = [
  { value: "low", label: "低" },
  { value: "balanced", label: "中" },
  { value: "high", label: "高" },
];

const MODE_EASE: [number, number, number, number] = [0.22, 1, 0.36, 1];

type LogEntry = {
  ts: number;
  level: string;
  category: string;
  message: string;
};

type CurrentConfig = EditableConfig & {
  services: Array<{
    name: string;
    label: string;
    available: boolean;
    reason?: string | null;
    detail?: string;
  }>;
};

type UsageSnapshot = {
  since: number;
  models: Array<{
    role: string;
    provider: string;
    model: string;
    calls: number;
    failed_calls: number;
    cancelled_calls: number;
    input_tokens: number;
    output_tokens: number;
    reasoning_tokens: number;
    avg_latency_ms: number;
    last_latency_ms: number;
    avg_ttft_ms: number | null;
    last_ttft_ms: number | null;
    avg_tokens_per_sec: number | null;
    last_tokens_per_sec: number | null;
  }>;
};

type RetryInput = { localRequestId?: string; message: string; attachments: UploadedAttachment[] };

type SpeechFetch = {
  controller: AbortController;
  promise: Promise<Speech>;
};

async function requestAudition(id: string, thread: string, signal: AbortSignal, longPortion: boolean) {
  const response = await fetch(`${API_BASE}/api/xiaoxun/audition/${encodeURIComponent(id)}?thread_id=${encodeURIComponent(thread)}`, {
    method: "POST", redirect: "error",
    headers: {"X-Mercy-Audition":"current-sentence", Accept:"application/x-ndjson", "X-Mercy-Tail-Ready":"1",
      ...(longPortion ? {"X-Mercy-Long-Audition":"current-portion"} : {})},
    signal: AbortSignal.any([signal, AbortSignal.timeout(180000)]),
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw Error(typeof error.detail === "string" ? error.detail : "阶跃朗读暂不可用。");
  }
  return response;
}

function longSpeech(text: string) {
  return Array.from(text).length > 120 || new TextEncoder().encode(text).length > 360;
}

function makeId(prefix: string) {
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

function timeLabel(timestamp?: number) {
  if (!timestamp) return "";
  const date = new Date(timestamp < 1e12 ? timestamp * 1000 : timestamp);
  return date.toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit" });
}

function compactTokenCount(value: number) {
  if (value < 1000) return String(value);
  const precision = value >= 100_000 ? 0 : 1;
  return `${(value / 1000).toFixed(precision).replace(/\.0$/, "")}k`;
}

function formatMilliseconds(value: number | null) {
  return value === null ? "—" : `${Math.round(value)} ms`;
}

function formatTokenRate(value: number | null) {
  return value === null ? "—" : `${value.toFixed(1)} tok/s`;
}

const usageRoleLabels: Record<string, string> = {
  conversation: "对话",
  report: "写报告",
  research: "调查",
  research_max: "深度调查",
  vision: "看图",
  video: "视频",
  document: "文档",
};

function stripMarkdown(value: string) {
  return value
    .replace(/!\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/`+/g, "")
    .replace(/\*\*|__|~~|\*|_/g, "")
    .replace(/^\s{0,3}#{1,6}\s*/, "")
    .replace(/^\s*>\s?/, "")
    .replace(/^\s*(?:[-+*]|\d+[.)])\s+/, "")
    .replace(/<[^>]*>/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

function reportSummary(markdown: string, title: string) {
  const lines = markdown.split(/\r?\n/);
  const tableLines = new Set<number>();
  const separator = /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$/;
  for (let index = 0; index < lines.length; index += 1) {
    if (!separator.test(lines[index])) continue;
    tableLines.add(index);
    for (let row = index - 1; row >= 0 && lines[row].includes("|"); row -= 1) tableLines.add(row);
    for (let row = index + 1; row < lines.length && lines[row].includes("|"); row += 1) tableLines.add(row);
  }

  const normalizedTitle = stripMarkdown(title).toLocaleLowerCase();
  let fence: { character: string; length: number } | null = null;
  let hasCode = false;
  let hasTable = tableLines.size > 0;
  let prose = "";
  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index];
    const fenceMatch = line.match(/^\s*(`{3,}|~{3,})/);
    if (fence) {
      if (
        fenceMatch &&
        fenceMatch[1][0] === fence.character &&
        fenceMatch[1].length >= fence.length
      ) {
        fence = null;
      }
      continue;
    }
    if (fenceMatch) {
      fence = { character: fenceMatch[1][0], length: fenceMatch[1].length };
      hasCode = true;
      continue;
    }
    if (tableLines.has(index)) continue;
    const cleanLine = stripMarkdown(line);
    if (!cleanLine) continue;
    const heading = line.match(/^\s{0,3}#{1,6}\s+/);
    if (heading && cleanLine.toLocaleLowerCase() === normalizedTitle) continue;
    prose = cleanLine;
    break;
  }

  if (prose) {
    const characters = Array.from(prose);
    return characters.length > 64 ? `${characters.slice(0, 63).join("")}…` : prose;
  }
  const fallback = [];
  if (hasTable) fallback.push("含表格");
  if (hasCode) fallback.push("含代码");
  return fallback.join(" · ");
}

function isAbortError(error: unknown) {
  return error instanceof Error && error.name === "AbortError";
}

export interface DialogueObserver {
  state(state: AvatarState, speech: Speech | null, clock: () => number | null): void;
  beforeVoice(signal: AbortSignal): Promise<void>;
  interrupt(): void;
}

export function App({ dialogueObserver }: { dialogueObserver?: DialogueObserver } = {}) {
  const [sessionId] = useState(() => {
    const saved = localStorage.getItem("mercy.threadId");
    if (saved) return saved;
    const id = makeId("mp");
    localStorage.setItem("mercy.threadId", id);
    return id;
  });
  const [query, setQuery] = useState("");
  const [attachments, setAttachments] = useState<UploadedAttachment[]>([]);
  const [stage, setStage] = useState<MediaStageData | null>(null);
  const [stageCurrentMediaId, setStageCurrentMediaId] = useState<string | null>(null);
  const [isReportExpanded, setIsReportExpanded] = useState(false);
  const [viewportWidth, setViewportWidth] = useState(() => window.innerWidth);
  const isNarrow = viewportWidth <= 1100;
  const [localCompanion, setLocalCompanion] = useState(import.meta.env.VITE_XIAOXUN_LOCAL === "1");
  const writtenTurn = useRef<string | null>(null);
  const [stepEnabled, setStepEnabled] = useState(false);
  const [unconfirmedTurn, setUnconfirmedTurn] = useState<string | null>(null);
  const [audition, setAudition] = useState<SpeechSentence | null>(null);
  const [nextPart, setNextPart] = useState(0);
  type VoiceMode = "step" | "local" | "off";
  const longConsent = localStorage.getItem("mercy.stepLongConsent." + sessionId) === "1";
  const stepConsent = localStorage.getItem("mercy.stepConsent." + sessionId) === "1";
  const [voiceMode, setVoiceMode] = useState<VoiceMode>("local");
  const voiceModeRef = useRef<VoiceMode>("local");
  const [localAsr, setLocalAsr] = useState(false);
  const voiceInput = useRef<ReturnType<typeof startCompanionVoiceInput> | null>(null);
  const [isListening, setIsListening] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [isAudioPlaying, setIsAudioPlaying] = useState(false);
  const [hasQueuedSpeech, setHasQueuedSpeech] = useState(false);
  const [speech, setSpeech] = useState<Speech | null>(null);
  const [caption, setCaption] = useState<{ source: "chat" | "performance"; text: string } | null>(null);
  const subtitle = caption?.text ?? "";
  const clearPerformanceCaption = useCallback(() => {
    setCaption(current => current?.source === "performance" ? null : current);
  }, []);
  const [backendState, setBackendState] = useState<BackendState>("idle");
  const [workingLabel, setWorkingLabel] = useState("");
  const [backendConnected, setBackendConnected] = useState(false);
  const [maxTierAvailable, setMaxTierAvailable] = useState(false);
  const [imageInputAvailable, setImageInputAvailable] = useState<boolean | null>(null);
  const [deepMode, setDeepMode] = useState(false);
  const [leftExpanded, setLeftExpanded] = useState(false);
  const [avatarQuality, setAvatarQuality] = useState<Quality>(() => {
    const saved = localStorage.getItem("mercy.avatarQuality");
    return saved === "low" || saved === "high" ? saved : "balanced";
  });
  const [currentConfig, setCurrentConfig] = useState<CurrentConfig | null>(null);
  const [configVersion, setConfigVersion] = useState(0);
  const [configUnavailable, setConfigUnavailable] = useState(false);
  const [usageSnapshot, setUsageSnapshot] = useState<UsageSnapshot | null>(null);
  const [statsUnavailable, setStatsUnavailable] = useState(false);
  const [logsExpanded, setLogsExpanded] = useState(false);
  const [clock, setClock] = useState("");
  const [reports, setReports] = useState<Report[]>([]);
  const [pendingReportHighlight, setPendingReportHighlight] = useState<{
    reportId: string;
    anchor: string;
    nonce: number;
  } | null>(null);
  const [retry, setRetry] = useState<{ noticeId: string; input: RetryInput } | null>(null);
  const [messages, setMessages] = useState<DialogueMessage[]>([]);
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [hasUnreadReports, setHasUnreadReports] = useState(false);
  const [appMode, setAppMode] = useState<AppMode>(() =>
    localCompanion || new URLSearchParams(location.search).get("xiaoxunPilot") === "1"
      || sessionStorage.getItem("mercy.appMode") === "chat" ? "chat" : "investigation");
  const selection = useAvatarSelection(appMode, localCompanion);
  const isAvatarLoaded = selection.loaded;
  const [avatars, setAvatars] = useState<AvatarProfile[]>(() => [...BUILTIN_AVATARS]);
  const availableAvatars = localCompanion ? avatars.filter(avatar => avatar.personaId === "xiaoxun") : avatars;
  const [avatarSwitcherOpen, setAvatarSwitcherOpen] = useState(false);
  const [bodyReset, setBodyReset] = useState(0);
  const [avatarActionCue, setAvatarActionCue] = useState<AvatarActionCue | null>(null);
  const [avatarEmotion, setAvatarEmotion] = useState<AvatarEmotion | undefined>(undefined);
  const [previewDock, setPreviewDock] = useState<HTMLDivElement | null>(null);
  const [importedFaceFolder, setImportedFaceFolder] = useState<File[]>();
  const [reportModalOpen, setReportModalOpen] = useState(false);
  const [historyPreference, setChatHistoryOpen] = useState<boolean>();
  const compactBodyStage = viewportWidth <= 600 && appMode === "chat" && selection.active.personaId === "xiaoxun";
  const chatHistoryOpen = historyPreference ?? (messages.length > 0 && !compactBodyStage);

  const activeAvatar = selection.active;
  const switchingAvatar = selection.request.profile !== activeAvatar && !isAvatarLoaded;
  const supportedActions = selection.capabilities?.supportedActions ?? [];
  const renderer = activeAvatar.variants?.[appMode]?.renderer ?? activeAvatar.renderer;
  const ids = isAvatarLoaded && !switchingAvatar ? spokenActions(renderer,appMode,selection.capabilities) : [];
  const liveActionIds = useRef(ids);
  liveActionIds.current = ids;
  const sentenceActions = useRef<SentenceActions | null>(null);
  const missingFrames = selection.capabilities?.missingFrames ?? [];
  const canRaiseSign = useRef(false);
  canRaiseSign.current = isAvatarLoaded && supportedActions.includes("raiseWaitSign");
  const [performing, setPerforming] = useState<"preview" | "replay" | null>(null);
  const [listeningAfterCancel, setListeningAfterCancel] = useState(false);
  const [performanceNotice, setPerformanceNotice] = useState("");
  const [player] = useState(() => new SpeechPlayer());
  const performanceRun = useRef<AbortController | null>(null);
  const quietResearchTurn = useRef(false);
  const audibleSentence = useRef<SpeechSentence | null>(null);
  const chatPlayback = useRef<AbortController | null>(null);
  const assistantName = activeAvatar.nickname || activeAvatar.name;

  const localVrmUrlsRef = useRef(new Set<string>());
  useEffect(() => {
    const urls = localVrmUrlsRef.current;
    return () => {
      urls.forEach((url) => URL.revokeObjectURL(url));
      urls.clear();
    };
  }, []);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const reportListRef = useRef<HTMLDivElement>(null);
  const dialogueListRef = useRef<HTMLDivElement>(null);
  const chatDialogueListRef = useRef<HTMLDivElement>(null);
  const appModeRef = useRef<AppMode>(appMode);
  const logFeedRef = useRef<HTMLDivElement>(null);
  const drawerCloseRef = useRef<HTMLButtonElement>(null);
  const drawerOpenerRef = useRef<HTMLButtonElement | null>(null);
  const subtitleTextRef = useRef<HTMLDivElement>(null);
  const reportAtBottomRef = useRef(true);
  const shouldFollowReportRef = useRef(false);
  const viewingReportIdRef = useRef<string | null>(null);
  const sessionRestoredRef = useRef(false);
  const requestControllerRef = useRef<AbortController | null>(null);
  const activeTurnIdRef = useRef<string | null>(null);
  const pendingInterruptedRef = useRef<{ turn_id: string; spoken_sentence_ids: string[] } | null>(null);
  const sentenceTextRef = useRef(new Map<string, string>());
  const spokenSentenceIdsRef = useRef(new Map<string, string[]>());
  const speechQueueRef = useRef<SpeechSentence[]>([]);
  const speechCacheRef = useRef(new Map<string, Speech>());
  const speechFetchesRef = useRef(new Map<string, SpeechFetch>());
  const speechFailuresRef = useRef(new Set<string>());
  const isPumpingRef = useRef(false);
  const audioEpochRef = useRef(0);
  const highlightTimersRef = useRef(
    new Map<string, { timer: number; target: HTMLElement }>(),
  );
  const reportHighlightNonceRef = useRef(0);

  const addSystemNotice = useCallback((content: string) => {
    const id = makeId("notice");
    setMessages((previous) => [
      ...previous,
      { id, role: "system", content, createdAt: Date.now() },
    ]);
    return id;
  }, []);

  const getSpeechAudio = useCallback((sentenceId: string) => {
    const cached = speechCacheRef.current.get(sentenceId);
    if (cached) return Promise.resolve(cached);

    const activeFetch = speechFetchesRef.current.get(sentenceId);
    if (activeFetch) return activeFetch.promise;

    const controller = new AbortController();
    const response = fetch(
      `${API_BASE}/api/speech/${encodeURIComponent(sentenceId)}`,
      {redirect:"error", signal: AbortSignal.any([controller.signal, AbortSignal.timeout(65000)])},
    );
    const promise = response.then(readSpeech)
      .then((audio) => {
        if (controller.signal.aborted) {
          URL.revokeObjectURL(audio.audioUrl);
          throw new DOMException("Aborted", "AbortError");
        }
        speechCacheRef.current.set(sentenceId, audio);
        return audio;
      })
      .catch((error: unknown) => {
        if (!isAbortError(error)) speechFailuresRef.current.add(sentenceId);
        throw error;
      })
      .finally(() => {
        if (speechFetchesRef.current.get(sentenceId)?.controller === controller) {
          speechFetchesRef.current.delete(sentenceId);
        }
      });

    speechFetchesRef.current.set(sentenceId, { controller, promise });
    return promise;
  }, []);

  const prefetchNextSentence = useCallback(() => {
    if (voiceModeRef.current !== "local") return;
    const next = speechQueueRef.current[0];
    if (!next || speechFailuresRef.current.has(next.id)) return;
    void getSpeechAudio(next.id).catch(() => undefined);
  }, [getSpeechAudio]);

  const cancelAvatarAction = useCallback(() => {
    dialogueObserver?.interrupt();
    quietResearchTurn.current = false;
    sentenceActions.current = null;
    setBodyReset(value => value + 1);
    const interrupted = performanceRun.current;
    if (interrupted) {
      setListeningAfterCancel(true);
      interrupted.abort();
      performanceRun.current = null;
      setSpeech(null);
      setIsAudioPlaying(false);
    }
    setPerforming(null);
    clearPerformanceCaption();
    setAvatarActionCue(null);
    setAvatarEmotion(undefined);
    setPerformanceNotice("");
    return Boolean(interrupted);
  }, [clearPerformanceCaption, dialogueObserver]);

  const pumpSpeechQueue = useCallback(async () => {
    if (isPumpingRef.current) return;
    isPumpingRef.current = true;
    const epoch = audioEpochRef.current;
    const controller = new AbortController();
    chatPlayback.current = controller;
    try {
      while (!controller.signal.aborted) {
        const sentence = speechQueueRef.current.shift();
        if (!sentence) break;
        if (!localCompanion) setCaption({ source: "chat", text: sentence.text });
        const motion = sentenceActions.current;
        let owned: Speech | undefined;
        try {
          if (speechFailuresRef.current.delete(sentence.id)) throw new Error("语音预取失败");
          const authorize = () => fetch(
            `${API_BASE}/api/speech/${encodeURIComponent(sentence.id)}?thread_id=${encodeURIComponent(sessionId)}`,
            { method: "HEAD", cache: "no-store", signal: controller.signal },
          );
          const started = () => {
            audibleSentence.current = sentence;
            setIsAudioPlaying(true);
            if (sentenceActions.current === motion) motion?.start(sentence.turn_id, sentence.id);
          };
          // Negotiate only for the already-authorized portion; consume either response on the same POST.
          const direct = localCompanion && voiceModeRef.current === "step"
            ? await requestAudition(sentence.id, sessionId, controller.signal, longSpeech(sentence.text)) : undefined;
          if (dialogueObserver) await dialogueObserver.beforeVoice(controller.signal);
          if (direct?.headers.get("Content-Type")?.split(";")[0].trim().toLowerCase() === "application/x-ndjson") {
            const terminal = await player.playStream(direct, controller.signal, {
              authorize,
              started: () => { setCaption({source:"chat",text:sentence.text}); started(); },
              receipt: (delivery, key, stage, position_ms) => {
                if (delivery.turn_id === sentence.turn_id && delivery.thread_id === sessionId && delivery.sentence_id === sentence.id)
                  sendDelivery({...delivery, stage, position_ms, receipt_key:key});
              },
            });
            if (terminal === "unconfirmed") {
              if (!controller.signal.aborted && activeTurnIdRef.current === sentence.turn_id) {
                setUnconfirmedTurn(sentence.turn_id);
                if (sentence.partNumber !== undefined) setNextPart(sentence.partNumber + 1);
              }
              continue;
            }
          } else {
            const audio = direct ? await readSpeech(direct) : await getSpeechAudio(sentence.id);
            controller.signal.throwIfAborted();
            speechCacheRef.current.delete(sentence.id);
            owned = audio;
            let playbackKey: string | null = null;
            if (localCompanion) {
              const current = await authorize();
              controller.signal.throwIfAborted();
              if (!current.ok) continue;
              playbackKey = current.headers.get("X-Mercy-Playback-Key");
              setCaption({source:"chat",text:sentence.text});
            }
            setSpeech(audio);
            prefetchNextSentence();
            await player.play(audio, controller.signal, started, (stage, position_ms) => {
              if (audio.delivery && playbackKey)
                sendDelivery({...audio.delivery, stage, position_ms, receipt_key: playbackKey});
            }, direct ? "step" : undefined);
          }
          if (controller.signal.aborted) return;
          if (sentence.partNumber !== undefined && activeTurnIdRef.current === sentence.turn_id) setNextPart(sentence.partNumber + 1);
          const spoken = spokenSentenceIdsRef.current.get(sentence.turn_id) ?? [];
          if (!spoken.includes(sentence.id)) spoken.push(sentence.id);
          spokenSentenceIdsRef.current.set(sentence.turn_id, spoken);
        } catch (error) {
          if (controller.signal.aborted) return;
          speechFailuresRef.current.delete(sentence.id);
          addSystemNotice(voiceModeRef.current === "step" && error instanceof Error
            ? error.message + " 已保留文字。" : "本句语音不可用，已保留字幕。");
        } finally {
          if (audibleSentence.current === sentence) audibleSentence.current = null;
          motion?.end(sentence.turn_id,sentence.id);
          setAvatarActionCue(cue => cue?.turnId === sentence.turn_id && cue.sentenceId === sentence.id ? null : cue);
          if (owned) URL.revokeObjectURL(owned.audioUrl);
        }
      }
    } finally {
      if (epoch === audioEpochRef.current) {
        chatPlayback.current = null;
        isPumpingRef.current = false;
        setSpeech(null);
        setIsAudioPlaying(false);
        setHasQueuedSpeech(false);
        if (!requestControllerRef.current) activeTurnIdRef.current = null;
      }
    }
  }, [getSpeechAudio, prefetchNextSentence, player, addSystemNotice, dialogueObserver, localCompanion, sessionId]);

  const enqueueSentence = useCallback((sentence: SpeechSentence) => {
    setListeningAfterCancel(false);
    sentenceTextRef.current.set(sentence.id, sentence.text);
    speechQueueRef.current.push(sentence);
    setHasQueuedSpeech(true);
    if (isPumpingRef.current) prefetchNextSentence();
    else void pumpSpeechQueue();
  }, [prefetchNextSentence, pumpSpeechQueue]);

  const readPortion = useCallback((sentence: SpeechSentence, index: number) => {
    const part = voiceModeRef.current === "step" ? sentence.parts?.[index] : undefined;
    enqueueSentence(part ? { ...part, turn_id: sentence.turn_id, partNumber: index } : sentence);
  }, [enqueueSentence]);

  const mutedRequest = useRef<AbortController | null>(null);
  const stopChatAudio = useCallback((preserveAudible = false) => {
    setAudition(null);
    for (const request of speechFetchesRef.current.values()) request.controller.abort();
    speechFetchesRef.current.clear();
    for (const audio of speechCacheRef.current.values()) URL.revokeObjectURL(audio.audioUrl);
    speechCacheRef.current.clear();
    speechFailuresRef.current.clear();
    speechQueueRef.current = [];
    if (preserveAudible && audibleSentence.current) return;
    audibleSentence.current = null;
    chatPlayback.current?.abort();
    chatPlayback.current = null;
    audioEpochRef.current += 1;
    isPumpingRef.current = false;
    setSpeech(null);
    setIsAudioPlaying(false);
    setHasQueuedSpeech(false);
  }, []);

  function changeVoiceMode(mode: VoiceMode) {
    if (mode === "step" && !stepConsent) return;
    stopChatAudio();
    setAudition(audition);
    voiceModeRef.current = mode;
    setVoiceMode(mode);
    localStorage.setItem("mercy.voiceMode." + sessionId, mode);
  }

  const interruptActiveTurn = useCallback(() => {
    cancelAvatarAction();
    const turnId = activeTurnIdRef.current;
    const hasActiveWork =
      Boolean(turnId) ||
      Boolean(requestControllerRef.current) ||
      speechQueueRef.current.length > 0 ||
      isPumpingRef.current;
    if (!hasActiveWork) return;

    if (turnId) {
      const spokenIds = [...(spokenSentenceIdsRef.current.get(turnId) ?? [])];
      pendingInterruptedRef.current = { turn_id: turnId, spoken_sentence_ids: spokenIds };
      const spokenText = spokenIds.map((id) => sentenceTextRef.current.get(id) ?? "").join("");
      const keepWritten = writtenTurn.current === turnId;
      if (keepWritten) setCaption(null);
      setMessages((previous) =>
        previous.map((message) =>
          !keepWritten && message.turnId === turnId
            ? { ...message, content: spokenText, interrupted: true }
            : message,
        ),
      );
    }

    requestControllerRef.current?.abort();
    requestControllerRef.current = null;
    stopChatAudio();
    activeTurnIdRef.current = null;
    setSpeech(null);
    setIsAudioPlaying(false);
    setHasQueuedSpeech(false);
    setIsLoading(false);
    setBackendState("idle");
    setAvatarActionCue(null);
    setAvatarEmotion(undefined);
  }, [cancelAvatarAction, stopChatAudio]);

  useEffect(() => {
    window.addEventListener("pagehide", interruptActiveTurn);
    return () => window.removeEventListener("pagehide", interruptActiveTurn);
  }, [interruptActiveTurn]);

  useEffect(() => {
    const updateClock = () =>
      setClock(new Date().toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit", hour12: false }));
    updateClock();
    const timer = window.setInterval(updateClock, 1000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    const updateWidth = () => setViewportWidth(window.innerWidth);
    window.addEventListener("resize", updateWidth);
    return () => window.removeEventListener("resize", updateWidth);
  }, []);

  useEffect(() => {
    const eventSource = new EventSource(`${API_BASE}/api/logs`);
    eventSource.onopen = () => setBackendConnected(true);
    eventSource.onerror = () => setBackendConnected(false);
    eventSource.onmessage = (event) => {
      try {
        const entry = JSON.parse(event.data) as LogEntry;
        setLogs((previous) => [...previous, entry].slice(-300));
      } catch {
        // Ignore malformed log entries and keep the live connection.
      }
    };
    return () => eventSource.close();
  }, []);

  useEffect(() => {
    if (!backendConnected) {
      setMaxTierAvailable(false);
      setImageInputAvailable(null);
      return;
    }
    const controller = new AbortController();
    fetch(`${API_BASE}/api/capabilities?thread_id=${encodeURIComponent(sessionId)}`, { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) throw new Error(`Capabilities request failed: ${response.status}`);
        return (await response.json()) as {
          xiaoxun_local?: boolean;
          xiaoxun_asr?: boolean;
          step_audition?: boolean;
          max_tier?: boolean;
          image_input?: boolean;
        };
      })
      .then((capabilities) => {
        setLocalCompanion(capabilities.xiaoxun_local === true);
        setLocalAsr(capabilities.xiaoxun_asr === true);
        const allowed = capabilities.step_audition === true;
        setStepEnabled(allowed);
        const saved = localStorage.getItem("mercy.voiceMode." + sessionId);
        const mode = allowed && saved === "off" ? "off"
          : allowed && stepConsent && saved !== "local" ? "step" : "local";
        voiceModeRef.current = mode;
        setVoiceMode(mode);
        const available = capabilities.max_tier === true;
        setMaxTierAvailable(available);
        setImageInputAvailable(capabilities.image_input === true);
        if (!available) setDeepMode(false);
      })
      .catch(() => undefined);
    return () => controller.abort();
  }, [backendConnected, configVersion, sessionId]);

  useEffect(() => {
    if (!backendConnected || sessionRestoredRef.current) return;
    const controller = new AbortController();
    fetch(`${API_BASE}/api/session/${encodeURIComponent(sessionId)}`, { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) {
          addSystemNotice("无法恢复本地会话记录。");
          return null;
        }
        return (await response.json()) as {
          reports?: Report[];
          stage?: MediaStageData | null;
          utterances?: Array<{
            id: number;
            turn_id: string;
            role: "user" | "assistant";
            text: string;
            attachments?: Array<{
              media_id: string;
              kind: "image" | "video" | "document";
              filename: string;
            }>;
            interrupted?: boolean;
            created_at: number;
          }>;
        };
      })
      .then((session) => {
        if (!session || controller.signal.aborted) return;
        sessionRestoredRef.current = true;
        const restoredReports = (session.reports ?? []).map((report) => ({
          ...report,
          complete: true,
          link_policy: report.link_policy ?? "open",
        }));
        const restoredMessages = (session.utterances ?? [])
          .filter((utterance) => utterance.text.trim() || utterance.attachments?.length)
          .map((utterance) => ({
            id: `utterance_${utterance.id}`,
            turnId: utterance.turn_id,
            role: utterance.role,
            content: utterance.text,
            attachments: utterance.attachments ?? [],
            interrupted: utterance.interrupted,
            createdAt: utterance.created_at,
          }));
        setReports((previous) => (previous.length ? previous : restoredReports));
        setMessages((previous) => (previous.length ? previous : restoredMessages));
        if (session.stage) {
          setStage(session.stage);
          setStageCurrentMediaId(session.stage.items[0]?.media_id ?? null);
        }
        shouldFollowReportRef.current = true;
      })
      .catch((error: unknown) => {
        if (isAbortError(error)) return;
      });
    return () => controller.abort();
  }, [addSystemNotice, backendConnected, sessionId]);

  useEffect(() => {
    const feed = logFeedRef.current;
    if (feed) feed.scrollTop = feed.scrollHeight;
  }, [logs]);

  useLayoutEffect(() => {
    if (leftExpanded) {
      drawerCloseRef.current?.focus();
      return;
    }
    if (drawerOpenerRef.current?.isConnected) drawerOpenerRef.current.focus();
    drawerOpenerRef.current = null;
  }, [leftExpanded]);

  useEffect(() => {
    if (!leftExpanded) return;
    let active = true;
    const configController = new AbortController();
    let statsController: AbortController | null = null;
    setConfigUnavailable(false);
    setStatsUnavailable(false);

    void fetch(`${API_BASE}/api/config`, { signal: configController.signal })
      .then((response) => {
        if (!response.ok) throw new Error("Config request failed");
        return response.json() as Promise<CurrentConfig>;
      })
      .then((config) => {
        if (active) setCurrentConfig(config);
      })
      .catch((error: unknown) => {
        if (active && !isAbortError(error)) setConfigUnavailable(true);
      });

    const loadStats = async () => {
      statsController?.abort();
      const controller = new AbortController();
      statsController = controller;
      try {
        const response = await fetch(`${API_BASE}/api/stats`, {
          signal: controller.signal,
        });
        if (!response.ok) throw new Error("Stats request failed");
        const snapshot = (await response.json()) as UsageSnapshot;
        if (active) {
          setUsageSnapshot(snapshot);
          setStatsUnavailable(false);
        }
      } catch (error) {
        if (active && !isAbortError(error)) setStatsUnavailable(true);
      }
    };

    void loadStats();
    const timer = window.setInterval(() => void loadStats(), 3000);
    return () => {
      active = false;
      window.clearInterval(timer);
      configController.abort();
      statsController?.abort();
    };
  }, [leftExpanded]);

  useEffect(() => {
    appModeRef.current = appMode;
  }, [appMode]);

  useEffect(() => {
    if (!leftExpanded) return;
    const closeOnEscape = (event: globalThis.KeyboardEvent) => {
      if (event.key !== "Escape" || reportModalOpen) return;
      event.preventDefault();
      setLeftExpanded(false);
      setLogsExpanded(false);
    };
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [leftExpanded, reportModalOpen]);

  useLayoutEffect(() => {
    const list = reportListRef.current;
    if (!list) return;
    if (shouldFollowReportRef.current) {
      list.scrollTop = list.scrollHeight;
      reportAtBottomRef.current = true;
      shouldFollowReportRef.current = false;
    } else if (shouldFollowReportRef.current || reportAtBottomRef.current) {
      list.scrollTop = list.scrollHeight;
      reportAtBottomRef.current = true;
    }
    if (shouldFollowReportRef.current) shouldFollowReportRef.current = false;
  }, [reports]);

  useEffect(() => {
    const list = reportListRef.current;
    if (!list) return;
    const cards = Array.from(list.querySelectorAll<HTMLElement>(".report-card"));
    const ratios = new Map<string, number>();
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          const id = (entry.target as HTMLElement).dataset.reportId;
          if (id) ratios.set(id, entry.isIntersecting ? entry.intersectionRatio : 0);
        }
        const visible = [...ratios.entries()].sort((a, b) => b[1] - a[1])[0];
        if (visible && visible[1] > 0) viewingReportIdRef.current = visible[0];
      },
      { root: list, threshold: [0, 0.2, 0.5, 0.8, 1] },
    );
    cards.forEach((card) => observer.observe(card));
    return () => observer.disconnect();
  }, [reports]);

  useEffect(() => {
    const panel = dialogueListRef.current;
    if (panel) panel.scrollTop = panel.scrollHeight;
    const chatPanel = chatDialogueListRef.current;
    if (chatPanel) chatPanel.scrollTop = chatPanel.scrollHeight;
  }, [messages, appMode, chatHistoryOpen]);

  useEffect(() => {
    const element = subtitleTextRef.current;
    if (element) element.scrollTop = element.scrollHeight;
  }, [subtitle]);

  useEffect(() => {
    if (!isListening) return;
    if (localCompanion) {
      const session = startCompanionVoiceInput({
        onHold: () => addSystemNotice("调查已暂停。说“继续查”可以恢复。"),
        onDraft: () => {},
        onFinal: text => setQuery(previous => previous ? previous + " " + text : text),
        onError: addSystemNotice,
        onEnd: () => setIsListening(false),
      }, localAsr, sessionId);
      voiceInput.current = session;
      const cancel = () => { session.cancel(); setIsListening(false); };
      const onKey = (event: globalThis.KeyboardEvent) => { if (event.key === "Escape") cancel(); };
      const onVisibility = () => { if (document.hidden) cancel(); };
      window.addEventListener("keydown", onKey);
      document.addEventListener("visibilitychange", onVisibility);
      return () => {
        session.cancel();
        voiceInput.current = null;
        window.removeEventListener("keydown", onKey);
        document.removeEventListener("visibilitychange", onVisibility);
      };
    }
    const Recognition = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
    if (!Recognition) {
      setIsListening(false);
      return;
    }
    const recognition = new Recognition();
    recognition.lang = "zh-CN";
    recognition.interimResults = false;
    recognition.onresult = (event: any) => {
      const recognized = event.results?.[0]?.[0]?.transcript;
      if (recognized) setQuery((previous) => (previous ? `${previous} ${recognized}` : recognized));
      setIsListening(false);
    };
    recognition.onerror = () => setIsListening(false);
    recognition.onend = () => setIsListening(false);
    try {
      recognition.start();
    } catch {
      setIsListening(false);
    }
    return () => {
      try {
        recognition.stop();
      } catch {
        // Recognition may already have stopped.
      }
    };
  }, [isListening, localCompanion, localAsr, sessionId, addSystemNotice]);

  useEffect(
    () => () => {
      requestControllerRef.current?.abort();
      for (const request of speechFetchesRef.current.values()) request.controller.abort();
      for (const audio of speechCacheRef.current.values()) URL.revokeObjectURL(audio.audioUrl);
      audioEpochRef.current++;
      chatPlayback.current?.abort();
      performanceRun.current?.abort();
      for (const { timer } of highlightTimersRef.current.values()) window.clearTimeout(timer);
    },
    [],
  );

  const applyReportHighlight = useCallback((reportId: string, anchor: string) => {
    const list = reportListRef.current;
    if (!list) return false;
    const card = Array.from(list.querySelectorAll<HTMLElement>(".report-card")).find(
      (item) => item.dataset.reportId === reportId,
    );
    if (!card) return false;
    const target = Array.from(card.querySelectorAll<HTMLElement>("h1,h2,h3,h4,h5,h6,p,li,td,pre")).find(
      (item) => item.textContent?.toLocaleLowerCase().includes(anchor.toLocaleLowerCase()),
    );
    if (!target) return false;
    const previous = highlightTimersRef.current.get(reportId);
    if (previous) {
      window.clearTimeout(previous.timer);
      previous.target.classList.remove("report-highlight");
      highlightTimersRef.current.delete(reportId);
    }
    target.classList.add("report-highlight");
    list.scrollTo({
      top: list.scrollTop + target.getBoundingClientRect().top - list.getBoundingClientRect().top - 24,
      behavior: "smooth",
    });
    const timer = window.setTimeout(() => {
      if (highlightTimersRef.current.get(reportId)?.timer !== timer) return;
      target.classList.remove("report-highlight");
      highlightTimersRef.current.delete(reportId);
    }, 4500);
    highlightTimersRef.current.set(reportId, { timer, target });
    return true;
  }, []);

  useLayoutEffect(() => {
    if (!pendingReportHighlight || !isReportExpanded) return;
    const frame = window.requestAnimationFrame(() => {
      if (applyReportHighlight(pendingReportHighlight.reportId, pendingReportHighlight.anchor)) {
        setPendingReportHighlight((pending) =>
          pending?.nonce === pendingReportHighlight.nonce ? null : pending,
        );
      }
    });
    return () => window.cancelAnimationFrame(frame);
  }, [applyReportHighlight, isReportExpanded, pendingReportHighlight, reports, stage]);

  const taskDeliveryChecks = useRef(new Map<string, AbortController>());
  const hiddenDeliveryTurns = useRef(new Set<string>());
  const deliveryPrefix = "mercy.task-delivery." + sessionId + ".";
  const initialTaskDeliveries = useRef<{prefix: string; handles: Array<[string, string]>} | null>(null);
  if (initialTaskDeliveries.current?.prefix !== deliveryPrefix) {
    // Capture handles before session restoration. Another tab may finish while this
    // one still has a session snapshot from before the pending answer was persisted.
    const handles: Array<[string, string]> = [];
    for (const key of Object.keys(localStorage)) {
      const turn = key.startsWith(deliveryPrefix) ? localStorage.getItem(key) : null;
      if (turn) handles.push([key.slice(deliveryPrefix.length), turn]);
    }
    initialTaskDeliveries.current = {prefix: deliveryPrefix, handles};
  }
  const forgetTaskDelivery = useCallback((command: string) => {
    localStorage.removeItem(deliveryPrefix + command);
    taskDeliveryChecks.current.get(command)?.abort();
    taskDeliveryChecks.current.delete(command);
  }, [deliveryPrefix]);

  const watchTaskDelivery = useCallback((command: string, turn: string) => {
    if (taskDeliveryChecks.current.has(command)) return;
    const controller = new AbortController();
    taskDeliveryChecks.current.set(command, controller);
    void (async () => {
      try {
        for (let attempt = 0; attempt < 30 && !controller.signal.aborted; attempt++) {
          const response = await fetch(`${API_BASE}/api/xiaoxun/recover-delivery`, {
            method: "POST", cache: "no-store", signal: AbortSignal.any([controller.signal, AbortSignal.timeout(5000)]),
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({thread_id: sessionId, command_id: command}),
          }).catch(() => null);
          if (controller.signal.aborted) return;
          if (response?.status === 200) {
            const recovered: {turn_id: string; text: string; delivery: DisplayDelivery} | null =
              await response.json().catch(() => null);
            if (controller.signal.aborted) return;
            if (recovered?.turn_id === turn && !hiddenDeliveryTurns.current.has(turn)) {
              setMessages(previous => {
                const assistant = previous.findIndex(message => message.role === "assistant" && message.turnId === turn);
                if (assistant >= 0) return previous.map((message, index) => index === assistant
                  ? {...message, content: recovered.text, delivery: recovered.delivery} : message);
                const user = previous.findIndex(message => message.role === "user" && message.turnId === turn);
                if (user < 0) return previous;
                return [...previous.slice(0, user + 1), {
                  id: turn, turnId: turn, role: "assistant", content: recovered.text,
                  delivery: recovered.delivery, createdAt: previous[user].createdAt,
                }, ...previous.slice(user + 1)];
              });
            }
            if (recovered) {
              forgetTaskDelivery(command);
              return;
            }
          }
          if (response && [403, 404, 409, 422].includes(response.status)) {
            forgetTaskDelivery(command);
            return;
          }
          await new Promise<void>(resolve => {
            const end = () => {
              window.clearTimeout(timer);
              controller.signal.removeEventListener("abort", end);
              resolve();
            };
            const timer = window.setTimeout(end, Math.min(250 * 2 ** attempt, 3000));
            controller.signal.addEventListener("abort", end, {once: true});
          });
        }
      } finally {
        if (taskDeliveryChecks.current.get(command) === controller) taskDeliveryChecks.current.delete(command);
      }
    })();
  }, [forgetTaskDelivery, sessionId]);

  useEffect(() => {
    if (!localCompanion || !backendConnected) return;
    const restore = () => {
      if (!sessionRestoredRef.current) return;
      for (const [command, turn] of initialTaskDeliveries.current?.handles ?? []) {
        watchTaskDelivery(command, turn);
      }
      for (const key of Object.keys(localStorage)) {
        if (key.startsWith(deliveryPrefix)) {
          const turn = localStorage.getItem(key);
          if (turn) watchTaskDelivery(key.slice(deliveryPrefix.length), turn);
        }
      }
    };
    let retries = 0;
    const timer = window.setInterval(() => {
      if (++retries >= 40 || sessionRestoredRef.current) window.clearInterval(timer);
      if (sessionRestoredRef.current) restore();
    }, 250);
    return () => {
      window.clearInterval(timer);
      const checks = taskDeliveryChecks.current;
      for (const controller of checks.values()) controller.abort();
      checks.clear();
    };
  }, [backendConnected, deliveryPrefix, localCompanion, watchTaskDelivery]);

  const handleChatEvent = useCallback(
    (event: ChatEvent, speakerName: string) => {
      switch (event.type) {
        case "playback.stop":
          if (localCompanion && activeTurnIdRef.current === event.turn_id) stopChatAudio();
          break;
        case "turn":
          setUnconfirmedTurn(null);
          if (localCompanion && !event.preserve_playback && audibleSentence.current
              && audibleSentence.current.turn_id !== event.turn_id) stopChatAudio();
          activeTurnIdRef.current = event.turn_id;
          spokenSentenceIdsRef.current.set(event.turn_id, []);
          setMessages((previous) => {
            if (localCompanion && previous.some(message => message.role === "assistant" && message.turnId === event.turn_id)) {
              return previous;
            }
            return [
              ...previous,
              {
                id: event.turn_id,
                turnId: event.turn_id,
                role: "assistant",
                speakerName,
                content: "",
                createdAt: Date.now(),
              },
            ];
          });
          break;
        case "status":
          if (event.state === "thinking") {
            setBackendState("thinking");
            setWorkingLabel("");
          } else if (event.state === "working") {
            setBackendState("working");
            setWorkingLabel(event.label ?? "正在处理");
          } else if (event.state === "idle") {
            setBackendState("idle");
            setWorkingLabel("");
          }
          break;
        case "chat.audio":
          if (activeTurnIdRef.current === event.turn_id) {
            if (localCompanion) setAudition(event);
            setNextPart(0);
            const needsLongConsent = voiceModeRef.current === "step" && !longConsent && longSpeech(event.text);
            if (voiceModeRef.current !== "off" && !needsLongConsent) readPortion(event, 0);
          }
          break;
        case "chat.text":
          if (activeTurnIdRef.current !== event.turn_id) break;
          writtenTurn.current = event.turn_id;
          if (event.hidden_turns?.length) {
            const hidden = new Set(event.hidden_turns);
            for (const turn of hidden) hiddenDeliveryTurns.current.add(turn);
            setMessages(previous => previous.filter(message =>
              message.role !== "assistant" || !message.turnId || !hidden.has(message.turnId)));
          }
          setMessages(previous => previous.map(message =>
            message.role === "assistant" && message.turnId === event.turn_id
              ? { ...message, content: event.text, delivery: event.delivery } : message));
          setCaption({source: "chat", text: event.text});
          break;
        case "speech.sentence":
          setMessages((previous) => {
            const index = previous.findIndex(
              (message) => message.role === "assistant" && message.turnId === event.turn_id,
            );
            if (index === -1) {
              return [
                ...previous,
                {
                  id: event.turn_id,
                  turnId: event.turn_id,
                  role: "assistant",
                  speakerName,
                  content: event.text,
                  createdAt: Date.now(),
                },
              ];
            }
            const next = [...previous];
            next[index] = { ...next[index], content: next[index].content + event.text };
            return next;
          });
          enqueueSentence({ turn_id: event.turn_id, id: event.id, text: event.text });
          break;
        case "report.open": {
          const follow = reportAtBottomRef.current;
          shouldFollowReportRef.current = follow;
          if (!follow || appModeRef.current === "chat") setHasUnreadReports(true);
          setReports((previous) => {
            if (previous.some((report) => report.report_id === event.report_id)) return previous;
            return [
              ...previous,
              {
                report_id: event.report_id,
                title: event.title,
                query: event.query,
                markdown: "",
                created_at: Date.now() / 1000,
                complete: false,
                link_policy: event.link_policy ?? "open",
                sources:
                  event.sources ??
                  (event.link_policy === "sources_only" ? [] : undefined),
              },
            ];
          });
          break;
        }
        case "report.delta":
          setReports((previous) =>
            previous.map((report) =>
              report.report_id === event.report_id
                ? { ...report, markdown: report.markdown + event.markdown }
                : report,
            ),
          );
          break;
        case "report.done":
          setReports((previous) =>
            previous.map((report) =>
              report.report_id === event.report_id ? { ...report, complete: true } : report,
            ),
          );
          break;
        case "report.highlight":
          setPendingReportHighlight({
            reportId: event.report_id,
            anchor: event.anchor,
            nonce: ++reportHighlightNonceRef.current,
          });
          setStage((previous) =>
            previous?.focus === "primary" ? { ...previous, focus: "normal" } : previous,
          );
          setIsReportExpanded(true);
          break;
        case "stage.show":
          setStage({ caption: event.caption, focus: event.focus, items: event.items });
          setStageCurrentMediaId((current) =>
            event.items.some((item) => item.media_id === current)
              ? current
              : event.items[0]?.media_id ?? null,
          );
          setIsReportExpanded(false);
          break;
        case "stage.clear":
          setStage(null);
          setStageCurrentMediaId(null);
          break;
        case "done":
          setMessages((previous) =>
            previous.map((message) =>
              message.role === "assistant" &&
              message.turnId === event.turn_id &&
              !message.content &&
              event.spoken_text
                ? { ...message, content: event.spoken_text }
                : message,
            ),
          );
          setBackendState("idle");
          setWorkingLabel("");
          break;
        case "error":
          setBackendState("idle");
          setWorkingLabel("");
          break;
        case "tool":
          break;
      }
    },
    [enqueueSentence, readPortion, localCompanion, longConsent, addSystemNotice, stopChatAudio],
  );

  const handleSend = useCallback(async (retryInput?: RetryInput) => {
    if (switchingAvatar) return;
    const message = retryInput?.message ?? (localCompanion ? query : query.trim());
    if (localCompanion && Array.from(message).length > COMPANION_INPUT_LIMIT) return;
    const pendingAttachments = retryInput?.attachments ?? attachments;
    if (!message.trim() && pendingAttachments.length === 0) return;
    const interruptedPerformance = cancelAvatarAction();
    setAudition(null);
    if (voiceInput.current) { voiceInput.current.cancel(); setIsListening(false); }
    if (localCompanion) {
      // A new turn supersedes any unread audio. Only the already-started clip may continue
      // until the server classifies this input or explicitly revokes playback.
      requestControllerRef.current?.abort();
      stopChatAudio(message.trim() !== "停播");
    } else if (
      activeTurnIdRef.current ||
      requestControllerRef.current ||
      speechQueueRef.current.length > 0 ||
      isPumpingRef.current
    ) {
      interruptActiveTurn();
    }

    setListeningAfterCancel(interruptedPerformance);
    const interrupted = pendingInterruptedRef.current ?? undefined;
    pendingInterruptedRef.current = null;
    const text = message || "请帮我看看这份媒体。";
    setRetry(null);
    if (!retryInput) {
      setQuery("");
      setAttachments([]);
      for (const attachment of pendingAttachments) {
        if (attachment.previewUrl) URL.revokeObjectURL(attachment.previewUrl);
      }
    }
    const localRequestId = localCompanion ? retryInput?.localRequestId ?? crypto.randomUUID() : undefined;
    const reportFailure = (message: string) => {
      const noticeId = addSystemNotice(message);
      setRetry({ noticeId, input: { message: text, attachments: pendingAttachments, localRequestId } });
    };
    const userMessageId = localRequestId ?? makeId("user");
    setMessages((previous) => {
      if (localRequestId && previous.some(message => message.role === "user" && message.id === userMessageId)) {
        return previous;
      }
      return [
        ...previous,
        {
          id: userMessageId,
          role: "user",
          content: text,
          attachments: pendingAttachments.map(({ media_id, kind, filename }) => ({
            media_id,
            kind,
            filename,
          })),
          createdAt: Date.now(),
        },
      ];
    });

    const controller = new AbortController();
    const offered = [...liveActionIds.current];
    const motion = new SentenceActions(new Set(offered), cue => {
      if (sentenceActions.current === motion && liveActionIds.current.includes(cue.id)) setAvatarActionCue(cue);
    });
    sentenceActions.current = motion;
    requestControllerRef.current = controller;
    quietResearchTurn.current = offered.includes("checkSources");
    setIsLoading(true);
    setBackendState("thinking");
    setWorkingLabel("");
    let pendingDeliveryTurn: string | undefined;
    try {
      // In the dedicated pilot, focus and chat are two views of the same Xiaoxun conversation.
      const conversationMode = localCompanion ? "chat" : appMode;
      const transport = getChatTransport(conversationMode);
      let overloadShown = false;
      await transport.send(
        {
          mode: conversationMode,
          avatarActionIds: offered,
          personaId: localCompanion ? "xiaoxun" : activeAvatar.personaId,
          voiceId: activeAvatar.voiceId,
          message: text,
          localRequestId,
          threadId: sessionId,
          attachments: pendingAttachments.map((attachment) => attachment.media_id),
          screenState: {
            viewing_report_id: viewingReportIdRef.current,
            stage_media_ids: stage?.items.map((item) => item.media_id) ?? [],
            stage_current_media_id: stageCurrentMediaId,
          },
          modelTier: deepMode ? "max" : "normal",
          interrupted,
        },
        {
          onEvent: event => {
            if (controller.signal.aborted || (event.type === "chat.audio" && mutedRequest.current === controller)) return;
            if (event.type === "turn") {
              motion.bind(event.turn_id);
              if (localRequestId) setMessages(previous => previous.map(message => message.id === userMessageId
                ? {...message, turnId: event.turn_id} : message));
            }
            if (event.type === "chat.text" && localRequestId) {
              if (event.task_pending) {
                localStorage.setItem(deliveryPrefix + localRequestId, event.turn_id);
                pendingDeliveryTurn = event.turn_id;
              } else if (event.delivery) {
                pendingDeliveryTurn = undefined;
                forgetTaskDelivery(localRequestId);
              }
            }
            if (event.type === "avatar_action") {
              if (sentenceActions.current === motion) motion.receive(event);
              return;
            }
            handleChatEvent(event, activeAvatar.nickname || activeAvatar.name);
            if (event.type === "error") reportFailure(event.message);
            if (event.type === "error" && event.reason === "service_overload" && !overloadShown) {
              overloadShown = true;
              if (selection.committed.current?.profile.id === "xiaoxun" && canRaiseSign.current) {
                setAvatarActionCue({ id: "raiseWaitSign", eventId: makeId("overload"), priority: "high" });
              }
            }
          },
          onMalformedEvent: () => addSystemNotice("收到无法识别的后端事件。"),
        },
        controller.signal,
      );
    } catch (error) {
      if (!controller.signal.aborted && requestControllerRef.current === controller) {
        setBackendState("idle");
        setWorkingLabel("");
        reportFailure(error instanceof Error ? error.message : "对话请求失败。");
      }
    } finally {
      if (localRequestId && pendingDeliveryTurn) watchTaskDelivery(localRequestId, pendingDeliveryTurn);
      if (requestControllerRef.current === controller) {
        requestControllerRef.current = null;
        setIsLoading(false);
      }
      if (
        !requestControllerRef.current &&
        speechQueueRef.current.length === 0 &&
        !isPumpingRef.current
      ) {
        activeTurnIdRef.current = null;
      }
    }
  }, [localCompanion, activeAvatar, switchingAvatar, selection.committed, cancelAvatarAction, addSystemNotice, appMode, attachments, deepMode, handleChatEvent, interruptActiveTurn, stopChatAudio, query, sessionId, stage, stageCurrentMediaId, deliveryPrefix, forgetTaskDelivery, watchTaskDelivery]);

  const handleImageSelect = async (event: ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(event.target.files ?? []);
    event.target.value = "";
    for (const file of files) {
      try {
        const form = new FormData();
        form.append("thread_id", sessionId);
        form.append("file", file);
        const response = await fetch(`${API_BASE}/api/upload`, { method: "POST", body: form });
        if (!response.ok) {
          const body = await response.json().catch(() => null);
          throw new Error(body?.detail ?? `上传失败：${response.status}`);
        }
        const uploaded = (await response.json()) as {
          media_id: string;
          kind: "image" | "video" | "document";
          mime: string;
        };
        setAttachments((previous) => [
          ...previous,
          {
            ...uploaded,
            src: `/api/media/${uploaded.media_id}`,
            caption: file.name,
            filename: file.name,
            previewUrl:
              uploaded.kind === "image" ? URL.createObjectURL(file) : null,
          },
        ]);
      } catch (error) {
        addSystemNotice(error instanceof Error ? error.message : "媒体上传失败。");
      }
    }
  };

  const handleRemoveAttachment = (mediaId: string) => {
    setAttachments((previous) => {
      const removed = previous.find((item) => item.media_id === mediaId);
      if (removed?.previewUrl) URL.revokeObjectURL(removed.previewUrl);
      return previous.filter((item) => item.media_id !== mediaId);
    });
  };

  const handleCloseStage = useCallback(async () => {
    setStage(null);
    setStageCurrentMediaId(null);
    try {
      const response = await fetch(
        `${API_BASE}/api/session/${encodeURIComponent(sessionId)}/stage`,
        { method: "DELETE" },
      );
      if (!response.ok) throw new Error(`关闭展示台失败：${response.status}`);
    } catch (error) {
      addSystemNotice(error instanceof Error ? error.message : "关闭展示台失败。");
    }
  }, [addSystemNotice, sessionId]);

  const handleComposerChange = (event: ChangeEvent<HTMLTextAreaElement>) => {
    const next = event.target.value;
    if (!localCompanion) {
      if (next && !query) interruptActiveTurn();
      else cancelAvatarAction();
    }
    setQuery(next);
  };

  const handleComposerKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void handleSend();
    }
  };

  const handleMicToggle = () => {
    if (isListening && voiceInput.current) {
      voiceInput.current.finish();
      return;
    }
    if (!isListening && localCompanion) {
      mutedRequest.current = requestControllerRef.current;
      stopChatAudio();
      cancelAvatarAction();
    } else if (!isListening) interruptActiveTurn();
    else cancelAvatarAction();
    setIsListening((previous) => !previous);
  };

  const handleReportScroll = () => {
    const list = reportListRef.current;
    if (!list) return;
    const atBottom = list.scrollTop + list.clientHeight >= list.scrollHeight - 36;
    reportAtBottomRef.current = atBottom;
    if (atBottom) setHasUnreadReports(false);
  };

  const scrollToLatestReport = () => {
    const list = reportListRef.current;
    if (!list) return;
    list.scrollTo({ top: list.scrollHeight, behavior: "smooth" });
    reportAtBottomRef.current = true;
    setHasUnreadReports(false);
  };

  const status =
    isListening || query.trim()
      ? { state: "listening", label: "倾听中" }
      : hasQueuedSpeech || isAudioPlaying
        ? { state: "speaking", label: "说话中" }
        : backendState === "thinking"
          ? { state: "thinking", label: "思考中" }
          : backendState === "working"
            ? { state: "thinking", label: workingLabel || "正在处理" }
            : { state: "idle", label: "空闲" };
  const displayedState = listeningAfterCancel ? "listening" : status.state as AvatarState;
  useEffect(() => {
    dialogueObserver?.state(displayedState, speech, player.time);
  }, [dialogueObserver, displayedState, speech, player]);
  const latestReport = reports[reports.length - 1];
  const latestReportSummary = latestReport
    ? reportSummary(latestReport.markdown, latestReport.title)
    : "";
  const reportNeedsLayout = Boolean(
    latestReport &&
      (latestReport.markdown.length > 1500 ||
        /^\s*\|?.+\|\s*\n\s*\|?\s*:?-{3,}/m.test(latestReport.markdown)),
  );
  const layout = stage
    ? stage.focus === "primary" && !isNarrow
      ? "focus_evidence"
      : "evidence"
    : reportNeedsLayout
      ? "report"
      : "conversation";
  const closeSettings = () => {
    setLeftExpanded(false);
    setLogsExpanded(false);
  };
  const toggleSettings = (event: ReactMouseEvent<HTMLButtonElement>) => {
    if (leftExpanded) {
      closeSettings();
      return;
    }
    drawerOpenerRef.current = event.currentTarget;
    setLeftExpanded(true);
  };

  const handleModeChange = (nextMode: AppMode) => {
    if (nextMode === appMode) return;
    cancelAvatarAction();
    setListeningAfterCancel(false);
    selection.select(selection.request.profile, nextMode);
    setAppMode(nextMode);
    sessionStorage.setItem("mercy.appMode", nextMode);
    setAvatarSwitcherOpen(false);
    if (nextMode === "investigation") {
      setReportModalOpen(false);
    }
  };

  const handleSelectAvatar = (nextId: string) => {
    const next = avatars.find(item => item.id === nextId);
    if (!next || next.availability === "coming-soon") return;
    if (next !== selection.request.profile) {
      cancelAvatarAction();
      if (!isPumpingRef.current) setCaption(null);
    }
    setListeningAfterCancel(false);
    selection.select(next, appMode);
  };

  const canPerform = !isLoading && !hasQueuedSpeech;
  const hasHumanoidActions = isAvatarLoaded && renderer === "vrm" && !switchingAvatar;
  const humanoidMenu = vrmMenu(appMode,supportedActions);
  const humanoidCue = hasHumanoidActions && humanoidMenu.find(id => id === avatarActionCue?.id);
  const handCamera = !!humanoidCue && showsHands(humanoidCue);
  const studyCamera = humanoidCue && researchActions.includes(humanoidCue) && (!isNarrow || avatarActionCue?.priority !== "low");
  const lastQuietAction = useRef(-Infinity);
  // One quiet gesture after an uninterrupted idle interval, or when research work starts.
  // Rest, dance and celebration are deliberate choices in the companion menu.
  const researching = quietResearchTurn.current && isLoading && backendState === "working";
  const quietGesture = researching ? "checkSources" : supportedActions.includes("takeNotes") ? "takeNotes" : "quietIdle";
  const canAutoGesture = hasHumanoidActions && supportedActions.includes(quietGesture) &&
    !avatarActionCue && !query && !isListening && !performing && !hasQueuedSpeech && !isAudioPlaying &&
    !avatarSwitcherOpen && (!isLoading || researching);
  useEffect(() => {
    if (!canAutoGesture || document.hidden || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const timer = window.setTimeout(() => {
      if (document.hidden || performance.now() - lastQuietAction.current < 35000) return;
      lastQuietAction.current = performance.now();
      if (researching) quietResearchTurn.current = false;
      setAvatarActionCue({id: quietGesture, eventId: makeId("study"), priority: "low"});
    }, researching ? 750 : 75000);
    return () => window.clearTimeout(timer);
  }, [canAutoGesture, quietGesture, researching, appMode, bodyReset]);

  const runPerformance = async (previewText?: string, localSpeech?: Speech) => {
    if (requestControllerRef.current || isPumpingRef.current) return;
    if (!localSpeech) cancelAvatarAction();
    const run = new AbortController();
    performanceRun.current = run;
    setListeningAfterCancel(false);
    setPerforming(previewText === undefined ? "replay" : "preview");
    const beats = previewText === undefined ? XIAOXUN_REPLAY_BEATS
      : [{ action: "", line: previewText, durationMs: 1600 }];
    try {
      for (const beat of beats) {
        let speechAsset: Speech | undefined;
        let shown = false;
        const showBeat = (voiced: boolean) => {
          if (shown || run.signal.aborted) return;
          shown = true;
          setCaption({ source: "performance", text: beat.line });
          if (beat.action) setAvatarActionCue({
            id: beat.action, eventId: makeId("beat"), sentenceId: makeId("line"),
            timing: voiced ? "sentenceStart" : "now", priority: "high", loop: true,
          });
        };
        try {
          speechAsset = localSpeech ?? await synthesizeLine(beat.line, activeAvatar.voiceId, run.signal);
          run.signal.throwIfAborted();
          if (dialogueObserver) await dialogueObserver.beforeVoice(run.signal);
          setSpeech(speechAsset);
          await player.play(speechAsset, run.signal, () => {
            showBeat(true);
            setIsAudioPlaying(true);
          });
        } catch {
          run.signal.throwIfAborted();
          setSpeech(null);
          setIsAudioPlaying(false);
          setPerformanceNotice("语音不可用，按字幕计时播放。");
          showBeat(false);
          await holdFrame(beat.durationMs, run.signal);
        } finally {
          if (speechAsset && !localSpeech) URL.revokeObjectURL(speechAsset.audioUrl);
        }
      }
    } catch (error) {
      if (!run.signal.aborted) addSystemNotice(String(error));
    } finally {
      if (performanceRun.current === run) {
        performanceRun.current = null;
        setPerforming(null);
        clearPerformanceCaption();
        setSpeech(null);
        setIsAudioPlaying(false);
        if (!localSpeech) setAvatarActionCue(null);
      }
    }
  };

  const triggerXiaoxunBusy = () => {
    cancelAvatarAction();
    setListeningAfterCancel(false);
    setAvatarActionCue({ id: "raiseWaitSign", eventId: makeId("busy"), priority: "high" });
  };

  const handleImportVrm = (file: File) => {
    if (!file.name.toLowerCase().endsWith(".vrm")) {
      addSystemNotice("请选择有效的 .vrm 模型文件。");
      return;
    }
    const created = createLocalVrmAvatar(file);
    if (created.modelUrl) localVrmUrlsRef.current.add(created.modelUrl);
    cancelAvatarAction();
    setAvatars(previous => [...previous, created]);
    selection.select(created, appMode);
  };

  const handleRemoveLocalAvatar = (id: string) => {
    const target = avatars.find((item) => item.id === id && item.source === "local");
    if (!target) return;
    if (target.modelUrl) {
      URL.revokeObjectURL(target.modelUrl);
      localVrmUrlsRef.current.delete(target.modelUrl);
    }
    setAvatars((previous) => previous.filter((item) => item.id !== id));
    if (selection.request.profile.id === id || activeAvatar.id === id) {
      handleSelectAvatar(DEFAULT_AVATAR_ID);
    }
  };

  const handleOpenReportModal = () => {
    if (leftExpanded) closeSettings();
    setAvatarSwitcherOpen(false);
    setHasUnreadReports(false);
    setReportModalOpen(true);
  };

  const renderDialogueItems = (list: DialogueMessage[]) =>
    list.map((message) => (
      <div
        className={`dialogue-message ${message.role} ${message.interrupted ? "interrupted" : ""}`}
        key={message.id}
      >
        <div className="dialogue-meta">
          <span>
            {message.role === "user"
              ? "你"
              : message.role === "assistant"
                ? message.speakerName ?? assistantName
                : "系统"}
          </span>
          <time>{timeLabel(message.createdAt)}</time>
          {message.interrupted ? (
            <span className="interrupted-tag">已打断</span>
          ) : null}
        </div>
        {(message.content || message.attachments?.length) ? (
          <div className="dialogue-bubble">
            {message.content && <PresentedReply delivery={message.delivery}>{localCompanion && message.role === "assistant"
              ? message.content.split(/(https:\/\/docs\.(?:github|gitlab)\.com\/[^\s]+)/g).map((part, i) =>
                i % 2 ? <a key={i} href={part} target="_blank" rel="noreferrer">{part}</a> : part)
              : message.content}</PresentedReply>}
            {message.role === "assistant" && message.turnId === unconfirmedTurn &&
              <small role="status">这段音频已播完，阶跃未返回结束确认。</small>}
            {localCompanion && audition && message.role === "assistant" && message.turnId === audition.turn_id && (
              <div>
                {hasQueuedSpeech || isAudioPlaying ? (
                  <button type="button" className="xiaoxun-demo-btn" onClick={() => {
                    stopChatAudio();
                    setAudition(audition);
                  }}>停止朗读</button>
                ) : (
                  <button type="button" className="xiaoxun-demo-btn"
                    disabled={voiceMode === "off" || isListening}
                    onClick={() => {
                      const index = audition.parts && nextPart < audition.parts.length ? nextPart : 0;
                      setNextPart(index);
                      readPortion(audition, index);
                    }}>
                    {voiceMode === "step" && !longConsent && longSpeech(audition.text)
                      ? "同意发送本部分给阶跃并朗读" : voiceMode === "step" && audition.parts && nextPart < audition.parts.length
                      ? `继续朗读第 ${nextPart + 1} 部分（共 ${audition.parts.length} 部分）` : "朗读当前回复"}
                  </button>
                )}
                {voiceMode === "step" && audition.parts &&
                  <small>每部分首次向阶跃发送时使用 1 次名额，下一部分等你点击。</small>}
              </div>
            )}
            {retry?.noticeId === message.id && (
              <button type="button" className="xiaoxun-demo-btn" disabled={isLoading}
                onClick={() => void handleSend(retry.input)}>重试</button>
            )}
            {message.attachments?.map((attachment) =>
              attachment.kind === "image" ? (
                <img
                  className="dialogue-image"
                  key={attachment.media_id}
                  src={`${API_BASE}/api/media/${attachment.media_id}${localCompanion ? `?thread_id=${encodeURIComponent(sessionId)}` : ""}`}
                  alt={attachment.filename}
                />
              ) : attachment.kind === "video" ? (
                <div className="dialogue-video" key={attachment.media_id}>
                  视频 · {attachment.filename}
                </div>
              ) : (
                <div className="dialogue-document" key={attachment.media_id}>
                  <FileText size={14} />
                  <span>{attachment.filename}</span>
                </div>
              ),
            )}
          </div>
        ) : null}
        {message.role === "assistant" && !message.content && isLoading && (
          <div className="dialogue-bubble thinking-bubble">正在思考…</div>
        )}
      </div>
    ));

  const isChatMode = appMode === "chat";
  const compactFocus = isNarrow && !isChatMode;
  const canPreviewVrmSpeech = renderer === "vrm" && activeAvatar.personaId === "xiaoxun" &&
    selection.capabilities?.lipSync === true && isAvatarLoaded && !switchingAvatar;
  const workshopDock = <div className="avatar-preview-dock" ref={setPreviewDock}>
    {renderer === "vrm" && (canPreviewVrmSpeech || humanoidMenu.length > 0) && <div className="xiaoxun-pilot-controls vrm-action-controls">
      {humanoidMenu.length > 0 && <select className="xiaoxun-demo-btn" aria-label={activeAvatar.name + "动作"} data-testid="vrm-action-picker" value=""
        disabled={!hasHumanoidActions || !humanoidMenu.length}
        onChange={event => {
          quietResearchTurn.current = false;
          sentenceActions.current = null;
          lastQuietAction.current = performance.now();
          if (event.target.value === "stop") { setAvatarActionCue(null); return; }
          const id = event.target.value as HumanoidActionId;
          if (humanoidMenu.includes(id)) setAvatarActionCue({id,eventId:makeId("vrm"),priority:"high"});
        }}>
        <option value="" disabled>{humanoidCue ? actionLabels[humanoidCue] : "角色动作"}</option>
        {humanoidCue && <option value="stop">停止动作</option>}
        {humanoidMenu.map(id => <option key={id} value={id}>{actionLabels[id]}</option>)}
      </select>}
      {canPreviewVrmSpeech && <button type="button" className="pilot-audition" data-testid="xiaoxun-3d-preview"
        disabled={performing !== "preview" && !canPerform}
        onClick={() => performing === "preview" ? cancelAvatarAction() : void runPerformance(listeningLine, listeningSpeech)}>
        {performing === "preview" ? "停止试听" : "试听台词"}
      </button>}
    </div>}
  </div>;

  return (
    <MotionConfig reducedMotion="user">
    <div
      id="app"
      data-mode={appMode}
      data-layout={layout}
      data-left-expanded={leftExpanded}
      data-state={status.state}
    >
      <header id="topbar" data-tauri-drag-region>
        <div className="topbar-left" data-tauri-drag-region>
          <div className="brand" data-tauri-drag-region>
            <div className="brand-mark">M</div>
            <span>Mercy</span>
          </div>
          {!backendConnected && (
            <button className="sys-pill" type="button" onClick={toggleSettings}>
              <span className="dot-live offline" />
              <span>后端离线</span>
            </button>
          )}
          <button
            className="settings-trigger"
            type="button"
            aria-label="设置与状态"
            aria-controls="left-rail"
            aria-expanded={leftExpanded}
            title="设置与状态"
            onClick={toggleSettings}
          >
            <Settings size={16} />
          </button>
        </div>

        <div className="topbar-center">
          <div
            className="mode-switcher"
            role="radiogroup"
            aria-label="界面视图切换"
            data-testid="mode-switcher"
          >
            <button
              type="button"
              role="radio"
              aria-checked={!isChatMode}
              className={`mode-switch-btn ${!isChatMode ? "active" : ""}`}
              title="专注：报告文档、媒体展示台与深度分析"
              onClick={() => handleModeChange("investigation")}
              data-testid="mode-btn-investigation"
            >
              {!isChatMode && (
                <motion.span
                  layoutId="mode-switch-indicator"
                  className="mode-switch-indicator"
                  transition={{ type: "spring", stiffness: 460, damping: 36 }}
                />
              )}
              <LayoutGrid size={14} aria-hidden="true" />
              <span>专注</span>
            </button>
            <button
              type="button"
              role="radio"
              aria-checked={isChatMode}
              className={`mode-switch-btn ${isChatMode ? "active" : ""}`}
              title="陪伴：全屏角色舞台与轻松闲聊"
              onClick={() => handleModeChange("chat")}
              data-testid="mode-btn-chat"
            >
              {isChatMode && (
                <motion.span
                  layoutId="mode-switch-indicator"
                  className="mode-switch-indicator"
                  transition={{ type: "spring", stiffness: 460, damping: 36 }}
                />
              )}
              <Sparkles size={14} aria-hidden="true" />
              <span>陪伴</span>
            </button>
          </div>
        </div>

        <div className="topbar-right">
          {stepEnabled && <label>小寻声音 <select aria-label="小寻声音" value={voiceMode}
            onChange={event => changeVoiceMode(event.target.value as VoiceMode)}>
            <option value="step" disabled={!stepConsent}>阶跃 · 甜润女声</option>
            <option value="local">本地声音</option><option value="off">关闭语音</option>
          </select></label>}
          {stepEnabled && !stepConsent && <a href="/deepseek.html">开启阶跃朗读</a>}
          {!isChatMode && maxTierAvailable && (
            <button
              className={`deep-mode-toggle ${deepMode ? "active" : ""}`}
              type="button"
              aria-pressed={deepMode}
              onClick={() => setDeepMode((value) => !value)}
            >
              {deepMode && <span className="deep-mode-dot" />}
              <span>{deepMode ? "深度模式 · 开" : "深度模式"}</span>
            </button>
          )}
          <span className="clock-text">{clock}</span>
        </div>
      </header>

      <button
        id="left-drawer-backdrop"
        aria-label="关闭设置与状态"
        type="button"
        onClick={closeSettings}
      />

      <main id="workspace">
        <aside id="left-rail" aria-label="设置与状态">
          <div className="left-full settings-drawer" role="dialog" aria-labelledby="settings-drawer-title">
            <div className="settings-drawer-head">
              <div>
                <h2 id="settings-drawer-title">设置与状态</h2>
              </div>
              <button
                className="settings-close"
                type="button"
                aria-label="关闭"
                onClick={closeSettings}
                ref={drawerCloseRef}
              >
                <X size={16} />
              </button>
            </div>
            <div className="settings-drawer-body">
              <section className="rail-section settings-avatar">
                <div className="rail-head">
                  <span className="rail-title">虚拟角色</span>
                  <span className="rail-badge">{activeAvatar.rendererLabel}</span>
                </div>
                {leftExpanded && (
                  <AvatarSwitcher
                    avatars={availableAvatars}
                    activeId={activeAvatar.id}
                    onSelect={handleSelectAvatar}
                    onImportVrm={localCompanion ? undefined : handleImportVrm}
                    onRemoveLocal={handleRemoveLocalAvatar}
                    variant="inline"
                  />
                )}
              </section>

              <section className="rail-section settings-display">
                <div className="rail-head">
                  <span className="rail-title">画质</span>
                </div>
                <div className="segmented" role="radiogroup" aria-label="画质">
                  {QUALITY_OPTIONS.map((option) => (
                    <button
                      key={option.value}
                      type="button"
                      role="radio"
                      aria-checked={avatarQuality === option.value}
                      className={avatarQuality === option.value ? "selected" : ""}
                      onClick={() => {
                        setAvatarQuality(option.value);
                        localStorage.setItem("mercy.avatarQuality", option.value);
                      }}
                    >
                      {option.label}
                    </button>
                  ))}
                </div>
              </section>

              <section className="rail-section settings-config">
                <div className="rail-head">
                  <span className="rail-title">模型</span>
                </div>
                {currentConfig ? (
                  <>
                    <ModelSettings
                      config={currentConfig}
                      onConfigChanged={(config) => {
                        setCurrentConfig((current) =>
                          current ? { ...current, ...config, services: (config as Partial<CurrentConfig>).services ?? current.services } : current,
                        );
                        setConfigVersion((version) => version + 1);
                      }}
                    />
                    <div className="config-services">
                      <span className="config-services-title">服务</span>
                      {currentConfig.services.map((service) => (
                        <div className="config-service-row" key={service.name}>
                          <span className="config-service-name">
                            <span
                              className={`config-status-dot ${service.available ? "online" : "offline"}`}
                            />
                            {service.label}
                          </span>
                          <span className={`config-service-detail ${service.available ? "" : "unavailable"}`}>
                            {service.available ? service.detail ?? "可用" : service.reason}
                          </span>
                        </div>
                      ))}
                    </div>
                  </>
                ) : (
                  <div className="settings-empty">
                    {configUnavailable ? "暂时无法读取配置" : "读取配置中…"}
                  </div>
                )}
              </section>

              <section className="rail-section settings-usage">
                <div className="rail-head">
                  <span className="rail-title">用量统计</span>
                  <span className="rail-badge">
                    {usageSnapshot
                      ? `自启动 ${timeLabel(usageSnapshot.since)} 起`
                      : statsUnavailable
                        ? "暂不可用"
                        : "读取中…"}
                  </span>
                </div>
                <p className="usage-caption">
                  首 token 延迟包含模型思考时间；embedding 和语音合成不计入
                </p>
                {!usageSnapshot ? (
                  <div className="settings-empty">
                    {statsUnavailable ? "暂时无法读取统计" : "读取统计中…"}
                  </div>
                ) : usageSnapshot.models.length === 0 ? (
                  <div className="usage-empty">还没有模型调用</div>
                ) : (
                  <div className="usage-model-list">
                    {usageSnapshot.models.map((model) => (
                      <article className="usage-model-card" key={`${model.role}:${model.provider}:${model.model}`}>
                        <h3>
                          {usageRoleLabels[model.role] ?? model.role} · {model.provider} · {model.model}
                        </h3>
                        <div className="usage-metrics">
                          <div className="usage-metric">
                            <span>调用</span>
                            <strong>
                              {model.calls} 次
                              {(model.failed_calls > 0 || model.cancelled_calls > 0) && (
                                <small>（失败 {model.failed_calls} / 取消 {model.cancelled_calls}）</small>
                              )}
                            </strong>
                          </div>
                          <div className="usage-metric">
                            <span>输入 / 输出</span>
                            <strong>
                              {compactTokenCount(model.input_tokens)} / {compactTokenCount(model.output_tokens)}
                            </strong>
                          </div>
                          <div className="usage-metric">
                            <span>首 token</span>
                            <strong>
                              平均 {formatMilliseconds(model.avg_ttft_ms)}
                              <small>（最近 {formatMilliseconds(model.last_ttft_ms)}）</small>
                            </strong>
                          </div>
                          <div className="usage-metric">
                            <span>生成</span>
                            <strong>
                              平均 {formatTokenRate(model.avg_tokens_per_sec)}
                              <small>（最近 {formatTokenRate(model.last_tokens_per_sec)}）</small>
                            </strong>
                          </div>
                        </div>
                      </article>
                    ))}
                  </div>
                )}
              </section>

              <section className="rail-section settings-logs">
                <button
                  className="settings-log-toggle"
                  type="button"
                  aria-expanded={logsExpanded}
                  aria-controls="settings-log-feed"
                  onClick={() => setLogsExpanded((expanded) => !expanded)}
                >
                  <span>后端日志（{logs.length}）</span>
                  <ChevronDown
                    size={15}
                    className={logsExpanded ? "expanded" : ""}
                    aria-hidden="true"
                  />
                </button>
                {logsExpanded && (
                  <div className="log-feed settings-log-feed" id="settings-log-feed" ref={logFeedRef}>
                    {logs.length === 0 ? (
                      <div className="log-empty">等待后端事件…</div>
                    ) : (
                      logs.map((entry, index) => (
                        <div className="log-item" key={`${entry.ts}-${index}`}>
                          <span className={`log-dot ${entry.level === "error" ? "err" : entry.level === "warning" ? "accent" : "ok"}`} />
                          <span className="log-time">{timeLabel(entry.ts)}</span>
                          <span className="log-content">
                            <strong>{entry.category}</strong>
                            <span>{entry.message}</span>
                          </span>
                        </div>
                      ))
                    )}
                  </div>
                )}
              </section>
            </div>
            <footer className="settings-drawer-footer">
              <span className="settings-session-id" title={sessionId}>
                会话 ID <code>{sessionId}</code>
              </span>
              <button
                type="button"
                className="settings-reports-link"
                onClick={handleOpenReportModal}
              >
                {reports.length} 份报告
              </button>
            </footer>
          </div>
        </aside>

        <AnimatePresence initial={false}>
          {!isChatMode && (
            <motion.section
              id="center-col"
              key="investigation-center"
              initial={{ opacity: 0, x: -24 }}
              animate={{ opacity: 1, x: 0 }}
              exit={{ opacity: 0, x: -24 }}
              transition={{ duration: 0.28, ease: MODE_EASE }}
            >
              <AnimatePresence initial={false}>
                {stage && (
                  <Stage
                    stage={stage}
                    currentMediaId={stageCurrentMediaId}
                    onCurrentChange={setStageCurrentMediaId}
                    onClose={() => void handleCloseStage()}
                  />
                )}
              </AnimatePresence>
              {layout === "focus_evidence" && latestReport && !isReportExpanded ? (
                <div className="stage-report-summary">
                  <strong>{latestReport.title}</strong>
                  <span>{latestReportSummary}</span>
                  <div className="stage-report-summary-actions">
                    <button type="button" onClick={handleOpenReportModal}>
                      历史报告（{reports.length}）
                    </button>
                    <button type="button" onClick={() => setIsReportExpanded(true)}>展开</button>
                  </div>
                </div>
              ) : (
                <div id="log-panel" className="surface-card" aria-label="报告文档区">
                  <div id="log-full-view">
                    <div className="panel-header">
                      <div className="panel-title-wrap">
                        <span className="panel-title">报告文档</span>
                      </div>
                      <button
                        type="button"
                        className={`report-history-btn ${hasUnreadReports ? "has-unread" : ""}`}
                        onClick={handleOpenReportModal}
                        data-testid="investigation-open-reports-btn"
                      >
                        <FileText size={13} aria-hidden="true" />
                        <span>历史报告</span>
                        {reports.length > 0 && (
                          <span className="stage-hud-badge">{reports.length}</span>
                        )}
                        {hasUnreadReports && (
                          <span className="stage-hud-unread-dot" aria-label="有未读报告" />
                        )}
                      </button>
                    </div>

                    <ReportFeed
                      reports={reports}
                      listId="report-list"
                      listRef={reportListRef}
                      onScroll={handleReportScroll}
                      hasUnreadReports={hasUnreadReports}
                      onScrollToLatest={scrollToLatestReport}
                    />
                  </div>
                </div>
              )}

              <ChatComposer
                inputLimit={localCompanion ? COMPANION_INPUT_LIMIT : undefined}
                assistantName={assistantName}
                query={query}
                attachments={attachments}
                imageInputAvailable={imageInputAvailable}
                isListening={isListening}
                isLoading={isLoading}
                switchingAvatar={switchingAvatar}
                placeholder={`和 ${assistantName} 说点什么…`}
                fileInputRef={fileInputRef}
                onFileSelect={handleImageSelect}
                onRemoveAttachment={handleRemoveAttachment}
                onChange={handleComposerChange}
                onKeyDown={handleComposerKeyDown}
                onMicToggle={handleMicToggle}
                onSend={() => void handleSend()}
                variant="investigation"
              />
            </motion.section>
          )}
        </AnimatePresence>

        <aside id="right-col" aria-label={`${assistantName} 角色与口语对话`}>
          {!compactFocus && workshopDock}
          <div
            id="avatar-card"
            data-state={status.state}
            data-humanoid-action={humanoidCue || undefined}
            data-manual-study={handCamera || studyCamera || undefined}
            data-avatar-loaded={isAvatarLoaded}
            data-avatar-id={activeAvatar.id}
            data-avatar-renderer={activeAvatar.variants?.[selection.committed.current?.mode ?? appMode]?.renderer ?? activeAvatar.renderer}
          >
            {compactFocus && workshopDock}
            <div className="avatar-scene">
              <AvatarHost
                profile={selection.request.profile}
                mode={appMode}
                variantMode={selection.request.mode}
                loadGeneration={selection.request.generation}
                onReady={selection.onReady}
                onError={selection.onError}
                getSpeechTime={player.time}
                bodyPerformance={{ reset: bodyReset, line: subtitle }}
                previewControls={{
                  dock: previewDock, available: isAvatarLoaded && canPerform, playing: performing === "preview",
                  importedFolder: importedFaceFolder, onFolderLoaded: setImportedFaceFolder,
                }}
                onPreviewSpeech={runPerformance}
                onStopPreview={cancelAvatarAction}
                speech={speech}
                state={displayedState}
                quality={avatarQuality}
                framing={isChatMode ? "full-body" : studyCamera ? "study" : handCamera ? "upper" : selection.request.profile.renderer === "vrm" && selection.request.profile.personaId === "xiaoxun"
                  ? (compactFocus ? "face" : "bust") : "auto"}
                emotion={avatarEmotion}
                actionCue={avatarActionCue}
                onActionEnd={id => setAvatarActionCue(previous => previous?.eventId === id ? null : previous)}
              />
            </div>
            <div className="avatar-vignette" />
            <div className="avatar-top-bar">
              <div className="avatar-top-left">
                <div className="avatar-pill-anchor">
                  <button
                    type="button"
                    className={`avatar-name-pill is-interactive ${avatarSwitcherOpen ? "open" : ""}`}
                    aria-haspopup="menu"
                    aria-expanded={avatarSwitcherOpen}
                    title={localCompanion ? "切换小寻外观" : "切换虚拟角色或导入本地 VRM"}
                    onClick={() => setAvatarSwitcherOpen((value) => !value)}
                    data-testid="avatar-switcher-trigger"
                  >
                    <span
                      className="avatar-accent-dot"
                      style={{ background: activeAvatar.accentColor }}
                      aria-hidden="true"
                    />
                    <span>{activeAvatar.name}</span>
                    {activeAvatar.source === "local" && <span className="avatar-pill-kind">{activeAvatar.rendererLabel}</span>}
                    <ChevronDown
                      size={12}
                      className={`avatar-pill-chevron ${avatarSwitcherOpen ? "open" : ""}`}
                      aria-hidden="true"
                    />
                  </button>
                  <AnimatePresence initial={false}>
                    {avatarSwitcherOpen && (
                      <motion.div
                        className="avatar-switcher-pop-wrap"
                        key="avatar-switcher-pop"
                        initial={{ opacity: 0, y: -6, scale: 0.98 }}
                        animate={{ opacity: 1, y: 0, scale: 1 }}
                        exit={{ opacity: 0, y: -6, scale: 0.98 }}
                        transition={{ duration: 0.16, ease: MODE_EASE }}
                      >
                        <AvatarSwitcher
                          avatars={availableAvatars}
                          activeId={activeAvatar.id}
                          onSelect={handleSelectAvatar}
                          onImportVrm={localCompanion ? undefined : handleImportVrm}
                          onRemoveLocal={handleRemoveLocalAvatar}
                          onClose={() => setAvatarSwitcherOpen(false)}
                          variant="popover"
                        />
                      </motion.div>
                    )}
                  </AnimatePresence>
                </div>
                {status.state !== "idle" && (
                  <div className="status-pill">
                    {status.state === "speaking" ? (
                      <span className="voice-bars active" aria-hidden="true">
                        <i />
                        <i />
                        <i />
                      </span>
                    ) : (
                      <span className="status-dot" />
                    )}
                    <span>{status.label}</span>
                  </div>
                )}
              </div>

              <AnimatePresence initial={false}>
                {isChatMode && (
                  <motion.div
                    className="chat-stage-actions"
                    key="chat-stage-actions"
                    initial={{ opacity: 0, y: -8 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -8 }}
                    transition={{ duration: 0.22, ease: MODE_EASE }}
                  >
                    <button
                      type="button"
                      className={`stage-hud-btn ${chatHistoryOpen ? "active" : ""}`}
                      aria-pressed={chatHistoryOpen}
                      aria-expanded={chatHistoryOpen}
                      onClick={() => setChatHistoryOpen(!chatHistoryOpen)}
                      data-testid="chat-toggle-history-btn"
                    >
                      <MessageSquare size={14} aria-hidden="true" />
                      <span>对话</span>
                      {messages.length > 0 && (
                        <span className="stage-hud-badge">{messages.length}</span>
                      )}
                    </button>
                    <button
                      type="button"
                      className={`stage-hud-btn ${hasUnreadReports ? "has-unread" : ""}`}
                      onClick={handleOpenReportModal}
                      data-testid="chat-open-reports-btn"
                    >
                      <FileText size={14} aria-hidden="true" />
                      <span>历史报告</span>
                      {reports.length > 0 && (
                        <span className="stage-hud-badge">{reports.length}</span>
                      )}
                      {hasUnreadReports && (
                        <span className="stage-hud-unread-dot" aria-label="有未读报告" />
                      )}
                    </button>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
            {!isAvatarLoaded && !selection.error && <span className="avatar-loading">角色加载中</span>}

            {(selection.error || performanceNotice || missingFrames.length > 0) && (
              <span className="avatar-resource-notice" role="status">{selection.error || performanceNotice || `部分表演资源缺失（${missingFrames.join("、")}），对应姿态使用静态回退。`}</span>
            )}
            {activeAvatar.id === "xiaoxun" && (
              <div
                className="xiaoxun-demo-bar"
                role="group"
                aria-label="小寻动作演示"
                data-testid="xiaoxun-demo-bar"
              >
                {isChatMode && (
                  <select className="xiaoxun-demo-btn body-action-picker" aria-label="演示身体动作" value=""
                    disabled={!isAvatarLoaded || !BODY_ACTIONS.some(id => supportedActions.includes(id))}
                    onChange={event => {
                      const id = event.target.value;
                      if (!isBodyAction(id)) return;
                      cancelAvatarAction();
                      setListeningAfterCancel(false);
                      setAvatarActionCue({ id, eventId: makeId("gesture"), priority: "high" });
                    }}>
                    <option value="" disabled>演示动作</option>
                    {BODY_ACTIONS.filter(id => supportedActions.includes(id)).map(id =>
                      <option key={id} value={id}>{BODY_LABELS[id]}</option>)}
                  </select>
                )}
                <button
                  type="button"
                  className={`xiaoxun-demo-btn ${performing === "replay" ? "active" : ""}`}
                  disabled={!canPerform || !isAvatarLoaded || !supportedActions.includes(XIAOXUN_REPLAY_ACTION)}
                  onClick={() => void runPerformance()}
                  data-testid="xiaoxun-demo-replay"
                >
                  你的这一笔
                </button>
                <button
                  type="button"
                  className={`xiaoxun-demo-btn ${avatarActionCue?.id === "raiseWaitSign" ? "active" : ""}`}
                  disabled={!isAvatarLoaded || !supportedActions.includes("raiseWaitSign")}
                  onClick={triggerXiaoxunBusy}
                  data-testid="xiaoxun-demo-busy"
                >
                  稍等牌
                </button>
                {(avatarActionCue || performing === "replay") && (
                  <button
                    type="button"
                    className="xiaoxun-demo-btn is-cancel"
                    onClick={cancelAvatarAction}
                    data-testid="xiaoxun-demo-cancel"
                  >
                    打断
                  </button>
                )}
              </div>
            )}

            <div
              id="subtitle-bar"
              data-has-text={Boolean(subtitle)}
              data-chat-visible={Boolean(subtitle && (caption?.source === "performance" || status.state === "speaking" || !chatHistoryOpen))}
              aria-live="polite"
            >
              <div id="subtitle-text" ref={subtitleTextRef}>
                {subtitle}
              </div>
            </div>

            <AnimatePresence initial={false}>
              {isChatMode && chatHistoryOpen && (
                <motion.aside
                  className="chat-stage-history"
                  key="chat-stage-history"
                  aria-label="聊天记录"
                  initial={{ opacity: 0, x: -16, y: 8 }}
                  animate={{ opacity: 1, x: 0, y: 0 }}
                  exit={{ opacity: 0, x: -16, y: 8 }}
                  transition={{ duration: 0.24, ease: MODE_EASE }}
                  data-testid="chat-stage-history"
                >
                  <div className="chat-stage-history-head">
                    <span>聊天记录</span>
                    <button
                      type="button"
                      className="chat-stage-history-close"
                      aria-label="收起聊天记录"
                      onClick={() => setChatHistoryOpen(false)}
                    >
                      <X size={13} />
                    </button>
                  </div>
                  <div className="chat-stage-history-list" ref={chatDialogueListRef}>
                    {messages.length ? renderDialogueItems(messages) : (
                      <p className="chat-history-empty">还没有对话。在下方发条消息，开始和{assistantName}聊天。</p>
                    )}
                  </div>
                </motion.aside>
              )}
            </AnimatePresence>

            <AnimatePresence initial={false}>
              {isChatMode && (
                <motion.div
                  className="chat-stage-composer"
                  key="chat-stage-composer"
                  initial={{ opacity: 0, y: 20 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: 20 }}
                  transition={{ duration: 0.28, ease: MODE_EASE }}
                  data-testid="chat-stage-composer"
                >
                  <ChatComposer
                inputLimit={localCompanion ? COMPANION_INPUT_LIMIT : undefined}
                    assistantName={assistantName}
                    query={query}
                    attachments={attachments}
                    imageInputAvailable={imageInputAvailable}
                    isListening={isListening}
                    isLoading={isLoading}
                    switchingAvatar={switchingAvatar}
                    placeholder={localCompanion ? "问小寻：GitHub 和 GitLab 的草稿能合并吗？" : `和 ${assistantName} 随便聊聊…`}
                    fileInputRef={fileInputRef}
                    onFileSelect={handleImageSelect}
                    onRemoveAttachment={handleRemoveAttachment}
                    onChange={handleComposerChange}
                    onKeyDown={handleComposerKeyDown}
                    onMicToggle={handleMicToggle}
                    onSend={() => void handleSend()}
                    variant="chat"
                  />
                </motion.div>
              )}
            </AnimatePresence>
          </div>

          <AnimatePresence initial={false}>
            {!isChatMode && (
              <motion.div
                id="dialogue-panel"
                key="investigation-dialogue"
                className="surface-card"
                initial={{ opacity: 0, y: 14, flexBasis: 0, minHeight: 0 }}
                animate={{ opacity: 1, y: 0, flexBasis: "42%", minHeight: 190 }}
                exit={{ opacity: 0, y: 14, flexBasis: 0, minHeight: 0 }}
                transition={{ duration: 0.28, ease: MODE_EASE }}
              >
                <div className="panel-header">
                  <div className="panel-title-wrap">
                    <span className="panel-title">对话</span>
                  </div>
                </div>
                <div id="dialogue-list" ref={dialogueListRef}>
                  {messages.length === 0 ? (
                    <div className="dialogue-empty">对话内容会显示在这里。</div>
                  ) : (
                    renderDialogueItems(messages)
                  )}
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </aside>
      </main>

      <ReportModal
        open={reportModalOpen}
        onClose={() => setReportModalOpen(false)}
        reports={reports}
        stage={stage}
        stageCurrentMediaId={stageCurrentMediaId}
        onStageCurrentChange={setStageCurrentMediaId}
        onCloseStage={() => void handleCloseStage()}
      />
    </div>
    </MotionConfig>
  );
}
