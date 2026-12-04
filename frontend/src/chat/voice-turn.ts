import { startVoiceCapture } from "./voice-capture";

type VoiceCallbacks = {
  onUnavailable?(): void;
  onHold?(): void;
  onDraft(text: string): void;
  onFinal(text: string): void;
  onError(message: string): void;
  onEnd(): void;
};

interface LocalResult {
  isFinal: boolean;
  0: { transcript: string };
}

interface LocalRecognizer {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  processLocally: boolean;
  onresult: ((event: {results: ArrayLike<LocalResult>}) => void) | null;
  onerror: ((event: {error: string}) => void) | null;
  onend: (() => void) | null;
  start(): void;
  abort(): void;
}

type LocalRecognition = {
  new(): LocalRecognizer;
  available?(options: { langs: string[]; processLocally: true }): Promise<string>;
};

const unavailable = "当前浏览器缺少可用的本地中文识别。可以使用系统听写或键入文字。";

/** A caller-owned, one-utterance microphone session. Never falls back to cloud recognition. */
export function startLocalVoiceInput(callbacks: VoiceCallbacks): () => void {
  const host = window as Window & {
    SpeechRecognition?: LocalRecognition;
    webkitSpeechRecognition?: LocalRecognition;
  };
  const Engine = host.SpeechRecognition ?? host.webkitSpeechRecognition;
  let recognizer: LocalRecognizer | undefined;
  let finished = false;
  const end = (error?: string) => {
    if (finished) return;
    finished = true;
    if (error) callbacks.onError(error);
    callbacks.onEnd();
  };
  const missing = () => {
    if (finished) return;
    if (!callbacks.onUnavailable) return end(unavailable);
    finished = true;
    callbacks.onUnavailable();
  };
  async function listen() {
    if (!Engine?.available ||
        await Engine.available({ langs: ["zh-CN"], processLocally: true }) !== "available") {
      missing();
      return;
    }
    if (finished) return;
    const local = new Engine();
    if (!("processLocally" in local)) {
      missing();
      return;
    }
    recognizer = local;
    local.processLocally = true;
    local.lang = "zh-CN";
    local.continuous = false;
    local.interimResults = true;
    local.onend = () => end();
    local.onerror = event => end("本机语音识别未完成（" + event.error + "），可以键入文字。");
    local.onresult = event => {
      if (finished || !event.results.length) return;
      const results = Array.from(event.results);
      const text = results.map(part => part[0].transcript).join("").trim();
      if (!text) return;
      if (results.every(part => part.isFinal)) {
        finished = true;
        try { callbacks.onFinal(text); } finally { callbacks.onEnd(); }
      } else callbacks.onDraft(text);
    };
    local.start();
  }
  // Return the disposer before callbacks can update the caller's ownership state.
  void Promise.resolve().then(listen).catch(missing);
  return () => {
    if (finished) return;
    end();
    recognizer?.abort();
  };
}


/** Send recording only to this same-origin local companion after explicit microphone input. */
export function startCompanionVoiceInput(callbacks: VoiceCallbacks, canTranscribe: boolean, thread?: string) {
  const abort = new AbortController();
  let capture: ReturnType<typeof startVoiceCapture> | undefined;
  let stopNative: (() => void) | undefined;
  let binding: string | undefined;
  let prefix: Promise<void> = Promise.resolve();
  let held = false;
  let uploading = false;
  let finished = false;
  const end = () => { if (!finished && !abort.signal.aborted) { finished = true; callbacks.onEnd(); } };
  const query = () => new URLSearchParams({thread_id: thread || "", capture_id: binding || ""});
  function closeBinding() {
    if (!binding) return;
    const url = "/api/xiaoxun/voice-capture?" + query();
    binding = undefined;
    void fetch(url, {method:"POST", redirect:"error", keepalive:true}).catch(() => {});
  }
  function record() {
    if (abort.signal.aborted || finished) return;
    if (!canTranscribe) { callbacks.onError(unavailable); end(); return; }
    capture = startVoiceCapture({
      onError: callbacks.onError,
      onEnd: () => { if (!uploading) { closeBinding(); end(); } },
      onPrefix: binding ? blob => {
        prefix = prefix.then(async () => {
          if (!binding || held || abort.signal.aborted) return;
          const response = await fetch("/api/xiaoxun/transcribe?" + query(), {
            method:"POST", body:blob, redirect:"error", signal:abort.signal,
          });
          if (!response.ok) throw Error("中途语音未能确认。");
          const result = await response.json();
          held = result.held === true;
          if (held && !abort.signal.aborted) callbacks.onHold?.();
        }).catch(() => { if (binding && !abort.signal.aborted) callbacks.onError("中途语音未能确认，请在输入框核对后发送。"); });
      } : undefined,
      onAudio: async blob => {
        uploading = true;
        closeBinding();
        try {
          await prefix;
          const response = await fetch("/api/xiaoxun/transcribe", {
            method:"POST", body:blob, redirect:"error", signal:abort.signal,
          });
          const result = await response.json();
          if (!response.ok || !result.text) throw Error(result.detail || "本机转写失败。");
          if (!abort.signal.aborted) callbacks.onFinal(result.text);
        } catch (e) {
          if (!abort.signal.aborted) callbacks.onError(e instanceof Error ? e.message : "本机转写失败。");
        } finally { end(); }
      },
    });
  }
  async function listen() {
    if (canTranscribe && thread) {
      try {
        const resp = await fetch("/api/xiaoxun/voice-capture?" + new URLSearchParams({thread_id:thread}), {
          method:"POST", redirect:"error", signal:AbortSignal.any([abort.signal, AbortSignal.timeout(1200)]),
        });
        if (resp.ok) binding = (await resp.json()).capture_id || undefined;
      } catch { /* Standard local transcription remains available. */ }
      if (abort.signal.aborted || finished) { closeBinding(); return; }
      if (binding) { record(); return; }
    }
    stopNative = startLocalVoiceInput({...callbacks, onEnd:end, onUnavailable:record});
  }
  void listen();
  return {
    finish() { closeBinding(); if (capture) capture.finish(); else if (stopNative) stopNative(); else end(); },
    cancel() { closeBinding(); abort.abort(); capture?.cancel(); stopNative?.(); },
  };
}
