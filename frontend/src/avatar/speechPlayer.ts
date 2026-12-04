import { playNarration, type NarrationCallbacks } from "./streamNarration";
import { API_BASE } from "../api";
import levelProcessor from "./pcm-output.worklet.js?url&no-inline";
import type { Speech } from "./types";

export async function readSpeech(response: Response): Promise<Speech> {
  if (!response.ok) throw new Error(`语音服务返回 HTTP ${response.status}`);
  const { audio, mime, visemes, delivery } = await response.json();
  if (typeof audio !== "string" || !audio.length) throw new Error("语音服务返回空音频");
  const bytes = Uint8Array.from(atob(audio), c => c.charCodeAt(0));
  if (delivery) {
    const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
    if (Array.from(hash, x => x.toString(16).padStart(2, "0")).join("") !== delivery.audio_sha256) {
      throw new Error("本句音频与任务输出不一致");
    }
  }
  return {
    delivery,
    audioUrl: URL.createObjectURL(new Blob([bytes], { type: mime })),
    visemes: Array.isArray(visemes) ? visemes : [],
  };
}

export async function synthesizeLine(text: string, voiceId: string | undefined, signal: AbortSignal) {
  const response = await fetch(`${API_BASE}/api/speech`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, voice_id: voiceId }),
    signal: AbortSignal.any([signal, AbortSignal.timeout(12000)]),
  });
  return readSpeech(response);
}

/** One media element for chat, rehearsals and previews. Only a natural end counts as heard. */
export class SpeechPlayer {
  private audio?: HTMLAudioElement;
  private cancel?: () => void;
  private streamMs: number | null = null;
  time = () => this.streamMs !== null ? this.streamMs / 1000
    : this.audio && !this.audio.paused && !this.audio.ended ? this.audio.currentTime : null;
  stop = () => this.cancel?.();

  async playStream(response: Response, signal: AbortSignal, callbacks: Omit<NarrationCallbacks, "position">) {
    signal.throwIfAborted();
    this.stop();
    const exit = new AbortController();
    const cancel = () => exit.abort();
    this.cancel = cancel;
    try {
      return await playNarration(response, AbortSignal.any([signal, exit.signal]), {
        ...callbacks, position: ms => { this.streamMs = ms; },
      });
    } finally {
      if (this.cancel === cancel) {
        this.cancel = undefined;
        this.streamMs = null;
      }
    }
  }

  play(speech: Speech, signal: AbortSignal, onStart?: () => void,
       onCursor?: (stage: "audio_progress" | "audio_ended", positionMs: number) => void,
       voice?: "step"): Promise<void> {
    signal.throwIfAborted();
    this.stop();
    this.streamMs = null;
    // A MediaElementSource permanently owns its element. Keep local/rehearsal output on the plain element.
    const audio = voice === "step" ? new Audio() : this.audio ?? new Audio();
    this.audio = audio;
    const levelContext = voice === "step" ? new AudioContext() : undefined;
    // Own the entire routed graph until pause/ended has disposed of the media.
    let mediaSource: MediaElementAudioSourceNode | undefined;
    let levelOutput: AudioWorkletNode | undefined;
    return new Promise((resolve, reject) => {
      let started = false;
      let timer = 0;
      const armTimeout = () => {
        window.clearTimeout(timer);
        timer = window.setTimeout(() => finish(new Error("音频播放超时")), 12000);
      };
      const cancel = () => finish(new DOMException("播放已取消", "AbortError"));
      const finish = (error?: Error) => {
        if (this.cancel !== cancel) return;
        this.cancel = undefined;
        signal.removeEventListener("abort", cancel);
        window.clearTimeout(timer);
        audio.onended = audio.onerror = audio.onplaying = audio.ontimeupdate = null;
        audio.pause();
        audio.removeAttribute("src");
        audio.load();
        if (levelContext) {
          mediaSource?.disconnect();
          levelOutput?.disconnect();
          void levelContext.close().catch(() => undefined);
          this.audio = undefined;
        }
        if (error) reject(error);
        else resolve();
      };
      this.cancel = cancel;
      let progressed = false;
      audio.onended = event => {
        if (event.isTrusted && started && audio.ended && audio.currentTime > 0) {
          onCursor?.("audio_ended", Math.round(audio.currentTime * 1000));
        }
        finish();
      };
      audio.onerror = () => finish(new Error("音频解码或加载失败"));
      audio.onplaying = () => {
        if (!started) onStart?.();
        started = true;
        armTimeout();
      };
      audio.ontimeupdate = event => {
        armTimeout();
        if (!progressed && event.isTrusted && started && audio.currentTime >= 0.05) {
          progressed = true;
          onCursor?.("audio_progress", Math.round(audio.currentTime * 1000));
        }
      };
      signal.addEventListener("abort", cancel, { once: true });
      armTimeout();
      audio.src = speech.audioUrl;
      const startMedia = async () => {
        if (levelContext) {
          await levelContext.audioWorklet.addModule(levelProcessor);
          if (this.cancel !== cancel) return;
          mediaSource = levelContext.createMediaElementSource(audio);
          levelOutput = new AudioWorkletNode(levelContext, "mercy-step-level");
          mediaSource.connect(levelOutput).connect(levelContext.destination);
          await levelContext.resume();
          if (this.cancel !== cancel) return;
        }
        await audio.play();
      };
      void startMedia().catch(err => finish(err));
    });
  }
}

export function holdFrame(ms: number, signal: AbortSignal) {
  signal.throwIfAborted();
  return new Promise<void>((resolve, reject) => {
    const abort = () => {
      clearTimeout(timer);
      reject(signal.reason);
    };
    const timer = setTimeout(() => {
      signal.removeEventListener("abort", abort);
      resolve();
    }, ms);
    signal.addEventListener("abort", abort, { once: true });
  });
}
