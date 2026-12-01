import { API_BASE } from "../api";
import type { Speech } from "./types";

export async function readSpeech(response: Response): Promise<Speech> {
  if (!response.ok) throw new Error(`语音服务返回 HTTP ${response.status}`);
  const { audio, mime, visemes } = await response.json();
  if (typeof audio !== "string" || !audio.length) throw new Error("语音服务返回空音频");
  const bytes = Uint8Array.from(atob(audio), c => c.charCodeAt(0));
  return {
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
  time = () => this.audio && !this.audio.paused && !this.audio.ended ? this.audio.currentTime : null;
  stop = () => this.cancel?.();

  play(speech: Speech, signal: AbortSignal, onStart?: () => void): Promise<void> {
    signal.throwIfAborted();
    this.stop();
    const audio = this.audio ??= new Audio();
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
        if (error) reject(error);
        else resolve();
      };
      this.cancel = cancel;
      audio.onended = () => finish();
      audio.onerror = () => finish(new Error("音频解码或加载失败"));
      audio.onplaying = () => {
        if (!started) onStart?.();
        started = true;
        armTimeout();
      };
      audio.ontimeupdate = armTimeout;
      signal.addEventListener("abort", cancel, { once: true });
      armTimeout();
      audio.src = speech.audioUrl;
      void audio.play().catch(err => finish(err));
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
