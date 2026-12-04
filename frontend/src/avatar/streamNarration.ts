import type { AudioDelivery } from "../chat/types";
import processorUrl from "./pcm-output.worklet.js?url&no-inline";

const RATE = 24000;
const MAX_BYTES = RATE * 2 * 360;

export interface NarrationCallbacks {
  authorize: () => Promise<Response>;
  started: () => void;
  position: (milliseconds: number) => void;
  receipt: (delivery: AudioDelivery, key: string, stage: "audio_progress" | "audio_ended", ms: number) => void;
}

// The server binds the canonical 44-byte PCM WAV header followed by the exact received bytes.
async function wavHash(chunks: Uint8Array[], bytes: number) {
  const wav = new Uint8Array(44 + bytes);
  const view = new DataView(wav.buffer);
  const ascii = (position: number, text: string) => {
    for (let i = 0; i < text.length; i++) wav[position + i] = text.charCodeAt(i);
  };
  ascii(0, "RIFF"); view.setUint32(4, bytes + 36, true); ascii(8, "WAVEfmt ");
  view.setUint32(16,16,true); view.setUint16(20,1,true); view.setUint16(22,1,true);
  view.setUint32(24,RATE,true); view.setUint32(28,RATE*2,true);
  view.setUint16(32,2,true); view.setUint16(34,16,true); ascii(36,"data"); view.setUint32(40,bytes,true);
  let offset = 44;
  for (const chunk of chunks) { wav.set(chunk, offset); offset += chunk.length; }
  const hash = await crypto.subtle.digest("SHA-256", wav);
  return Array.from(new Uint8Array(hash), b => b.toString(16).padStart(2,"0")).join("");
}

type Terminal = "done" | "unconfirmed";
export async function playNarration(response: Response, signal: AbortSignal, cb: NarrationCallbacks): Promise<Terminal> {
  signal.throwIfAborted();
  if (!response.body) throw new Error("阶跃没有返回语音流。");
  const reader = response.body.getReader();
  const ctx = new AudioContext({sampleRate: RATE});
  const chunks: Uint8Array[] = [];
  let bytes = 0, rendered = 0, queued = 0;
  let terminal: Terminal | undefined;
  let connected = false, tailReady = false;
  let delivery: AudioDelivery | undefined;
  let receiptKey: string | null = null;
  let progressSent = false;
  let node: AudioWorkletNode | undefined;
  let resolveDrain!: (frames: number) => void, rejectDrain!: (cause: Error) => void;
  const drained = new Promise<number>((resolve, reject) => { resolveDrain = resolve; rejectDrain = reject; });
  void drained.catch(() => undefined);

  const stopOutput = () => {
    node?.disconnect();
    void reader.cancel().catch(() => undefined);
    void ctx.close().catch(() => undefined);
  };
  const cancel = () => {
    stopOutput();
    rejectDrain(new DOMException("播放已取消", "AbortError"));
  };
  signal.addEventListener("abort", cancel, {once:true});
  const progress = () => {
    if (!progressSent && delivery && receiptKey && rendered > 0) {
      progressSent = true;
      cb.receipt(delivery, receiptKey, "audio_progress", Math.max(1, Math.round(rendered / RATE * 1000)));
    }
  };
  const requirePermission = async () => {
    const permission = await cb.authorize();
    signal.throwIfAborted();
    if (!permission.ok) throw new Error("这段语音的播放许可已失效。");
  };
  const playPending = async (permissionChecked = false) => {
    if (!node) return;
    if (!connected) {
      if (bytes < RATE && !terminal && !tailReady) return;
      if (!permissionChecked) await requirePermission();
      let resumeTimeout = 0;
      try {
        await Promise.race([ctx.resume(), new Promise<never>((_, reject) => {
          resumeTimeout = window.setTimeout(() => reject(new Error("浏览器尚未允许播放音频。")), 6000);
        })]);
      } finally { window.clearTimeout(resumeTimeout); }
      signal.throwIfAborted();
      node.connect(ctx.destination);
      connected = true;
    }
    while (queued < chunks.length) {
      const b = chunks[queued++];
      // atob decoded into a fresh, aligned buffer; supported browser hosts are little-endian.
      node.port.postMessage(new Int16Array(b.buffer, b.byteOffset, b.byteLength / 2));
    }
  };
  const accept = async (line: string) => {
    if (!line.trim()) return;
    if (terminal) throw new Error("终止帧之后又收到语音数据。");
    const frame = JSON.parse(line);
    if (frame.type === "error") throw new Error(typeof frame.detail === "string" ? frame.detail : "阶跃语音连接中断。");
    if (frame.type === "pcm" && typeof frame.audio === "string") {
      if (tailReady) throw new Error("尾音标记之后又收到语音数据。");
      const part = Uint8Array.from(atob(frame.audio), c => c.charCodeAt(0));
      if (!part.length || part.length % 2 || bytes + part.length > MAX_BYTES) throw new Error("阶跃返回的音频块无效。");
      chunks.push(part);
      bytes += part.length;
      await playPending();
    } else if (frame.type === "tail_ready" || frame.type === "unconfirmed") {
      if (!bytes || !Number.isSafeInteger(frame.pcm_bytes) || frame.pcm_bytes !== bytes || frame.delivery != null)
        throw new Error("阶跃返回的末尾记录和已接收的音频不一致。");
      if (frame.type === "tail_ready" && tailReady) throw new Error("尾音标记重复。");
      await requirePermission();
      if (frame.type === "tail_ready") {
        tailReady = true;
        await playPending(true);
        node!.port.postMessage("tail_ready");
      } else {
        terminal = "unconfirmed";
        await playPending(true);
      }
    } else if (frame.type === "done" && bytes) {
      terminal = "done";
      if (frame.delivery) {
        if (await wavHash(chunks, bytes) !== frame.delivery.audio_sha256) throw new Error("语音与该任务的输出不一致。");
        delivery = frame.delivery;
        const current = await cb.authorize();
        signal.throwIfAborted();
        if (!current.ok) throw new Error("这段语音的播放许可已失效。");
        receiptKey = current.headers.get("X-Mercy-Playback-Key");
        progress();
      }
      await playPending();
    } else throw new Error("阶跃返回了不能识别的语音帧。");
  };
  try {
    await ctx.audioWorklet.addModule(processorUrl);
    signal.throwIfAborted();
    if (ctx.sampleRate !== RATE) throw new Error("当前浏览器无法播放 24 kHz 流式语音。");
    node = new AudioWorkletNode(ctx, "mercy-narration", {outputChannelCount:[1]});
    node.onprocessorerror = () => {
      stopOutput();
      rejectDrain(new Error("浏览器语音渲染失败。"));
    };
    node.port.onmessage = ({data}) => {
      if (signal.aborted) return;
      rendered = data.frames;
      cb.position(Math.round(rendered / RATE * 1000));
      if (data.type === "started") cb.started();
      if (data.type === "progress") progress();
      if (data.type === "drained") resolveDrain(rendered);
    };
    const decoder = new TextDecoder("utf-8", {fatal:true});
    let pending = "";
    for (;;) {
      const packet = await reader.read();
      signal.throwIfAborted();
      pending += decoder.decode(packet.value, {stream:!packet.done});
      let index: number;
      while ((index = pending.indexOf("\n")) >= 0) {
        await accept(pending.slice(0,index));
        pending = pending.slice(index+1);
      }
      if (pending.length > 2 * 1024 * 1024) throw new Error("语音帧过长。");
      if (packet.done) break;
    }
    if (pending.trim()) await accept(pending);
    if (!terminal) throw new Error("连接在完成标记之前关闭。");
    node.port.postMessage(null);
    let drainTimeout = 0;
    let frames: number;
    try {
      const remainingMs = Math.ceil((bytes / 2 - rendered) / RATE * 1000);
      frames = await Promise.race([drained, new Promise<never>((_, reject) => {
        drainTimeout = window.setTimeout(() => reject(new Error("浏览器未完成播放。")), remainingMs + 12000);
      })]);
    } finally { window.clearTimeout(drainTimeout); }
    signal.throwIfAborted();
    if (frames * 2 !== bytes) throw new Error("语音播放未完成。");
    if (terminal === "unconfirmed") {
      const final = await cb.authorize();
      signal.throwIfAborted();
      if (!final.ok) throw new Error("这段语音的播放许可已失效。");
    } else if (delivery && receiptKey) {
      const final = await cb.authorize();
      signal.throwIfAborted();
      if (final.ok && final.headers.get("X-Mercy-Playback-Key") === receiptKey)
        cb.receipt(delivery, receiptKey, "audio_ended", Math.round(frames / RATE * 1000));
    }
    return terminal;
  } catch (e) {
    if (signal.aborted) throw e;
    const reason = e instanceof Error ? e.message : "未知原因。";
    throw new Error((rendered ? "朗读中断。" : "本次朗读未完成。") + " " + reason);
  } finally {
    signal.removeEventListener("abort",cancel);
    if (node) { node.port.onmessage = null; node.port.close(); }
    stopOutput();
  }
}
