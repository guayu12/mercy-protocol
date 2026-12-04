type CaptureCallbacks = {
  onAudio(blob: Blob): void;
  onPrefix?(blob: Blob): void;
  onError(message: string): void;
  onEnd(): void;
};

/** Call from an explicit user gesture. No fetch or automatic microphone acquisition on load. */
export function startVoiceCapture(callbacks: CaptureCallbacks): {finish(): void; cancel(): void} {
  const mime = "audio/webm;codecs=opus";
  const chunks: Blob[] = [];
  let stream: MediaStream | undefined;
  let recorder: MediaRecorder | undefined;
  let timer: number | undefined;
  const prefixTimers: number[] = [];
  let prefixPending = false;
  let ended = false;
  function end(error?: string) {
    if (ended) return;
    ended = true;
    window.clearTimeout(timer);
    prefixTimers.forEach(timer => window.clearTimeout(timer));
    if (recorder?.state === "recording") recorder.stop();
    stream?.getTracks().forEach(track => track.stop());
    if (error) callbacks.onError(error);
    callbacks.onEnd();
  }
  function finish() {
    if (recorder?.state === "recording") recorder.stop();
    else if (!recorder) end();
  }
  async function listen() {
    if (ended) return;
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined" || !MediaRecorder.isTypeSupported(mime)) {
      end("当前浏览器无法采集本地 WebM 语音。");
      return;
    }
    const opened = await navigator.mediaDevices.getUserMedia({audio:true});
    if (ended) { opened.getTracks().forEach(track => track.stop()); return; }
    stream = opened;
    recorder = new MediaRecorder(opened, {mimeType:mime, audioBitsPerSecond:64000});
    recorder.ondataavailable = e => {
      if (ended || !e.data.size) return;
      chunks.push(e.data);
      if (prefixPending && recorder?.state === "recording") {
        prefixPending = false;
        callbacks.onPrefix?.(new Blob(chunks, {type:mime}));
      }
    };
    recorder.onerror = () => end("本机录音失败。");
    recorder.onstop = () => {
      if (ended) return;
      const blob = new Blob(chunks, {type:mime});
      if (!blob.size) { end("没有录到语音。"); return; }
      try { callbacks.onAudio(blob); } finally { end(); }
    };
    recorder.start();
    if (callbacks.onPrefix) for (const delay of [3000, 7100]) prefixTimers.push(window.setTimeout(() => {
      if (recorder?.state === "recording") {
        prefixPending = true;
        recorder.requestData();
      }
    }, delay));
    // Allow the recorder to flush below the server's 12-second decoded-audio limit.
    timer = window.setTimeout(finish, 11_500);
  }
  void Promise.resolve().then(listen).catch(() => end("无法打开麦克风，请检查浏览器权限。"));
  return {finish, cancel: () => end()};
}
