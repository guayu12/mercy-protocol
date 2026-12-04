"""Short, user-triggered Mandarin transcription with an installed, offline Whisper model."""
import asyncio
import io
import importlib.util
import json
import os
import sys
from pathlib import Path

MAX_SECONDS = 12
MAX_BYTES = 2 * 1024 * 1024
RATE = 16_000
TIMEOUT_SECONDS = 35
_FORMAT = {"audio/wav": "wav", "audio/webm": "webm"}
_worker_slot = asyncio.Semaphore(1)


def _installation():
    interpreter = os.environ.get("MERCY_ASR_PYTHON") or sys.executable
    model_dir = os.environ.get("MERCY_ASR_MODEL")
    if not model_dir or not all((Path(model_dir) / name).is_file() for name in ("model.bin", "config.json", "tokenizer.json")):
        raise RuntimeError("本机未配置离线中文语音模型。")
    if not os.path.isabs(interpreter) or not os.access(interpreter, os.X_OK):
        raise RuntimeError("本机未配置可用的离线语音解释器。")
    if not os.environ.get("MERCY_ASR_PYTHON") and importlib.util.find_spec("faster_whisper") is None:
        raise RuntimeError("当前 Python 环境缺少离线语音引擎。")
    return interpreter, str(Path(model_dir).resolve())


def configured() -> bool:
    """Cheap capability check for the UI; the worker still reports actual import/decode errors."""
    try:
        _installation()
    except RuntimeError:
        return False
    return True


async def transcribe_local(audio: bytes, content_type: str) -> str:
    """Decode up to 12 s from memory. Cancellation terminates the isolated worker."""
    fmt = _FORMAT.get(content_type.partition(";")[0].strip().lower())
    if not fmt or not audio or len(audio) > MAX_BYTES:
        raise ValueError("请提交 2 MiB 以内的短 WAV 或 WebM 语音。")
    interpreter, model_dir = _installation()
    if _worker_slot.locked():
        raise RuntimeError("本机正在转写上一段语音，请稍后再试。")
    async with _worker_slot:
        worker = await asyncio.create_subprocess_exec(
            interpreter, "-B", str(Path(__file__).resolve()), fmt, model_dir,
            env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            output, _ = await asyncio.wait_for(worker.communicate(audio), TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            raise TimeoutError("本机语音转写超时。") from None
        finally:
            if worker.returncode is None:
                try:
                    worker.kill()
                except ProcessLookupError:
                    pass
                await worker.wait()
    if worker.returncode:
        raise RuntimeError("本地语音引擎不可用，请检查离线识别环境。")
    result = json.loads(output)
    if result.get("error"):
        raise ValueError(result["error"])
    if not result.get("text"):
        raise ValueError("没有识别出可用的语音。")
    return result["text"]


def _decode(raw, fmt):
    import av
    import numpy as np

    parts = []
    count = 0
    # Select the demuxer explicitly. All content comes from bytes; no media URLs are opened.
    with av.open(io.BytesIO(raw), format=fmt, options={"protocol_whitelist": "pipe"}) as media:
        if len(media.streams.audio) != 1 or len(media.streams) != 1:
            raise ValueError("请提供只有一个音轨的语音。")
        converter = av.AudioResampler(format="flt", layout="mono", rate=RATE)
        def append(frames):
            nonlocal count
            for normalized in frames:
                count += normalized.samples
                if count > MAX_SECONDS * RATE:
                    raise ValueError("单段语音最长 12 秒。")
                parts.append(normalized.to_ndarray().ravel())
        for frame in media.decode(audio=0):
            append(converter.resample(frame))
        append(converter.resample(None))
    if count < RATE // 5:
        raise ValueError("语音太短。")
    return np.concatenate(parts)


def _worker(fmt, model_dir):
    import av
    from faster_whisper import WhisperModel
    data = sys.stdin.buffer.read(MAX_BYTES + 1)
    if fmt not in _FORMAT.values() or len(data) > MAX_BYTES:
        raise ValueError("语音格式或大小不符合要求。")
    try:
        samples = _decode(data, fmt)
    except av.error.FFmpegError:
        raise ValueError("不能解码这段语音。") from None
    model = WhisperModel(model_dir, device="cpu", compute_type="int8", cpu_threads=4, local_files_only=True)
    segments, _ = model.transcribe(samples, language="zh", beam_size=3, condition_on_previous_text=False,
                                   vad_filter=True, vad_parameters={"min_silence_duration_ms": 400})
    return "".join(segment.text.strip() for segment in segments).strip()


if __name__ == "__main__":
    try:
        response = {"text": _worker(*sys.argv[1:])}
    except ValueError as error:
        response = {"error": str(error)}
    print(json.dumps(response, ensure_ascii=False))
