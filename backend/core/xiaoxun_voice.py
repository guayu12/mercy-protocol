"""macOS on-device speech for Xiaoxun's local experience."""
import asyncio
import base64
import sys
import tempfile
import wave
from pathlib import Path


async def synthesize_local(text: str) -> dict:
    """Return a WAV in the same envelope consumed by the existing speech player."""
    if sys.platform != "darwin":
        raise RuntimeError("本机合成需要 macOS 系统语音。")
    if not text.strip() or len(text) > 16000:
        raise ValueError("每次本机朗读需要 1 至 16000 字。")
    with tempfile.TemporaryDirectory(prefix="mercy-voice-") as directory:
        target = Path(directory) / "speech.wav"
        source = Path(directory) / "speech.txt"
        source.write_text(text, encoding="utf-8")
        process = await asyncio.create_subprocess_exec(
            "/usr/bin/say", "-v", "Tingting", "-o", str(target),
            "--file-format=WAVE", "--data-format=LEI16@22050", "-f", str(source),
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            status = await asyncio.wait_for(process.wait(), timeout=60)
        finally:
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
                await process.wait()
        if status or not target.is_file():
            raise RuntimeError("本机中文语音合成失败。")
        with wave.open(str(target), "rb") as recording:
            if recording.getnframes() == 0:
                raise RuntimeError("系统语音返回空音频，请检查 macOS 本地语音权限。")
        return {
            "audio": base64.b64encode(target.read_bytes()).decode("ascii"),
            "mime": "audio/wav",
            "visemes": [],
        }
