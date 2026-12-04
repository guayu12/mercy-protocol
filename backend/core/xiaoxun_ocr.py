"""Local macOS Vision transcription of a user-selected screenshot region."""
import asyncio
import io
from pathlib import Path
import sys

from PIL import Image, ImageOps

MAX_PIXELS = 12_000_000
SWIFT = Path("/usr/bin/swift")
WORKER = Path(__file__).with_suffix(".swift")
MAX_SECONDS = 20
slot = asyncio.Semaphore(1)


def _prepare(raw, region):
    try:
        source = Image.open(io.BytesIO(raw))
    except Image.DecompressionBombError:
        raise ValueError("图片太大，先裁小一点再发给我。") from None
    with source:
        if source.width * source.height > MAX_PIXELS:
            raise ValueError("图片太大，先裁小一点再发给我。")
        image = ImageOps.exif_transpose(source)
        w, h = image.size
        if region == "right_column":
            image = image.crop((w // 2, 0, w, h))
        elif region == "left_column":
            image = image.crop((0, 0, max(1, w // 2), h))
        if "A" in image.getbands() or "transparency" in image.info:
            rgba = image.convert("RGBA")
            image = Image.new("RGB", rgba.size, "white")
            image.paste(rgba, mask=rgba.getchannel("A"))
        image.thumbnail((2400, 2400))
        encoded = io.BytesIO()
        image.convert("RGB").save(encoded, format="PNG")
        return encoded.getvalue()


async def recognize(raw, region):
    if sys.platform != "darwin" or not SWIFT.is_file():
        raise RuntimeError("这台电脑没有可用的本机截图识字工具。")
    image = await asyncio.to_thread(_prepare, raw, region)
    proc = await asyncio.create_subprocess_exec(str(SWIFT), str(WORKER), stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
    try:
        out, _ = await asyncio.wait_for(proc.communicate(image), MAX_SECONDS)
    except asyncio.TimeoutError:
        raise RuntimeError("本机识字超时了。") from None
    finally:
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            await proc.wait()
    if proc.returncode:
        raise RuntimeError("本机识字工具运行失败。")
    return out.decode().strip()[:600]
