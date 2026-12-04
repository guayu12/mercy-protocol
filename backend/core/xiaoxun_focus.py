"""Bind a user's screenshot reference and read its selected area on explicit request."""
import asyncio
import hashlib
import os
from pathlib import Path
import re
import stat

from core import media_store, xiaoxun_ocr


_NEW = re.compile(r"新(?:的)?(?:截?图|截图|那?张)|最新|刚(?:才|刚)?(?:发|传)")
_OLD = re.compile(r"旧(?:的)?(?:截?图|截图|那?张)|前一张|上一张|之前那张")
_IMAGE = re.compile(r"截图|图片|照片|新图|旧图|[这那张幅]图|图[中里上]|[左右](?:侧|边)?[栏列]")
_UNNAMED_IMAGE = re.compile(
    r"(?:这|那|上一|前一|下一|后一)张"
    r"(?:(?:呢|吧|怎么样)?[呀啊。？！，!?\s]*$|(?:上|里|中)?(?:写|画)(?:着|了|的)?(?:什么|啥))"
)
_REGIONS = {"right_column": re.compile(r"右(?:边|侧)?(?:那|这)?(?:一)?列|右栏"),
            "left_column": re.compile(r"左(?:边|侧)?(?:那|这)?(?:一)?列|左栏")}
_READ = re.compile(r"写(?:着|了|的)?(?:些)?(?:什么|啥)|读(?:一?下|出来|出|一读|给我)|念(?:一?下|出来|出)|识别|文字(?:是|内容|是什么)|什么(?:文字|字)|显示(?:的|了)?什么|内容是(?:什么|啥)")
_REGION_LABEL = {"right_column": "右列", "left_column": "左列", "whole": "整张图"}


def wants_image_text(text):
    return bool(_READ.search(text) and (_IMAGE.search(text) or _UNNAMED_IMAGE.search(text)))


def _clarify(reply):
    return {"status": "clarify", "reply": reply, "binding": None}


def _read_upload(record, include_bytes=False):
    path = Path(record["path"] or "")
    if path.parent != media_store.media_directory() or not path.name.startswith("m_"):
        raise ValueError("outside uploaded media")
    # Registration records file paths independent of the public media_id.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as uploaded:
        info = os.fstat(uploaded.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_size != record["bytes"]
                or not 0 < info.st_size <= media_store.IMAGE_LIMIT):
            raise ValueError("invalid upload")
        kind = media_store.sniff_media(uploaded.read(144))
        if kind != ("image", record["mime"]):
            raise ValueError("invalid image")
        uploaded.seek(0)
        if include_bytes:
            raw = uploaded.read(info.st_size + 1)
            if len(raw) != info.st_size:
                raise ValueError("upload changed")
            return hashlib.sha256(raw).hexdigest(), raw
        return hashlib.file_digest(uploaded, "sha256").hexdigest(), None


def focus_is_current(binding, *, thread_id, task_id, revision, current_binding):
    """A consumer supplies its current lease and most recently bound focus in that lease."""
    return bool(binding and binding == current_binding and binding["thread_id"] == thread_id
                and binding["task_id"] == task_id and binding["revision"] == revision)


async def bind_focus(thread_id: str, text: str, attachment_ids: list[str], *, task_id: str, revision: int) -> dict:
    """Read registered images in this turn or the server's stage, without mutating either."""
    stage = None
    if not attachment_ids and not _IMAGE.search(text):
        if _UNNAMED_IMAGE.search(text):
            stage = await media_store.get_stage(thread_id)
        if not any(item.get("kind") == "image" for item in (stage or {}).get("items", [])):
            return {"status": "unrelated", "reply": "", "binding": None}
    if not thread_id or not task_id or type(revision) is not int or revision < 1:
        return _clarify("这张图要用于哪项调查？")
    if stage is None:
        stage = await media_store.get_stage(thread_id)
    stage_ids = [item["media_id"] for item in (stage or {}).get("items", [])
                 if item.get("kind") == "image" and item.get("media_id")]
    ids = list(dict.fromkeys([*stage_ids, *attachment_ids]))
    if len(ids) > 20:
        return _clarify("请单独发一下你想看的那张图。")
    images = []
    for media_id in ids:
        image = await media_store.get_media(media_id, thread_id=thread_id)
        if not image or image["origin"] != "upload" or image["kind"] != "image":
            if media_id in attachment_ids or _NEW.search(text) or _OLD.search(text):
                return _clarify("我找不到这次附上的本地图片。请再发一次。")
            continue
        images.append(image)
    if not images:
        return _clarify("我这边还没有你指的图，可以把它发过来吗？")
    new, old = _NEW.search(text), _OLD.search(text)
    regions = [region for region, pattern in _REGIONS.items() if pattern.search(text)]
    if new and old:
        return _clarify("你指的是刚发的图，还是前一张？")
    if len(regions) > 1:
        return _clarify("你想先看左列，还是右列？")
    if not regions and re.search(r"左|右|上半|下半|中间|第.{1,3}[行列]|角落", text):
        return _clarify("你指的是整张图、左列，还是右列？")
    if old or new:
        images.sort(key=lambda image: image["created_at"])
        if old and len(images) < 2:
            return _clarify("我这里只有一张可定位的图。请把前一张也发来。")
        index = -2 if old else -1
        image = images[index]
        if sum(row["created_at"] == image["created_at"] for row in images) > 1:
            return _clarify("这几张图的先后分不清，请单独发一下你指的那张。")
    else:
        latest_attachments = [image for image in images if image["media_id"] in attachment_ids]
        choices = latest_attachments or images
        if len(choices) != 1:
            return _clarify("这里有几张图，你指的是新图还是前一张？")
        image = choices[0]
    region = regions[0] if regions else "whole"
    label = _REGION_LABEL[region]
    reply = f"你指的是{image['caption'] or '这张图'}的{label}。"
    try:
        if _READ.search(text):
            if xiaoxun_ocr.slot.locked():
                return _clarify("本机正在读另一张图，稍后再试。")
            async with xiaoxun_ocr.slot:
                digest, raw = await asyncio.to_thread(_read_upload, image, True)
                try:
                    words = await xiaoxun_ocr.recognize(raw, region)
                    reply = f"{label}里我读到的是：{words}" if words else f"{label}里我没有读出清楚的文字。"
                except (RuntimeError, ValueError) as exc:
                    reply = f"我找到了{label}，但没能读出文字。{exc}"
                except (OSError, SyntaxError):
                    reply = f"我找到了{label}，但无法识别这张图片。"
        else:
            digest, _ = await asyncio.to_thread(_read_upload, image)
    except (OSError, ValueError):
        return _clarify("这张图的原文件读不到了，可以重发吗？")
    binding = {"thread_id": thread_id, "task_id": task_id, "revision": revision,
               "media_id": image["media_id"], "sha256": digest, "region": region, "source_text": text}
    return {"status": "bound", "reply": reply, "binding": binding}
