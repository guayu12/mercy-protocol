import hashlib
import io
import json

from PIL import Image
import pytest

from core import media_store
from core.xiaoxun_focus import bind_focus, focus_is_current


def image_bytes(marker):
    image = Image.new("RGB", (20, 12), "#e5e8ed")
    image.paste(marker, (10, 0, 20, 12))
    data = io.BytesIO()
    image.save(data, format="PNG")
    return data.getvalue()


@pytest.mark.asyncio
async def test_two_images_scope_revision_and_safety(tmp_path):
    await media_store.init_store(str(tmp_path / "session.db"))
    try:
        red, blue = image_bytes("#b40812"), image_bytes("#160aa1")
        old = await media_store.register_legacy_image("owner", red)
        new = await media_store.register_legacy_image("owner", blue)
        outsider = await media_store.register_legacy_image("other", blue)
        not_shown = await media_store.register_legacy_image("owner", red)
        await media_store.set_stage("owner", [
            {"kind": "image", "media_id": new["media_id"]},
            {"kind": "image", "media_id": old["media_id"]},
        ], "两张截图", "normal")
        async def resolve(text, attachments=(), revision=1):
            return await bind_focus("owner", text, list(attachments), task_id="T1", revision=revision)

        before = (await resolve("旧图左列"))["binding"]
        assert before["sha256"] == hashlib.sha256(red).hexdigest()
        assert before["region"] == "left_column" and before["media_id"] == old["media_id"]
        after = (await resolve("新图右列", [new["media_id"]], 2))["binding"]
        assert after["source_text"] == "新图右列" and after["region"] == "right_column"
        assert after["sha256"] == hashlib.sha256(blue).hexdigest()
        assert after["media_id"] == new["media_id"]
        assert not focus_is_current(before, thread_id="owner", task_id="T1", revision=2, current_binding=after)
        assert not focus_is_current(after, thread_id="other", task_id="T1", revision=2, current_binding=after)
        assert not focus_is_current(after, thread_id="owner", task_id="T2", revision=2, current_binding=after)
        assert focus_is_current(after, thread_id="owner", task_id="T1", revision=2, current_binding=after)
        same_revision = (await resolve("前一张左列", revision=2))["binding"]
        assert not focus_is_current(same_revision, thread_id="owner", task_id="T1", revision=2, current_binding=after)
        for words in ["看截图", "看新图左列和右列", "看新图旧图", "新图第三列"]:
            assert (await resolve(words))["status"] == "clarify"
        for unavailable in [outsider["media_id"], str(tmp_path / "session.db"), "nonexistent-id"]:
            assert (await resolve("看新图右列", [unavailable]))["binding"] is None
        assert (await resolve("继续调查"))["status"] == "unrelated"
        assert await media_store.get_media(before["media_id"], thread_id="owner")
        # A same-thread registered upload that is absent from both inputs never becomes the latest.
        assert after["media_id"] != not_shown["media_id"]
        assert (await media_store.get_stage("owner"))["items"][1]["media_id"] == before["media_id"]
        print(json.dumps({"r1": before, "r2": after}, ensure_ascii=False))
    finally:
        await media_store.close_store()


@pytest.mark.asyncio
async def test_external_or_missing_registered_path_is_never_read(tmp_path):
    await media_store.init_store(str(tmp_path / "session.db"))
    try:
        data = image_bytes("white")
        outside = tmp_path / "m_outside"
        outside.write_bytes(data)
        link = media_store.media_directory() / "m_link"
        link.symlink_to(outside)
        for path in [outside, link, media_store.media_directory() / "m_missing"]:
            item = await media_store.register_media("owner", "image", "upload", "image/png",
                                                   "截图", path=str(path), byte_count=len(data))
            answer = await bind_focus("owner", "看新图", [item["media_id"]], task_id="T1", revision=1)
            assert answer["status"] == "clarify" and answer["binding"] is None
    finally:
        await media_store.close_store()


@pytest.mark.asyncio
async def test_text_reference_and_unnamed_image_use_conversation_context(tmp_path):
    await media_store.init_store(str(tmp_path / "session.db"))
    try:
        async def resolve(text):
            return await bind_focus("owner", text, [], task_id="T1", revision=1)

        note = "我只是赶时间，没生气。刚才那张带伞的便签，四个字就行。"
        assert (await resolve(note))["status"] == "unrelated"
        assert (await resolve("看这张。"))["status"] == "unrelated"
        assert (await resolve("看这张图。"))["status"] == "clarify"
        image = await media_store.register_legacy_image("owner", image_bytes("red"))
        await media_store.set_stage("owner", [{"kind": "image", "media_id": image["media_id"]}], "截图", "normal")
        assert (await resolve(note))["status"] == "unrelated"
        assert (await resolve("看这张。"))["binding"]["media_id"] == image["media_id"]
        assert (await resolve("看这张照片的右列。"))["binding"]["region"] == "right_column"
    finally:
        await media_store.close_store()
