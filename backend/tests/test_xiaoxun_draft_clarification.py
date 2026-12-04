from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from core.xiaoxun_tasks import TaskConversation, draft_topics

ORIGINAL = "请用官方文档,比较github和githLab,插一茶草稿能不能合并,怎么改成和省月。 两家是 GitHub 和 GitLab。 仅查官网，不登录，也不实际操作仓库。"


@pytest.mark.asyncio
async def test_missing_question_and_resolution():
    with TemporaryDirectory() as temp:
        calls = []
        async def search(query):
            calls.append(query)
            return {"results":[]}
        tasks = TaskConversation(Path(temp)/"ledger.db", search=search)
        async def say(thread, words, ident):
            reply, pending = await tasks.handle(thread, words, ident)
            if pending:
                await pending[1]
            return reply
        try:
            for thread, phrase in [("fix", ORIGINAL), ("drop", "比较 GitHub 和 GitLab 草稿能否合并，以及如何设置那个状态。"),
                                   ("cancel", ORIGINAL), ("scope", ORIGINAL), ("only", ORIGINAL)]:
                answer = await say(thread, phrase, thread+"-1")
                assert "合并" in answer and "另一项" in answer and "可审阅" not in answer
                assert tasks.current(thread) is None
            assert not calls
            await say("fresh", "我是说改为可审阅", "outside")
            assert tasks.current("fresh") is None
            await say("cancel", "取消任务", "cancel-2")
            await say("cancel", "我是说改为可审阅", "cancel-3")
            assert tasks.current("cancel") is None
            await say("fix", "我是说改为可审阅", "fix-2")
            await say("drop", "第二项不用查", "drop-2")
            before = len(calls)
            notice = await say("scope", "先只查 GitHub", "scope-2")
            assert tasks.current("scope") is None
            assert "GitHub" in notice and "另一项" in notice
            assert tasks.pending_question("scope")["subjects"] == ["GitHub"]
            assert await say("scope", "我是说，你今天冷不冷？", "chitchat") is None
            assert len(calls) == before
            await say("scope", "我是说改为可审阅", "scope-3")
            await say("only", "改成只查 GitHub 怎样转为可审阅", "only-2")
            for thread, sites, topics in [("fix",["GitHub","GitLab"],{"merge","ready"}),
                                         ("drop",["GitHub","GitLab"],{"merge"}),("scope",["GitHub"],{"merge","ready"}),
                                         ("only",["GitHub"],{"ready"})]:
                task=tasks.current(thread)
                assert task["state"]=="completed" and task["revision"]==1
                assert [q["subject"] for q in task["spec"]["queries"]]==sites
                assert all(draft_topics(q["query"])==topics for q in task["spec"]["queries"])
                assert {"no_login","no_repository_mutation","official_sources_only"} <= set(task["spec"]["constraints"])
                assert tasks.pending_question(thread) is None
        finally:
            await tasks.pilot.close()


@pytest.mark.asyncio
async def test_clear_requests_and_new_assignment(tmp_path):
    async def empty(query):
        return {"results":[]}
    tasks=TaskConversation(tmp_path/"ledger.db",search=empty)
    try:
        for thread, words in [
            ("single","GitHub 的草稿能不能合并？"),("ready","请核对 GitHub 的草稿怎样转为可审阅。"),
            ("double", "请比较 GitHub 和 GitLab 的草稿能否合并，以及怎样改为可供审阅的状态。")]:
            reply, pending=await tasks.handle(thread,words,thread)
            assert pending and "没听清" not in reply
            if thread=="single":
                assert "审阅" not in reply
            await pending[1]
        await tasks.handle("replace",ORIGINAL,"ask")
        _, pending=await tasks.handle("replace","比较 A 和 B 的语音样本","replace")
        await pending[1]
        assert tasks.pending_question("replace") is None
        assert tasks.current("replace")["spec"]["queries"][0]["subject"]=="A"
    finally:
        await tasks.pilot.close()
