import pytest

from core.xiaoxun_tasks import listening_turn


@pytest.mark.parametrize("utterance", [
    "我今天在 GitHub 和 GitLab 之间来回核对，累死了。陪我聊两句就好，别替我查。",
    "我昨晚自己比较了 A 和 B，反复看资料看到半夜。",
    "刚把 A 和 B 的流程对照了一遍，有点烦。听我说说，不用你去搜。",
    "先聊会儿，刚才那项照常查。",
    "我都查了好久了，先听我说说，手上的调查按原定范围继续。",
])
def test_recounting_or_declining_a_new_assignment_returns_to_conversation(utterance):
    assert listening_turn(utterance)


@pytest.mark.parametrize("utterance", [
    "我有点累，还是请你帮我核对 A 和 B。只看证据。",
    "GitHub 和 GitLab 的草稿都能合并吗？",
    "对了，刚才那项先暂停，陪我歇一会儿。",
    "先不说我的事，帮我比较一下 A 和 B。",
    "只查 A，最多一条。",
])
def test_a_present_question_assignment_or_control_reaches_the_task_parser(utterance):
    assert not listening_turn(utterance)
