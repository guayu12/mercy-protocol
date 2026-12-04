from core.xiaoxun_memory_turn import MemoryTurns, referred_project


def test_personal_project_and_one_turn_preferences_have_distinct_lifetimes(tmp_path):
    memory = MemoryTurns(tmp_path / "continuity.db")
    memory.handle("我个人偏好青色，请记住。", "personal")
    memory.handle("海雀项目的客户要求用青色。", "project-a")
    memory.handle("灯塔项目的客户要求用米色。", "project-b")
    memory.handle("明天继续核对报告。", "promise")
    assert memory.choices()["配色"]["source_id"] == "personal"
    assert memory.choices("海雀")["配色"]["source_id"] == "project-a"
    assert memory.choices("灯塔")["配色"]["source_id"] == "project-b"

    assert memory.local_projection("海雀项目这次用银色。", "海雀") == [
        {"范围": "本次", "事项": "配色", "值": "银色"}
    ]
    assert memory.choices("海雀")["配色"]["value"] == "青色"
    memory.handle("青色只是客户要求，不是我的偏好；忘掉把青色当我偏好的记录。", "forget")
    reopened = MemoryTurns(tmp_path / "continuity.db")
    assert reopened.choices() == {}
    assert reopened.choices("海雀")["配色"]["version"] == 1
    assert reopened.choices("灯塔")["配色"]["value"] == "米色"
    assert [row["source_id"] for row in reopened.context()["commitments"]] == ["promise"]


def test_unnamed_project_needs_a_real_immediate_referent(tmp_path):
    memory = MemoryTurns(tmp_path / "continuity.db")
    assert memory.handle("这个项目的客户要求用灰色。", "unknown") == "这是哪个项目的要求？"
    assert memory.choices("这个") == {}
    memory.handle("我在做海雀项目，客户要求用银色。", "named")
    assert memory.choices("海雀")["配色"]["source_id"] == "named"
    assert memory.choices("我在做海雀") == {}

    history = [
        {"role": "user", "text": "我想知道海雀项目的客户要求什么颜色？"},
        {"role": "assistant", "text": "约定已经保存。"},
    ]
    assert referred_project("这个项目要用哪种颜色？", history) == "海雀"
    assert referred_project("这个项目要用哪种颜色？", []) is None
    assert referred_project("今天聊点别的。", history) is None
