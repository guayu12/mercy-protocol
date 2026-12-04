import json

import httpx
import openai
import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph._internal._constants import CONFIG_KEY_RUNTIME
from langgraph.prebuilt import ToolNode
from langgraph.runtime import DEFAULT_RUNTIME

from core import provider_errors
from core.agent import graph, search
from conftest import make_test_runtime


class LeakyError(Exception):
    status_code = 401
    body = {"error": "sk-FAKEKEY1234567890abcdef boom"}

    def __str__(self):
        return "sk-FAKEKEY1234567890abcdef boom"


def test_provider_error_classification_never_uses_exception_text():
    error = LeakyError()
    classified = provider_errors.classify(error)
    assert classified.message == "key 无效"
    assert "FAKEKEY" not in classified.message
    assert "boom" not in classified.message


def test_model_not_found_uses_clear_message():
    response = httpx.Response(
        404, request=httpx.Request("POST", "https://example.invalid")
    )
    with pytest.raises(httpx.HTTPStatusError) as error:
        response.raise_for_status()

    classified = provider_errors.classify(error.value)

    assert classified.category == "model_access"
    assert classified.message == "模型不存在或无权使用"


def test_model_not_found_code_uses_clear_message():
    class ModelNotFoundError(Exception):
        code = "model_not_found"

    classified = provider_errors.classify(ModelNotFoundError())

    assert classified.category == "model_access"
    assert classified.message == "模型不存在或无权使用"


def test_forbidden_model_access_message_is_unchanged():
    response = httpx.Response(
        403, request=httpx.Request("POST", "https://example.invalid")
    )
    with pytest.raises(httpx.HTTPStatusError) as error:
        response.raise_for_status()

    classified = provider_errors.classify(error.value)

    assert classified.category == "model_access"
    assert classified.message == "无权使用该模型"


@pytest.mark.asyncio
async def test_chat_sse_and_log_redact_provider_error(monkeypatch):
    import main

    async def no_links(*_args):
        return None

    async def failed_query(*_args):
        raise LeakyError()
        yield

    monkeypatch.setattr(main, "_register_message_links", no_links)
    monkeypatch.setattr(main, "process_query", failed_query)
    queue = main.log_bus.subscribe()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app), base_url="http://test"
        ) as client:
            response = await client.post(
                "/api/chat", json={"message": "hello", "thread_id": "redaction"}
            )
        log = await queue.get()
        assert "模型调用失败：key 无效" in response.text
        assert "sk-FAKEKEY1234567890abcdef" not in response.text
        assert "boom" not in response.text
        assert "sk-FAKEKEY1234567890abcdef" not in log
        assert "boom" not in log
        assert "LeakyError" in log
    finally:
        main.log_bus.unsubscribe(queue)


def _upstream_response(status):
    return httpx.Response(status, request=httpx.Request("POST", "https://example.invalid"))


def _upstream_http_error(status):
    response = _upstream_response(status)
    return httpx.HTTPStatusError(
        "Upstream returned an error", request=response.request, response=response
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "message", "overload"),
    [
        pytest.param(
            openai.InternalServerError(
                "Upstream unavailable", response=_upstream_response(503), body=None
            ),
            "模型服务出错", True, id="sdk-503",
        ),
        pytest.param(_upstream_http_error(503), "模型服务出错", True, id="http-503"),
        pytest.param(_upstream_http_error(401), "key 无效", False, id="http-401"),
        pytest.param(_upstream_http_error(403), "无权使用该模型", False, id="http-403"),
        pytest.param(_upstream_http_error(404), "模型不存在或无权使用", False, id="http-404"),
        pytest.param(_upstream_http_error(429), "请求太频繁", False, id="http-429"),
        pytest.param(_upstream_http_error(500), "模型服务出错", False, id="http-500"),
        pytest.param(httpx.ReadTimeout("Timed out waiting for HTTP 503"), "网络失败", False, id="timeout"),
        pytest.param(httpx.ConnectError("Unreachable"), "网络失败", False, id="offline"),
    ],
)
async def test_chat_sse_only_labels_explicit_503_as_overload(monkeypatch, error, message, overload):
    import main

    async def no_links(*_args):
        return None

    async def failed_query(*_args):
        raise error
        yield

    monkeypatch.setattr(main, "_register_message_links", no_links)
    monkeypatch.setattr(main, "process_query", failed_query)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app), base_url="http://test"
    ) as client:
        response = await client.post("/api/chat", json={"message": "hello"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    line, blank = response.text.splitlines()
    assert line.startswith("data: ")
    assert blank == ""
    expected = {"type": "error", "message": f"模型调用失败：{message}"}
    if overload:
        expected["reason"] = "service_overload"
    assert json.loads(line.removeprefix("data: ")) == expected


@pytest.mark.asyncio
async def test_toolnode_errors_and_stale_tool_calls_are_safe(monkeypatch):
    execution = []

    @tool
    async def failing_tool(value: str) -> str:
        """Raise a provider error for redaction testing."""
        execution.append(value)
        raise LeakyError()

    @tool
    async def unavailable_tool(value: str) -> str:
        """Track whether a stale tool call is executed."""
        execution.append(value)
        return "should not execute"

    runtime = make_test_runtime(set())
    monkeypatch.setattr(graph, "runtime_from", lambda _config: runtime)
    config = {
        "configurable": {
            CONFIG_KEY_RUNTIME: DEFAULT_RUNTIME,
            "runtime": runtime,
        }
    }

    error_node = ToolNode([failing_tool], handle_tool_errors=graph._safe_tool_error)
    error_result = await error_node.ainvoke(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "failing_tool", "args": {"value": "x"}, "id": "call-1"}
                    ],
                )
            ]
        },
        config,
    )
    error_text = error_result["messages"][0].content
    assert error_text == "工具执行失败：key 无效。请口头告诉用户。"
    assert "FAKEKEY" not in error_text and "boom" not in error_text

    stale_node = ToolNode(
        [unavailable_tool],
        awrap_tool_call=graph._runtime_tool_gate,
    )
    stale_result = await stale_node.ainvoke(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "unavailable_tool",
                            "args": {"value": "x"},
                            "id": "call-2",
                        }
                    ],
                )
            ]
        },
        config,
    )
    assert stale_result["messages"][0].content == "没有这个工具。"
    assert "unavailable_tool" not in stale_result["messages"][0].content
    assert execution == ["x"]


@pytest.mark.asyncio
async def test_tavily_error_redaction(monkeypatch):
    class FailingSearch:
        async def ainvoke(self, *_args, **_kwargs):
            raise LeakyError()

    monkeypatch.setattr(search, "_web_search", lambda: FailingSearch())
    result = await search.tavily_raw(
        "query", {"configurable": {"runtime": make_test_runtime(set())}}
    )
    assert result == {"error": "联网搜索失败：key 无效"}
    assert "FAKEKEY" not in str(result)
    assert "boom" not in str(result)
