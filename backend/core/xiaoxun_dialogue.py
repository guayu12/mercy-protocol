"""Optional loopback-only free conversation. Commands and ledger reports stay upstream."""
import asyncio
import http.client
import json
import logging
import os

logger = logging.getLogger(__name__)


def _generate(port, payload):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(payload).encode(),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"HTTP {response.status}")
        raw = response.read(65537)
        if len(raw) > 65536:
            raise ValueError("oversize response")
        value = json.loads(raw)["choices"][0]["message"]["content"]
        if not isinstance(value, str):
            raise ValueError("missing text")
        value = value.split("</think>")[-1].strip()
        if not value or "<think>" in value:
            raise ValueError("missing final answer")
        return value
    finally:
        conn.close()


async def reply(text, *, turns=(), task_hint="", persona_prompt=""):
    """Accept up to six caller-filtered chat messages ({role, content}); no tools or retries."""
    model = os.environ.get("MERCY_DIALOGUE_MODEL")
    port = os.environ.get("MERCY_DIALOGUE_PORT")
    if not model or not port:
        return None
    system = (persona_prompt + "\n此时是闲聊。只接住用户这一句话，用中文口语自然回应，一两句即可。"
              "不用每次都反问或给建议。不要编造你有身体、看得见现场或替用户做了事。"
              "任务操作和查询由另一路处理；闲聊时不播报进度、不编造任务结果。")
    system += ("\n你在屏幕里和用户发语音。只写实际要说出口的话，禁止括号旁白、动作描写、"
               "虚构自己到场、虚构用户背景。像接朋友的一句话一样，抓住用户自己提到的细节。"
               "例如朋友说‘车终于到了’，你可以说‘可算来了，等这趟车真够磨人的。’")
    if task_hint:
        system += "\n当前可用的任务背景：" + task_hint[:300]
    messages = [{"role": "system", "content": system}]
    for item in list(turns)[-6:]:
        if item.get("role") in {"assistant", "user"} and isinstance(item.get("content"), str):
            messages.append({"role": item["role"], "content": item["content"][:700]})
    messages.append({"role": "user", "content": text[:2000]})
    try:
        port = int(port)
        if not 1 <= port <= 65535:
            raise ValueError("invalid port")
        return await asyncio.to_thread(_generate, port, {
            "model": model, "messages": messages, "temperature": 0.55,
            "max_tokens": 128, "chat_template_kwargs": {"enable_thinking": False},
        })
    except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, TypeError) as exc:
        logger.warning("Local dialogue unavailable (%s)", type(exc).__name__)
        return None
