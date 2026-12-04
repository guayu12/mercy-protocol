"""Launch a dedicated loopback App with a fixed, nonrenewing trial allowance."""
import argparse
import json
import logging
import os
from pathlib import Path
import runpy
import secrets
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
START = ROOT / "docs/tasks/MERCY-0003/author/start.py"
sys.path.insert(0, str(ROOT / "backend"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audience", choices=("qa", "human"))
    parser.add_argument("--chat-model", choices=("deepseek-flash", "gpt-6.2-sol"), default="deepseek-flash")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--official-reads", choices=("on", "off"), default="on")
    args = parser.parse_args()
    from core import runtime_logs
    from core.env import load_env
    from core.models import _base_url, parse_spec, provider_key
    from core.runtime import current_snapshot

    permit = HERE / ("quota-" + args.audience) / "permit.json"
    cap = json.loads(permit.read_text())
    if permit != ROOT / cap["original_permit"]:
        parser.error("use the original permit directory")
    if args.audience == "human":
        policy = ROOT / "docs/tasks/MERCY-0048/coord/human-budget/policy.json"
        os.environ["MERCY_HUMAN_BUDGET_POLICY"] = str(policy)
    else:
        os.environ.pop("MERCY_HUMAN_BUDGET_POLICY", None)
    load_env()
    gpt_trial = args.chat_model == "gpt-6.2-sol"
    if gpt_trial:
        if args.audience != "human":
            parser.error("GPT comparison requires the human trial")
        if _base_url("openai").rstrip("/") != "https://api.openai.com/v1" or not provider_key("openai"):
            parser.error("configured OpenAI connection unavailable")
        os.environ["MERCY_HUMAN_CHAT_MODEL"] = args.chat_model
    else:
        os.environ.pop("MERCY_HUMAN_CHAT_MODEL", None)
        spec = parse_spec("lite.conversation", current_snapshot().profiles_view["lite"]["conversation"])
        if ((spec.provider, spec.model, spec.effort) != ("deepseek", "deepseek-flash", "none")
                or _base_url("deepseek") != "https://api.deepseek.com" or not provider_key("deepseek")):
            parser.error("configured DeepSeek lite conversation unavailable")
    if args.resume:
        directory = args.resume.resolve(strict=True)
        identity = json.loads((directory / ".dialogue-trial").read_text())
        if identity["audience"] != args.audience or not (directory / ".xiaoxun-demo").is_file():
            parser.error("resume requires the same dedicated instance and audience")
    else:
        directory = Path(tempfile.mkdtemp(prefix="mercy-deepseek-" + args.audience + "-")).resolve()
        identity = {"audience": args.audience, "thread": "mercy-0013-synthetic" if args.audience == "qa"
                    else secrets.token_urlsafe(28)}
        (directory / ".xiaoxun-demo").touch()
        (directory / ".dialogue-trial").write_text(json.dumps(identity))
        subprocess.run(["node", START.with_name("build.mjs"), directory], cwd=ROOT, check=True)
    thread = identity["thread"]
    entry = HERE / "entry.html"
    if gpt_trial:
        # Different consent and provider. Old open tabs keep their DeepSeek-only identity.
        identity_path = directory / ".gpt-sol-thread"
        if not identity_path.exists():
            with identity_path.open("x", encoding="utf-8") as out:
                out.write(secrets.token_urlsafe(28))
        thread = identity_path.read_text(encoding="utf-8").strip()
        if not thread or thread == identity["thread"]:
            parser.error("invalid GPT trial identity")
        os.environ["MERCY_STEP_AUDITION_THREAD"] = thread
        entry = HERE / "entry-sol.html"
    page = entry.read_text().replace("THREAD_JSON", json.dumps(thread))
    if runtime_logs.minimum_level() == logging.DEBUG:
        notice = ("<p>当前为调试试聊。本机将保存你提交的文字、发给模型的上下文、"
                  "模型返回和小寻发出的回复，用来定位对话问题。诊断日志最多保留七天。</p>")
        page = page.replace('<button id="enter">', notice + '<button id="enter">')
    (directory / "site/deepseek.html").write_text(page)
    os.environ.pop("MERCY_LIVE_DIALOGUE_BUDGET", None)
    os.environ.pop("MERCY_DIALOGUE_PORT", None)
    os.environ.update(MERCY_DEEPSEEK_DIALOGUE_PERMIT=str(permit), MERCY_DIALOGUE_TRIAL_THREAD=thread)
    print("体验入口：打开下方 App 同端口的 /deepseek.html，阅读后主动进入。", flush=True)
    if args.port:
        print(f"http://127.0.0.1:{args.port}/deepseek.html", flush=True)
    sys.argv = [str(START), "--resume", str(directory), "--port", str(args.port), "--official-reads", args.official_reads]
    runpy.run_path(str(START), run_name="__main__")


if __name__ == "__main__":
    main()
