"""Run with backend/venv/bin/python -B from the repository root."""
import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--official-reads", choices=("on","off"), default=os.environ.get("MERCY_XIAOXUN_OFFICIAL_READS","on"))
    parser.add_argument("--resume", type=Path, help="previous isolated instance directory")
    args = parser.parse_args()
    if args.resume:
        directory = args.resume.resolve(strict=True)
        if not (directory / ".xiaoxun-demo").is_file():
            parser.error("not an isolated instance")
    else:
        directory = Path(tempfile.mkdtemp(prefix="mercy-xiaoxun-")).resolve()
        (directory / ".xiaoxun-demo").touch()
        subprocess.run(["node", HERE / "build.mjs", directory], cwd=ROOT, check=True)
    os.environ.update(MERCY_XIAOXUN_LOCAL="1", MERCY_XIAOXUN_DATA=str(directory),
                      MERCY_XIAOXUN_OFFICIAL_READS=args.official_reads)
    os.chdir(directory)
    sys.path.insert(0, str(ROOT / "backend"))
    import uvicorn
    from fastapi.staticfiles import StaticFiles
    from core import runtime_logs
    from main import app
    app.mount("/", StaticFiles(directory=directory / "site", html=True), name="existing-react-app")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", args.port))
        port = listener.getsockname()[1]
        print(f"Official HTTPS reads: {args.official_reads} (A/B/C use labeled local samples)\nApp: http://127.0.0.1:{port}/?xiaoxunPilot=1\nInstance: {directory}", flush=True)
        uvicorn.Server(uvicorn.Config(app, log_level=runtime_logs.minimum_level(), access_log=False, timeout_graceful_shutdown=2)).run(sockets=[listener])


if __name__ == "__main__":
    main()
