"""Root launcher for the FastAPI visual Web UI of mini-agent-harness."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import uvicorn

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run mini-agent-harness FastAPI Web UI")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--mock", action="store_true", help="Force offline mock LLM mode")
    args = parser.parse_args()

    if args.mock:
        os.environ["MINI_AGENT_MOCK"] = "1"

    from mini_agent.server import create_app

    app = create_app(mock_mode=args.mock)
    print(f"mini-agent-harness Web UI -> http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
