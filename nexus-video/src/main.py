"""Loopback-only Uvicorn entrypoint for Nexus Video Studio (port 7865)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import uvicorn

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from api.app import create_app  # noqa: E402
from api.auth import assert_loopback_host  # noqa: E402
from config import load_studio_config  # noqa: E402


def main() -> None:
    cfg = load_studio_config()
    parser = argparse.ArgumentParser(description="Nexus Video Studio FastAPI server (port 7865)")
    parser.add_argument("--host", default=cfg.host)
    parser.add_argument("--port", type=int, default=cfg.port)
    args = parser.parse_args()

    host = assert_loopback_host(args.host)
    app = create_app(cfg)
    uvicorn.run(app, host=host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
