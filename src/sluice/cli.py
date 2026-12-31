from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import uvicorn

from .app import create_app
from .config import ConfigError, load
from .fake import create_fake


def main() -> None:
    parser = argparse.ArgumentParser(prog="sluice", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, port, about in (
        ("serve", 8080, "start a server; start as many as you like on one database"),
        ("fake", 9090, "start a pretend provider that enforces the limits in the settings"),
    ):
        command = commands.add_parser(name, help=about)
        command.add_argument("--config", type=Path, default=Path("sluice.yaml"))
        command.add_argument("--host", default="127.0.0.1")
        command.add_argument("--port", type=int, default=port)
    commands.choices["fake"].add_argument(
        "--counts", choices=["output", "max_tokens"], default="output"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        config = load(args.config)
        if args.command == "serve":
            app = create_app(config)
        else:
            app = create_fake(config.rules(config.models[0]).limits, args.counts)
    except ConfigError as error:
        sys.exit(f"sluice: {error}")
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="warning",
        timeout_graceful_shutdown=30,
    )
