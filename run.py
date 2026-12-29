#!/usr/bin/env python3
"""Launch PromptSpeak as a native desktop window (default) or local Web UI (--web)."""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="PromptSpeak — Voice, Keyboard & Notes to AI Prompt")
    parser.add_argument("--web", action="store_true", help="Launch the local browser Web UI instead of Tkinter")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind when running with --web")
    parser.add_argument("--port", type=int, default=8765, help="Port to bind when running with --web")
    args = parser.parse_args()

    if args.web:
        from promptspeak.web import run_web_server

        run_web_server(host=args.host, port=args.port)
    else:
        from promptspeak.app import main as run_desktop

        run_desktop()


if __name__ == "__main__":
    main()
