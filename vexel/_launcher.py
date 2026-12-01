"""Frozen desktop launcher entry point for Vexel Studio."""

from __future__ import annotations

import argparse
import sys
import traceback

from vexel.studio import run_studio


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="VexelStudio", description="Launch Vexel Studio local GUI.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab.")
    args = parser.parse_args(argv)

    try:
        run_studio(host=args.host, port=args.port, open_browser=not args.no_browser)
    except Exception:
        traceback.print_exc()
        if sys.stdin is not None and sys.stdin.isatty():
            input("\n按回车键退出 / Press Enter to exit...")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
