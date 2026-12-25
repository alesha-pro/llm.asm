"""Command line: `serve` runs both front ends; `repl` tries the decoy locally."""
from __future__ import annotations

import argparse
import os
import sys
import threading

from .honeypot import Config, Honeypot
from .servers import start_background


def _config(args: argparse.Namespace) -> Config:
    return Config(
        seed=args.seed,
        host=getattr(args, "host", "127.0.0.1"),
        terminal_port=getattr(args, "terminal_port", 2323),
        http_port=getattr(args, "http_port", 8088),
        log_path=args.log, llm_url=args.llm_url, llm_model=args.llm_model,
        llm_api_key=os.environ.get("LLM_API_KEY"), max_delay=args.max_delay,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="asm_honeypot", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("serve", "repl"):
        p = sub.add_parser(name)
        p.add_argument("--seed", default="web-prod")
        p.add_argument("--log", default=None, help="JSON-lines event log path")
        p.add_argument("--llm-url", default=None,
                       help="OpenAI-compatible base URL, e.g. http://127.0.0.1:8080/v1")
        p.add_argument("--llm-model", default="llm-asm")
        p.add_argument("--max-delay", type=float, default=4.0)
        if name == "serve":
            p.add_argument("--host", default="127.0.0.1")
            p.add_argument("--terminal-port", type=int, default=2323)
            p.add_argument("--http-port", type=int, default=8088)
    args = parser.parse_args(argv)
    if args.cmd == "serve":
        hp = Honeypot(_config(args))
        terminal, http = start_background(hp, args.host, args.terminal_port, args.http_port)
        print(f"terminal on {terminal.address}, http lure on {http.address}", file=sys.stderr)
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
        return 0
    hp = Honeypot(_config(args))
    session = hp.session("repl", "127.0.0.1", "repl", transport="repl")
    while True:
        try:
            line = input(session.prompt)
        except EOFError:
            print()
            break
        result = session.run(line)
        if result.output:
            print(result.output)
        if result.close:
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
