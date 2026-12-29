"""Command-line interface for scripts and agents: a .pyto project in, one JSON object out (see AGENTS.md).

    python -m pyto.agent validate PROJECT [--output DIR]   mesh, selections and formulation checked; nothing solved
    python -m pyto.agent analyze  PROJECT [--output DIR]   FE analysis of the full design
    python -m pyto.agent optimize PROJECT [--output DIR]   analysis, then the project's optimization

stdout carries only the reply {"ok": true, "command", "result"} or {"ok": false, "command", "error"}; everything the
library prints goes to stderr. Each call is appended to DIR/agent_calls.jsonl (DIR defaults to results/ next to the
project). Formulations that call Python files are refused. Exit code: 0 done, 1 error, 2 optimization done but not
successful (a constraint not met, or a NaN).
"""
import argparse
import contextlib
import json
import os
import sys
import time
import traceback

from pyto.io.project_manager import run_project


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m pyto.agent", description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["validate", "analyze", "optimize"])
    parser.add_argument("project", help="path to the .pyto project file")
    parser.add_argument("--output", help="output directory (default: results/ next to the project)")
    args = parser.parse_args(argv)
    output_dir = args.output or os.path.join(os.path.dirname(os.path.abspath(args.project)), "results")
    start, error = time.time(), None
    try:
        with contextlib.redirect_stdout(sys.stderr):
            reply = {"ok": True, "command": args.command,
                     "result": run_project(args.project, output_dir, mode=args.command)}
    except Exception as e:
        error = traceback.format_exc()
        reply = {"ok": False, "command": args.command, "error": f"{type(e).__name__}: {e}"}
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "agent_calls.jsonl"), "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "command": args.command,
                            "project": os.path.abspath(args.project), "ok": reply["ok"],
                            "seconds": round(time.time() - start, 2), "traceback": error}) + "\n")
    print(json.dumps(reply, indent=2))
    if not reply["ok"]:
        return 1
    return 2 if not reply["result"].get("optimization", {"success": True})["success"] else 0


if __name__ == "__main__":
    sys.exit(main())
