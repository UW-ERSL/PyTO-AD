"""Command-line interface for scripts and agents: a .pyto project in, one JSON object out (see AGENTS.md).

    python -m pyto.agent validate       PROJECT   mesh, selections and formulation checked; nothing solved
    python -m pyto.agent analyze        PROJECT   FE analysis of the full design
    python -m pyto.agent check_gradient PROJECT   the formulation's gradients against finite differences
    python -m pyto.agent optimize       PROJECT   analysis, then the project's optimization (writes design.vtu)
    python -m pyto.agent evaluate       PROJECT   a finished design under this project's loads [--design VTU]
    python -m pyto.agent export         PROJECT   the design as an STL surface [--design VTU] [--smoothing cnn|gaussian]
    common option: --output DIR (default: results/ next to the project; --design defaults to DIR/design.vtu)

stdout carries only the reply {"ok": true, "command", "result"} or {"ok": false, "command", "error"}; everything the
library prints goes to stderr. Each call is appended to DIR/agent_calls.jsonl. Formulations that call Python files are
refused. Exit code: 0 done, 1 error, 2 done but its check failed (optimization not successful, gradient check failed,
evaluated design misses a constraint, exported part's volume check failed).
"""
import argparse
import contextlib
import json
import os
import sys
import time
import traceback

from pyto.io.project_manager import run_project

COMMANDS = ("validate", "analyze", "check_gradient", "optimize", "evaluate", "export")
CHECKS = {"optimize": ("optimization", "success"), "check_gradient": ("gradient_check", "passed"),
          "evaluate": ("evaluation", "constraints_met"), "export": ("export", "volume_check_ok")}


@contextlib.contextmanager
def _stdout_to_stderr():
    """Everything written to stdout, from Python or from C libraries, goes to stderr meanwhile."""
    sys.stdout.flush()
    saved = os.dup(1)
    os.dup2(2, 1)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            yield
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m pyto.agent", description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("project", help="path to the .pyto project file")
    parser.add_argument("--output", help="output directory (default: results/ next to the project)")
    parser.add_argument("--design", help="design.vtu for evaluate and export (default: OUTPUT/design.vtu)")
    parser.add_argument("--smoothing", choices=("cnn", "gaussian"), help="export: density smoothing (default cnn)")
    args = parser.parse_args(argv)
    output_dir = args.output or os.path.join(os.path.dirname(os.path.abspath(args.project)), "results")
    start, error = time.time(), None
    try:
        with _stdout_to_stderr():
            reply = {"ok": True, "command": args.command,
                     "result": run_project(args.project, output_dir, mode=args.command, design=args.design,
                                           smoothing=args.smoothing)}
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
    key, flag = CHECKS.get(args.command, (None, None))
    return 2 if key and not reply["result"][key].get(flag, True) else 0


if __name__ == "__main__":
    sys.exit(main())
