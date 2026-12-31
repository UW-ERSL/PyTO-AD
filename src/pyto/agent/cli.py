"""Command-line interface for scripts and agents: a .pyto project in, one JSON object out (see AGENTS.md).

    python -m pyto.agent validate       PROJECT   mesh, selections and formulation checked; nothing solved
    python -m pyto.agent analyze        PROJECT   FE analysis of the full design
    python -m pyto.agent check_gradient PROJECT   the formulation's gradients against finite differences
    python -m pyto.agent optimize       PROJECT   analysis, then the project's optimization (writes design.vtu)
    python -m pyto.agent evaluate       PROJECT   a finished design under this project's loads [--design VTU]
    python -m pyto.agent export         PROJECT   the design as an STL surface [--design VTU] [--smoothing cnn|gaussian]
    python -m pyto.agent job            [JOB]     a background job's state and, once done, its reply (no JOB: all jobs)
    python -m pyto.agent cancel         JOB       stop a queued or running job
    common options: --output DIR (default: results/ next to the project; --design defaults to DIR/design.vtu);
                    --background: return a job id at once, the command runs in its own process, one job at a time

stdout carries only the reply {"ok": true, "command", "output", "result"} or {"ok": false, "command", "error"};
everything the library prints goes to stderr. Each project command is appended to DIR/agent_calls.jsonl.
Formulations that call Python files are refused. Exit code: 0 done, 1 error, 2 done but its check failed
(optimization not successful, gradient check failed, evaluated design misses a constraint, exported part's volume
check failed).
"""
import argparse
import contextlib
import json
import os
import sys
import time
import traceback

from pyto.agent import jobs

COMMANDS = ("validate", "analyze", "check_gradient", "optimize", "evaluate", "export")
JOB_COMMANDS = ("job", "cancel")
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
    parser.add_argument("command", choices=COMMANDS + JOB_COMMANDS)
    parser.add_argument("target", nargs="?", metavar="PROJECT|JOB", help="the .pyto project file; for job and cancel, "
                        "the job id")
    parser.add_argument("--output", help="output directory (default: results/ next to the project)")
    parser.add_argument("--design", help="design.vtu for evaluate and export (default: OUTPUT/design.vtu)")
    parser.add_argument("--smoothing", choices=("cnn", "gaussian"), help="export: density smoothing (default cnn)")
    parser.add_argument("--background", action="store_true", help="return a job id at once; the command runs in its "
                        "own process, one job at a time")
    args = parser.parse_args(argv)
    if args.command in JOB_COMMANDS or args.background:
        return _job_reply(args)
    if args.target is None:
        parser.error("the project file is missing")
    output_dir = _output_dir(args)
    start, error = time.time(), None
    try:
        with _stdout_to_stderr():
            # imported here: what the library writes to stdout while loading goes to stderr too, and a failed
            # import is an {"ok": false} reply
            from pyto.agent.project import run_project
            reply = {"ok": True, "command": args.command, "output": output_dir,
                     "result": run_project(args.target, output_dir, mode=args.command, design=args.design,
                                           smoothing=args.smoothing)}
    except Exception as e:
        error = traceback.format_exc()
        reply = {"ok": False, "command": args.command, "error": f"{type(e).__name__}: {e}"}
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "agent_calls.jsonl"), "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "command": args.command,
                            "project": os.path.abspath(args.target), "ok": reply["ok"],
                            "seconds": round(time.time() - start, 2), "traceback": error}) + "\n")
    print(json.dumps(reply, indent=2))
    if not reply["ok"]:
        return 1
    key, flag = CHECKS.get(args.command, (None, None))
    return 2 if key and not reply["result"][key].get(flag, True) else 0


def _output_dir(args):
    return os.path.abspath(args.output or os.path.join(os.path.dirname(os.path.abspath(args.target)), "results"))


def _job_reply(args):
    """job, cancel, and a command with --background: the reply comes from the job store."""
    try:
        if args.command == "job":
            result = jobs.status(args.target)
        elif args.command == "cancel":
            result = jobs.cancel(args.target)
        elif args.target is None:
            raise ValueError("the project file is missing")
        else:
            argv = [args.command, os.path.abspath(args.target), "--output", _output_dir(args)]
            argv += ["--design", os.path.abspath(args.design)] if args.design else []
            argv += ["--smoothing", args.smoothing] if args.smoothing else []
            result = jobs.submit(argv, _output_dir(args))
        reply = {"ok": True, "command": args.command, "result": result}
    except Exception as e:
        reply = {"ok": False, "command": args.command, "error": f"{type(e).__name__}: {e}"}
    print(json.dumps(reply, indent=2))
    return 0 if reply["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
