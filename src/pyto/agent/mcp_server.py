"""MCP server for PyTO-AD: the commands of python -m pyto.agent as tools, over stdio. Register it with an MCP client:

    claude mcp add pyto -- /path/to/python -m pyto.agent.mcp_server
    claude mcp add pyto -- ssh labserver /path/to/python -m pyto.agent.mcp_server      (PyTO-AD on another machine)

Each tool runs the command in its own process and returns its JSON reply; optimize returns a job id at once (poll it
with the job tool). A project is a path on the server's machine, or the project itself as a JSON object (saved under
$PYTO_AGENT_HOME/projects, its results next to it). Standard library only: newline-delimited JSON-RPC 2.0.
"""
import hashlib
import json
import os
import subprocess
import sys

from pyto.agent.jobs import home

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
INSTRUCTIONS = (
    "PyTO-AD topology optimization (SI units; a load's force is the total force on its selection). Workflow: validate "
    "(check each selection's node count), state the loads, supports, objective, constraints with limits and the "
    "aggregates to the user, optionally analyze and check_gradient, then optimize (a job: poll it with job). Report "
    "optimization.success (not ok), each constraint's final_design value against its limit, stop_reason, message, "
    "stress_peak.ratio for stress constraints, final_design_is_binary, and every entry of warnings (e.g. a displacement "
    "that suggests a unit mistake). evaluate re-analyzes the design under other "
    "loads (same geometry and elements); export writes design.stl. Formulations that call Python files are refused.")

_PROJECT = {"type": ["string", "object"],
            "description": "path of the .pyto project on the server's machine, or the project itself (JSON object)"}
_OUTPUT = {"type": "string", "description": "output directory (default: results/ next to the project)"}
_DESIGN = {"type": "string", "description": "design.vtu of an earlier optimize (default: <output>/design.vtu)"}
_JOB = {"type": "string", "description": "job id, from optimize"}
TOOLS = {   # name: (description, extra properties, required)
    "validate": ("Mesh, selections (node counts) and formulation checked; nothing solved.", {}, ["project"]),
    "analyze": ("FE analysis of the full (solid) design: maximum displacement, stress or temperature.", {},
                ["project"]),
    "check_gradient": ("The formulation's gradients against finite differences on 5 elements.", {}, ["project"]),
    "optimize": ("Start the topology optimization (MMA) as a background job and return its job id at once; jobs run "
                 "one at a time. Poll it with the job tool.", {}, ["project"]),
    "evaluate": ("Re-analyze an optimized design (same geometry and elements) under this project's supports, loads "
                 "and formulation.", {"design": _DESIGN}, ["project"]),
    "export": ("The optimized design as design.stl (STL recovery), with its watertightness and volume check.",
               {"design": _DESIGN, "smoothing": {"type": "string", "enum": ["cnn", "gaussian"]}}, ["project"]),
    "job": ("A job's state and, once done, the command's reply; without job_id, all jobs.", {"job_id": _JOB}, []),
    "cancel": ("Stop a queued or running job.", {"job_id": _JOB}, ["job_id"]),
}


def tool_list():
    tools = []
    for name, (description, extra, required) in TOOLS.items():
        props = extra if name in ("job", "cancel") else {"project": _PROJECT, "output": _OUTPUT, **extra}
        tools.append({"name": name, "description": description,
                      "inputSchema": {"type": "object", "properties": props, "required": required}})
    return tools


def call(name, args):
    """Run the tool's command in its own process; the result carries its JSON reply."""
    if name in ("job", "cancel"):
        argv = [name] + ([args["job_id"]] if args.get("job_id") else [])
    else:
        project = args["project"]
        if isinstance(project, dict):
            text = json.dumps(project, indent=1, sort_keys=True)
            folder = os.path.join(home(), "projects", hashlib.sha1(text.encode()).hexdigest()[:12])
            os.makedirs(folder, exist_ok=True)
            project = os.path.join(folder, "project.pyto")
            with open(project, "w") as f:
                f.write(text)
        argv = [name, project] + [x for k in ("output", "design", "smoothing") if args.get(k)
                                  for x in ("--" + k, args[k])] + (["--background"] if name == "optimize" else [])
    # ponytail: the other commands run while the client waits; very large analyses may hit the client's timeout
    p = subprocess.run([sys.executable, "-m", "pyto.agent", *argv], capture_output=True, text=True,
                       stdin=subprocess.DEVNULL)
    try:
        reply = json.loads(p.stdout)
    except ValueError:
        reply = {"ok": False, "command": name, "error": (p.stderr or p.stdout)[-2000:]}
    return {"content": [{"type": "text", "text": json.dumps(reply, indent=1)}], "isError": not reply.get("ok")}


def handle(msg):
    """The response to one JSON-RPC message, or None for notifications and responses."""
    if "method" not in msg or "id" not in msg:
        return None
    method, params = msg["method"], msg.get("params") or {}
    try:
        if method == "initialize":
            version = params.get("protocolVersion")
            result = {"protocolVersion": version if version in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                      "capabilities": {"tools": {}}, "serverInfo": {"name": "pyto-ad", "version": "1"},
                      "instructions": INSTRUCTIONS}
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": tool_list()}
        elif method == "tools/call":
            if params.get("name") not in TOOLS:
                return {"jsonrpc": "2.0", "id": msg["id"],
                        "error": {"code": -32602, "message": f"Unknown tool {params.get('name')!r}"}}
            result = call(params["name"], params.get("arguments") or {})
        else:
            return {"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": f"No method {method!r}"}}
    except Exception as e:
        return {"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32603, "message": f"{type(e).__name__}: {e}"}}
    return {"jsonrpc": "2.0", "id": msg["id"], "result": result}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            reply = handle(json.loads(line))
        except ValueError as e:
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {e}"}}
        if reply is not None:
            sys.stdout.write(json.dumps(reply) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
