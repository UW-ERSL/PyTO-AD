"""Background jobs for python -m pyto.agent: a command runs in its own process and its job id comes back at once.

Jobs take turns on one lock, so one runs at a time (each run uses all cores). Each job has a folder in
$PYTO_AGENT_HOME/jobs (default ~/.pyto/agent/jobs): job.json (command, state, times, exit code), reply.json (the
command's JSON reply) and log.txt (its progress output). States: queued, running, done, cancelled, died (the process
ended without recording its end: killed, or out of memory; see log.txt).
"""
import contextlib
import json
import os
import secrets
import signal
import subprocess
import sys
import time

try:
    import fcntl
except ImportError:                     # ponytail: Windows has no flock, so jobs there run side by side
    fcntl = None


def home():
    return os.environ.get("PYTO_AGENT_HOME") or os.path.join(os.path.expanduser("~"), ".pyto", "agent")


def _path(job, name="job.json"):
    return os.path.join(home(), "jobs", job, name)


def _read(job):
    if not job or os.sep in job or not os.path.exists(_path(job)):
        raise ValueError(f"No job {job!r}; 'job' without an id lists the jobs.")
    with open(_path(job)) as f:
        return json.load(f)


def _update(job_id, **changes):
    info = {**_read(job_id), **changes} if os.path.exists(_path(job_id)) else changes
    with open(_path(job_id, "job.json.tmp"), "w") as f:
        json.dump(info, f, indent=1)
    os.replace(_path(job_id, "job.json.tmp"), _path(job_id))


def _alive(pid):
    with contextlib.suppress(ChildProcessError):            # our own child: reap it if it has ended (no zombie)
        if os.waitpid(pid, os.WNOHANG)[0] == pid:
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:             # another user's process
        pass
    return True


def submit(argv, output_dir):
    """Start `python -m pyto.agent *argv` as a job; returns its status (with the job id)."""
    job = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
    os.makedirs(os.path.dirname(_path(job)))
    _update(job, job=job, command=argv[0], argv=argv, output=output_dir, state="queued", submitted=time.time())
    with open(_path(job, "reply.json"), "w") as out, open(_path(job, "log.txt"), "w") as log:
        subprocess.Popen([sys.executable, "-m", "pyto.agent.jobs", job], stdin=subprocess.DEVNULL, stdout=out,
                         stderr=log, start_new_session=True)     # outlives the caller; its group can be cancelled
    return status(job)


def status(job=None):
    """The job's state (and, once done, its exit code and reply); without a job id, all jobs, newest last."""
    if job is None:
        folder = os.path.join(home(), "jobs")
        infos = [status(j) for j in (os.listdir(folder) if os.path.isdir(folder) else []) if os.path.exists(_path(j))]
        return {"jobs": [{k: info.get(k) for k in ("job", "command", "state", "exit_code")}
                         for info in sorted(infos, key=lambda info: info["submitted"])]}
    info = _read(job)
    if info["state"] in ("queued", "running") and "pid" in info and not _alive(info["pid"]):
        info["state"] = "died"
    if info["state"] == "done":
        with open(_path(job, "reply.json")) as f:
            info["reply"] = json.load(f)
    info["log"] = _path(job, "log.txt")
    return info


def cancel(job):
    """Stop a queued or running job (the whole process group)."""
    info = status(_read(job)["job"])
    if info["state"] in ("queued", "running"):
        with contextlib.suppress(ProcessLookupError, KeyError):
            os.killpg(info["pid"], signal.SIGTERM)
            _update(job, state="cancelled", ended=time.time())
    return status(job)


def _run(job):
    """In the job's own process: wait for the lock, run the command, record the end."""
    from pyto.agent.cli import main
    _update(job, pid=os.getpid())
    # read-only is enough for flock, so users sharing one PYTO_AGENT_HOME can all take the lock
    with os.fdopen(os.open(os.path.join(home(), "jobs", "lock"), os.O_RDONLY | os.O_CREAT, 0o644)) as lock:
        if fcntl:
            fcntl.flock(lock, fcntl.LOCK_EX)    # ponytail: queued jobs start in no guaranteed order
        _update(job, state="running", started=time.time())
        code = main(_read(job)["argv"])
        sys.stdout.flush()                      # the reply (stdout is reply.json) is on disk before the job is "done"
        _update(job, state="done", exit_code=code, ended=time.time())   # before the next job can take the lock


if __name__ == "__main__":
    _run(sys.argv[1])
