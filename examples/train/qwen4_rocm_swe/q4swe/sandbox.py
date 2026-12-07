"""Docker sandboxes for the `swe` skyrl-gym env.

Synchronous: SkyRLGymGenerator calls env.init/step/close in its env thread pool (generator.max_env_workers), so every
call here blocks its own worker thread.

Every sandbox:
- named `<Q4SWE_SBX_PREFIX><run>-<idx>-<rand>` (default prefix `q4swe-sbx-`);
- --network none, CPU / memory / pids limits, auto-remove, docker-init (PID 1 reaps zombies), no core dumps;
- never --privileged, never --pid=host, no host mounts.
Only the launcher container (the SkyRL generator process) gets docker.sock. Timeouts: per command (`timeout -k`), per
setup, per verify, per trajectory (enforced by the env). Leftovers: `reap()` by exact name prefix (+ the run label),
called at generator start, at process exit, and by `python -m q4swe.sandbox reap`.

Knobs (env vars): Q4SWE_SBX_PREFIX (q4swe-sbx-), Q4SWE_RUN (run tag in names/labels), Q4SWE_SBX_CPUS (2), Q4SWE_SBX_MEM (8g), Q4SWE_SBX_PIDS (512),
Q4SWE_CMD_TIMEOUT (180 s), Q4SWE_OUT_LIMIT (4000 chars), Q4SWE_LANE_{CREATE,CMD,VERIFY} (16/64/16 concurrent).
"""

import atexit
import io
import itertools
import os
import re
import sys
import tarfile
import threading
import time
import uuid

PREFIX = os.environ.get("Q4SWE_SBX_PREFIX", "q4swe-sbx-")
LABEL = "qwen4.sbx"
RUN = re.sub(r"[^a-zA-Z0-9_.-]", "-", os.environ.get("Q4SWE_RUN", "dev"))[:40]
CPUS = float(os.environ.get("Q4SWE_SBX_CPUS", "2"))
MEM = os.environ.get("Q4SWE_SBX_MEM", "8g")
PIDS = int(os.environ.get("Q4SWE_SBX_PIDS", "512"))
CMD_TIMEOUT = int(os.environ.get("Q4SWE_CMD_TIMEOUT", "180"))
OUT_LIMIT = int(os.environ.get("Q4SWE_OUT_LIMIT", "4000"))
_LANES = {
    "create": threading.BoundedSemaphore(int(os.environ.get("Q4SWE_LANE_CREATE", "16"))),
    "cmd": threading.BoundedSemaphore(int(os.environ.get("Q4SWE_LANE_CMD", "64"))),
    "verify": threading.BoundedSemaphore(int(os.environ.get("Q4SWE_LANE_VERIFY", "16"))),
}
_IDX = itertools.count()
_LIVE = {}  # name -> container, for atexit cleanup of this process's sandboxes
_LIVE_LOCK = threading.Lock()
_CLIENT = None
_CLIENT_LOCK = threading.Lock()


def client():
    global _CLIENT
    with _CLIENT_LOCK:
        if _CLIENT is None:
            import docker  # docker SDK (pip install docker), needed only in the generator process

            _CLIENT = docker.from_env(timeout=300)
            atexit.register(_atexit_kill)
        return _CLIENT


def _atexit_kill():
    with _LIVE_LOCK:
        live = list(_LIVE.values())
    for c in live:
        try:
            c.kill()
        except Exception:
            pass


def _clip(s: str) -> str:
    """Keep the first and last OUT_LIMIT // 2 characters of a stream longer than OUT_LIMIT."""
    if len(s) <= OUT_LIMIT:
        return s
    h = OUT_LIMIT // 2
    head, tail = s[:h], (s[-h:] if h else "")
    return f"{head}\n[... output truncated: {len(s) - len(head) - len(tail)} characters omitted ...]\n{tail}"


def fmt(code, out, err):
    """Observation text for one command: `exit_code: N`, then `stdout:` / `stderr:` sections for non-empty streams,
    each part ending with a newline and each stream cut to OUT_LIMIT characters (head + tail)."""
    parts = [f"exit_code: {code}\n"]
    for name, s in (("stdout", out), ("stderr", err)):
        if s:
            s = _clip(s)
            parts.append(f"{name}:\n{s}" + ("" if s.endswith("\n") else "\n"))
    return "".join(parts)


EXEC_ERROR = -1  # exit code reported for a docker-API failure of exec_run (see Sandbox.exec_raw)

class Sandbox:
    def __init__(self, image, workdir="/testbed", env=None, cpus=CPUS, mem=MEM, pids=PIDS, cmd_timeout=CMD_TIMEOUT,
                 task_id=""):
        import docker

        self.workdir, self.cmd_timeout = workdir, cmd_timeout
        self.name = f"{PREFIX}{RUN}-{next(_IDX):05d}-{uuid.uuid4().hex[:6]}"
        self.t = {"create": 0.0, "cmd": 0.0, "verify": 0.0}
        self.n_cmd = 0
        kw = dict(
            image=image, command=["sleep", "infinity"], entrypoint=[], name=self.name, detach=True, auto_remove=True,
            network_mode="none", nano_cpus=int(cpus * 1e9), mem_limit=mem, memswap_limit=mem, pids_limit=pids,
            working_dir=workdir, init=True, environment=env or None, privileged=False,
            labels={LABEL: "1", f"{LABEL}.run": RUN, f"{LABEL}.task": str(task_id)[:200], f"{LABEL}.t0": str(int(time.time()))},
            ulimits=[docker.types.Ulimit(name="core", soft=0, hard=0)],
        )
        t0 = time.monotonic()
        with _LANES["create"]:
            self.c = client().containers.run(**kw)
        with _LIVE_LOCK:
            _LIVE[self.name] = self.c
        self.t["create"] = time.monotonic() - t0

    def put_files(self, files: dict, base="/"):
        """Write {absolute path: text} into the container under `base` with one put_archive call. `.sh` files get mode
        0755, others 0644; missing parent directories are created (0755, root) by the daemon while extracting."""
        buf = io.BytesIO()
        now = int(time.time())
        with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for path, content in files.items():
                name = str(path).lstrip("/")
                if not name or name.endswith("/"):
                    raise ValueError(f"put_files: not a file path: {path!r}")
                data = content if isinstance(content, bytes) else str(content).encode("utf-8")
                ti = tarfile.TarInfo(name)
                ti.size, ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = len(data), now, 0, 0, "root", "root"
                ti.mode = 0o755 if name.endswith(".sh") else 0o644
                tar.addfile(ti, io.BytesIO(data))
        if not self.c.put_archive(base, buf.getvalue()):
            raise RuntimeError(f"put_archive to {base} failed in {self.name}")

    def exec_raw(self, cmd: str, timeout: int):
        """`bash -c cmd` in workdir under coreutils `timeout -k 2 <timeout>` (TERM, then KILL 2 s later), inside the
        container. -> (exit_code, stdout, stderr). A docker API failure is never raised or retried (the command may have
        run): it returns (EXEC_ERROR, "", <note>) and is counted in self.n_exec_errors / self.last_exec_error."""
        timeout = int(timeout)
        argv = ["timeout", "-k", "2", str(timeout), "bash", "-c", cmd]
        try:
            res = self.c.exec_run(argv, workdir=self.workdir, stdout=True, stderr=True, stdin=False, tty=False,
                                  demux=True)
            if res.exit_code is None:
                raise RuntimeError("exec finished without an exit code")
            code = int(res.exit_code)
            o, e = res.output if res.output is not None else (None, None)
        except Exception as ex:
            self.n_exec_errors = getattr(self, "n_exec_errors", 0) + 1
            self.last_exec_error = f"{type(ex).__name__}: {ex}"[:300]
            return EXEC_ERROR, "", f"[sandbox error: could not read the command's output ({type(ex).__name__})]"
        out = (o or b"").decode("utf-8", errors="replace")
        err = (e or b"").decode("utf-8", errors="replace")
        if code in (124, 137):
            err += f"\n[command timed out after {timeout}s]"
        return code, out, err

    def run(self, cmd: str, timeout: int = None, lane="cmd"):
        t0 = time.monotonic()
        with _LANES[lane]:
            code, out, err = self.exec_raw(cmd, timeout or self.cmd_timeout)
        self.t[lane] += time.monotonic() - t0
        self.n_cmd += lane == "cmd"
        return code, out, err

    def verify(self, script: str, timeout: int):
        """Run a verify script from a file the agent never saw; -> (exit_code, output)."""
        t0 = time.monotonic()
        with _LANES["verify"]:
            self.put_files({"/tmp/.q4v/verify.sh": script}, "/")
            code, out, err = self.exec_raw("bash /tmp/.q4v/verify.sh", timeout)
        self.t["verify"] += time.monotonic() - t0
        return code, out + err

    def git_clean(self, base_commit: str, timeout: int = 300):
        """Git-history cleanup (q4swe/gitclean.py) in this sandbox. -> (exit_code, head_sha, proof, output).
        exit 0 + head_sha = history folded to one Initial commit with base_commit's tree; anything else = reject."""
        from q4swe import gitclean

        code, out, err = self.run(gitclean.script(self.workdir, base_commit), timeout, lane="verify")
        head, proof = gitclean.parse(out)
        return code, (head if code == 0 else None), proof, out + err

    def destroy(self):
        """Kill; auto_remove deletes it. Wait until it is gone (removal is asynchronous), else force-remove."""
        try:
            self.c.kill()
        except Exception:
            pass
        try:
            self.c.wait(condition="removed", timeout=60)
        except Exception:
            try:
                self.c.remove(force=True)
            except Exception:
                pass
        with _LIVE_LOCK:
            _LIVE.pop(self.name, None)


def reap(run=None, max_age_s=0, dry=False):
    """Kill leftover sandboxes by exact name prefix (and run label if given) older than max_age_s. -> names killed.
    Only touches containers whose name starts with PREFIX AND carry the qwen4.sbx label."""
    flt = {"name": PREFIX, "label": [f"{LABEL}=1"] + ([f"{LABEL}.run={run}"] if run else [])}
    now, out = time.time(), []
    for c in client().containers.list(all=True, filters=flt):
        if not c.name.startswith(PREFIX):
            continue
        age = now - int(c.labels.get(f"{LABEL}.t0", "0") or 0)
        if age < max_age_s:
            continue
        out.append(c.name)
        if not dry:
            try:
                c.remove(force=True)
            except Exception:
                pass
    return out


if __name__ == "__main__":
    # python -m q4swe.sandbox reap [--run R] [--max-age S] [--dry]   |   python -m q4swe.sandbox ls
    a = sys.argv[1:]
    if a and a[0] == "ls":
        for c in client().containers.list(all=True, filters={"name": PREFIX, "label": f"{LABEL}=1"}):
            print(c.name, c.status, c.labels.get(f"{LABEL}.run"), c.labels.get(f"{LABEL}.task"))
    elif a and a[0] == "reap":
        run = a[a.index("--run") + 1] if "--run" in a else None
        age = int(a[a.index("--max-age") + 1]) if "--max-age" in a else 0
        names = reap(run, age, dry="--dry" in a)
        print(f"reaped {len(names)}: {' '.join(names)}")
    else:
        print(__doc__)
