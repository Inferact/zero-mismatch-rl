"""`swe` skyrl-gym env: a multi-turn bash agent in a per-trajectory docker sandbox 

Protocol (mini-swe-agent style, so no tool parser is needed): each assistant turn holds a THOUGHT plus exactly
ONE ```bash block. The env runs it in the sandbox (fresh `bash -c` in /testbed with the task's env/PATH, per-command
timeout) and returns `exit_code/stdout/stderr` (each cut to Q4SWE_OUT_LIMIT chars) as the next user turn.

Episode end:
- submit: a command whose stdout's first line is COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT  -> verify -> reward 1/0
- two consecutive replies without a bash block                                           -> verify -> reward 1/0
- overflow: turn limit (generator.max_turns), a turn cut at max_generate_length (stop_reason "length"), trajectory
  wall-clock limit (Q4SWE_TRAJ_TIMEOUT, 3600 s)                                          -> reward 0, no verify
- context overflow (> generator.max_input_length) ends in the generator before the next turn; the env is closed with
  no step, reward 0.
- sandbox create/setup failure -> the first step ends the episode, reward 0, metric setup_failed=1 (logged loudly).
Reward 1 iff every FAIL_TO_PASS and PASS_TO_PASS test passes in the agent's own sandbox, after the hidden test files
are restored (build_verify). SWE-bench Verified rows (grader == "swebench", or eval_script + log_parser present)
are graded with the official swebench eval script + log parser instead (q4swe/verified.py).

Row extras (env_extras["extras"], a dict or a JSON string): instance_id, image, workdir (/testbed), setup_cmds (str or
list), FAIL_TO_PASS, PASS_TO_PASS, test_files, and optionally restore_files (default test_files), test_cmd, verify_script
(used verbatim if present; exit 0 = pass), env (dict; default the SWE-smith testbed PATH), cmd_timeout, setup_timeout,
verify_timeout, and the sandbox limits cpus/mem/pids: the row's values (the conditions its gold validation ran
under), else the Q4SWE_SBX_* knobs (defaults 2 / 8g / 512).
"""

import base64
import json
import logging
import os
import re
import time
from typing import Any, Dict

from skyrl_gym.envs.base_text_env import BaseTextEnv, BaseTextEnvStepOutput

from q4swe import gitclean
from q4swe import sandbox as sbx


def _pylib_last():
    """Q4SWE_PYLIB (e.g. swebench>=5 for Verified grading) goes at the END of sys.path, after site-packages, so it only
    supplies modules the image lacks; on PYTHONPATH its own numpy etc. (other python ABI) would shadow the image's."""
    import sys
    p = os.environ.get("Q4SWE_PYLIB")
    if p and p not in sys.path:
        sys.path.append(p)
from q4swe.prompts import MARKER, make_prompt

log = logging.getLogger("q4swe.env")
BASH_RE = re.compile(r"```bash[ \t]*\n(.*?)```", re.S)
TESTBED_PATH = "/opt/miniconda3/envs/testbed/bin:/opt/miniconda3/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
TRAJ_TIMEOUT = float(os.environ.get("Q4SWE_TRAJ_TIMEOUT", "3600"))
# Q4SWE_GIT_CLEAN=1 folds the repo history to one Initial commit before the first turn (q4swe/gitclean.py; the row
# must carry base_commit) and fixes GIT_AUTHOR/COMMITTER name+date in every sandbox command. Default off (the SWE-smith
# run in ../README.md ran with it off).
GIT_CLEAN = os.environ.get("Q4SWE_GIT_CLEAN", "0") == "1"
PROMPT_MODE = os.environ.get("Q4SWE_PROMPT", "env")  # env: build from the problem statement; row: use the row prompt
END_REASONS = ("submit", "no_bash_twice", "max_turns", "turn_overflow", "traj_timeout", "setup_failed", "sandbox_error",
               "closed")

FORMAT_ERROR = (
    "Format error: your reply must contain exactly one ```bash code block (found {n}). "
    "Reply with a short THOUGHT and then exactly one ```bash block with the command to run. "
    f"When you are done, run `echo {MARKER}` as your only command."
)


def _b64(s: str) -> str:
    return base64.b64encode(s.encode()).decode()


def _shq(s: str) -> str:
    import shlex
    return shlex.quote(str(s))


def _as_list(x):
    if x is None:
        return []
    if isinstance(x, str):
        try:
            v = json.loads(x)
            return list(v) if isinstance(v, (list, tuple)) else [x]
        except ValueError:
            return [x]
    return [str(i) for i in list(x)]  # list / tuple / numpy array (parquet)


# Parser run inside the sandbox by the verify script (python -I, so files in the repo cannot shadow stdlib modules).
# argv: <test log> <base64 JSON {"f2p": [...], "p2p": [...]}>. Understands pytest's short summary (-r) lines
# "PASSED <id>" / "FAILED <id> - msg", the verbose progress lines "<id> PASSED [ 10%]" ("<id> <- <file> PASSED" for a
# test defined in another file) and pytest-xdist's "[gw0] [ 10%] PASSED <id>". An id counts as passed if it was
# reported PASSED or XFAIL and never FAILED or ERROR (a test whose call passed but whose teardown errored is reported
# both ways).
_VERIFY_PARSER = r"""
import base64, json, re, sys
GOOD, BAD = ("PASSED", "XFAIL"), ("FAILED", "ERROR")
ST = "PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS"
want = json.loads(base64.b64decode(sys.argv[2]).decode("utf-8"))
f2p, p2p = list(want["f2p"]), list(want["p2p"])
ids = set(f2p) | set(p2p)
summ = re.compile(r"^(%s) (.+)$" % ST)
verb = re.compile(r"^(.+?) (%s)(?:\s+\[\s*\d+%%\])?$" % ST)
xdist = re.compile(r"^\[gw\d+\]\s+(?:\[\s*\d+%%\]\s+)?(%s) (.+)$" % ST)
seen = {}  # id -> set of statuses
def add(st, rest, sep):
    rest = rest.strip()
    hit = False
    for i in ids:  # an expected id, possibly followed by sep + more
        if rest == i or rest.startswith(i + sep):
            seen.setdefault(i, set()).add(st)
            hit = True
    if not hit:
        seen.setdefault(rest.split(sep)[0], set()).add(st)
with open(sys.argv[1], encoding="utf-8", errors="replace") as fh:
    for line in fh:
        line = line.rstrip("\r\n").rstrip()
        m = xdist.match(line) or summ.match(line)
        if m:  # "<STATUS> <id> - <message>"
            add(m.group(1), m.group(2), " - " if m.group(1) != "PASSED" else "\0")  # a pass has no message
            continue
        m = verb.match(line)
        if m:  # "<id> <- <file defining the test> <STATUS>"
            add(m.group(2), m.group(1), " <- ")
passed = set(k for k, v in seen.items() if v & set(GOOD) and not v & set(BAD))
a = sum(1 for i in f2p if i not in passed)
c = sum(1 for i in p2p if i not in passed)
ok = bool(f2p or p2p) and a == 0 and c == 0
print("f2p_fail=%d/%d p2p_fail=%d/%d passed_total=%d" % (a, len(f2p), c, len(p2p), len(passed)))
sys.exit(0 if ok else 1)
"""


def build_verify(task: Dict[str, Any]) -> str:
    """Bash script graded after the episode: exit 0 iff every FAIL_TO_PASS and PASS_TO_PASS id passed (and there is at
    least one). Last stdout line: `f2p_fail=a/b p2p_fail=c/d passed_total=n`."""
    if task.get("verify_script"):
        return task["verify_script"]
    f2p = list(dict.fromkeys(_as_list(task.get("FAIL_TO_PASS"))))
    p2p = list(dict.fromkeys(_as_list(task.get("PASS_TO_PASS"))))
    test_files = _as_list(task.get("test_files"))
    if not test_files:
        test_files = sorted({i.split("::", 1)[0] for i in f2p + p2p if i.split("::", 1)[0]})
    restore = task.get("restore_files")
    restore_files = test_files if restore is None else _as_list(restore)
    workdir = task.get("workdir") or "/testbed"
    test_cmd = task.get("test_cmd")
    # Lists go in as base64 of NUL-separated (file lists) or JSON (ids) text, so no character in them reaches the shell.
    nul = lambda xs: base64.b64encode("".join(x + "\0" for x in xs).encode()).decode()
    ids = _b64(json.dumps({"f2p": f2p, "p2p": p2p}))
    if test_cmd:
        run = f'bash -c "$(printf %s {_b64(test_cmd)} | base64 -d)"'
    else:
        # -rfEsxXp: short summary with the full node id of every test (passes included, without their captured
        # output); -vv: never trim; --tb=no and captured stdout keep test output out of the log; no cache, no .pyc.
        run = ('if command -v pytest >/dev/null 2>&1; then PYT=(pytest); else PYT=(python -m pytest); fi\n'
               '"${PYT[@]}" -rfEsxXp -vv --tb=no --color=no -p no:cacheprovider "${TF[@]}"')
    return f"""#!/bin/bash
# q4swe verify (generated by q4swe.env.build_verify)
exec 2>&1
export PYTHONDONTWRITEBYTECODE=1
WD={_shq(workdir)}
cd "$WD" || {{ echo "verify: cannot cd to $WD"; echo "f2p_fail={len(f2p)}/{len(f2p)} p2p_fail={len(p2p)}/{len(p2p)} passed_total=0"; exit 1; }}
find . -name __pycache__ -type d -prune -exec rm -rf {{}} + 2>/dev/null
RF=()
while IFS= read -r -d '' f; do RF+=("$f"); done < <(printf %s {nul(restore_files)} | base64 -d)
for f in "${{RF[@]}}"; do
  git -c safe.directory='*' checkout HEAD -- "$f" >/dev/null 2>&1 || true
done
TF=()
while IFS= read -r -d '' f; do TF+=("$f"); done < <(printf %s {nul(test_files)} | base64 -d)
LOGD=$(mktemp -d /tmp/q4v_log.XXXXXX 2>/dev/null) || {{ LOGD=/tmp/q4v_log.$$; mkdir -p "$LOGD"; }}
LOG="$LOGD/test.log"
{{
{run}
}} >"$LOG" 2>&1 </dev/null
TEST_RC=$?
tail -n 40 "$LOG"
echo "verify: test command exit $TEST_RC"
PARSER={_b64(_VERIFY_PARSER)}
cd / && python -I -c "$(printf %s "$PARSER" | base64 -d)" "$LOG" {ids}
RC=$?
if [ "$RC" != 0 ] && [ "$RC" != 1 ]; then
  echo "verify: result parser failed (exit $RC)"
  echo "f2p_fail={len(f2p)}/{len(f2p)} p2p_fail={len(p2p)}/{len(p2p)} passed_total=0"
  exit 1
fi
exit $RC
"""


def _is_swebench(task) -> bool:
    return task.get("grader") == "swebench" or (bool(task.get("eval_script")) and bool(task.get("log_parser")))


def normalize_task(extras: Dict[str, Any]) -> Dict[str, Any]:
    """Accept two row layouts:
    - a column `extras` (dict or JSON) with instance_id/image/setup_cmds/FAIL_TO_PASS/...;
    - `extra_info.task` (dict or JSON) with id/image/env/setup/verify/... (aliased to the names above).
    A row's own `setup`/`verify` scripts are used verbatim, so the reward is the one its gold validation measured."""
    if extras.get("extras") is not None:
        t = extras["extras"]
    elif isinstance(extras.get("extra_info"), dict) and extras["extra_info"].get("task") is not None:
        t = extras["extra_info"]["task"]
    else:
        t = extras
    t = dict(json.loads(t) if isinstance(t, str) else t)
    alias = {"id": "instance_id", "setup": "setup_cmds", "verify": "verify_script"}
    for a, b in alias.items():
        if a in t and b not in t:
            t[b] = t[a]
    raw = t.get("raw") or {}
    for k in ("FAIL_TO_PASS", "PASS_TO_PASS", "problem_statement"):
        if k not in t and k in raw:
            t[k] = raw[k]
    return t


class SWEEnv(BaseTextEnv):
    def __init__(self, env_config: Any = None, extras: Dict[str, Any] = {}):
        super().__init__()
        self.task = normalize_task(extras)
        self.task_id = str(self.task.get("instance_id", "?"))
        self.max_turns = int(extras.get("max_turns") or 30)
        self.turn_info = extras.get("_q4_turn")  # filled by SWEGymGenerator: stop_reason of the last engine call
        if isinstance(self.turn_info, dict):
            self.turn_info["env"] = self
        self.sb = None
        self.closed = False
        self.setup_error = None
        self.consec_nobash = 0
        self.m = {k: 0.0 for k in ("format_errors", "cmd_timeouts", "exec_errors", "submitted", "reward", "setup_failed")}
        self.end_reason = None
        self.verify_line = ""
        self.git_head = None
        self.git_proof = {}
        self.t0 = None

    # -- lifecycle ----------------------------------------------------------------------------------------------------
    def init(self, prompt):
        self.t0 = time.monotonic()
        t = self.task
        problem = t.get("problem_statement") or t.get("instruction")
        if PROMPT_MODE == "env" and problem:
            prompt = make_prompt(problem, t.get("workdir", "/testbed"))
        try:
            env = dict(t.get("env") or {"PATH": TESTBED_PATH, "PYTHONDONTWRITEBYTECODE": "1"})
            if GIT_CLEAN:
                env.update(gitclean.FIXED_ENV)
            self.sb = sbx.Sandbox(
                t["image"], workdir=t.get("workdir", "/testbed"), env=env,
                cpus=float(t.get("cpus", sbx.CPUS)), mem=t.get("mem", sbx.MEM), pids=int(t.get("pids", sbx.PIDS)),
                cmd_timeout=int(t.get("cmd_timeout", sbx.CMD_TIMEOUT)), task_id=self.task_id)
            setup = t.get("setup_cmds") or ""
            if not isinstance(setup, str):
                setup = "\n".join(_as_list(setup))
            if setup.strip():
                t1 = time.monotonic()
                code, out, err = self.sb.run(setup, int(t.get("setup_timeout", 300)), lane="verify")
                self.sb.t["verify"] -= time.monotonic() - t1  # setup uses the verify lane; time it separately
                self.sb.t["setup"] = time.monotonic() - t1
                if code != 0:
                    raise RuntimeError(f"setup exit {code}: {(out + err)[-400:]}")
            if GIT_CLEAN:  # after setup_cmds, so anything setup committed is folded in too
                t1 = time.monotonic()
                code, head, self.git_proof, out = self.sb.git_clean(str(t.get("base_commit") or ""))
                self.sb.t["verify"] -= time.monotonic() - t1
                self.sb.t["git_clean"] = time.monotonic() - t1
                if code != 0 or head is None:
                    raise RuntimeError(f"git_clean exit {code}: {out[-400:]}")
                self.git_head = head
        except Exception as e:  # the episode ends at the first step with reward 0
            self.setup_error = repr(e)[:500]
            log.error(f"[q4swe] {self.task_id}: sandbox setup failed: {self.setup_error}")
        return prompt, {}

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.end_reason is None:
            self.end_reason = "closed"  # generator stopped the loop (context overflow) or an error
        if self.sb is not None:
            self.sb.destroy()

    # -- step ---------------------------------------------------------------------------------------------------------
    def _end(self, reason, verify: bool) -> BaseTextEnvStepOutput:
        self.end_reason = reason
        reward = 0.0
        if verify and self.sb is not None and _is_swebench(self.task):
            # SWE-bench Verified: the instance's official eval script in the agent's sandbox, graded with swebench's own
            # log parser + get_eval_report (q4swe/verified.py). Needs swebench>=5 on PYTHONPATH.
            _pylib_last()
            from q4swe import verified as q4v

            vt = gitclean.eval_script_for(self.task, self.git_head) if self.git_head else self.task
            code, out = self.sb.verify(q4v.verify_script(vt), int(self.task.get("verify_timeout", 1800)))
            try:
                resolved, rep = q4v.grade(vt, out, code)
                ts = rep.get("tests_status", {})
                f2p, p2p = ts.get("FAIL_TO_PASS", {}), ts.get("PASS_TO_PASS", {})
                self.verify_line = (f"swebench resolved={resolved} f2p_fail={len(f2p.get('failure', []))}/"
                                    f"{len(f2p.get('success', [])) + len(f2p.get('failure', []))} p2p_fail="
                                    f"{len(p2p.get('failure', []))}/{len(p2p.get('success', [])) + len(p2p.get('failure', []))}")
            except Exception as e:  # a grading error is unresolved, loudly
                resolved = False
                self.verify_line = f"swebench grade error: {e!r}"[:200]
                log.error(f"[q4swe] {self.task_id}: {self.verify_line}")
            reward = 1.0 if resolved else 0.0
        elif verify and self.sb is not None:
            code, out = self.sb.verify(build_verify(self.task), int(self.task.get("verify_timeout", 900)))
            lines = out.strip().splitlines()
            self.verify_line = lines[-1][:200] if lines else ""
            reward = 1.0 if code == 0 else 0.0
        self.m["reward"] = reward
        return BaseTextEnvStepOutput(observations=[], reward=reward, done=True,
                                     metadata={"end_reason": reason, "verify": self.verify_line, "git_head": self.git_head})

    def step(self, action: str) -> BaseTextEnvStepOutput:
        self.turns += 1
        if self.setup_error is not None or self.sb is None:
            self.m["setup_failed"] = 1.0
            return self._end("setup_failed", verify=False)
        if self.turn_info is not None and self.turn_info.get("stop_reason") == "length":
            return self._end("turn_overflow", verify=False)
        if time.monotonic() - self.t0 > TRAJ_TIMEOUT:
            return self._end("traj_timeout", verify=False)

        blocks = BASH_RE.findall(action)
        if len(blocks) != 1:
            self.m["format_errors"] += 1
            self.consec_nobash = self.consec_nobash + 1 if not blocks else 0
            if self.consec_nobash >= 2:
                return self._end("no_bash_twice", verify=True)
            obs = FORMAT_ERROR.format(n=len(blocks))
        else:
            self.consec_nobash = 0
            code, out, err = self.sb.run(blocks[0])
            if code in (124, 137):
                self.m["cmd_timeouts"] += 1
            if code == sbx.EXEC_ERROR:
                self.m["exec_errors"] += 1
                sess = (self.turn_info or {}).get("session")
                msg = (f"Q4SWE_EXEC_ERROR task={self.task_id} session={sess} turn={self.turns} "
                       f"n={int(self.m['exec_errors'])} err={getattr(self.sb, 'last_exec_error', '')!r} cmd={blocks[0][:600]!r}")
                log.error(msg)
                print(msg, flush=True)  # stdout too: reaches the run log whatever the logging config
                if self.m["exec_errors"] >= 3:  # broken sandbox: end ungraded rather than keep failing
                    return self._end("sandbox_error", verify=False)
            first = out.lstrip().splitlines()[0].strip() if out.strip() else ""
            if first == MARKER:
                self.m["submitted"] = 1.0
                return self._end("submit", verify=True)
            obs = sbx.fmt(code, out, err)
        if self.turns >= self.max_turns:
            return self._end("max_turns", verify=False)
        return BaseTextEnvStepOutput(observations=[{"role": "user", "content": obs}], reward=0.0, done=False,
                                     metadata={})

    # -- metrics ------------------------------------------------------------------------------------------------------
    def get_metrics(self) -> Dict[str, Any]:
        m = dict(self.m, turns=float(self.turns))
        if self.sb is not None:
            m.update(n_cmd=float(self.sb.n_cmd), create_s=self.sb.t["create"], setup_s=self.sb.t.get("setup", 0.0),
                     git_clean_s=self.sb.t.get("git_clean", 0.0),
                     cmd_s=self.sb.t["cmd"], verify_s=self.sb.t["verify"])
        if self.t0 is not None:
            m["wall_s"] = time.monotonic() - self.t0
        # SkyRLGymGenerator reads metrics before close(): no end reason yet = the generator stopped the loop
        # (context overflow, > generator.max_input_length)
        end = self.end_reason or "closed"
        for r in END_REASONS:
            m[f"end_{r}"] = float(end == r)
        return m
