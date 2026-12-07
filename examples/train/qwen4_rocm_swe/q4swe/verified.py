"""SWE-bench Verified grading hook for the q4swe `swe` env 

The env runs `verify_script(task)` in the agent's own sandbox after the episode (Sandbox.verify), then calls
`grade(task, output)` in the env process. The script is the instance's OFFICIAL swebench eval script (reset the test
files to base_commit, apply the hidden test patch, run the tests between the >>>>> markers), with stdout+stderr
merged in order (set -x writes the markers to stderr). `grade` parses the log with swebench's own log parser +
get_eval_report: resolved iff every FAIL_TO_PASS and PASS_TO_PASS test passes.

Task fields used (from the SWE-bench/SWE-bench_Verified row, carried in extras): instance_id, image, repo, version,
FAIL_TO_PASS, PASS_TO_PASS, eval_script, log_parser, eval_type. Requires `swebench>=5` importable in the env process
(pure python; see Q4SWE_PYLIB in env.py).
"""
import base64
import os
import tempfile

from swebench.harness.constants import TESTS_TIMEOUT
from swebench.harness.grading import get_eval_report
from swebench.harness.utils import make_test_spec

SPEC_KEYS = ("instance_id", "image", "repo", "version", "FAIL_TO_PASS", "PASS_TO_PASS", "eval_script", "log_parser",
             "eval_type")


def is_verified(task) -> bool:
    return task.get("grader") == "swebench" or (bool(task.get("eval_script")) and bool(task.get("log_parser")))


def verify_script(task) -> str:
    spec = make_test_spec({k: task[k] for k in SPEC_KEYS})
    b = base64.b64encode(spec.eval_script.encode()).decode()
    return (f"mkdir -p /tmp/.q4v && echo {b} | base64 -d > /tmp/.q4v/eval.sh\n"
            "bash /tmp/.q4v/eval.sh 2>&1\n")


def grade(task, output: str, exit_code: int = 0):
    """-> (resolved: bool, report: dict). exit_code 124/137 (timeout) => unresolved (TESTS_TIMEOUT)."""
    spec = make_test_spec({k: task[k] for k in SPEC_KEYS})
    if exit_code in (124, 137):
        output += f"\n{TESTS_TIMEOUT}\n"
    fd, path = tempfile.mkstemp(prefix="q4v_", suffix=".log")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(output)
        rep = get_eval_report(spec, {"instance_id": spec.instance_id, "model_patch": "<sandbox working tree>",
                                     "model_name_or_path": "qwen4"}, path, include_tests_status=True)
    finally:
        os.unlink(path)
    rep = rep[spec.instance_id]
    return bool(rep.get("resolved")), rep
