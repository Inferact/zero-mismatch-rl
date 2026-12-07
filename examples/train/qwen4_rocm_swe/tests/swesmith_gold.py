"""Gold / empty check of build_verify on real SWE-smith tasks (docker; not part of the package).

usage: Q4SWE_SBX_PREFIX=q4swe-test-sbx- python tests/swesmith_gold.py <tasks.json> <instance_id> [<instance_id> ...] [--runs N]
tasks.json: {instance_id: SWE-smith row} with fields instance_id, image_name, patch, FAIL_TO_PASS, PASS_TO_PASS.

Per run, a fresh sandbox from the row's image_name: the bug `patch` is applied in /testbed and committed (HEAD = the
buggy repo, like the env's setup_cmds), then
- gold : the bug patch reverse-applied (= the fix), then Sandbox.verify(build_verify(task)) must exit 0;
- empty: nothing changed, verify must exit != 0.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import conftest  # noqa: E402,F401  (sys.path for q4swe + skyrl_gym)

from q4swe import env as q4env  # noqa: E402
from q4swe import sandbox  # noqa: E402

GIT = "git -c user.name=setup -c user.email=setup@example.com -c commit.gpgsign=false"
SETUP = f"""set -e
cd /testbed
git reset -q --hard HEAD && git clean -qfdx
git apply --whitespace=nowarn /tmp/q4/bug.diff
git add -A
{GIT} commit -qm "bug" --no-verify
git status --porcelain | wc -l
"""


def one(row, mode):
    assert sandbox.PREFIX.startswith("q4swe-test-")
    task = {"instance_id": row["instance_id"], "FAIL_TO_PASS": row["FAIL_TO_PASS"], "PASS_TO_PASS": row["PASS_TO_PASS"],
            "workdir": "/testbed"}
    sb = sandbox.Sandbox(row["image_name"], workdir="/testbed",
                         env={"PATH": q4env.TESTBED_PATH, "PYTHONDONTWRITEBYTECODE": "1"}, task_id=row["instance_id"])
    try:
        sb.put_files({"/tmp/q4/bug.diff": row["patch"]})
        code, out, err = sb.run(SETUP, 300, lane="verify")
        if code != 0 or out.strip() != "0":
            raise RuntimeError(f"setup failed ({code}): {out[-500:]} {err[-1000:]}")
        if mode == "gold":
            code, out, err = sb.run("git apply -R --whitespace=nowarn /tmp/q4/bug.diff && git status --porcelain", 120)
            if code != 0:
                raise RuntimeError(f"reverse apply failed ({code}): {err[-1000:]}")
        t0 = time.monotonic()
        code, out = sb.verify(q4env.build_verify(task), 900)
        last = out.strip().splitlines()[-1] if out.strip() else ""
        return code, last, time.monotonic() - t0, out
    finally:
        sb.destroy()


def main():
    a = sys.argv[1:]
    runs = 3
    if "--runs" in a:
        i = a.index("--runs")
        runs = int(a[i + 1])
        del a[i:i + 2]
    rows = json.load(open(a[0]))
    summary = []
    for iid in a[1:]:
        row = rows[iid]
        res = {}
        for mode in ("gold", "empty"):
            ok = 0
            for r in range(runs):
                code, last, dt, out = one(row, mode)
                good = (code == 0) if mode == "gold" else (code != 0)
                ok += good
                print(f"{iid} {mode} run{r + 1}: exit={code} {last} ({dt:.1f}s) {'OK' if good else 'BAD'}", flush=True)
                if not good:
                    print("\n".join(out.splitlines()[-60:]), flush=True)
            res[mode] = ok
        summary.append((iid, res["gold"], res["empty"]))
    print("\nSUMMARY")
    for iid, g, e in summary:
        print(f"{iid}: gold {g}/{runs} pass, empty {e}/{runs} fail")
    return 0 if all(g == runs and e == runs for _, g, e in summary) else 1


if __name__ == "__main__":
    sys.exit(main())
