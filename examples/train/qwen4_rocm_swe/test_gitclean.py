"""CPU test for q4swe.gitclean: real git repos with future history planted every way we know, run the cleanup script
with bash, then check from outside that no future object survives.  python test_gitclean.py  -> TEST_GITCLEAN PASS"""
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q4swe import gitclean  # noqa: E402


def sh(cmd, cwd, check=True, env=None):
    r = subprocess.run(cmd, cwd=cwd, shell=True, capture_output=True, text=True, env=env)
    if check and r.returncode:
        raise RuntimeError(f"{cmd}: {r.returncode} {r.stdout} {r.stderr}")
    return r.stdout.strip()


def commit(repo, msg, f="a.py", txt=None, date="2020-01-01T00:00:00+0000"):
    os.makedirs(os.path.dirname(os.path.join(repo, f)), exist_ok=True)
    open(os.path.join(repo, f), "a").write(txt or f"# {msg}\n")
    e = dict(os.environ, GIT_AUTHOR_DATE=date, GIT_COMMITTER_DATE=date, GIT_AUTHOR_NAME="u", GIT_AUTHOR_EMAIL="u@x",
             GIT_COMMITTER_NAME="u", GIT_COMMITTER_EMAIL="u@x")
    sh(f"git add -A && git commit -qm '{msg}'", repo, env=e)
    return sh("git rev-parse HEAD", repo)


def make(root, name, date_shift=0):
    """upstream repo with past + future, then a 'testbed' clone checked out at base with every leak kind."""
    up = os.path.join(root, name + "_up")
    os.makedirs(up)
    sh("git init -q -b main", up)
    commit(up, "past1")
    commit(up, "past2", "tests/test_a.py", "def test_x(): assert 0\n")
    base = commit(up, "base", "b.py")
    fix = commit(up, "THE FIX", "a.py", "FIXED = True\n", "2021-01-01T00:00:00+0000")
    commit(up, "test patch", "tests/test_a.py", "def test_x(): assert 1\n", "2021-01-02T00:00:00+0000")
    tb = os.path.join(root, name, "testbed")
    os.makedirs(os.path.dirname(tb))
    sh(f"git clone -q {up} {tb}", root)  # remote refs origin/main -> future
    sh(f"git checkout -q {base}", tb)  # detached at base (as SWE-bench images)
    sh(f"git tag -a v9 {fix} -m future-tag", tb, env=dict(os.environ, GIT_COMMITTER_NAME="u", GIT_COMMITTER_EMAIL="u@x"))
    sh(f"git branch future {fix}", tb)
    e = dict(os.environ, GIT_AUTHOR_NAME="u", GIT_AUTHOR_EMAIL="u@x", GIT_COMMITTER_NAME="u", GIT_COMMITTER_EMAIL="u@x")
    open(os.path.join(tb, "b.py"), "a").write("stash me\n")
    sh("git stash -q", tb, env=e)
    sh("git pack-refs --all", tb)
    # dangling commit (only in the object store) + notes
    dang = sh(f"git commit-tree {fix}^{{tree}} -m dangling", tb, env=e)
    sh(f"git notes add -m note {base}", tb, env=e)
    # uncommitted state the image may ship (must survive unchanged)
    open(os.path.join(tb, "a.py"), "a").write("# local edit\n")
    open(os.path.join(tb, "untracked.txt"), "w").write("u\n")
    return tb, base, fix, dang


def run_clean(tb, base):
    s = gitclean.script(tb, base)
    r = subprocess.run(["bash", "-c", s], capture_output=True, text=True, env=dict(os.environ, HOME=os.path.dirname(tb)))
    return r.returncode, r.stdout + r.stderr


def main():
    root = tempfile.mkdtemp(prefix="q4git_")
    try:
        heads = []
        for name in ("one", "two"):
            tb, base, fix, dang = make(root, name)
            diff0 = sh("git diff HEAD", tb)
            rc, out = run_clean(tb, base)
            head, proof = gitclean.parse(out)
            assert rc == 0, out
            assert proof["commit_objects_after"] == 1 and proof["tag_objects"] == 0, proof
            assert proof["commit_objects_before"] >= 7, proof  # past1, past2, base, fix, testpatch, stash x2, dangling..
            # independent outside checks
            for o in (fix, dang, base):
                assert subprocess.run(f"git cat-file -e {o}", cwd=tb, shell=True).returncode != 0, f"{o} still present"
            assert sh("git log --all --format=%s", tb) == "Initial commit"
            assert sh("git for-each-ref --format='%(refname)'", tb) == "refs/heads/main"
            assert sh("git stash list", tb) == "" and sh("git remote", tb) == "" and sh("git tag", tb) == ""
            assert sh("git reflog --all", tb, check=False) == ""
            assert "FIXED" not in sh("git grep -h FIXED $(git rev-list --all) || true", tb)
            assert sh("git diff HEAD", tb) == diff0, "working tree diff changed"
            assert os.path.exists(os.path.join(tb, "untracked.txt"))
            assert sh("git log -1 --format='%an %ad %cd' --date=iso-strict", tb) == "q4 2000-01-01T00:00:00+00:00 2000-01-01T00:00:00+00:00"
            # eval-script substitution: restoring the test file at the folded sha == at base
            task = {"instance_id": name, "base_commit": base,
                    "eval_script": f"git -c core.fileMode=false diff {base}\ngit checkout {base} tests/test_a.py\n"}
            t2 = gitclean.eval_script_for(task, head)
            assert base not in t2["eval_script"] and t2["eval_script"].count(head) == 2 and task["eval_script"] != t2["eval_script"]
            open(os.path.join(tb, "tests/test_a.py"), "w").write("agent edit\n")
            sh(t2["eval_script"], tb)
            assert open(os.path.join(tb, "tests/test_a.py")).read() == "def test_x(): assert 0\n"
            heads.append(head)
            print(f"{name}: head {head[:12]} proof {proof}")
        assert heads[0] == heads[1], f"folded sha not deterministic: {heads}"
        # negative: HEAD not at base -> 92
        tb, base, fix, dang = make(root, "neg")
        sh(f"git checkout -q {fix}", tb, check=False)
        sh("git checkout -q -- . && git checkout -q " + fix, tb, check=False)
        rc, out = run_clean(tb, base)
        assert rc == 92 and "head_tree_ne_base_tree" in out, (rc, out)
        # negative: missing base -> 91
        rc, out = run_clean(tb, "0" * 40)
        assert rc == 91, (rc, out)
        try:
            gitclean.script(tb, "HEAD")
            raise AssertionError("non-sha base accepted")
        except ValueError:
            pass
        try:
            gitclean.eval_script_for({"instance_id": "x", "base_commit": "a" * 40, "eval_script": "pytest"}, "b" * 40)
            raise AssertionError("missing base in eval_script accepted")
        except ValueError:
            pass
        print("TEST_GITCLEAN PASS")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
