"""build_verify run with bash against a small local git repo with a pytest suite (no docker)."""
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
import textwrap

import pytest

from q4swe.env import build_verify

BIN = os.path.dirname(sys.executable)  # this python has pytest; the script calls `pytest` / `python` from PATH
LAST = re.compile(r"^f2p_fail=(\d+)/(\d+) p2p_fail=(\d+)/(\d+) passed_total=(\d+)$")

MOD_BUGGY = "def add(a, b):\n    return a - b\n\n\ndef echo(s):\n    return s\n"
MOD_FIXED = "def add(a, b):\n    return a + b\n\n\ndef echo(s):\n    return s\n"
WEIRD = ["a b", "x[1]", "it's", 'say "hi"', "$(touch PWNED)", "semi;colon `bt` & | > <", "back\\slash", "ds $HOME"]

TEST_ADD = textwrap.dedent("""
    from pkg.mod import add

    def test_add():
        assert add(2, 3) == 5

    class TestAdd:
        def test_zero(self):
            assert add(1, 1) == 2
""")
TEST_ECHO = textwrap.dedent("""
    import pytest
    from pkg.mod import echo

    WEIRD = %r

    @pytest.mark.parametrize("s", WEIRD)
    def test_echo(s):
        assert echo(s) == s

    @pytest.mark.parametrize("s", ["p q", "r[s]"])
    def test_add_param(s):
        from pkg.mod import add
        assert add(1, 1) == 2

    @pytest.mark.xfail(strict=True)
    def test_known_bad():
        assert False

    @pytest.fixture
    def bad_teardown():
        yield
        raise RuntimeError("teardown")

    def test_teardown_error(bad_teardown):
        pass
""") % (WEIRD,)


@pytest.fixture(autouse=True, scope="module")
def _cleanup_logs():
    """The verify script keeps its pytest log in /tmp/q4v_log.*; remove the ones these tests created."""
    import glob
    before = set(glob.glob("/tmp/q4v_log.*"))
    yield
    for d in set(glob.glob("/tmp/q4v_log.*")) - before:
        shutil.rmtree(d, ignore_errors=True)


def git(repo, *a):
    subprocess.run(["git", "-C", repo, *a], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    (r / "pkg").mkdir(parents=True)
    (r / "tests").mkdir()
    (r / "pkg" / "__init__.py").write_text("")
    (r / "pkg" / "mod.py").write_text(MOD_BUGGY)
    (r / "tests" / "test_add.py").write_text(TEST_ADD)
    (r / "tests" / "test_echo weird.py").write_text(TEST_ECHO)  # a space in a test file name
    (r / "conftest.py").write_text("")  # rootdir anchor + sys.path for `pkg`
    # a test defined in another file: pytest -v prints "<id> <- tests/base_cases.py PASSED"
    (r / "tests" / "base_cases.py").write_text("class Base:\n    def test_inherited(self):\n        assert True\n")
    (r / "tests" / "test_inh.py").write_text("from tests.base_cases import Base\n\n\nclass TestInh(Base):\n    pass\n")
    git(str(r), "init", "-q")
    git(str(r), "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    git(str(r), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "bug")
    return str(r)


def collect(repo):
    p = subprocess.run([os.path.join(BIN, "python"), "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"],
                       cwd=repo, capture_output=True, text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    return [l for l in p.stdout.splitlines() if "::" in l]


F2P = ["tests/test_add.py::test_add", "tests/test_add.py::TestAdd::test_zero"]


def echo_ids():
    # what pytest prints for the WEIRD params (ascii-printable strings are used verbatim as ids)
    return [f"tests/test_echo weird.py::test_echo[{s}]".replace("\\", "\\\\") for s in WEIRD]  # pytest escapes \\


def P2P():
    return echo_ids() + ["tests/test_echo weird.py::test_known_bad", "tests/test_inh.py::TestInh::test_inherited"]


def run(repo, task, tmp_path):
    task = dict(task)
    task.setdefault("workdir", repo)
    script = tmp_path / "verify.sh"
    script.write_text(build_verify(task))
    env = {"PATH": BIN + ":/usr/bin:/bin", "HOME": str(tmp_path)}
    p = subprocess.run(["bash", str(script)], capture_output=True, text=True, env=env, cwd=str(tmp_path))
    last = p.stdout.rstrip("\n").split("\n")[-1]
    m = LAST.match(last)
    assert m, (last, p.stdout[-3000:], p.stderr)
    return p.returncode, tuple(int(x) for x in m.groups()), p


def write(repo, rel, text):
    with open(os.path.join(repo, rel), "w") as f:
        f.write(text)


def test_ids_as_collected(repo):
    ids = collect(repo)
    for i in F2P + P2P():
        assert i in ids, (i, ids)


def test_empty_patch_fails(repo, tmp_path):
    rc, (a, b, c, d, n), _ = run(repo, {"FAIL_TO_PASS": F2P, "PASS_TO_PASS": P2P()}, tmp_path)
    assert rc == 1 and (a, b) == (2, 2) and (c, d) == (0, len(P2P()))


def test_gold_passes(repo, tmp_path):
    write(repo, "pkg/mod.py", MOD_FIXED)
    rc, (a, b, c, d, n), p = run(repo, {"FAIL_TO_PASS": F2P, "PASS_TO_PASS": P2P()}, tmp_path)
    assert rc == 0, p.stdout[-3000:]
    assert (a, b, c, d) == (0, 2, 0, len(P2P()))
    # passed: 2 add + 8 echo + 2 add_param + xfail (counted as passed); teardown-error test is not passed
    assert n == 2 + len(WEIRD) + 2 + 1 + 1
    assert " <- tests/base_cases.py PASSED" in p.stdout  # the verbose form was in the log and not double counted
    assert not os.path.exists(os.path.join(repo, "PWNED")) and not os.path.exists(os.path.join(tmp_path, "PWNED"))
    assert not os.path.exists(os.path.join(repo, ".pytest_cache"))
    assert not any("__pycache__" in d for d, _, _ in os.walk(repo))


def test_json_string_ids(repo, tmp_path):
    write(repo, "pkg/mod.py", MOD_FIXED)
    rc, _, _ = run(repo, {"FAIL_TO_PASS": json.dumps(F2P), "PASS_TO_PASS": json.dumps(P2P())}, tmp_path)
    assert rc == 0


def test_one_f2p_failing(repo, tmp_path):
    write(repo, "pkg/mod.py", "def add(a, b):\n    return 2 if a == b == 1 else a - b\n\n\ndef echo(s):\n    return s\n")
    rc, (a, b, c, d, n), _ = run(repo, {"FAIL_TO_PASS": F2P, "PASS_TO_PASS": P2P()}, tmp_path)
    assert rc == 1 and (a, b, c) == (1, 2, 0)


def test_p2p_failing(repo, tmp_path):
    write(repo, "pkg/mod.py", "def add(a, b):\n    return a + b\n\n\ndef echo(s):\n    return s if s != 'a b' else ''\n")
    rc, (a, b, c, d, n), _ = run(repo, {"FAIL_TO_PASS": F2P, "PASS_TO_PASS": P2P()}, tmp_path)
    assert rc == 1 and a == 0 and c == 1  # only the "a b" param fails


def test_single_weird_p2p_failing(repo, tmp_path):
    write(repo, "pkg/mod.py", "def add(a, b):\n    return a + b\n\n\ndef echo(s):\n    return s if '$(' not in s else ''\n")
    rc, (a, b, c, d, n), _ = run(repo, {"FAIL_TO_PASS": F2P, "PASS_TO_PASS": P2P()}, tmp_path)
    assert rc == 1 and (a, c) == (0, 1)


def test_teardown_error_not_passed(repo, tmp_path):
    write(repo, "pkg/mod.py", MOD_FIXED)
    rc, (a, b, c, d, n), _ = run(repo, {"FAIL_TO_PASS": F2P, "PASS_TO_PASS": ["tests/test_echo weird.py::test_teardown_error"]},
                                 tmp_path)
    assert rc == 1 and (c, d) == (1, 1)


def test_unknown_id_not_passed(repo, tmp_path):
    write(repo, "pkg/mod.py", MOD_FIXED)
    rc, (a, b, c, d, n), _ = run(repo, {"FAIL_TO_PASS": F2P + ["tests/test_add.py::test_nope"], "PASS_TO_PASS": []},
                                 tmp_path)
    assert rc == 1 and (a, b) == (1, 3)


@pytest.mark.parametrize("f2p,p2p", [([], []), (None, None), ("[]", "[]")])
def test_empty_ids_fail(repo, tmp_path, f2p, p2p):
    write(repo, "pkg/mod.py", MOD_FIXED)
    rc, t, _ = run(repo, {"FAIL_TO_PASS": f2p, "PASS_TO_PASS": p2p, "test_files": ["tests/test_add.py"]}, tmp_path)
    assert rc == 1 and t[:4] == (0, 0, 0, 0)


def test_only_p2p_passes(repo, tmp_path):
    rc, t, _ = run(repo, {"FAIL_TO_PASS": [], "PASS_TO_PASS": P2P()}, tmp_path)
    assert rc == 0 and t[:4] == (0, 0, 0, len(P2P()))


def test_restore_modified_test_file(repo, tmp_path):
    # the agent "fixes" the failing test instead of the code: restored -> still failing
    write(repo, "tests/test_add.py", "def test_add():\n    pass\n\nclass TestAdd:\n    def test_zero(self):\n        pass\n")
    rc, t, _ = run(repo, {"FAIL_TO_PASS": F2P, "PASS_TO_PASS": P2P()}, tmp_path)
    assert rc == 1 and t[0] == 2
    assert open(os.path.join(repo, "tests/test_add.py")).read() == TEST_ADD


def test_restore_staged_and_deleted(repo, tmp_path):
    write(repo, "pkg/mod.py", MOD_FIXED)
    write(repo, "tests/test_add.py", "def test_add():\n    assert 0\n")
    git(repo, "add", "tests/test_add.py")
    os.remove(os.path.join(repo, "tests", "test_echo weird.py"))
    rc, t, p = run(repo, {"FAIL_TO_PASS": F2P, "PASS_TO_PASS": P2P()}, tmp_path)
    assert rc == 0, p.stdout[-2000:]
    assert open(os.path.join(repo, "tests/test_add.py")).read() == TEST_ADD
    assert os.path.exists(os.path.join(repo, "tests", "test_echo weird.py"))


def test_restore_files_override(repo, tmp_path):
    # restore_files=[] -> the agent's test edit stays (and makes the bug "pass")
    write(repo, "tests/test_add.py", "def test_add():\n    pass\n\nclass TestAdd:\n    def test_zero(self):\n        pass\n")
    rc, _, _ = run(repo, {"FAIL_TO_PASS": F2P, "PASS_TO_PASS": [], "restore_files": []}, tmp_path)
    assert rc == 0
    # explicit restore_files only restores what it lists (a file that does not exist in HEAD is ignored)
    rc, _, _ = run(repo, {"FAIL_TO_PASS": F2P, "PASS_TO_PASS": [], "restore_files": ["tests/test_add.py", "nope.py"]},
                   tmp_path)
    assert rc == 1


def test_stale_pycache_removed(repo, tmp_path):
    # a stale .pyc of the FIXED module that python would use without checking the source (unchecked-hash pyc)
    src = os.path.join(repo, "pkg", "mod.py")
    write(repo, "pkg/mod.py", MOD_FIXED)
    pyc = py_compile.compile(src, cfile=None, invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)
    write(repo, "pkg/mod.py", MOD_BUGGY)
    assert os.path.exists(pyc)
    # control: without the cleanup python really would import the stale fixed bytecode
    ctl = subprocess.run([sys.executable, "-c", "from pkg.mod import add; print(add(2, 3))"], cwd=repo,
                         capture_output=True, text=True)
    assert ctl.stdout.strip() == "5"
    os.makedirs(os.path.join(repo, "tests", "__pycache__"), exist_ok=True)
    rc, t, _ = run(repo, {"FAIL_TO_PASS": F2P, "PASS_TO_PASS": P2P()}, tmp_path)
    assert rc == 1 and t[0] == 2
    assert not any("__pycache__" in d for d, _, _ in os.walk(repo))


def test_test_files_and_test_cmd(repo, tmp_path):
    write(repo, "pkg/mod.py", MOD_FIXED)
    # explicit test_files: only test_add.py runs -> P2P ids from the other file are not seen
    rc, t, _ = run(repo, {"FAIL_TO_PASS": F2P, "PASS_TO_PASS": echo_ids()[:1], "test_files": ["tests/test_add.py"]},
                   tmp_path)
    assert rc == 1 and t[2] == 1
    # custom test_cmd (SWE-smith style --verbose output without -r)
    cmd = "pytest --disable-warnings --color=no --tb=no --verbose -p no:cacheprovider 'tests/test_add.py' 'tests/test_echo weird.py' tests/test_inh.py"
    rc, t, p = run(repo, {"FAIL_TO_PASS": F2P, "PASS_TO_PASS": P2P(), "test_cmd": cmd}, tmp_path)
    assert rc == 0, p.stdout[-2000:]


def test_last_line_exact(repo, tmp_path):
    write(repo, "pkg/mod.py", MOD_FIXED)
    rc, _, p = run(repo, {"FAIL_TO_PASS": F2P, "PASS_TO_PASS": P2P()}, tmp_path)
    assert p.stdout.endswith(f"f2p_fail=0/2 p2p_fail=0/{len(P2P())} passed_total=14\n")
    assert p.stderr == ""  # exec 2>&1: nothing can land after the result line when callers do out + err


def test_missing_workdir(tmp_path):
    rc, t, _ = run(None, {"FAIL_TO_PASS": ["a.py::b"], "PASS_TO_PASS": [], "workdir": str(tmp_path / "nope")}, tmp_path)
    assert rc == 1 and t == (1, 1, 0, 0, 0)


def test_verify_script_passthrough():
    s = "#!/bin/bash\necho custom\nexit 0\n"
    assert build_verify({"verify_script": s, "FAIL_TO_PASS": ["x"]}) is s
    assert build_verify({"verify_script": s}) == s
