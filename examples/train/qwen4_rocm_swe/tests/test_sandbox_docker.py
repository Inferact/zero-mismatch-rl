"""Sandbox.put_files / exec_raw / verify against a real container (docker). Run with Q4SWE_SBX_PREFIX=q4swe-test-sbx-."""
import os

import pytest

docker = pytest.importorskip("docker")
IMAGE = os.environ.get("Q4SWE_TEST_IMAGE", "python:3.12-slim")


@pytest.fixture(scope="module")
def sb():
    from q4swe import sandbox
    assert sandbox.PREFIX.startswith("q4swe-test-"), "run with Q4SWE_SBX_PREFIX=q4swe-test-sbx-"
    try:
        sandbox.client().ping()
    except Exception as e:
        pytest.skip(f"no docker: {e}")
    s = sandbox.Sandbox(IMAGE, workdir="/testbed", env={"PYTHONDONTWRITEBYTECODE": "1"}, cpus=1, mem="1g", pids=128)
    yield s
    s.destroy()


def test_name_and_network(sb):
    from q4swe import sandbox
    assert sb.name.startswith("q4swe-test-sbx-")
    sb.c.reload()
    assert sb.c.attrs["HostConfig"]["NetworkMode"] == "none"
    assert sb.c.attrs["HostConfig"]["Privileged"] is False


def test_streams_separate(sb):
    code, out, err = sb.exec_raw("echo out1; echo err1 >&2; echo out2; printf 'err2' >&2", 10)
    assert code == 0
    assert out == "out1\nout2\n"
    assert err == "err1\nerr2"


def test_workdir_and_exit_codes(sb):
    assert sb.exec_raw("pwd", 10) == (0, "/testbed\n", "")
    assert sb.exec_raw("exit 3", 10) == (3, "", "")
    code, out, err = sb.exec_raw("false", 10)
    assert code == 1
    code, out, err = sb.exec_raw("nonexistent_cmd_xyz", 10)
    assert code == 127 and "not found" in err


def test_shell_features_and_quotes(sb):
    code, out, _ = sb.exec_raw("x='a b'; for i in 1 2; do echo \"$x $i\"; done | tac && echo \"it's\"", 10)
    assert code == 0 and out == "a b 2\na b 1\nit's\n"


def test_env_inherited(sb):
    assert sb.exec_raw("echo $PYTHONDONTWRITEBYTECODE", 10) == (0, "1\n", "")


def test_utf8_replacement(sb):
    code, out, _ = sb.exec_raw("printf 'h\\xc3\\xa9 \\xff\\n'", 10)
    assert code == 0 and out == "hé �\n"


def test_timeout_term(sb):
    code, out, err = sb.exec_raw("echo start; sleep 30", 2)
    assert code == 124
    assert out == "start\n"
    assert err.endswith("\n[command timed out after 2s]")


def test_timeout_kill(sb):
    # ignores TERM -> KILL after the 2 s grace -> 137
    import time
    t0 = time.monotonic()
    code, out, err = sb.exec_raw("trap '' TERM; echo s; while :; do sleep 0.2; done", 1)
    dt = time.monotonic() - t0
    assert code == 137, (code, out, err)
    assert err.endswith("[command timed out after 1s]")
    assert dt < 15


def test_no_timeout_note_on_normal_exit(sb):
    code, out, err = sb.exec_raw("exit 2", 5)
    assert code == 2 and "timed out" not in err


def test_put_files_modes_nested(sb):
    files = {
        "/opt/q4t/a/b/c/deep.txt": "deep\n",
        "/opt/q4t/run.sh": "#!/bin/bash\necho ran \"$@\"\n",
        "/opt/q4t/plain.py": "print('hi')\n",
        "/opt/q4t/sp ace/ünicode name.txt": "éè\n",
        "/tmp/.q4v/verify.sh": "echo v\n",
    }
    sb.put_files(files, "/")
    code, out, err = sb.exec_raw(
        "stat -c '%a %U %n' /opt/q4t/a/b/c/deep.txt /opt/q4t/run.sh /opt/q4t/plain.py /tmp/.q4v/verify.sh "
        "/opt/q4t/a/b/c /opt/q4t/a; cat /opt/q4t/a/b/c/deep.txt; /opt/q4t/run.sh x; cat '/opt/q4t/sp ace/ünicode name.txt'",
        10)
    assert code == 0, err
    lines = out.splitlines()
    assert lines[0] == "644 root /opt/q4t/a/b/c/deep.txt"
    assert lines[1] == "755 root /opt/q4t/run.sh"
    assert lines[2] == "644 root /opt/q4t/plain.py"
    assert lines[3] == "755 root /tmp/.q4v/verify.sh"
    assert lines[4].startswith("755 ") and lines[5].startswith("755 ")
    assert lines[6:] == ["deep", "ran x", "éè"]
    # /tmp itself keeps its sticky 1777 mode (no directory entries are written over existing dirs)
    assert sb.exec_raw("stat -c %a /tmp", 10)[1] == "1777\n"


def test_put_files_overwrite_and_base(sb):
    sb.put_files({"/x/f.txt": "one"}, "/testbed")
    sb.put_files({"/x/f.txt": "two"}, "/testbed")
    assert sb.exec_raw("cat /testbed/x/f.txt", 10) == (0, "two", "")


def test_verify_roundtrip(sb):
    code, out = sb.verify("echo hello; echo err >&2; exit 1", 30)
    assert code == 1 and out == "hello\nerr\n"


def test_exec_error(sb, monkeypatch):
    class Boom(Exception):
        pass

    def bad(*a, **k):
        raise Boom("32 is not a valid stream")

    if hasattr(sb, "n_exec_errors"):
        del sb.n_exec_errors
    monkeypatch.setattr(sb.c, "exec_run", bad)
    from q4swe import sandbox
    r = sb.exec_raw("echo hi", 5)
    assert r == (sandbox.EXEC_ERROR, "", "[sandbox error: could not read the command's output (Boom)]")
    assert sb.n_exec_errors == 1
    assert sb.last_exec_error == "Boom: 32 is not a valid stream"
    sb.run("echo again")
    assert sb.n_exec_errors == 2
    monkeypatch.setattr(sb.c, "exec_run", lambda *a, **k: (_ for _ in ()).throw(ValueError("x" * 1000)))
    code, _, _ = sb.exec_raw("echo hi", 5)
    assert code == sandbox.EXEC_ERROR and sb.n_exec_errors == 3 and len(sb.last_exec_error) == 300
    monkeypatch.undo()
    assert sb.exec_raw("echo ok", 5) == (0, "ok\n", "")


def test_destroy_removes():
    from q4swe import sandbox
    s = sandbox.Sandbox(IMAGE, cpus=1, mem="512m", pids=64)
    name = s.name
    s.destroy()
    assert not sandbox.client().containers.list(all=True, filters={"name": name})
