import importlib

import pytest


@pytest.fixture
def sbx(monkeypatch):
    from q4swe import sandbox
    return sandbox


def test_exit_only(sbx):
    assert sbx.fmt(0, "", "") == "exit_code: 0\n"
    assert sbx.fmt(3, None, None) == "exit_code: 3\n"


def test_stdout_only(sbx):
    assert sbx.fmt(0, "hello\n", "") == "exit_code: 0\nstdout:\nhello\n"
    assert sbx.fmt(0, "no newline", "") == "exit_code: 0\nstdout:\nno newline\n"


def test_stderr_only(sbx):
    assert sbx.fmt(2, "", "boom") == "exit_code: 2\nstderr:\nboom\n"


def test_both(sbx):
    assert sbx.fmt(1, "a\nb\n", "c") == "exit_code: 1\nstdout:\na\nb\nstderr:\nc\n"


def test_negative_code(sbx):
    assert sbx.fmt(sbx.EXEC_ERROR, "", "x").startswith("exit_code: -1\n")


def test_exactly_limit_not_truncated(sbx):
    s = "x" * sbx.OUT_LIMIT
    assert sbx.fmt(0, s, "") == f"exit_code: 0\nstdout:\n{s}\n"


def test_truncation(sbx):
    L = sbx.OUT_LIMIT
    h = L // 2
    s = "".join(chr(ord("a") + i % 26) for i in range(L * 3 + 7))
    r = sbx.fmt(0, s, s)
    assert r.count("truncated") == 2
    out = r.split("stdout:\n", 1)[1].split("stderr:\n", 1)[0]
    lines = out.split("\n")
    # head \n <note line> \n tail \n
    assert out.startswith(s[:h] + "\n")
    assert out.endswith("\n" + s[-h:] + "\n")
    note = out[len(s[:h]) + 1: -(h + 2)]
    assert "\n" not in note and "truncated" in note
    assert str(len(s) - 2 * h) in note


def test_truncation_other_limit(monkeypatch, sbx):
    monkeypatch.setattr(sbx, "OUT_LIMIT", 10)
    r = sbx.fmt(0, "0123456789ABCDEF", "")
    assert r.startswith("exit_code: 0\nstdout:\n01234\n")
    assert r.endswith("\nBCDEF\n")
    assert "truncated" in r
    assert sbx.fmt(0, "0123456789", "") == "exit_code: 0\nstdout:\n0123456789\n"
