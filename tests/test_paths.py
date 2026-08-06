import json
import os
import subprocess
from pathlib import Path

import pytest

from vastlib import paths


def test_state_dir_honors_env_override(tmp_path, monkeypatch):
    target = tmp_path / "custom-home"
    monkeypatch.setenv("VASTAI_LLM_HOME", str(target))
    assert paths.state_dir() == target
    assert target.is_dir()


def test_state_dir_falls_back_to_home(tmp_path, monkeypatch):
    monkeypatch.delenv("VASTAI_LLM_HOME", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    assert paths.state_dir() == tmp_path / ".vastai-llm"


def test_state_dir_is_private_on_posix(tmp_path, monkeypatch):
    if os.name != "posix":
        pytest.skip("POSIX mode bits")
    monkeypatch.setenv("VASTAI_LLM_HOME", str(tmp_path / "s"))
    created = paths.state_dir()
    assert (created.stat().st_mode & 0o777) == 0o700


def test_offers_path_is_scoped_to_label(tmp_path, monkeypatch):
    monkeypatch.setenv("VASTAI_LLM_HOME", str(tmp_path / "state"))
    assert paths.offers_path("llama31-8b-fp8") == paths.state_dir() / "offers-llama31-8b-fp8.json"


def test_write_json_atomic_round_trips_non_ascii(tmp_path):
    target = tmp_path / "r.json"
    paths.write_json_atomic(target, {"model": "café/modèle-中文"})
    assert json.loads(target.read_text(encoding="utf-8"))["model"] == "café/modèle-中文"


def test_write_json_atomic_leaves_no_temp_files(tmp_path):
    target = tmp_path / "r.json"
    paths.write_json_atomic(target, {"a": 1})
    assert [p.name for p in tmp_path.iterdir()] == ["r.json"]


def test_interrupted_write_leaves_previous_file_intact(tmp_path, monkeypatch):
    target = tmp_path / "r.json"
    paths.write_json_atomic(target, {"generation": 1})

    def boom(src, dst):
        raise OSError("simulated crash before replace")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        paths.write_json_atomic(target, {"generation": 2})
    assert json.loads(target.read_text(encoding="utf-8")) == {"generation": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["r.json"]


def test_harden_sets_0600_on_posix(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "_is_windows", lambda: False)
    target = tmp_path / "secret.json"
    target.write_text("{}", encoding="utf-8")
    if os.name != "posix":
        pytest.skip("cannot assert POSIX bits off POSIX")
    assert paths.harden(target) is True
    assert (target.stat().st_mode & 0o777) == 0o600


def test_harden_builds_icacls_argument_list_on_windows(tmp_path, monkeypatch):
    calls = []

    def fake_run(args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(paths, "_is_windows", lambda: True)
    monkeypatch.setattr(paths.subprocess, "run", fake_run)
    monkeypatch.setattr(paths, "_current_windows_user", lambda: "TESTUSER")
    target = tmp_path / "secret.json"
    target.write_text("{}", encoding="utf-8")

    assert paths.harden(target) is True
    assert len(calls) == 1
    args = calls[0]
    assert isinstance(args, list)
    assert args[0] == "icacls"
    assert args[1] == str(target)
    assert "/inheritance:r" in args
    assert "/grant:r" in args
    assert "TESTUSER:F" in args


def test_harden_failure_warns_and_returns_false(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paths, "_is_windows", lambda: True)
    monkeypatch.setattr(paths, "_current_windows_user", lambda: "TESTUSER")

    def failing_run(args, **kwargs):
        return subprocess.CompletedProcess(args, 1, "", "Access is denied.")

    monkeypatch.setattr(paths.subprocess, "run", failing_run)
    target = tmp_path / "secret.json"
    target.write_text("{}", encoding="utf-8")

    assert paths.harden(target) is False
    captured = capsys.readouterr()
    assert "secret.json" in captured.err
    assert "readable" in captured.err.lower()


def test_harden_never_raises_when_user_lookup_fails(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paths, "_is_windows", lambda: True)

    def failing_user_lookup():
        raise ModuleNotFoundError("No module named 'pwd'")

    monkeypatch.setattr(paths, "_current_windows_user", failing_user_lookup)
    target = tmp_path / "secret.json"
    target.write_text("{}", encoding="utf-8")

    assert paths.harden(target) is False
    assert target.name in capsys.readouterr().err
