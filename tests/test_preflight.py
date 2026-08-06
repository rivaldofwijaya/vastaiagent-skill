import sys

import pytest

import preflight
from fixtures import load
from vastlib import api


class StubClient:
    def __init__(self, user=None, error=None):
        self._user = user or {"balance": 25.0, "email": "a@b.c"}
        self._error = error

    def current_user(self):
        if self._error:
            raise self._error
        return self._user


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    monkeypatch.setenv("VASTAI_LLM_HOME", str(tmp_path / "state"))


def test_interpreter_check_passes_on_this_interpreter():
    result = preflight.check_interpreter()
    assert result["ok"] is True
    assert str(sys.version_info[0]) in result["detail"]


def test_interpreter_check_fails_below_floor(monkeypatch):
    monkeypatch.setattr(preflight.sys, "version_info", (3, 8, 10))
    result = preflight.check_interpreter()
    assert result["ok"] is False
    assert "3.9" in result["remediation"]


def test_credentials_check_fails_without_key(monkeypatch, tmp_path):
    monkeypatch.delenv("VASTAI_API_KEY", raising=False)
    monkeypatch.setattr(api.Path, "home", classmethod(lambda cls: tmp_path))
    result = preflight.check_credentials()
    assert result["ok"] is False
    assert "VASTAI_API_KEY" in result["remediation"]
    assert "$env:" in result["remediation"]  # PowerShell dialect present
    assert "export " in result["remediation"]
    assert "set VASTAI_API_KEY=" in result["remediation"]


def test_credentials_check_never_prints_the_key(monkeypatch):
    monkeypatch.setenv("VASTAI_API_KEY", "super-secret-value")
    result = preflight.check_credentials()
    assert result["ok"] is True
    assert "super-secret-value" not in result["detail"]


def test_auth_check_reports_balance():
    result = preflight.check_auth(StubClient(user={"balance": 12.5, "email": "a@b.c"}))
    assert result["ok"] is True
    assert "12.5" in result["detail"]


def test_auth_failure_is_reported_as_bad_key():
    result = preflight.check_auth(StubClient(error=api.AuthError("HTTP 401")))
    assert result["ok"] is False
    assert "VASTAI_API_KEY" in result["remediation"]


def test_tls_failure_is_reported_as_tls_not_as_generic_failure():
    result = preflight.check_auth(StubClient(error=api.TlsError("certificate verify failed")))
    assert result["ok"] is False
    assert "certificate" in result["detail"].lower()
    assert "not downgraded" in (result["detail"] + result["remediation"]).lower()


def test_balance_check_fails_when_projected_cost_exceeds_balance():
    result = preflight.check_balance({"balance": 1.0}, projected_usd=8.16)
    assert result["ok"] is False
    assert "8.16" in result["detail"]


def test_balance_check_passes_with_headroom():
    assert preflight.check_balance({"balance": 25.0}, projected_usd=8.16)["ok"] is True


def test_preflight_uses_credit_when_balance_is_zero():
    # Real credit-only vast.ai accounts report balance=0 and the spendable
    # figure in `credit` (see tests/fixtures/users_current.json). The old
    # code read `balance` and reported $0.00 on a funded account.
    user = load("users_current.json")
    result = preflight.check_balance(user, projected_usd=1.50)
    assert result["ok"] is True
    assert "credit" in result["detail"]
    assert "$9.40" in result["detail"]
    assert "$0.00" not in result["detail"]


def test_preflight_reports_unknown_when_no_balance_field_is_present():
    result = preflight.check_balance({"email": "a@b.c"}, projected_usd=1.50)
    assert "$0.00" not in result["detail"]
    assert "unknown" in result["detail"].lower()


def test_run_all_stops_at_first_failure(monkeypatch, tmp_path):
    monkeypatch.delenv("VASTAI_API_KEY", raising=False)
    monkeypatch.setattr(api.Path, "home", classmethod(lambda cls: tmp_path))
    result = preflight.run_all()
    assert result["ok"] is False
    names = [check["name"] for check in result["checks"]]
    assert names[-1] == "credentials"
    assert "auth" not in names  # never attempted after a failure


def test_run_all_passes_with_stub_client(monkeypatch):
    monkeypatch.setenv("VASTAI_API_KEY", "k")
    result = preflight.run_all(projected_usd=1.0, client=StubClient())
    assert result["ok"] is True
    assert [check["name"] for check in result["checks"]] == [
        "interpreter", "credentials", "state_dir", "auth", "balance",
    ]


def test_run_all_surfaces_api_failure_instead_of_crashing(monkeypatch):
    monkeypatch.setenv("VASTAI_API_KEY", "k")
    result = preflight.run_all(client=StubClient(error=api.ApiError("boom")))
    assert result is not None
    assert result["ok"] is False
    auth = next(check for check in result["checks"] if check["name"] == "auth")
    assert "boom" in auth["detail"]


def test_main_returns_nonzero_on_failure(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("VASTAI_API_KEY", raising=False)
    monkeypatch.setattr(api.Path, "home", classmethod(lambda cls: tmp_path))
    assert preflight.main([]) == 1
    assert "VASTAI_API_KEY" in capsys.readouterr().out


def test_json_output_does_not_leak_the_raw_user_object(monkeypatch, capsys):
    monkeypatch.setenv("VASTAI_API_KEY", "k")
    user = {
        "email": "a@b.c",
        "balance": 25.0,
        "ssh_key": "SENTINEL-SHOULD-NOT-APPEAR",
    }
    monkeypatch.setattr(
        preflight.api, "VastClient", lambda key: StubClient(user=user)
    )

    assert preflight.main(["--json"]) == 0
    assert "SENTINEL-SHOULD-NOT-APPEAR" not in capsys.readouterr().out


def test_env_set_command_covers_three_dialects():
    text = preflight.env_set_command("HF_TOKEN", "hf_xxx")
    assert "export HF_TOKEN=hf_xxx" in text
    assert '$env:HF_TOKEN="hf_xxx"' in text
    assert "set HF_TOKEN=hf_xxx" in text
