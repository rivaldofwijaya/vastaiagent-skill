import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

import preflight
from fixtures import load
from vastlib import api


class StubClient:
    def __init__(self, user=None, error=None, ssh_keys=None, ssh_error=None):
        self._user = user or {"balance": 25.0, "email": "a@b.c"}
        self._error = error
        self._ssh_keys = list(ssh_keys or [])
        self._ssh_error = ssh_error
        self.posted = []

    def current_user(self):
        if self._error:
            raise self._error
        return self._user

    def list_ssh_keys(self):
        if self._ssh_error:
            raise self._ssh_error
        return {"ssh_keys": [{"public_key": key} for key in self._ssh_keys]}

    def attach_ssh_key(self, public_key):
        self.posted.append(public_key)
        self._ssh_keys.append(public_key)
        return {"success": True}


class StubOpener:
    """Replays canned Hugging Face responses; never touches the network."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.urls = []

    def open(self, request, timeout=None):
        self.urls.append(request.full_url)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return io.BytesIO(json.dumps(item).encode("utf-8"))


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    monkeypatch.setenv("VASTAI_LLM_HOME", str(tmp_path / "state"))
    # A developer with HF_TOKEN exported must not turn the suite into live traffic.
    monkeypatch.delenv("HF_TOKEN", raising=False)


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
    assert result["status"] == "failed"
    assert "8.16" in result["detail"]


def test_balance_check_passes_with_headroom():
    result = preflight.check_balance({"balance": 25.0}, projected_usd=8.16)
    assert result["ok"] is True
    assert result["status"] == "verified"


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
    assert result["ok"] is True
    assert result["status"] == "could-not-verify"
    assert "$0.00" not in result["detail"]
    assert "unknown" in result["detail"].lower()


def test_unknown_balance_stays_non_failing_and_renders_as_a_warning(monkeypatch, capsys):
    monkeypatch.setenv("VASTAI_API_KEY", "k")
    monkeypatch.setattr(
        preflight.sshkeys, "local_public_keys",
        lambda home=None: [{"path": Path("id_ed25519.pub"), "key": ED25519 + " me@here"}])
    client = StubClient(user={"email": "a@b.c"})

    result = preflight.run_all(projected_usd=1.50, client=client)
    balance = next(check for check in result["checks"] if check["name"] == "balance")
    assert result["ok"] is True
    assert balance["status"] == "could-not-verify"

    monkeypatch.setattr(preflight, "run_all", lambda *args, **kwargs: result)
    assert preflight.main([]) == 0
    captured = capsys.readouterr()
    output = captured.out + captured.err
    balance_line = next(line for line in output.splitlines() if "balance:" in line)
    assert balance_line.startswith("⚠ WARNING:")
    assert not balance_line.startswith("✓")
    assert balance["remediation"] in output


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
    # run_all resolves ~/.ssh itself, so stub the discovery rather than $HOME.
    monkeypatch.setattr(
        preflight.sshkeys, "local_public_keys",
        lambda home=None: [{"path": Path("id_ed25519.pub"), "key": ED25519 + " me@here"}])
    result = preflight.run_all(projected_usd=1.0, client=StubClient())
    assert result["ok"] is True
    assert [check["name"] for check in result["checks"]] == [
        "interpreter", "credentials", "state_dir", "auth", "ssh_access",
        "hugging_face", "balance",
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
    # run_all resolves ~/.ssh itself, so stub the discovery rather than $HOME.
    monkeypatch.setattr(
        preflight.sshkeys, "local_public_keys",
        lambda home=None: [{"path": Path("id_ed25519.pub"), "key": ED25519 + " me@here"}])

    assert preflight.main(["--json"]) == 0
    assert "SENTINEL-SHOULD-NOT-APPEAR" not in capsys.readouterr().out


def test_env_set_command_covers_three_dialects():
    text = preflight.env_set_command("HF_TOKEN", "hf_xxx")
    assert "export HF_TOKEN=hf_xxx" in text
    assert '$env:HF_TOKEN="hf_xxx"' in text
    assert "set HF_TOKEN=hf_xxx" in text


ED25519 = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIExampleBodyForTests"


def write_key(home, filename, text):
    directory = home / ".ssh"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / filename).write_text(text + "\n", encoding="utf-8")


def test_ssh_check_passes_and_names_the_key_file(tmp_path):
    write_key(tmp_path, "id_ed25519.pub", ED25519 + " me@here")
    client = StubClient(ssh_keys=[ED25519 + " someone@elsewhere"])
    result = preflight.check_ssh_access(client, home=tmp_path)
    assert result["ok"] is True
    assert "id_ed25519.pub" in result["detail"]
    assert client.posted == []


def test_ssh_check_registers_a_missing_key_and_says_so(tmp_path):
    write_key(tmp_path, "id_ed25519.pub", ED25519 + " me@here")
    client = StubClient(ssh_keys=[])
    result = preflight.check_ssh_access(client, home=tmp_path)
    assert result["ok"] is True
    # The check mutates the user's vast.ai account, so the line it prints has to say so
    # rather than reading as a passive inspection.
    assert "registered" in result["detail"]
    assert "ADDED" in result["detail"]
    assert client.posted == [ED25519 + " me@here"]


def test_ssh_check_fails_without_a_local_key(tmp_path):
    """Proceeding would bill an instance with no diagnostic path in."""
    result = preflight.check_ssh_access(StubClient(), home=tmp_path)
    assert result["ok"] is False
    assert "ssh-keygen -t ed25519" in result["remediation"]


def test_ssh_check_fails_on_an_api_error(tmp_path):
    write_key(tmp_path, "id_ed25519.pub", ED25519 + " me@here")
    result = preflight.check_ssh_access(
        StubClient(ssh_error=api.ApiError("HTTP 500")), home=tmp_path)
    assert result["ok"] is False
    assert "500" in result["detail"]
    assert result["remediation"]


def test_ssh_check_reports_the_filename_not_the_key_body(tmp_path):
    """The public key is not secret, but a full key line in a check summary is noise
    that hides the one fact the operator needs: which key was used."""
    write_key(tmp_path, "id_ed25519.pub", ED25519 + " me@here")
    result = preflight.check_ssh_access(StubClient(), home=tmp_path)
    assert "id_ed25519.pub" in result["detail"]
    assert "AAAAC3Nza" not in result["detail"]


def test_ssh_check_fails_cleanly_on_a_malformed_local_key(tmp_path):
    """A corrupted or armored .pub file passes local_public_keys()'s existence check
    but fails sshkeys.normalize(). That must report a remediation, not crash with a
    raw ValueError traceback."""
    write_key(tmp_path, "id_ed25519.pub", "not-a-valid-key-at-all")
    result = preflight.check_ssh_access(StubClient(), home=tmp_path)
    assert result["ok"] is False
    assert "id_ed25519.pub" in result["remediation"] or "id_ed25519.pub" in result["detail"]
    assert "ssh-keygen -t ed25519" in result["remediation"]


def test_ssh_check_malformed_key_report_omits_the_key_body(tmp_path):
    write_key(tmp_path, "id_ed25519.pub", "not-a-valid-key-at-all")
    result = preflight.check_ssh_access(StubClient(), home=tmp_path)
    assert "not-a-valid-key-at-all" not in result["detail"]
    assert "not-a-valid-key-at-all" not in result["remediation"]


def test_balance_detail_breaks_the_projection_down_when_transfer_is_named():
    result = preflight.check_balance(
        {"credit": 10.0}, projected_usd=0.62, projected_transfer_usd=0.22)
    assert "$0.62" in result["detail"]
    assert "$0.22" in result["detail"]
    assert "transfer" in result["detail"]
    assert result["ok"] is True


def test_balance_refusal_says_which_part_the_credit_failed_to_cover():
    """A near-limit account that passes on compute alone and fails on the true total is
    exactly the case the compute-only gate let through."""
    result = preflight.check_balance(
        {"credit": 0.45}, projected_usd=0.62, projected_transfer_usd=0.22)
    assert result["ok"] is False
    assert "$0.22" in result["detail"]
    assert "transfer" in result["detail"]


def test_transfer_is_a_portion_of_the_projection_not_an_addition():
    """--projected-usd is the caller's single total. Adding transfer to it again would
    double-count and refuse deployments that are affordable."""
    result = preflight.check_balance(
        {"credit": 0.65}, projected_usd=0.62, projected_transfer_usd=0.22)
    assert result["ok"] is True


def test_omitting_the_transfer_figure_leaves_the_detail_line_unchanged():
    old = preflight.check_balance({"credit": 10.0}, projected_usd=0.62)
    assert "transfer" not in old["detail"]
    assert "projected run cost $0.62" in old["detail"]


def test_projection_detail_marks_a_known_subcent_transfer_instead_of_free():
    """The same '$0.00 reads as free' exposure applies to the projection line: a real,
    known, sub-cent transfer must not render indistinguishably from a free one."""
    result = preflight.check_balance(
        {"credit": 10.0}, projected_usd=0.1002, projected_transfer_usd=0.0002)
    assert "~$0.00" not in result["detail"]
    assert "~<$0.01" in result["detail"]


def test_cli_accepts_projected_transfer_usd():
    parser_argv = ["--offline", "--projected-usd", "0.62",
                   "--projected-transfer-usd", "0.22"]
    assert preflight.main(parser_argv) in (0, 1)   # parses; offline skips the live checks


def test_hf_check_without_a_token_or_model_cannot_verify_and_says_why():
    result = preflight.check_hugging_face()
    assert result["ok"] is True
    assert result["status"] == "could-not-verify"
    assert "HF_TOKEN" in result["remediation"]


def test_hf_check_fails_on_a_gated_repo_before_anything_is_rented():
    """The failure this exists to prevent bills the full inbound transfer first."""
    gated = urllib.error.HTTPError(
        "https://huggingface.co/vendor/gated/resolve/main/config.json", 401,
        "Unauthorized", {}, io.BytesIO(b"{}"))
    result = preflight.check_hugging_face(
        model="vendor/gated", token=None, opener=StubOpener([gated]))
    assert result["ok"] is False
    assert "HF_TOKEN" in result["remediation"]


def test_hf_check_passes_on_a_readable_repo():
    opener = StubOpener([
        load("hf_llama31_8b_config.json"),
        {"siblings": [{"rfilename": "config.json"}]},
    ])
    result = preflight.check_hugging_face(model="meta-llama/Llama-3.1-8B-Instruct",
                                          token="hf_x", opener=opener)
    assert result["ok"] is True
    assert "readable" in result["detail"]


def test_hf_check_rejects_a_revoked_token():
    revoked = urllib.error.HTTPError(
        "https://huggingface.co/api/whoami-v2", 401, "Unauthorized", {}, io.BytesIO(b"{}"))
    result = preflight.check_hugging_face(token="hf_dead", opener=StubOpener([revoked]))
    assert result["ok"] is False
    assert "rejected" in result["detail"]


def test_hf_check_treats_an_unreachable_hub_as_could_not_verify():
    """Hugging Face being down is not a reason to refuse to deploy."""
    result = preflight.check_hugging_face(
        model="vendor/model", token=None,
        opener=StubOpener([urllib.error.URLError("dns")]))
    assert result["ok"] is True
    assert result["status"] == "could-not-verify"
