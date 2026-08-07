import pytest

from vastlib import api, sshkeys


class KeyClient:
    def __init__(self, registered=(), error=None):
        self.registered = list(registered)
        self.error = error
        self.posted = []

    def list_ssh_keys(self):
        if self.error:
            raise self.error
        return {"ssh_keys": [{"id": index, "public_key": key}
                             for index, key in enumerate(self.registered)]}

    def attach_ssh_key(self, public_key):
        self.posted.append(public_key)
        self.registered.append(public_key)
        return {"success": True}


ED25519 = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIExampleBodyForTests"


def write_key(home, filename, text):
    directory = home / ".ssh"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / filename).write_text(text + "\n", encoding="utf-8")


def test_normalize_ignores_the_comment_field():
    """Comments vary by machine; comparing whole lines produces false
    'not registered' results and duplicate registrations."""
    assert sshkeys.normalize(ED25519 + " alice@laptop") == \
        sshkeys.normalize(ED25519 + " alice@desktop")


def test_normalize_rejects_something_that_is_not_a_public_key():
    assert sshkeys.normalize("") == ""
    assert sshkeys.normalize("ssh-ed25519") == ""


def test_local_public_keys_prefers_ed25519(tmp_path):
    write_key(tmp_path, "id_rsa.pub", "ssh-rsa AAAARSA rsa@host")
    write_key(tmp_path, "id_ed25519.pub", ED25519 + " ed@host")
    found = sshkeys.local_public_keys(home=tmp_path)
    assert [entry["path"].name for entry in found] == ["id_ed25519.pub", "id_rsa.pub"]


def test_local_public_keys_is_empty_without_any(tmp_path):
    assert sshkeys.local_public_keys(home=tmp_path) == []


def test_already_registered_key_produces_no_post():
    client = KeyClient(registered=[ED25519 + " someone@elsewhere"])
    outcome = sshkeys.ensure_registered(client, ED25519 + " me@here")
    assert outcome["registered"] is False
    assert client.posted == []


def test_unregistered_key_produces_exactly_one_post():
    client = KeyClient(registered=["ssh-rsa AAAAOTHER other@host"])
    outcome = sshkeys.ensure_registered(client, ED25519 + " me@here")
    assert outcome["registered"] is True
    assert client.posted == [ED25519 + " me@here"]


def test_ensure_registered_rejects_a_non_key():
    with pytest.raises(ValueError):
        sshkeys.ensure_registered(KeyClient(), "not-a-key")


def test_api_errors_propagate_rather_than_being_swallowed():
    with pytest.raises(api.ApiError):
        sshkeys.ensure_registered(KeyClient(error=api.ApiError("boom")), ED25519 + " a@b")
