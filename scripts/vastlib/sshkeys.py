"""Local SSH public keys, and registering one with the vast.ai account.

`runtype: "ssh"` on a created instance means nothing if the account has no key
registered: the instance comes up with no way in, which is exactly how a boot
failure became a 22-minute guessing game. This module reads a key the operator
already has and registers it. It never writes to ~/.ssh and never generates key
material the operator did not ask for.
"""

from pathlib import Path

# Preference order: ed25519 first, then the older types, so a machine with several
# keys registers the one an operator would expect to be used.
PUBLIC_KEY_FILENAMES = ("id_ed25519.pub", "id_rsa.pub", "id_ecdsa.pub")

KEYGEN_REMEDIATION = (
    "No SSH public key was found in ~/.ssh. Create one, then re-run:\n"
    "  ssh-keygen -t ed25519\n"
    "(accept the default path; a passphrase is optional). This bundle does not "
    "generate key material for you. Without a key, a failed deployment has no "
    "diagnostic path in and the container log is the only evidence available."
)


def local_public_keys(home=None):
    """Return the readable public keys under ~/.ssh, in preference order."""
    base = Path(home) if home is not None else Path.home()
    found = []
    for filename in PUBLIC_KEY_FILENAMES:
        path = base / ".ssh" / filename
        try:
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if text:
            found.append({"path": path, "key": text})
    return found


def normalize(key):
    """Reduce a public key to `type + base64 body`, discarding the comment.

    Comments carry the machine name and differ between copies of the same key, so
    comparing whole lines reports a registered key as missing and registers a
    duplicate every run.
    """
    parts = str(key or "").split()
    if len(parts) < 2 or not parts[0] or not parts[1]:
        return ""
    return "{} {}".format(parts[0], parts[1])


def _key_text(entry):
    if isinstance(entry, str):
        return entry
    if isinstance(entry, dict):
        for field in ("public_key", "ssh_key", "key"):
            value = entry.get(field)
            if isinstance(value, str) and value.strip():
                return value
    return ""


def registered_fingerprints(client):
    """Normalised forms of every key already on the account."""
    payload = client.list_ssh_keys()
    if isinstance(payload, dict):
        entries = payload.get("ssh_keys") or payload.get("results") or []
    else:
        entries = payload or []
    return {normalize(_key_text(entry)) for entry in entries
            if normalize(_key_text(entry))}


def ensure_registered(client, key):
    """Register `key` with the account unless an equivalent key is already there.

    Returns {"registered": bool, "detail": str} so a caller can report which of the
    two happened. API errors propagate: a check that silently passed on a failed
    lookup would be worse than no check.
    """
    normalized = normalize(key)
    if not normalized:
        raise ValueError(
            "{!r} is not an SSH public key (expected `<type> <base64> [comment]`)".format(
                str(key)[:60]))
    if normalized in registered_fingerprints(client):
        return {"registered": False, "detail": "already registered with vast.ai"}
    client.attach_ssh_key(key)
    return {"registered": True,
            "detail": "newly registered - this check ADDED it to your vast.ai account"}
