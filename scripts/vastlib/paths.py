"""State directory resolution, atomic JSON writes, and per-OS permission hardening.

Nothing is ever written inside the bundle directory: the bundle may be installed
system-wide or unpacked into a read-only layer.
"""

import getpass
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

from vastlib import console

STATE_DIR_ENV = "VASTAI_LLM_HOME"
DEFAULT_STATE_DIR_NAME = ".vastai-llm"
REGISTRY_FILENAME = "deployments.json"
REGISTRY_LOCK_FILENAME = REGISTRY_FILENAME + ".lock"


def state_dir():
    """Return the state directory, creating it privately if needed."""
    override = os.environ.get(STATE_DIR_ENV)
    target = Path(override).expanduser() if override else Path.home() / DEFAULT_STATE_DIR_NAME
    if not target.is_dir():
        target.mkdir(parents=True, exist_ok=True)
        if os.name == "posix":
            try:
                target.chmod(0o700)
            except OSError as exc:
                console.warn(
                    "could not set private permissions on {}: {}. "
                    "Other users on this machine may be able to read it.".format(target, exc)
                )
    return target


def registry_path():
    return state_dir() / REGISTRY_FILENAME


def registry_lock_path():
    return state_dir() / REGISTRY_LOCK_FILENAME


def registry_label_lock_path(label):
    digest = hashlib.sha256(str(label).encode("utf-8")).hexdigest()
    return state_dir() / "{}-label-{}.lock".format(REGISTRY_FILENAME, digest)


def plan_path(label):
    return state_dir() / "deploy-plan-{}.json".format(label)


def offers_path(label):
    return state_dir() / "offers-{}.json".format(label)


def _current_windows_user():
    domain = os.environ.get("USERDOMAIN")
    user = os.environ.get("USERNAME") or getpass.getuser()
    return "{}\\{}".format(domain, user) if domain else user


def _is_windows():
    """Windows needs icacls; POSIX needs chmod. Isolated so tests can force either branch."""
    return os.name == "nt"


def harden(path):
    """Restrict `path` to the current user. Warn and return False on failure."""
    path = Path(path)
    try:
        if _is_windows():
            args = [
                "icacls",
                str(path),
                "/inheritance:r",
                "/grant:r",
                "{}:F".format(_current_windows_user()),
            ]
            completed = subprocess.run(
                args, capture_output=True, text=True, encoding="utf-8", errors="replace"
            )
            if completed.returncode != 0:
                raise OSError(completed.stderr.strip() or "icacls exited {}".format(completed.returncode))
        else:
            path.chmod(0o600)
    except Exception as exc:
        console.warn(
            "could not restrict permissions on {}: {}. This file contains an endpoint "
            "bearer token and may be readable by other users on this machine.".format(path, exc)
        )
        return False
    return True


def read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json_atomic(path, data, restrict=True):
    """Write JSON via a same-directory temp file plus os.replace (atomic everywhere)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle_fd, temp_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(handle_fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, ensure_ascii=False, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if restrict:
            harden(temp_path)
        os.replace(str(temp_path), str(path))
    except BaseException:
        if temp_path.exists():
            temp_path.unlink()
        raise
    if restrict:
        harden(path)
    return path
