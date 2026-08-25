"""Bounded, re-entrant advisory file locking with a visible safe fallback."""

import errno
import math
import os
import threading
import time
from contextlib import contextmanager

try:
    import fcntl
except ImportError:  # pragma: no cover - exercised on Windows CI
    fcntl = None

try:
    import msvcrt
except ImportError:  # pragma: no cover - exercised on POSIX CI
    msvcrt = None

from vastlib import console

DEFAULT_TIMEOUT_S = 5.0
POLL_S = 0.05


class FileLockTimeoutError(TimeoutError):
    """An advisory file lock was held longer than its bounded timeout."""


_process_lock_guard = threading.Lock()
_process_locks = {}
_thread_lock_state = threading.local()
_warning_guard = threading.Lock()
_warned_unlocked = False


def backend_name():
    if fcntl is not None:
        return "fcntl"
    if msvcrt is not None:
        return "msvcrt"
    return None


def _process_lock(path):
    key = os.path.abspath(os.fspath(path))
    with _process_lock_guard:
        return _process_locks.setdefault(key, threading.RLock())


def _lock_contention(exc):
    return isinstance(exc, BlockingIOError) or getattr(exc, "errno", None) in (
        errno.EACCES, errno.EAGAIN,
    )


def _prepare_windows_lock(handle):
    # msvcrt locks a byte range rather than the whole file. Ensure byte zero exists
    # and reset the cursor so every process names the same one-byte region.
    handle.seek(0, os.SEEK_END)
    if handle.tell() == 0:
        handle.write(b"\0")
        handle.flush()
    handle.seek(0)


def _try_file_lock(handle, backend):
    try:
        if backend == "fcntl":
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            _prepare_windows_lock(handle)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    except (AttributeError, OSError) as exc:
        return False if _lock_contention(exc) else None
    return True


def _unlock_file(handle, backend):
    try:
        if backend == "fcntl":
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        else:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    except (AttributeError, OSError):
        # Closing the owned handle also releases the OS lock. Unlock errors must not
        # hide the caller's exception or make teardown unreachable.
        pass


def _acquire_file_lock(handle, backend, deadline):
    while True:
        outcome = _try_file_lock(handle, backend)
        if outcome is True:
            return True
        if outcome is None:
            return None
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(POLL_S, remaining))


def _warn_unlocked(path, reason):
    """Warn once per process when a supported backend cannot protect state."""
    global _warned_unlocked
    with _warning_guard:
        if _warned_unlocked:
            return
        _warned_unlocked = True
    console.warn(
        "advisory locking is unavailable for {} ({}); continuing unlocked, so "
        "concurrent registry changes may be lost.".format(path, reason)
    )


@contextmanager
def lock(path, timeout=DEFAULT_TIMEOUT_S, backend=None, description="file lock"):
    """Lock ``path`` within and between processes, with a bounded wait.

    The lock file intentionally persists: ownership belongs to the open handle, so
    process exit releases it and a leftover file cannot strand a later teardown.
    Unsupported platforms run unlocked. Failures on an otherwise supported backend
    also degrade instead of blocking teardown, but are warned once per process.
    """
    backend = backend_name() if backend is None else backend
    if backend is None:
        yield
        return

    if timeout is None:
        timeout = DEFAULT_TIMEOUT_S
    try:
        timeout = max(0.0, float(timeout))
    except (TypeError, ValueError, OverflowError):
        raise ValueError("file lock timeout must be a finite number")
    if not math.isfinite(timeout):
        raise ValueError("file lock timeout must be a finite number")

    process_lock = _process_lock(path)
    key = os.path.abspath(os.fspath(path))
    held = getattr(_thread_lock_state, "held", None)
    if held is None:
        held = {}
        _thread_lock_state.held = held

    if key in held:
        process_lock.acquire()
        held[key]["depth"] += 1
        try:
            yield
        finally:
            held[key]["depth"] -= 1
            process_lock.release()
        return

    deadline = time.monotonic() + timeout
    acquired = process_lock.acquire(blocking=False) if timeout == 0 else process_lock.acquire(
        timeout=max(0.0, deadline - time.monotonic()))
    if not acquired:
        raise FileLockTimeoutError(
            "timed out acquiring {} {} after {:.3f}s".format(description, path, timeout)
        )

    released = False

    def release_process_lock():
        nonlocal released
        if not released:
            released = True
            process_lock.release()

    try:
        try:
            mode = "a+b" if backend == "msvcrt" else "a+"
            handle = path.open(mode, encoding=None)
        except (AttributeError, OSError) as exc:
            release_process_lock()
            _warn_unlocked(path, "could not open lock file: {}".format(exc))
            yield
            return

        outcome = _acquire_file_lock(handle, backend, deadline)
        if outcome is None:
            handle.close()
            release_process_lock()
            _warn_unlocked(path, "the {} lock syscall failed".format(backend))
            yield
            return
        if not outcome:
            handle.close()
            release_process_lock()
            raise FileLockTimeoutError(
                "timed out acquiring {} {} after {:.3f}s".format(description, path, timeout)
            )

        held[key] = {"depth": 1, "handle": handle, "backend": backend}
        try:
            yield
        finally:
            state = held.pop(key)
            _unlock_file(state["handle"], state["backend"])
            try:
                state["handle"].close()
            except OSError:
                pass
            release_process_lock()
    except BaseException:
        # Failures before and after file-lock ownership share this path. The local
        # flag makes the process lock's exactly-once release an explicit invariant.
        release_process_lock()
        raise
