"""The deployment registry.

Its entire reason to exist is that a rented instance bills whether or not anyone
remembers it. The row is written before the wait loop begins, so a crash cannot
leave a billing instance untracked; drift against live state is reported on every
reconcile rather than silently overwritten.
"""

import math
import os
import time
from contextlib import contextmanager

errno = __import__("errno")
threading = __import__("threading")

try:
    fcntl = __import__("fcntl")
except ImportError:  # pragma: no cover - exercised on Windows CI
    fcntl = None

try:
    msvcrt = __import__("msvcrt")
except ImportError:  # pragma: no cover - exercised on POSIX CI
    msvcrt = None

from vastlib import api, money, paths

REQUIRED_FIELDS = ("instance_id", "label", "model", "stack")

REGISTRY_FIELDS = (
    "instance_id", "label", "model", "stack", "gpu_name", "num_gpus", "dph_total",
    "public_ipaddr", "external_port", "container_port", "api_key", "created_at",
    "status", "last_verified_at", "last_seen_at",
    # A transiently incomplete listing must not mark a billable row gone; reconcile
    # records consecutive misses here and requires corroboration before doing so.
    "missing_count", "destroyed_at",
    "final_cost_usd",
    "plan_ref",
    # Bandwidth and storage were 37% of one reported run's true cost and appeared in no
    # figure this tool printed. A row written before these fields existed loads unchanged
    # (add() preserves unknown keys and stores missing ones as None) and every accessor
    # below treats a missing field as UNKNOWN, never as zero.
    "inet_down_cost", "inet_up_cost", "storage_cost", "transfer_usd_once", "disk_gb",
)

HOURS_PER_MONTH = 24 * 30
REGISTRY_LOCK_TIMEOUT_S = 5.0
REGISTRY_LOCK_POLL_S = 0.05

TERMINATED_STATES = ("destroyed", "gone", "evicted")


class RegistryLockTimeoutError(TimeoutError):
    """The registry lock was held longer than its bounded acquisition timeout."""


_process_lock_guard = threading.Lock()
_process_locks = {}
_thread_lock_state = threading.local()


def _lock_backend():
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
        time.sleep(min(REGISTRY_LOCK_POLL_S, remaining))


@contextmanager
def lock(timeout=REGISTRY_LOCK_TIMEOUT_S, label=None):
    """Hold the registry lock, or safely run unlocked when no backend is usable.

    The OS lock is advisory and the file itself is intentionally persistent: flock and
    msvcrt release ownership when the file handle closes, so a file left by a crashed
    process is not a stale lock that can strand teardown forever. A process-local RLock
    makes nested registry calls safe without opening a second OS lock on the same path.
    A label-scoped lock is used by deploy.py to reserve one duplicate-label decision
    while its network create runs; unrelated registry operations still use the global
    lock file.
    """
    backend = _lock_backend()
    if backend is None:
        yield
        return

    if timeout is None:
        timeout = REGISTRY_LOCK_TIMEOUT_S
    try:
        timeout = max(0.0, float(timeout))
    except (TypeError, ValueError, OverflowError):
        raise ValueError("registry lock timeout must be a finite number")
    if not math.isfinite(timeout):
        raise ValueError("registry lock timeout must be a finite number")

    try:
        path = (paths.registry_label_lock_path(label) if label is not None else
                paths.registry_lock_path())
    except OSError:
        # A read-only or otherwise unusable state directory must not make destroy
        # unreachable; callers continue with the same best-effort semantics as a
        # platform without an advisory locking primitive.
        yield
        return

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
        raise RegistryLockTimeoutError(
            "timed out acquiring registry lock {} after {:.3f}s".format(path, timeout)
        )

    try:
        try:
            mode = "a+b" if backend == "msvcrt" else "a+"
            handle = path.open(mode, encoding=None)
        except (AttributeError, OSError):
            process_lock.release()
            yield
            return

        outcome = _acquire_file_lock(handle, backend, deadline)
        if outcome is None:
            handle.close()
            process_lock.release()
            yield
            return
        if not outcome:
            handle.close()
            process_lock.release()
            raise RegistryLockTimeoutError(
                "timed out acquiring registry lock {} after {:.3f}s".format(path, timeout)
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
            process_lock.release()
    except BaseException:
        # The normal body-finally above handles an acquired file lock. This branch
        # covers failures before state was recorded, including unexpected open errors.
        if key not in held:
            try:
                process_lock.release()
            except RuntimeError:
                pass
        raise


def load():
    data = paths.read_json(paths.registry_path(), default=None)
    if not isinstance(data, dict) or "deployments" not in data:
        return {"deployments": []}
    return data


def save(data):
    return paths.write_json_atomic(paths.registry_path(), data)


def add(row):
    missing = [field for field in REQUIRED_FIELDS if not row.get(field)]
    if missing:
        raise ValueError("registry row is missing required field(s): {}".format(", ".join(missing)))
    stored = {field: row.get(field) for field in REGISTRY_FIELDS}
    for key, value in row.items():
        if key not in stored:
            stored[key] = value
    if not stored.get("created_at"):
        stored["created_at"] = int(time.time())
    if not stored.get("status"):
        stored["status"] = "creating"

    with lock():
        data = load()
        rows = [item for item in data["deployments"]
                if int(item["instance_id"]) != int(row["instance_id"])]
        rows.append(stored)
        data["deployments"] = rows
        save(data)
    return stored


def get(instance_id):
    for item in load()["deployments"]:
        if int(item.get("instance_id", -1)) == int(instance_id):
            return item
    return None


def update(instance_id, **fields):
    with lock():
        data = load()
        found = None
        for item in data["deployments"]:
            if int(item.get("instance_id", -1)) == int(instance_id):
                item.update(fields)
                found = item
        if found is not None:
            save(data)
    return found


def remove(instance_id):
    with lock():
        data = load()
        before = len(data["deployments"])
        data["deployments"] = [
            item for item in data["deployments"]
            if int(item.get("instance_id", -1)) != int(instance_id)
        ]
        if len(data["deployments"]) == before:
            return False
        save(data)
        return True


def _coerce_float(value):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _coerce_nonnegative_float(value):
    """Coerce a finite rate while preserving negative values as unknown."""
    number = _coerce_float(value)
    return number if number is not None and number >= 0 else None


def _coerce_epoch(value):
    if isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if isinstance(value, float) and (not math.isfinite(value) or value != number):
        return None
    return number


def hourly_rate_usd(row):
    """Return a stored hourly rate, or None when the rate is unknown."""
    if "dph_total" not in row:
        return None
    return _coerce_float(row.get("dph_total"))


def created_at_epoch(row):
    """Return the stored creation epoch, or None when it is unknown."""
    if "created_at" not in row:
        return None
    return _coerce_epoch(row.get("created_at"))


def unknown_cost_fields(row):
    """Name cost inputs that cannot support a trustworthy calculation."""
    missing = []
    if hourly_rate_usd(row) is None:
        missing.append("dph_total")
    if created_at_epoch(row) is None:
        missing.append("created_at")
    return missing


def is_billable(row):
    """Return whether the registry has confirmed that this row is still billable.

    Unknown, new, and otherwise unexpected statuses are deliberately treated as
    billable. Only an explicit terminal state or destruction timestamp stops the
    current-cost calculation.
    """
    status = str(row.get("status") or "").strip().lower()
    destroyed_at = row.get("destroyed_at")
    if destroyed_at is not None and destroyed_at != "":
        return False
    return status not in TERMINATED_STATES


def accrued_cost_usd(row, now):
    """Dollars billed from creation to now (or destruction), or None when unknown.

    The billing interval ends at min(now, destroyed_at) when destroyed_at is set
    and numeric, so a terminated instance's recomputed cost stops growing once it
    was torn down. Clock skew (a negative interval) still clamps to 0.0.
    """
    rate = hourly_rate_usd(row)
    created_at = created_at_epoch(row)
    if rate is None or created_at is None:
        return None
    end = _coerce_epoch(now)
    if end is None:
        end = int(now)
    destroyed_at = _coerce_epoch(row.get("destroyed_at"))
    if destroyed_at is not None:
        end = min(end, destroyed_at)
    elapsed = max(0, end - created_at)
    # round_nonzero, not round: a cheap instance checked shortly after creation
    # (rate under ~$0.18/hr within ~1s is routine) produces a real, nonzero
    # charge that plain round() would collapse to exactly 0.0 - a stored claim
    # the charge was free. Every downstream consumer (final_or_accrued_cost_usd,
    # total_cost_usd's compute component, destroy.py's frozen final_cost_usd)
    # inherits whatever this returns, so the guard belongs here.
    return money.round_nonzero(rate * elapsed / 3600.0, 4)


def _billed_hours(row, now):
    """Hours from creation to now (or destruction), or None when either is unknown."""
    created_at = created_at_epoch(row)
    if created_at is None:
        return None
    end = _coerce_epoch(now)
    if end is None:
        end = int(now)
    destroyed_at = _coerce_epoch(row.get("destroyed_at"))
    if destroyed_at is not None:
        end = min(end, destroyed_at)
    return max(0, end - created_at) / 3600.0


def estimated_extras_usd(row, now):
    """Non-compute charges for this row: {"transfer": ..., "storage": ...}.

    Both are ESTIMATES and both are None when unknown. Transfer is the one-off inbound
    volume priced at the offer's $/GB rate, computed at deploy time and frozen in the
    row - it does not grow with uptime. Storage is the offer's $/GB/month rate times the
    provisioned disk, pro-rated over the billed interval.

    Egress is absent by design: inference response volume is unknowable at plan time, and
    a fabricated number sitting next to two derived ones would be worse than an omission.
    """
    transfer = _coerce_float(row.get("transfer_usd_once"))

    storage = None
    storage_rate = _coerce_float(row.get("storage_cost"))
    disk_gb = _coerce_float(row.get("disk_gb"))
    hours = _billed_hours(row, now)
    if storage_rate is not None and disk_gb is not None and hours is not None:
        # round_nonzero, not round: a real, tiny pro-rated charge (routine for a
        # short-lived instance) must not be stored as an exact 0.0, which every
        # downstream consumer would then read as a claim the charge was free.
        storage = money.round_nonzero(storage_rate * disk_gb * hours / HOURS_PER_MONTH)

    return {"transfer": transfer, "storage": storage}


def total_cost_usd(row, now):
    """Compute plus estimated extras, with every component named and unknowns marked.

    `total` sums compute and the extras that are KNOWN, so a row missing one rate still
    reports a floor rather than nothing - but `incomplete` is True whenever any component
    is unknown, so no caller can present a partial figure as the whole bill.

    accrued_cost_usd()'s meaning is deliberately left alone here: it means compute, all
    its callers mean compute, and silently widening it to include the extras below would
    have made every existing display ambiguous. (It does guard against the same false-
    zero collapse as the extras, via money.round_nonzero - that is a storage-side fix to
    how the compute figure is rounded, not a change to what it measures.)
    """
    compute = final_or_accrued_cost_usd(row, now)
    extras = estimated_extras_usd(row, now)
    known = [value for value in (compute, extras["transfer"], extras["storage"])
             if value is not None]
    incomplete = (compute is None or extras["transfer"] is None
                  or extras["storage"] is None)
    return {
        "compute": compute,
        "transfer": extras["transfer"],
        "storage": extras["storage"],
        "total": None if compute is None else money.round_nonzero(sum(known)),
        "incomplete": incomplete,
    }


def final_or_accrued_cost_usd(row, now):
    """Prefer the recorded final_cost_usd for a terminated row over recomputation.

    final_cost_usd is NOT an authoritative figure from vast.ai. destroy.py computes it
    locally as accrued_cost_usd(row, now) and freezes it at teardown, so it is this
    tool's own dph_total x uptime arithmetic and it covers compute only - no transfer,
    no storage. See total_cost_usd for the all-in figure.

    It is only trusted when the row is no longer billable (destroyed_at set or a terminal
    status) and the value is a genuine number. Otherwise this falls back to the
    (destroyed_at-clamped) accrued_cost_usd computation.
    """
    final_cost = row.get("final_cost_usd")
    if final_cost is not None and not is_billable(row):
        coerced = _coerce_float(final_cost)
        if coerced is not None:
            return coerced
    return accrued_cost_usd(row, now)


def _instance_id(value):
    """Coerce an API instance id without allowing malformed live data to raise."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _live_identity(live):
    if not isinstance(live, dict):
        return "raw={}".format(live)
    gpu_name = live.get("gpu_name") or live.get("gpu") or "unknown"
    rate = live.get("dph_total") if "dph_total" in live else live.get("dph")
    rate = "unknown" if rate is None else rate
    ip = (live.get("public_ipaddr") or live.get("public_ip") or
          live.get("ip") or "unknown")
    return "gpu_name={}, rate={}/hr, ip={}".format(gpu_name, rate, ip)


def _unidentifiable_live_drift(live):
    return {
        "instance_id": None,
        "kind": "unidentifiable_live",
        "detail": "live instance was returned that could not be matched to a registry "
                   "row ({})".format(_live_identity(live)),
        "live": live,
    }


def _reconcile_unlocked(live_instances, now):
    """Join the registry against live API state, reporting every discrepancy."""
    data = load()
    drift = []
    changed = False
    live_by_id = {}

    for item in live_instances or []:
        if not isinstance(item, dict):
            drift.append(_unidentifiable_live_drift(item))
            continue
        instance_id = _instance_id(item.get("id"))
        if instance_id is None:
            drift.append(_unidentifiable_live_drift(item))
            continue
        live_by_id.setdefault(instance_id, []).append(item)

    for row in data["deployments"]:
        instance_id = int(row["instance_id"])
        candidates = live_by_id.get(instance_id, [])
        live = candidates.pop(0) if candidates else None
        if not candidates:
            live_by_id.pop(instance_id, None)
        if live is None:
            if row.get("status") not in TERMINATED_STATES:
                drift.append({
                    "instance_id": instance_id,
                    "kind": "gone_remotely",
                    "detail": "tracked as {} but vast.ai no longer lists it (destroyed or "
                              "evicted outside this tool)".format(row.get("status")),
                })
                previous_missing = _coerce_epoch(row.get("missing_count"))
                if previous_missing is None or previous_missing < 0:
                    missing_count = 1
                else:
                    missing_count = previous_missing + 1
                row["missing_count"] = missing_count
                if missing_count >= 2:
                    row["status"] = "gone"
                row["last_seen_at"] = int(now)
                changed = True
            continue

        if row.get("missing_count") is not None:
            # A present listing breaks the consecutive-absence streak; retaining the
            # old count would let an unrelated future miss become terminal immediately.
            row["missing_count"] = None
            changed = True

        live_status = live.get("actual_status") or live.get("cur_state") or "unknown"
        if live_status != row.get("status"):
            drift.append({
                "instance_id": instance_id,
                "kind": "status_changed",
                "detail": "{} -> {}".format(row.get("status"), live_status),
            })
            row["status"] = live_status
            changed = True

        try:
            live_port = api.external_port(live, int(row.get("container_port") or 8000))
        except (TypeError, ValueError, OverflowError):
            live_port = None
        if live_port and live_port != row.get("external_port"):
            drift.append({
                "instance_id": instance_id,
                "kind": "port_changed",
                "detail": "{} -> {}".format(row.get("external_port"), live_port),
            })
            row["external_port"] = live_port
            changed = True

        if live.get("public_ipaddr") and live["public_ipaddr"] != row.get("public_ipaddr"):
            row["public_ipaddr"] = live["public_ipaddr"]
            changed = True

    for instance_id, candidates in sorted(live_by_id.items()):
        for live in candidates:
            drift.append({
                "instance_id": instance_id,
                "kind": "missing_locally",
                "detail": "running on vast.ai at ${}/hr but not tracked here; it was "
                          "created outside this tool and is not adopted automatically "
                          "({})".format(live.get("dph_total", "unknown"),
                                           _live_identity(live)),
                "live": live,
            })

    if changed:
        save(data)
    return {"rows": data["deployments"], "drift": drift}


def reconcile(live_instances, now):
    with lock():
        return _reconcile_unlocked(live_instances, now)
