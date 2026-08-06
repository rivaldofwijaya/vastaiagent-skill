"""The deployment registry.

Its entire reason to exist is that a rented instance bills whether or not anyone
remembers it. The row is written before the wait loop begins, so a crash cannot
leave a billing instance untracked; drift against live state is reported on every
reconcile rather than silently overwritten.
"""

import time

from vastlib import api, paths

REQUIRED_FIELDS = ("instance_id", "label", "model", "stack")

REGISTRY_FIELDS = (
    "instance_id", "label", "model", "stack", "gpu_name", "num_gpus", "dph_total",
    "public_ipaddr", "external_port", "container_port", "api_key", "created_at",
    "status", "last_verified_at", "last_seen_at", "destroyed_at", "final_cost_usd",
    "plan_ref",
)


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

    data = load()
    rows = [item for item in data["deployments"] if int(item["instance_id"]) != int(row["instance_id"])]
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


def accrued_cost_usd(row, now):
    """Dollars billed since creation. Clock skew yields 0, never a negative."""
    elapsed = max(0, int(now) - int(row.get("created_at") or now))
    return round(float(row.get("dph_total") or 0.0) * elapsed / 3600.0, 4)


def reconcile(live_instances, now):
    """Join the registry against live API state, reporting every discrepancy."""
    data = load()
    live_by_id = {int(item["id"]): item for item in live_instances if "id" in item}
    drift = []
    changed = False

    for row in data["deployments"]:
        instance_id = int(row["instance_id"])
        live = live_by_id.pop(instance_id, None)
        if live is None:
            if row.get("status") != "gone":
                drift.append({
                    "instance_id": instance_id,
                    "kind": "gone_remotely",
                    "detail": "tracked as {} but vast.ai no longer lists it (destroyed or "
                              "evicted outside this tool)".format(row.get("status")),
                })
                row["status"] = "gone"
                row["last_seen_at"] = int(now)
                changed = True
            continue

        live_status = live.get("actual_status") or live.get("cur_state") or "unknown"
        if live_status != row.get("status"):
            drift.append({
                "instance_id": instance_id,
                "kind": "status_changed",
                "detail": "{} -> {}".format(row.get("status"), live_status),
            })
            row["status"] = live_status
            changed = True

        live_port = api.external_port(live, int(row.get("container_port") or 8000))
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

    for instance_id, live in sorted(live_by_id.items()):
        drift.append({
            "instance_id": instance_id,
            "kind": "missing_locally",
            "detail": "running on vast.ai at ${}/hr but not tracked here; it was created "
                      "outside this tool and is not adopted automatically".format(
                          live.get("dph_total")),
        })

    if changed:
        save(data)
    return {"rows": data["deployments"], "drift": drift}
