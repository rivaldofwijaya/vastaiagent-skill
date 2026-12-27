"""Create a vast.ai instance from a deploy plan, then prove it serves traffic.

Two invariants:
  - No instance is created without explicit approval (--yes, after the cost is shown).
  - A pre-create breadcrumb remains until the registry row is durably written, so a
    timeout, dropped response, or crash cannot silently lose a billing instance.
"""

import argparse
import json
import math
import secrets
import sys
import time
from pathlib import Path

import preflight
import verify_endpoint
from vastlib import api, console, paths, registry, sshkeys, stacks
from vastlib.redaction import redact

DEFAULT_WAIT_S = 1800
DEFAULT_POLL_S = 10
HOURS_PER_DAY = 24
DAYS_PER_MONTH = 30

# How often to print a heartbeat line while polling, when the state detail has not
# changed. Frequent enough that a user watching a long image pull knows the process
# is alive; infrequent enough not to spam the console every poll_s seconds.
WAIT_HEARTBEAT_INTERVAL_S = 60

# How often wait_for_server may pull the container log tail. instance_logs is a PUT
# to request_logs plus a retried GET against the returned URL, so calling it every
# poll_s would hammer the API and could block the loop for minutes inside its own
# backoff. Once a minute is enough to catch a boot failure within a minute of it
# happening, which is the whole point.
LOG_PROBE_INTERVAL_S = 60

# Substrings that mean the server is not coming up, no matter how long it is given.
# Matched case-insensitively against each log line; the matched line is reported
# verbatim so the operator sees the server's own words, not our paraphrase.
FATAL_LOG_MARKERS = (
    "exiting due to model loading error",
    "error loading model",
    "failed to load model",
    "cuda out of memory",
    "torch.outofmemoryerror",
    "unrecognized argument",
    "rope_scaling` must be a dictionary",
)


def fatal_log_line(logs):
    """Return (line, marker) for the first fatal line in `logs`, else (None, None)."""
    for line in str(logs or "").splitlines():
        lowered = line.lower()
        for marker in FATAL_LOG_MARKERS:
            if marker in lowered:
                return line.strip(), marker
    return None, None


# Substrings vast.ai's status text uses while a container image is still being
# pulled/unpacked (Docker's own progress vocabulary, echoed back verbatim by the
# API). Used only to make a timeout message more actionable, never to suppress it.
IMAGE_PULL_PROGRESS_MARKERS = (
    "Downloading", "Extracting", "Verifying Checksum", "Pulling fs layer",
    "Pull complete",
)


def _looks_like_image_pull_in_progress(detail):
    text = str(detail or "")
    return any(marker in text for marker in IMAGE_PULL_PROGRESS_MARKERS)


def generate_api_key():
    return "sk-vast-" + secrets.token_urlsafe(32)


def plan_projection(plan, offer):
    """hourly/daily/monthly are compute-only rates, unchanged by the keys below.

    transfer_usd_once and first_day_usd are read straight off the offer - find_offers.rank
    already computed them onto the offers cache that _lookup_offer reads from - never
    recomputed here. Each is None, not 0.0, when the offer carries no rate for it.
    """
    hourly = registry._coerce_nonnegative_float(offer.get("dph_total"))
    return {
        "hourly": None if hourly is None else round(hourly, 4),
        "daily": None if hourly is None else round(hourly * HOURS_PER_DAY, 2),
        "monthly": None if hourly is None else round(
            hourly * HOURS_PER_DAY * DAYS_PER_MONTH, 2),
        "transfer_usd_once": offer.get("transfer_usd_once"),
        "first_day_usd": offer.get("first_day_usd"),
    }


def _redact(text, *secrets_to_hide):
    return redact(text, *secrets_to_hide)


def _safe_filename_label(label):
    """Keep a user label in the state directory without allowing path separators."""
    return "".join(character if character.isalnum() or character in "._-" else "_"
                   for character in str(label)) or "deployment"


def deploy_attempt_path(label, started_at=None):
    """Return a unique breadcrumb path for one deployment attempt."""
    started_at = int(time.time()) if started_at is None else int(started_at)
    nonce = secrets.token_hex(4)
    filename = "deploy-attempt-{}-{}-{}.json".format(
        _safe_filename_label(label), started_at, nonce)
    return paths.state_dir() / filename


def _warn_leftover_attempts():
    for breadcrumb in sorted(paths.state_dir().glob("deploy-attempt-*.json")):
        if not breadcrumb.is_file():
            continue
        console.warn(
            "leftover deployment breadcrumb {} means an instance may exist and still be "
            "billing. Check it with status.py or in the vast.ai console before retrying."
            .format(breadcrumb.name)
        )


def _active_row_for_label(label):
    for row in registry.load().get("deployments", []):
        if row.get("label") != label:
            continue
        if row.get("destroyed_at") is not None:
            continue
        if str(row.get("status") or "").lower() == "destroyed":
            continue
        return row
    return None


def _format_rate(dph, secrets_to_hide=()):
    try:
        return "${:.3f}/hr".format(float(dph))
    except (TypeError, ValueError):
        return _redact("{}/hr".format(dph), *secrets_to_hide)


def _emit_duplicate_label_refusal(row, label, secrets_to_hide):
    instance_id = _redact(row.get("instance_id"), *secrets_to_hide)
    status = _redact(row.get("status") or "unknown", *secrets_to_hide)
    rate = _format_rate(row.get("dph_total"), secrets_to_hide)
    console.error(_redact(
        "label {!r} already has a non-destroyed instance: id {}, status {}, rate {}. "
        "Destroy it first with destroy.py --instance {} --yes, or choose a different --label. "
        "Use --force only when you intentionally want a second billing instance."
        .format(label, instance_id, status, rate, instance_id),
        *secrets_to_hide))


def _warn_uncertain_creation(breadcrumb):
    console.warn(
        "the create request may have been accepted even though its response failed; an "
        "instance may be running and billing. Check status.py or the vast.ai console. "
        "Retained breadcrumb: {}".format(breadcrumb.name)
    )


def dry_run_payload(plan, offer_id, api_key, hf_token, bid_price=None):
    body = stacks.create_body(plan, api_key, hf_token, plan.get("disk_gb", 40),
                              bid_price=bid_price)
    redacted = dict(body)
    redacted["env"] = body["env"].replace(api_key, "REDACTED")
    if hf_token:
        redacted["env"] = redacted["env"].replace(hf_token, "REDACTED")
    redacted["onstart"] = body["onstart"].replace(api_key, "REDACTED")
    return {"method": "PUT", "path": "/api/v0/asks/{}/".format(offer_id), "body": redacted}


_MISSING_ANSWER = object()


def create(client, plan, offer, api_key, hf_token, label, probe=None):
    """Create and register an instance, retaining a breadcrumb until registration commits.

    `probe` is an optional _CreationProbe. A retained breadcrumb means "a create request
    was sent and its outcome is unknown"; when the probe can prove the account gained no
    instance, that uncertainty is gone and the breadcrumb is removed instead of left to
    train the operator into ignoring breadcrumbs.
    """
    body = stacks.create_body(plan, api_key, hf_token, plan.get("disk_gb", 40),
                              bid_price=offer.get("bid_usd_hr"))
    creation_secrets = (getattr(client, "api_key", None), api_key, hf_token)
    started_at = int(time.time())
    breadcrumb = deploy_attempt_path(label, started_at=started_at)
    breadcrumb_payload = {
        "label": label,
        "offer_id": int(offer["id"]),
        "model": plan["model"],
        "started_at": started_at,
        "dph": offer.get("dph_total"),
        "dph_total": offer.get("dph_total"),
    }
    paths.write_json_atomic(breadcrumb, breadcrumb_payload)
    try:
        instance_id = client.create_instance(int(offer["id"]), body)
    except Exception:
        if probe is not None and probe.nothing_created() is True:
            try:
                breadcrumb.unlink()
            except OSError:
                _warn_uncertain_creation(breadcrumb)
        else:
            _warn_uncertain_creation(breadcrumb)
        raise
    try:
        identified_breadcrumb = dict(breadcrumb_payload)
        identified_breadcrumb["instance_id"] = instance_id
        paths.write_json_atomic(breadcrumb, identified_breadcrumb)
    except Exception as exc:
        detail = _redact(str(exc), *creation_secrets)
        console.error(_redact(
            "INSTANCE {} CREATED BUT ITS ID COULD NOT BE WRITTEN TO THE DEPLOYMENT "
            "BREADCRUMB: {}".format(instance_id, detail), *creation_secrets))
        console.warn(
            "Retained deployment breadcrumb {}. The instance may be running and billing; "
            "check status.py or the vast.ai console.".format(breadcrumb.name)
        )
        console.emit(_redact(
            "Destroy this billing instance by hand: destroy.py --instance {} --yes".format(
                instance_id), *creation_secrets))
        raise RuntimeError(
            "instance {} was created but its breadcrumb could not record the instance id: "
            "{}".format(instance_id, detail)
        ) from exc
    try:
        registry.add({
            "instance_id": instance_id,
            "label": label,
            "model": plan["model"],
            "stack": plan.get("stack", "vllm"),
            "gpu_name": offer.get("gpu_name"),
            "num_gpus": offer.get("num_gpus"),
            "dph_total": offer.get("dph_total"),
            "public_ipaddr": offer.get("public_ipaddr"),
            "external_port": None,
            "container_port": stacks.CONTAINER_PORT,
            "api_key": api_key,
            "created_at": int(time.time()),
            "status": "creating",
            "last_verified_at": None,
            # The plan's own label: --label may name this deployment something else.
            "plan_ref": paths.plan_path(plan.get("label") or label).name,
            "bid_usd_hr": offer.get("bid_usd_hr"),
            # From the offer the operator was shown, so what gets billed and what was
            # quoted are the same numbers. Absent fields stay None: a $0.00 transfer
            # line would be a claim, and an untrue one.
            "inet_down_cost": offer.get("inet_down_cost"),
            "inet_up_cost": offer.get("inet_up_cost"),
            "storage_cost": offer.get("storage_cost"),
            "transfer_usd_once": offer.get("transfer_usd_once"),
            "disk_gb": plan.get("disk_gb"),
        })
    except Exception as exc:
        detail = _redact(str(exc), *creation_secrets)
        console.error(_redact(
            "INSTANCE {} CREATED BUT REGISTRATION FAILED: {}".format(instance_id, detail),
            *creation_secrets))
        console.warn(
            "Retained deployment breadcrumb {}. The instance may be running and billing; "
            "check status.py or the vast.ai console.".format(breadcrumb.name)
        )
        console.emit(_redact(
            "Destroy this billing instance by hand: destroy.py --instance {} --yes".format(
                instance_id), *creation_secrets))
        raise RuntimeError(
            "instance {} was created but registry registration failed: {}".format(
                instance_id, detail)
        ) from exc
    try:
        breadcrumb.unlink()
    except OSError as exc:
        console.warn(
            "registry row for instance {} is committed, but could not remove deployment "
            "breadcrumb {}: {}".format(
                _redact(instance_id, *creation_secrets), breadcrumb.name,
                _redact(str(exc), *creation_secrets))
        )
    return instance_id


class _CreationProbe:
    """Answers, once, whether a failed create request left a billing instance behind.

    vast.ai can reject a create request for an offer that has just been rented by someone
    else, and it can also accept one and then fail to answer. The two are indistinguishable
    from the exception alone, which is why the bundle has always retained a breadcrumb and
    told the operator to go and look. Trying the next candidate offer automatically is only
    safe once that ambiguity is resolved, so this compares the account's instance ids
    across the attempt.

    True  - the account gained no instance; the request provably did nothing.
    False - an instance appeared; it is billing and nothing further may be attempted.
    None  - could not be told (the listing failed, or was never taken).
    """

    def __init__(self, client, before=None):
        self._client = client
        self._before = before
        self._answer = _MISSING_ANSWER

    @staticmethod
    def snapshot(client):
        """Instance ids on the account now, or None when the listing cannot be read."""
        try:
            instances = client.list_instances()
        except (api.ApiError, ValueError):
            return None
        ids = set()
        for instance in instances or []:
            identifier = instance.get("id")
            if identifier is not None:
                ids.add(int(identifier))
        return ids

    def nothing_created(self):
        if self._answer is not _MISSING_ANSWER:
            return self._answer
        if self._before is None:
            self._answer = None
            return None
        after = self.snapshot(self._client)
        self._answer = None if after is None else (after <= self._before)
        return self._answer


def _instance_detail(instance, secrets_to_hide=()):
    if not instance:
        return "no instance state returned"
    state = instance.get("actual_status") or instance.get("cur_state") or "unknown"
    reason = (instance.get("status_msg") or instance.get("error") or
              instance.get("error_msg"))
    safe_state = _redact(state, *secrets_to_hide)
    safe_reason = _redact(reason, *secrets_to_hide) if reason else reason
    if reason and str(reason) != str(state):
        return "{} ({})".format(safe_state, safe_reason)
    return safe_state


def wait_for_running(client, instance_id, timeout_s=DEFAULT_WAIT_S, poll_s=DEFAULT_POLL_S,
                     sleeper=None, clock=None, secrets_to_hide=()):
    sleeper = sleeper or time.sleep
    clock = clock or time.monotonic
    started = clock()
    last = None
    last_detail = "no instance state returned"
    last_error = None
    last_printed_detail = None
    last_heartbeat_elapsed = 0.0
    instance = None
    while True:
        try:
            instance = client.get_instance(instance_id)
        except api.ApiError as exc:
            last_error = _redact(str(exc), *secrets_to_hide)
            instance = None
            last_detail = "API error: {}".format(last_error)
        else:
            if instance:
                last_error = None
                last = instance.get("actual_status") or instance.get("cur_state")
                last_detail = _instance_detail(instance, secrets_to_hide)
                if last == "running":
                    return {"ok": True, "instance": instance, "detail": "running"}
                if last in ("exited", "error"):
                    return {"ok": False, "instance": instance,
                            "detail": "instance entered state {!r}: {}".format(
                                _redact(last, *secrets_to_hide), last_detail)}
        elapsed = clock() - started
        if elapsed >= timeout_s:
            if last_error is not None and last is None:
                detail = "timed out after {}s; last API error: {}".format(
                    timeout_s, last_error)
            else:
                detail = "timed out after {}s; last state was {!r}: {}".format(
                    timeout_s, _redact(last, *secrets_to_hide), last_detail)
                if _looks_like_image_pull_in_progress(last_detail):
                    detail += (
                        " The Docker image appears to have still been downloading when "
                        "the deadline passed; consider retrying with a larger --timeout.")
            return {"ok": False, "instance": instance,
                    "detail": detail}
        if last_detail != last_printed_detail:
            console.emit(_redact(
                "  waiting for instance {}: {}".format(instance_id, last_detail),
                *secrets_to_hide))
            last_printed_detail = last_detail
            last_heartbeat_elapsed = elapsed
        elif elapsed - last_heartbeat_elapsed >= WAIT_HEARTBEAT_INTERVAL_S:
            console.emit(_redact(
                "  still waiting for instance {} ({:.0f}s elapsed): {}".format(
                    instance_id, elapsed, last_detail),
                *secrets_to_hide))
            last_heartbeat_elapsed = elapsed
        sleeper(poll_s)


def wait_for_port_mapping(client, instance_id, container_port, timeout_s=DEFAULT_WAIT_S,
                          poll_s=DEFAULT_POLL_S, sleeper=None, clock=None,
                          secrets_to_hide=()):
    """Poll until the instance's public port mapping appears.

    An instance reaching `running` does not mean Docker has started the container
    yet; the published port mapping lags behind. Poll for it the same way
    wait_for_running polls for state, tolerating transient API errors.
    """
    sleeper = sleeper or time.sleep
    clock = clock or time.monotonic
    started = clock()
    instance = None
    last_error = None
    last_detail = "no instance state returned"
    last_printed_detail = None
    last_heartbeat_elapsed = 0.0
    while True:
        try:
            instance = client.get_instance(instance_id)
        except api.ApiError as exc:
            last_error = _redact(str(exc), *secrets_to_hide)
            instance = None
            last_detail = "API error: {}".format(last_error)
        else:
            if instance:
                last_error = None
                last_detail = _instance_detail(instance, secrets_to_hide)
                port = api.external_port(instance, container_port)
                public_ipaddr = instance.get("public_ipaddr")
                if port and public_ipaddr:
                    return {"ok": True, "instance": instance, "port": port,
                            "public_ipaddr": public_ipaddr}
        elapsed = clock() - started
        if elapsed >= timeout_s:
            public_ipaddr = instance.get("public_ipaddr") if instance else None
            raw_ports = instance.get("ports") if instance else None
            detail = (
                "instance is running but no public endpoint mapping appeared within "
                "{:.0f}s (address={!r}, ports={!r}). Last API error: {}. Either the "
                "container had not published the port yet, or the instance was created "
                "without a usable direct-port mapping.".format(
                    elapsed, public_ipaddr, raw_ports, last_error)
            )
            if _looks_like_image_pull_in_progress(last_detail):
                detail += (
                    " The Docker image appears to have still been downloading when the "
                    "deadline passed; consider retrying with a larger --timeout.")
            return {"ok": False, "instance": instance, "detail": detail}
        if last_detail != last_printed_detail:
            console.emit(_redact(
                "  waiting for instance {} to publish its port mapping: {}".format(
                    instance_id, last_detail),
                *secrets_to_hide))
            last_printed_detail = last_detail
            last_heartbeat_elapsed = elapsed
        elif elapsed - last_heartbeat_elapsed >= WAIT_HEARTBEAT_INTERVAL_S:
            console.emit(_redact(
                "  still waiting for instance {} to publish its port mapping "
                "({:.0f}s elapsed): {}".format(instance_id, elapsed, last_detail),
                *secrets_to_hide))
            last_heartbeat_elapsed = elapsed
        sleeper(poll_s)


def _peek_logs(client, instance_id):
    """One-shot log tail, or None. A log that has not been published yet is the
    normal case early in a deployment, not an error worth printing."""
    try:
        return client.instance_logs(instance_id, max_attempts=1)
    except Exception:
        return None


def _report_log_tail(client, instance_id, secrets_to_hide, logs=None):
    """Print the container log tail WHILE the container still exists."""
    if logs is None:
        try:
            logs = client.instance_logs(instance_id)
        except Exception as exc:
            console.warn(
                "could not fetch logs: {}; container logs are often unavailable for a "
                "few moments after creation, retry with: status.py logs {}".format(
                    _redact(str(exc), *secrets_to_hide), instance_id))
            return
    console.emit(console.heading("Container logs"))
    console.emit(_redact(logs, *secrets_to_hide))


def wait_for_server(base_url, api_key, timeout_s=DEFAULT_WAIT_S, poll_s=DEFAULT_POLL_S,
                    sleeper=None, clock=None, opener=None, secrets_to_hide=None,
                    client=None, instance_id=None,
                    log_probe_interval_s=LOG_PROBE_INTERVAL_S):
    """Wait for /v1/models, watching the container while it waits.

    Weight download routinely exceeds ten minutes, so a long wait is not evidence
    of failure. But a wait that will never end is, and the only things that can
    tell them apart are the container's state and its log. With `client` and
    `instance_id` the loop checks both and aborts the moment one of them says the
    server is dead. Without them it behaves exactly as it did before, so existing
    callers keep working.
    """
    sleeper = sleeper or time.sleep
    clock = clock or time.monotonic
    started = clock()
    secrets_to_hide = tuple(secrets_to_hide or (api_key,))
    watching = client is not None and instance_id is not None
    last_probe_at = started
    state_text = None
    while True:
        result = verify_endpoint.check_models(base_url, api_key, opener=opener)
        if result["ok"]:
            return {"ok": True, "detail": _redact(result["detail"], *secrets_to_hide),
                    "logs_reported": False}
        last_detail = _redact(result["detail"], *secrets_to_hide)

        if watching:
            try:
                instance = client.get_instance(instance_id)
            except api.ApiError as exc:
                # A transient API failure is not evidence about the container.
                state_text = "API error: {}".format(_redact(str(exc), *secrets_to_hide))
            else:
                if instance is None:
                    return _abort_wait(
                        client, instance_id,
                        "instance {} is no longer listed by vast.ai while waiting for "
                        "the model server".format(instance_id), secrets_to_hide)
                state_text = _redact(
                    instance.get("actual_status") or instance.get("cur_state")
                    or "unknown", *secrets_to_hide)
                if state_text in ("exited", "error"):
                    return _abort_wait(
                        client, instance_id,
                        "the container entered state {!r} while waiting for the model "
                        "server: {}".format(
                            state_text, _instance_detail(instance, secrets_to_hide)),
                        secrets_to_hide)

            now = clock()
            if now - last_probe_at >= log_probe_interval_s:
                last_probe_at = now
                logs = _peek_logs(client, instance_id)
                line, _marker = fatal_log_line(logs)
                if line:
                    return _abort_wait(
                        client, instance_id,
                        "the container log reports a fatal startup error: {}".format(
                            _redact(line, *secrets_to_hide)),
                        secrets_to_hide, logs=logs)

        elapsed = clock() - started
        if elapsed >= timeout_s:
            return {"ok": False, "logs_reported": False,
                    "detail": "server never answered /v1/models within {}s: {}".format(
                        timeout_s, last_detail)}
        if state_text is None:
            progress = "{:.0f}s of {}s".format(elapsed, timeout_s)
        else:
            progress = "{:.0f}s of {}s, container state: {}".format(
                elapsed, timeout_s, state_text)
        console.emit(_redact(
            "  waiting for the model server ({}): {}".format(progress, last_detail),
            *secrets_to_hide))
        sleeper(poll_s)


def _abort_wait(client, instance_id, reason, secrets_to_hide, logs=None):
    """Report the diagnosis while the container still exists, then hand back.

    The caller prints the reason and the destroy recipe. Nothing here destroys
    anything: an abort makes the billing decision informed, it does not make it.
    """
    _report_log_tail(client, instance_id, secrets_to_hide, logs=logs)
    return {"ok": False, "detail": reason, "logs_reported": True}


def render_report(row, verification, plan, secrets_to_hide=(), instance=None):
    base_url = "http://{}:{}/v1".format(row["public_ipaddr"], row["external_port"])
    measured = (verification or {}).get("measured") or {}
    projection = plan_projection(plan, row)
    lines = [console.heading("Deployment ready: {}".format(row["label"]))]
    # Verification remains successful when an endpoint works but does not advertise
    # its context window. Keep that caveat beside "ready" so success cannot hide it.
    for check in (verification or {}).get("checks") or []:
        if check.get("status") == "could-not-verify":
            lines.append(console.warning(
                "{}: {}".format(check["name"], check.get("detail", ""))))
    lines.append("  base URL   : {}".format(base_url))
    lines.append("  API key    : stored in the protected deployment registry")
    lines.append("  model id   : {}".format(row["model"]))
    lines.append("  instance   : {} ({} x{}, {})".format(
        row["instance_id"], row["gpu_name"], row["num_gpus"], row["stack"]))
    lines.append("  cost       : {}/hr  =  {}/day  =  {}/month".format(
        console.money_measured(projection["hourly"], 3),
        console.money_measured(projection["daily"]),
        console.money_measured(projection["monthly"])))
    if measured:
        rate = measured.get("tokens_per_second")
        rate_text = "{} tok/s".format(rate) if rate is not None else \
            "unmeasurable (sample too short)"
        lines.append("\nMeasured just now against this endpoint:")
        lines.append("  time to first token : {} ms".format(measured.get("ttft_ms")))
        lines.append("  decode rate         : {}".format(rate_text))
    delta = (verification or {}).get("estimate_delta")
    if delta:
        if delta.get("skipped"):
            lines.append("  vs sizing model     : skipped — {}".format(
                delta.get("reason", "measurement unavailable")))
        else:
            lines.append("  vs sizing model     : {}".format(delta["summary"]))

    lines.append(
        "\nSECURITY: this endpoint is exposed over vast.ai's mapped public port, which is "
        "plain HTTP. The API key protects access but the traffic itself is unencrypted and "
        "the port is reachable from the internet. For confidentiality, tunnel instead:")
    # vast.ai reaches instances through a proxy host, not the instance's public IP, and
    # on a per-instance SSH port that is unrelated to the mapped API port. Printing
    # root@<public_ipaddr> with a <ssh-port> placeholder gave a command that could not
    # work and left the operator to resolve the host and port by hand.
    ssh_host = (instance or {}).get("ssh_host")
    ssh_port = (instance or {}).get("ssh_port")
    if ssh_host and ssh_port:
        lines.append("  ssh -N -L 8000:localhost:8000 -p {} root@{}".format(
            ssh_port, ssh_host))
        lines.append("  then use http://localhost:8000/v1 as the base URL.")
    else:
        lines.append(
            "  no tunnel command: vast.ai did not report ssh_host and ssh_port for this "
            "instance. Read them from the instance's page in the vast.ai console before "
            "tunnelling; the mapped API port above is not the SSH port.")
    lines.append(
        "\nThis instance bills at {}/hr until you destroy it:".format(
            console.money_measured(projection["hourly"], 3)))
    lines.append("  destroy.py --instance {} --yes".format(row["instance_id"]))
    return _redact("\n".join(lines), *secrets_to_hide)


def _load_plan(reference):
    candidate = Path(reference)
    if candidate.is_file():
        return paths.read_json(candidate)
    by_label = paths.plan_path(reference)
    if by_label.is_file():
        return paths.read_json(by_label)
    return None


OFFER_STALE_THRESHOLD_S = 30 * 60


def _cached_plan_mismatch(data, plan):
    """Return a refusal for a known relaxed cache that does not match `plan`.

    A cache from before relaxation metadata existed has no `used_relaxation` key and is
    intentionally left alone: its pricing basis is unknown, not silently treated as zero
    or as a newly relaxed plan. New relaxed caches carry the effective plan, which is the
    only safe basis for deciding whether the launch command describes the priced rental.
    """
    if "used_relaxation" not in data or data["used_relaxation"] is None:
        return None

    relaxation = data["used_relaxation"]
    effective = relaxation.get("plan") if isinstance(relaxation, dict) else None
    if not isinstance(effective, dict):
        name = relaxation.get("name", "unknown") if isinstance(relaxation, dict) else "unknown"
        return (
            "the offers cache records relaxation {!r} but does not contain a complete "
            "effective plan. Re-run size_model.py with the relaxed parameters to create "
            "a plan that matches, then find_offers.py against it."
        ).format(name)

    effective_requirements = effective.get("requirements")
    effective_gpu = effective.get("gpu")
    if (not isinstance(effective_requirements, dict)
            or "max_context" not in effective_requirements
            or not isinstance(effective_gpu, dict)
            or "min_vram_gb" not in effective_gpu
            or "quantization" not in effective):
        name = relaxation.get("name", "unknown") if isinstance(relaxation, dict) else "unknown"
        return (
            "the offers cache records relaxation {!r} without the quantization, "
            "max_context, and VRAM values needed to verify it. Re-run size_model.py with "
            "the relaxed parameters to create a plan that matches, then find_offers.py "
            "against it."
        ).format(name)

    requested_requirements = plan.get("requirements") or {}
    requested_gpu = plan.get("gpu") or {}
    effective_values = (
        effective_requirements.get("max_context"),
        effective.get("quantization"),
        effective_gpu.get("min_vram_gb"),
        bool(effective_requirements.get("interruptible", False)),
    )
    requested_values = (
        requested_requirements.get("max_context", 8192),
        plan.get("quantization", "bf16"),
        requested_gpu.get("min_vram_gb"),
        bool(requested_requirements.get("interruptible", False)),
    )
    if effective_values == requested_values:
        return None

    return (
        "these offers were priced for max_context {} / {} / interruptible {} (minimum "
        "VRAM {} GiB); the plan asks for {} / {} / interruptible {} (minimum VRAM {} "
        "GiB). Re-run size_model.py with the relaxed parameters to create a plan that "
        "matches, then find_offers.py against it."
    ).format(
        effective_values[0], effective_values[1], effective_values[3], effective_values[2],
        requested_values[0], requested_values[1], requested_values[3], requested_values[2],
    )


def _load_cached_offer(label, offer_id, plan):
    """Resolve `--offer` against the offers file find_offers.py wrote for this label.

    vast.ai's search endpoint returns a rotating sample, not a stable ranked list: an
    id obtained from find_offers.py seconds ago can already be absent from a fresh
    search. Re-searching to validate the id therefore produces constant false
    negatives. Instead we trust the record the user was shown, and let
    create_instance be the sole authority on whether the offer is still rentable.
    """
    offers_file = paths.offers_path(label)
    if not offers_file.is_file():
        return {
            "ok": False,
            "error": (
                "no cached offers found for label {!r}. Run find_offers.py --plan {} "
                "first, then deploy with an offer id from its output."
            ).format(label, label),
        }
    try:
        data = paths.read_json(offers_file) or {}
    except (OSError, ValueError) as exc:
        return {
            "ok": False,
            "error": (
                "the offers cache for label {!r} ({}) could not be read: {}. Re-run "
                "find_offers.py --plan {} to regenerate it."
            ).format(label, offers_file, exc, label),
        }
    offer = None
    for candidate in data.get("offers", []):
        try:
            if int(candidate.get("id")) == int(offer_id):
                offer = candidate
                break
        except (TypeError, ValueError):
            continue
    if offer is None:
        return {
            "ok": False,
            "error": (
                "offer {} is not among the offers found for label {!r} in {}. Re-run "
                "find_offers.py --plan {} to refresh the available offers."
            ).format(offer_id, label, offers_file, label),
        }

    # A cache record without a usable compute rate cannot support an approval quote;
    # rejecting it here keeps the missing value out of plan_projection and the gate.
    if registry._coerce_nonnegative_float(offer.get("dph_total")) is None:
        return {
            "ok": False,
            "error": (
                "offer {} in the cache for label {!r} has no usable compute rate: "
                "dph_total is missing or invalid. Re-run find_offers.py --plan {} "
                "to regenerate it."
            ).format(offer_id, label, label),
        }

    mismatch = _cached_plan_mismatch(data, plan)
    if mismatch is not None:
        return {"ok": False, "error": mismatch}

    fetched_at = data.get("fetched_at")
    age_s = None
    stale_message = None
    if isinstance(fetched_at, (int, float)):
        age_s = max(0, int(time.time()) - int(fetched_at))
        if age_s > OFFER_STALE_THRESHOLD_S:
            stale_message = (
                "the cached price for offer {} (label {!r}) is {} minutes old; prices "
                "may have moved since. Re-run find_offers.py --plan {} for a fresh "
                "quote if you want certainty."
            ).format(offer_id, label, age_s // 60, label)

    return {
        "ok": True,
        "offer": offer,
        "fetched_at": fetched_at,
        "age_s": age_s,
        "stale_message": stale_message,
    }


def _priced_for_rental_type(plan, lookup, bid_price):
    """Settle the bid for an interruptible plan, or refuse. Returns a lookup.

    A create request with no `price` is an on-demand rental whichever search found the
    offer, so a plan and an offer that disagree about the rental type must not go through:
    the user would approve one rate and be billed another.
    """
    if not lookup["ok"]:
        return lookup
    offer = lookup["offer"]
    interruptible = bool((plan.get("requirements") or {}).get("interruptible"))
    minimum = registry._coerce_nonnegative_float(offer.get("bid_usd_hr"))
    if not interruptible:
        if bid_price is not None:
            return {"ok": False, "error": "--bid-price applies only to a plan sized with "
                                          "--interruptible; this one is on-demand."}
        if minimum is not None:
            return {"ok": False, "error": (
                "offer {} was priced as an interruptible bid but the plan is on-demand. "
                "Re-run find_offers.py for this plan.").format(offer.get("id"))}
        return lookup
    if not minimum:
        return {"ok": False, "error": (
            "the plan is interruptible but offer {} carries no bid price, so it would be "
            "rented on demand. Re-run find_offers.py for this plan.").format(
                offer.get("id"))}
    if bid_price is None:
        return lookup
    if not math.isfinite(bid_price) or bid_price < minimum:
        return {"ok": False, "error": (
            "--bid-price {} is below offer {}'s minimum bid of ${:.4f}/hr, so it would "
            "not start.").format(bid_price, offer.get("id"), minimum)}
    offer = dict(offer, dph_total=bid_price, bid_usd_hr=bid_price)
    if offer.get("first_day_usd") is not None:
        offer["first_day_usd"] = round(
            offer["first_day_usd"] + (bid_price - minimum) * HOURS_PER_DAY, 2)
    return dict(lookup, offer=offer)


def _format_fetched_at(fetched_at, age_s):
    if not isinstance(fetched_at, (int, float)):
        return "unknown time"
    when = time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime(fetched_at))
    if age_s is None:
        return when
    minutes = max(0, age_s) // 60
    return "{} ({} minutes ago)".format(when, minutes)


def _public_row(row):
    safe = dict(row)
    if "api_key" in safe:
        safe["api_key"] = "REDACTED"
    return safe


def _emit_instance_failure(client, instance_id, detail, secrets_to_hide,
                           still_running=False, logs_already_reported=False):
    safe_detail = _redact(detail, *secrets_to_hide)
    console.error(safe_detail)
    if not logs_already_reported:
        _report_log_tail(client, instance_id, secrets_to_hide)
    if still_running:
        console.emit("DEPLOYMENT VERIFICATION FAILED: the instance is still running and still "
                     "billing. Destroy it with:")
    else:
        console.emit("The instance is registered and still billing. Destroy it with:")
    console.emit(_redact("  destroy.py --instance {} --yes".format(instance_id),
                         *secrets_to_hide))


def _post_creation(client, instance_id, plan, timeout_s, json_output, generated_key,
                   secrets_to_hide):
    """Run every operation after creation behind a billing-safe exception backstop."""
    try:
        console.ok(_redact("instance {} created and registered".format(instance_id),
                           *secrets_to_hide))

        try:
            running = wait_for_running(
                client, instance_id, timeout_s=timeout_s,
                secrets_to_hide=secrets_to_hide)
        except Exception as exc:
            _emit_instance_failure(
                client, instance_id, "waiting for the instance failed: {}".format(exc),
                secrets_to_hide, still_running=True)
            return 1
        if not running["ok"]:
            _emit_instance_failure(
                client, instance_id, running["detail"], secrets_to_hide)
            return 1

        instance = running["instance"]
        port = api.external_port(instance, stacks.CONTAINER_PORT)
        public_ipaddr = instance.get("public_ipaddr")
        if not port or not public_ipaddr:
            try:
                mapped = wait_for_port_mapping(
                    client, instance_id, stacks.CONTAINER_PORT, timeout_s=timeout_s,
                    secrets_to_hide=secrets_to_hide)
            except Exception as exc:
                _emit_instance_failure(
                    client, instance_id,
                    "waiting for the port mapping failed: {}".format(exc),
                    secrets_to_hide, still_running=True)
                return 1
            if not mapped["ok"]:
                _emit_instance_failure(
                    client, instance_id, mapped["detail"], secrets_to_hide,
                    still_running=True)
                return 1
            instance = mapped["instance"]
            port = mapped["port"]
            public_ipaddr = mapped["public_ipaddr"]
        try:
            updated = registry.update(instance_id, status="running", external_port=port,
                                      public_ipaddr=public_ipaddr)
        except Exception as exc:
            _emit_instance_failure(
                client, instance_id,
                "instance is running but registry update failed: {}".format(exc),
                secrets_to_hide, still_running=True)
            return 1
        if updated is None:
            _emit_instance_failure(
                client, instance_id,
                "instance is running but its registry row disappeared before endpoint setup",
                secrets_to_hide, still_running=True)
            return 1
        row = registry.get(instance_id)
        base_url = "http://{}:{}".format(row["public_ipaddr"], port)

        try:
            served = wait_for_server(
                base_url, generated_key, timeout_s=timeout_s,
                secrets_to_hide=secrets_to_hide,
                client=client, instance_id=instance_id)
        except Exception as exc:
            _emit_instance_failure(
                client, instance_id, "waiting for the model server failed: {}".format(exc),
                secrets_to_hide, still_running=True)
            return 1
        if not served["ok"]:
            _emit_instance_failure(
                client, instance_id, served["detail"], secrets_to_hide,
                still_running=True,
                logs_already_reported=served.get("logs_reported", False))
            return 1

        try:
            verification = verify_endpoint.verify(
                base_url, generated_key, plan["model"], expected=plan.get("estimates"),
                requested_context=plan["requirements"]["max_context"])
        except Exception as exc:
            _emit_instance_failure(
                client, instance_id, "endpoint verification could not complete: {}".format(exc),
                secrets_to_hide, still_running=True)
            return 1
        try:
            registry.update(instance_id, last_verified_at=int(time.time()))
        except Exception as exc:
            _emit_instance_failure(
                client, instance_id, "verification completed but registry update failed: {}".
                format(exc), secrets_to_hide, still_running=True)
            return 1
        row = registry.get(instance_id)

        if not verification["ok"]:
            console.error("DEPLOYMENT VERIFICATION FAILED")
            console.emit(_redact(verify_endpoint.render(verification), *secrets_to_hide))
            console.emit("The instance is still running and still billing. Destroy it with:")
            console.emit(_redact("  destroy.py --instance {} --yes".format(instance_id),
                                 *secrets_to_hide))
            if json_output:
                payload = {"row": _public_row(row), "verification": verification}
                console.emit(_redact(json.dumps(payload, indent=2, ensure_ascii=False),
                                     *secrets_to_hide))
            return 1

        if json_output:
            payload = {"row": _public_row(row), "verification": verification}
            console.emit(_redact(json.dumps(payload, indent=2, ensure_ascii=False),
                                 *secrets_to_hide))
        else:
            console.emit(render_report(row, verification, plan, secrets_to_hide,
                                       instance=instance))
        return 0
    except Exception as exc:
        _emit_instance_failure(
            client, instance_id,
            "unexpected failure after instance creation: {}".format(exc),
            secrets_to_hide, still_running=True)
        return 1


def ensure_ssh_key_registered(client, secrets_to_hide=()):
    """Refuse to create an instance that would have no diagnostic way into it.

    preflight.py runs the same check, but it is a separate documented step that
    deploy.py never invokes; a skipped Step 1 would otherwise still produce a
    billing instance with no way in. Both paths call sshkeys.ensure_registered, so
    they cannot drift.
    """
    keys = sshkeys.local_public_keys()
    if not keys:
        console.error("no SSH public key found in ~/.ssh, so this instance would have no "
                      "way in if the model server fails to start")
        console.emit(sshkeys.KEYGEN_REMEDIATION, stream=sys.stderr)
        return False
    chosen = keys[0]
    try:
        outcome = sshkeys.ensure_registered(client, chosen["key"])
    except ValueError:
        console.error("{} could not be parsed as an SSH public key".format(
            chosen["path"].name))
        console.emit(sshkeys.KEYGEN_REMEDIATION, stream=sys.stderr)
        return False
    except api.TlsError as exc:
        console.error(_redact(str(exc), *secrets_to_hide))
        console.emit(api.tls_remediation(), stream=sys.stderr)
        return False
    except api.ApiError as exc:
        console.error("could not check or register the account's SSH keys: {}".format(
            _redact(str(exc), *secrets_to_hide)))
        console.emit("Nothing was created. Retry, or check "
                     "https://cloud.vast.ai/manage-keys/ if it persists.")
        return False
    console.emit(_redact("  ssh key: {} - {}".format(
        chosen["path"].name, outcome["detail"]), *secrets_to_hide))
    return True


def _create_first_available(client, plan, lookups, api_key, hf_token, label,
                            secrets_to_hide):
    """Create on the first candidate offer that is still there. None when none was.

    The loop exists because a create can be refused for an offer that another renter took
    seconds earlier, and the operator's only recourse today is to run the whole command
    again by hand. It moves on ONLY when _CreationProbe proves the failed attempt left no
    instance on the account: an ambiguous failure - the request may have been accepted and
    the answer lost - stops everything, because the alternative is a second billing
    instance nobody asked for.
    """
    last_position = len(lookups) - 1
    # A single candidate needs no probe: there is no next offer to move on to, so the
    # extra listing would buy nothing and the retained-breadcrumb behaviour on an
    # ambiguous failure stays exactly as it has always been.
    probing = last_position > 0
    for position, lookup in enumerate(lookups):
        offer = lookup["offer"]
        probe = _CreationProbe(
            client, _CreationProbe.snapshot(client) if probing else None)
        try:
            return create(client, plan, offer, api_key, hf_token, label, probe=probe)
        except api.ApiError as exc:
            detail = _redact(str(exc), *secrets_to_hide)
            verdict = probe.nothing_created()
            if verdict is not True:
                console.error(_redact(
                    "vast.ai create request failed on offer {}: {}".format(
                        offer.get("id"), detail), *secrets_to_hide))
                console.emit(
                    "It could NOT be confirmed that this created nothing, so no other "
                    "offer was tried: doing so could leave two billing instances. Check "
                    "the retained deployment breadcrumb, status.py, or the vast.ai "
                    "console before retrying.")
                return None
            if position == last_position:
                console.error(_redact(
                    "vast.ai refused every candidate offer; the last was {}: {}".format(
                        offer.get("id"), detail), *secrets_to_hide))
                console.emit(
                    "Nothing was created and nothing is billing. The offers were taken "
                    "by other renters between the search and now; re-run find_offers.py "
                    "for a fresh list.")
                return None
            console.warn(_redact(
                "offer {} was refused and provably created nothing: {}".format(
                    offer.get("id"), detail), *secrets_to_hide))
            console.emit(_redact(
                "  trying the next approved candidate: offer {}".format(
                    lookups[position + 1]["offer"].get("id")), *secrets_to_hide))
    return None


def _parse_offer_ids(raw):
    """Ranked offer ids from --offer. Order is the operator's preference order."""
    ids = []
    for chunk in str(raw).replace(",", " ").split():
        try:
            offer_id = int(chunk)
        except ValueError:
            raise ValueError(
                "--offer takes an offer id or a comma-separated list of them; {!r} is "
                "not a number.".format(chunk))
        if offer_id not in ids:
            ids.append(offer_id)
    if not ids:
        raise ValueError("--offer named no offer id.")
    return ids


def _gated_without_token(plan, hf_token):
    """Refuse a gated model with no HF_TOKEN, or return "" when there is nothing to say.

    Checked before creation, and offline: size_model.py already asked Hugging Face what
    an anonymous reader gets. Without this the download 401s inside the container, which
    is after the full inbound transfer has been billed and while the GPU rents by the
    hour - the most expensive way in this bundle to learn that a variable is unset.
    """
    if hf_token:
        return ""
    if not (plan.get("artifact") or {}).get("weights_are_gated"):
        return ""
    return (
        "{} is gated on Hugging Face and HF_TOKEN is not set, so the container would "
        "download nothing and crash-loop after the transfer had been billed. Nothing "
        "was created. Set the token and re-run:\n{}".format(
            plan.get("model"),
            preflight.env_set_command("HF_TOKEN", "hf_..."))
    )


def main(argv=None):
    _warn_leftover_attempts()
    import os

    parser = argparse.ArgumentParser(description="Deploy a plan to vast.ai.")
    parser.add_argument("--plan", required=True)
    parser.add_argument(
        "--offer", required=True,
        help="offer id, or a comma-separated ranked list. Offers on a popular GPU tier "
             "are routinely rented by someone else between the search and the create, "
             "so the later ids are tried in order - but only after the failed attempt "
             "has been proven to have created nothing. At most one instance is created.")
    parser.add_argument("--label", default=None,
                        help="name for this deployment; defaults to the plan's own label")
    parser.add_argument("--bid-price", type=float, default=None,
                        help="$/hr to bid on an interruptible plan; defaults to the "
                             "offer's minimum bid. A higher bid is outbid less often")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the exact API call and exit without creating anything")
    parser.add_argument("--yes", action="store_true", help="approve creation and billing")
    parser.add_argument("--force", action="store_true",
                        help="permit a second billing instance with an existing label")
    parser.add_argument("--timeout", type=int, default=DEFAULT_WAIT_S)
    parser.add_argument("--json", action="store_true")
    options = parser.parse_args(argv)

    try:
        offer_ids = _parse_offer_ids(options.offer)
    except ValueError as exc:
        console.error(str(exc))
        return 1

    plan = _load_plan(options.plan)
    if plan is None:
        console.error("no deploy plan found for {!r}; run size_model.py first".format(
            options.plan))
        return 1
    try:
        stacks.validate_plan(plan)
    except ValueError as exc:
        console.error(str(exc))
        return 1
    label = options.label or plan.get("label") or "deployment"
    # find_offers.py files its results under the plan, whatever this deployment is called.
    offers_label = plan.get("label") or options.plan
    hf_token = os.environ.get("HF_TOKEN")
    gate_refusal = _gated_without_token(plan, hf_token)
    if gate_refusal:
        console.error(gate_refusal)
        return 1
    generated_key = generate_api_key()

    if options.dry_run:
        lookup = _priced_for_rental_type(
            plan, _load_cached_offer(offers_label, offer_ids[0], plan), options.bid_price)
        if not lookup["ok"]:
            console.error(lookup["error"])
            return 1
        if lookup["stale_message"]:
            console.warn(lookup["stale_message"])
        payload = dry_run_payload(plan, offer_ids[0], generated_key, hf_token,
                                  bid_price=lookup["offer"].get("bid_usd_hr"))
        console.emit(console.heading("Dry run - nothing was created"))
        console.emit(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    key = api.load_api_key()
    secrets_to_hide = (key, generated_key, hf_token)
    try:
        # This first check preserves the fast refusal path before offer lookup; the
        # second check closes the race opened by the network and approval steps.
        with registry.lock(label=label):
            existing = _active_row_for_label(label)
    except registry.RegistryLockTimeoutError as exc:
        console.error(_redact(
            "could not acquire the deployment label lock: {}".format(exc),
            *secrets_to_hide))
        return 1
    if existing is not None and not options.force:
        _emit_duplicate_label_refusal(existing, label, secrets_to_hide)
        return 1
    if not key:
        console.error("no vast.ai API key. Run preflight.py for setup instructions.")
        return 1
    client = api.VastClient(key)

    # Every candidate is resolved and priced BEFORE approval. A fallback the operator was
    # never shown a price for is a fallback they did not approve.
    lookups = []
    for offer_id in offer_ids:
        lookup = _priced_for_rental_type(
            plan, _load_cached_offer(offers_label, offer_id, plan), options.bid_price)
        if not lookup["ok"]:
            console.error(lookup["error"])
            return 1
        lookups.append(lookup)
    for lookup in lookups:
        if lookup["stale_message"]:
            console.warn(lookup["stale_message"])
    lookup = lookups[0]
    offer = lookup["offer"]

    projection = plan_projection(plan, offer)
    console.emit(_redact(console.heading("About to create a billing instance"),
                         *secrets_to_hide))
    console.emit(_redact(
        "  model : {} ({})".format(plan["model"], plan.get("quantization")),
        *secrets_to_hide))
    console.emit(_redact(
        "  gpu   : {} x{}".format(offer.get("gpu_name"), offer.get("num_gpus")),
        *secrets_to_hide))
    console.emit(_redact(
        "  cost  : {}/hr = {}/day = {}/month".format(
            console.money_measured(projection["hourly"], 3),
            console.money_measured(projection["daily"]),
            console.money_measured(projection["monthly"])),
        *secrets_to_hide))
    if offer.get("bid_usd_hr") is not None:
        console.emit("  type  : INTERRUPTIBLE bid at the rate above. Being outbid stops the "
                     "instance; its storage keeps billing until it is destroyed")
    transfer_value = projection["transfer_usd_once"]
    estimated_word = "estimated " if transfer_value is not None else ""
    console.emit(_redact(
        "  xfer  : {} {}inbound transfer, billed once at startup, paid in full even "
        "if the deployment fails to load".format(
            console.money_estimate(transfer_value), estimated_word),
        *secrets_to_hide))
    console.emit(_redact(
        "  day 1 : {} all-in (compute + transfer + pro-rated storage)".format(
            console.money_estimate(projection["first_day_usd"])),
        *secrets_to_hide))
    console.emit(_redact(
        "  quote : from find_offers.py cache, fetched {}. Not a live re-check; vast.ai "
        "prices change hourly.".format(
            _format_fetched_at(lookup["fetched_at"], lookup["age_s"])),
        *secrets_to_hide))
    if len(lookups) > 1:
        console.emit(_redact(
            "\n  Fallbacks, tried IN ORDER and only when the attempt above is refused "
            "outright with nothing created. AT MOST ONE INSTANCE IS CREATED; approving "
            "this approves whichever one of these is reached:", *secrets_to_hide))
        for position, candidate in enumerate(lookups[1:], start=2):
            candidate_offer = candidate["offer"]
            candidate_projection = plan_projection(plan, candidate_offer)
            console.emit(_redact(
                "    {}. offer {} - {} x{} - {}/hr, {} day 1".format(
                    position, candidate_offer.get("id"),
                    candidate_offer.get("gpu_name"), candidate_offer.get("num_gpus"),
                    console.money_measured(candidate_projection["hourly"], 3),
                    console.money_estimate(candidate_projection["first_day_usd"])),
                *secrets_to_hide))
    if not options.yes:
        console.emit("\nNothing was created. Re-run with --yes to approve this cost.")
        return 2

    try:
        with registry.lock(label=label):
            existing = _active_row_for_label(label)
            if existing is not None and not options.force:
                _emit_duplicate_label_refusal(existing, label, secrets_to_hide)
                return 1
            if existing is not None:
                console.emit(_redact(
                    "FORCE: a second billing instance is being created under existing label {!r}."
                    .format(label), *secrets_to_hide))

            if not ensure_ssh_key_registered(client, secrets_to_hide):
                return 1

            instance_id = _create_first_available(
                client, plan, lookups, generated_key, hf_token, label, secrets_to_hide)
            if instance_id is None:
                return 1
    except registry.RegistryLockTimeoutError as exc:
        console.error(_redact(
            "could not acquire the deployment label lock: {}".format(exc),
            *secrets_to_hide))
        return 1
    except api.ApiError as exc:
        console.error("vast.ai create request failed: {}".format(
            _redact(str(exc), *secrets_to_hide)))
        console.emit("The request may have been accepted. Check the retained deployment "
                     "breadcrumb, status.py, or the vast.ai console before retrying.")
        return 1
    except Exception as exc:
        console.error("deployment failed: {}".format(
            _redact(str(exc), *secrets_to_hide)))
        return 1

    return _post_creation(
        client, instance_id, plan, options.timeout, options.json, generated_key,
        secrets_to_hide)

if __name__ == "__main__":
    sys.exit(main())
