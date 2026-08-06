"""Secret redaction shared by the user-facing scripts."""

import re


REDACTION = "***redacted***"


def redact(text, *secrets_to_hide):
    """Redact long secrets anywhere and short secrets only as whole tokens."""
    redacted = str(text)
    for secret in secrets_to_hide:
        if secret is None:
            continue
        secret = str(secret)
        if not secret:
            continue
        if len(secret) >= 8:
            redacted = redacted.replace(secret, REDACTION)
            continue
        pattern = r"(?<![A-Za-z0-9]){}(?![A-Za-z0-9])".format(re.escape(secret))
        redacted = re.sub(pattern, REDACTION, redacted)
    return redacted
