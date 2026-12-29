"""Send an issue once. Buttondown for a real list, SMTP for a handful of addresses you own."""
from __future__ import annotations

import logging
import os
import smtplib
import ssl
from email.message import EmailMessage
from email.utils import formataddr

import httpx

from . import render
from .models import short_id

log = logging.getLogger(__name__)
BUTTONDOWN = "https://api.buttondown.com/v1/emails"
API_VERSION = "2026-11-10"      # older versions leave drafts out of the list, so an earlier draft would be missed
NOT_SENT = {"deleted", "errored"}


class DeliveryError(Exception):
    pass


def subject(issue: dict) -> str:
    return f"Residual, {render._env().filters['longday'](issue['date'])}: {render.lead_headline(issue)}"


def buttondown(issue: dict, transport: httpx.BaseTransport | None = None) -> str:
    """The list, the unsubscribe links and the headers mailbox providers require are Buttondown's job."""
    key = os.environ.get("BUTTONDOWN_API_KEY")
    if not key:
        raise DeliveryError("BUTTONDOWN_API_KEY is not set")
    slug = f"residual-{issue['date']}"
    draft = os.environ.get("RESIDUAL_SEND", "draft") != "live"
    with httpx.Client(timeout=30, transport=transport, headers={"Authorization": f"Token {key}",
                                                                     "X-API-Version": API_VERSION}) as c:
        # If an earlier run died between sending and saving the receipt, the email is already there.
        r = c.get(BUTTONDOWN, params={"ordering": "-creation_date"})
        if r.status_code != 200:
            raise DeliveryError(f"Buttondown answered {r.status_code} when listing emails")
        for e in r.json().get("results", []):
            if e.get("slug") == slug and e.get("status") not in NOT_SENT:
                if e.get("status") != "draft":
                    return f"buttondown:{e['id']}"
                if draft:
                    return f"buttondown:{e['id']} (draft)"
                raise DeliveryError(f"{slug} is already in Buttondown as a draft. Send it there, or delete it and run again")
        r = c.post(BUTTONDOWN, json={"subject": subject(issue), "slug": slug,
                                     "body": "<!-- buttondown-editor-mode: plaintext -->\n" + render.markdown(issue),
                                     "description": issue["intro"], "canonical_url": render.context(issue)["url"],
                                     "status": "draft" if draft else "about_to_send"},
                   headers={} if draft else {"X-Buttondown-Live-Dangerously": "true"})
        if r.status_code not in {200, 201}:
            raise DeliveryError(f"Buttondown answered {r.status_code}: {r.text[:200]}")
        return f"buttondown:{r.json()['id']}" + (" (draft)" if draft else "")


def message(issue: dict, sender: str, to: str) -> EmailMessage:
    m = EmailMessage()
    m["Subject"] = subject(issue)
    m["From"] = formataddr(("Residual", sender))
    m["To"] = to
    m["Message-ID"] = f"<{issue['date']}.{short_id(to)}@{sender.split('@')[-1]}>"
    m["List-Unsubscribe"] = f"<mailto:{sender}?subject=unsubscribe>"
    m.set_content(render.text(issue))
    m.add_alternative(render.email_html(issue), subtype="html")
    return m


def smtp(issue: dict) -> str:
    env = os.environ
    missing = [k for k in ("SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD", "RESIDUAL_TO") if not env.get(k)]
    if missing:
        raise DeliveryError("missing settings: " + ", ".join(missing))
    people = [a.strip() for a in env["RESIDUAL_TO"].split(",") if a.strip()]
    if len(people) > 50:
        raise DeliveryError("SMTP delivery is for small test lists; use Buttondown for more than 50 readers")
    with smtplib.SMTP_SSL(env["SMTP_HOST"], int(env.get("SMTP_PORT", "465")),
                          context=ssl.create_default_context(), timeout=30) as s:
        s.login(env["SMTP_USER"], env["SMTP_PASSWORD"])
        failed = 0
        for a in people:                       # one message each, so nobody sees the other addresses
            try:
                s.send_message(message(issue, env["SMTP_USER"], a))
            except (smtplib.SMTPException, OSError) as e:
                failed += 1
                log.error("one address failed: %s", type(e).__name__)      # never the address itself
    if failed == len(people):
        raise DeliveryError("no message could be sent")
    # A partial send still counts as sent. Trying again would mail everyone else twice.
    return f"smtp:{len(people) - failed}" + (f" of {len(people)}" if failed else "")


CHANNELS = {"buttondown": buttondown, "smtp": smtp}


def deliver(issue: dict, channel: str) -> str | None:
    """Returns a receipt, or None if this issue already went out on this channel."""
    if channel in issue.setdefault("receipts", {}):
        log.info("issue %s was already sent by %s", issue["date"], channel)
        return None
    if issue.get("held"):
        raise DeliveryError("this issue is held: " + "; ".join(issue["held"]))
    if "//example.org/" in render.context(issue)["url"]:
        raise DeliveryError("the web address is not set, so every link to the site would be dead. Set RESIDUAL_SITE_URL or GITHUB_REPOSITORY")
    receipt = CHANNELS[channel](issue)
    if not receipt.endswith("(draft)"):
        issue["receipts"][channel] = receipt
    return receipt
