"""A polite, bounded HTTP client. Sources are untrusted, so redirects, size and target hosts are all checked."""
from __future__ import annotations

import ipaddress
import logging
import os
import random
import socket
import threading
import time
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import httpx

log = logging.getLogger(__name__)
UA = "ResidualNewsletter/1.0 (+https://github.com/{}; weekly digest)".format(
    os.environ.get("GITHUB_REPOSITORY", "residual-newsletter/residual"))
MAX_BYTES = 12_000_000
MAX_SECONDS = 60      # for one response. The client timeout only limits each wait, so a slow drip could last for ever
# Seconds between requests to one host. arXiv's terms ask for one request every three seconds.
MIN_GAP = {"export.arxiv.org": 3.1, "arxiv.org": 3.1, "default": 0.4}


class FetchError(Exception):
    pass


class Http:
    def __init__(self, timeout: float = 20.0, transport: httpx.BaseTransport | None = None):
        self._offline = transport is not None
        self.client = httpx.Client(timeout=timeout, headers={"User-Agent": UA}, transport=transport)
        self._next: dict[str, float] = {}
        self._lock = threading.Lock()
        self._robots: dict[str, RobotFileParser | None] = {}

    def _check_target(self, url: str) -> str:
        p = urlsplit(url)
        if p.scheme not in {"http", "https"} or not p.hostname:
            raise FetchError(f"refused non-web address: {url[:80]}")
        if self._offline or os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"):
            try:                                   # a proxy resolves names, so only literals can be checked
                if not ipaddress.ip_address(p.hostname).is_global:
                    raise FetchError("refused private address")
            except ValueError:
                if p.hostname == "localhost" or p.hostname.endswith((".local", ".internal")):
                    raise FetchError("refused private address") from None
            return p.hostname
        try:
            infos = socket.getaddrinfo(p.hostname, None)
        except socket.gaierror as e:
            raise FetchError(f"cannot resolve {p.hostname}") from e
        if any(not ipaddress.ip_address(str(i[4][0]).split("%")[0]).is_global for i in infos):
            raise FetchError("refused private address")
        return p.hostname

    def _wait(self, host: str) -> None:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next.get(host, 0.0))
            self._next[host] = start + (0 if self._offline else MIN_GAP.get(host, MIN_GAP["default"]))
        time.sleep(max(0.0, start - now))

    def _once(self, url: str, params: dict | None, headers: dict | None) -> httpx.Response:
        for _ in range(6):                          # follow redirects by hand so each hop is checked
            self._wait(self._check_target(url))
            with self.client.stream("GET", url, params=params, headers=headers) as r:
                if r.is_redirect:
                    url, params, before = urljoin(str(r.url), r.headers["location"]), None, urlsplit(url).hostname
                    if urlsplit(url).hostname != before:            # a token is meant for one site only
                        headers = {k: v for k, v in (headers or {}).items() if k.lower() != "authorization"}
                    continue
                body, started = bytearray(), time.monotonic()
                for chunk in r.iter_bytes():
                    body += chunk
                    if len(body) > MAX_BYTES:
                        raise FetchError(f"response over {MAX_BYTES} bytes")
                    if time.monotonic() - started > MAX_SECONDS:
                        raise FetchError("response took too long")
                kept = {k: v for k, v in r.headers.items() if k.lower() in {"content-type", "retry-after"}}
                return httpx.Response(r.status_code, headers=kept, content=bytes(body), request=r.request)
        raise FetchError("too many redirects")

    def get(self, url: str, params: dict | None = None, headers: dict | None = None, tries: int = 3) -> httpx.Response:
        error = "failed"
        for attempt in range(tries):
            pause = 1.5 * 2 ** attempt
            try:
                r = self._once(url, params, headers)
                if r.status_code == 200:
                    return r
                error = f"HTTP {r.status_code}"
                if r.status_code not in {429, 500, 502, 503, 504}:
                    break
                try:
                    pause = max(pause, min(60.0, float(r.headers.get("retry-after", 0))))
                except ValueError:
                    pass
            except httpx.HTTPError as e:
                error = type(e).__name__
            if attempt < tries - 1:
                time.sleep(0 if self._offline else pause * random.uniform(1, 1.3))     # so parallel retries spread out
        raise FetchError(f"{error} for {url[:120]}")

    def allowed_by_robots(self, url: str) -> bool:
        p = urlsplit(url)
        root = f"{p.scheme}://{p.netloc}"
        if root not in self._robots:
            parser = RobotFileParser()
            try:
                parser.parse(self.get(root + "/robots.txt", tries=1).text.splitlines())
                self._robots[root] = parser
            except FetchError as e:
                parser.parse(["User-agent: *", "Disallow: /"])                    # unreachable: assume no
                self._robots[root] = None if "HTTP 4" in str(e) else parser     # no robots file means no rules
        rp = self._robots[root]
        return rp is None or rp.can_fetch(UA, url)
