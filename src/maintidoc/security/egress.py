"""Hard rule 9: the agent's outbound HTTP only goes to allowlisted hosts (MCP server, VLM).

Every HTTP client of the agent is built with `guarded_client()`: a request hook checks the host
before anything is sent, and redirects are not followed (they could lead elsewhere).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any
from urllib.parse import urlparse

import httpx2

from maintidoc.config import Settings


class EgressBlockedError(Exception):
    """An outbound request to a host that is not on the allowlist."""


def host_of(url: str) -> str:
    host = urlparse(url).hostname
    if not host:
        raise ValueError(f"URL without host: {url!r}")
    return host.lower()


def allowed_hosts(settings: Settings, extra_urls: Iterable[str] = ()) -> frozenset[str]:
    """The allowlist of the settings + the configured VLM endpoint (+ e.g. the MCP URL)."""
    hosts = {h.lower() for h in settings.security.egress_allowlist}
    urls = [*extra_urls] + ([settings.vlm.remote_base_url] if settings.vlm.remote_base_url else [])
    return frozenset(hosts | {host_of(u) for u in urls})


def guarded_client(allowed: frozenset[str], **kwargs: Any) -> httpx2.Client:
    def check_host(request: httpx2.Request) -> None:
        if request.url.host.lower() not in allowed:
            raise EgressBlockedError(f"sortie réseau interdite vers {request.url.host}")

    return httpx2.Client(event_hooks={"request": [check_host]}, follow_redirects=False, **kwargs)
