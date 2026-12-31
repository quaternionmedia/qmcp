"""One app on this machine, read over its HTTP API: what an app's tools share.

    LOOKSATWORDS = AppReader("looksatwords", "http://127.0.0.1:1414")
    LOOKSATWORDS.get("/api/conversations", list)

A reader asks the app its setting names (`QMCP_<APP>_URL`, with
`QMCP_<APP>_TIMEOUT` seconds to answer), makes GETs and nothing else, and
sends no account. An app that is not configured, does not answer, refuses, or
answers something else raises `AppError` saying which, and the server records
that as the invocation's error. Between calls it keeps one HTTP client.

What this cannot do: know that a GET changes nothing in the app. The module
that names a path has read the route behind it.
"""

from __future__ import annotations

import re
import threading
from typing import Any
from urllib.parse import quote

import httpx

from qmcp import config

CONNECT_TIMEOUT = 3.0
"""The most seconds a connection may take to open."""


class AppError(RuntimeError):
    """An app could not be asked, or refused what it was asked."""


def segment(value: Any) -> str:
    """A value as one path segment: `/` and every other reserved character escaped."""
    return quote(str(value), safe="")


def telling(text: Any, small: frozenset[str] = frozenset()) -> list[str]:
    """The words of a name or a search, lowercased, without the `small` ones."""
    return [word for word in re.findall(r"\w+", str(text or "").lower()) if word not in small]


def the_one(rows: list[dict[str, Any]], key: str, asked: Any, *,
            small: frozenset[str] = frozenset(), shown: int = 50) -> dict[str, Any]:
    """The one row whose `key` is `asked` in full, or alone holds all its words.

    Anything else raises `AppError` with the names there are, so that a caller
    asks again and no row is guessed at.
    """
    asked = str(asked or "").strip()
    if not asked:
        raise ValueError(f"{key} is required")
    found = [r for r in rows if str(r.get(key)).lower() == asked.lower()]
    if not found and (words := telling(asked, small)):
        found = [r for r in rows if set(words) <= set(telling(r.get(key)))]
    if len(found) == 1:
        return found[0]
    listed = "; ".join(f"{r['id']}: {r.get(key)}" if "id" in r else str(r.get(key))
                       for r in (found or rows)[:shown])
    matched = f"{len(found)} match the {key}" if found else f"no {key} matches"
    raise AppError(f"{matched} {asked!r}; there are {listed or 'none'}")


class AppReader:
    """The app `name`, at the address the settings give it. `example` is an
    address for the message that says there is none. A test sets `transport`."""

    def __init__(self, name: str, example: str) -> None:
        self.name, self.example = name, example
        self.transport: httpx.BaseTransport | None = None
        self._lock = threading.Lock()
        self._held: tuple[tuple[Any, ...], httpx.Client] | None = None

    def _client(self) -> tuple[str, float, httpx.Client]:
        settings = config.get_settings()
        url = (getattr(settings, f"{self.name}_url", None) or "").strip().rstrip("/")
        if not url:
            raise AppError(f"{self.name} is not configured: set QMCP_{self.name.upper()}_URL"
                           f" to its server's address, such as {self.example}")
        seconds = float(getattr(settings, f"{self.name}_timeout", 10.0))
        key = (url, seconds, self.transport)
        with self._lock:
            if self._held is None or self._held[0] != key:
                if self._held is not None:
                    self._held[1].close()
                self._held = key, httpx.Client(
                    base_url=url, transport=self.transport,
                    timeout=httpx.Timeout(seconds, connect=min(CONNECT_TIMEOUT, seconds)))
            return url, seconds, self._held[1]

    def get(self, path: str, kind: type, params: dict[str, Any] | None = None) -> Any:
        """The JSON the app answers `GET path` with, which must be a `kind`."""
        url, seconds, client = self._client()
        try:
            response = client.get(path, params=params)
        except httpx.TimeoutException as exc:
            raise AppError(f"{self.name} at {url} did not answer GET {path} in time"
                           f" ({type(exc).__name__}, {seconds:g} s)") from exc
        except httpx.HTTPError as exc:
            raise AppError(f"{self.name} at {url} could not be reached for GET {path}:"
                           f" {exc}") from exc
        try:
            body = response.json()
        except ValueError:
            body = None
        if response.is_error:
            detail = body.get("detail") if isinstance(body, dict) else None
            said = detail or response.text.strip()[:300] or response.reason_phrase
            raise AppError(f"{self.name} refused GET {path} ({response.status_code}): {said}")
        if not isinstance(body, kind):
            raise AppError(f"{self.name} at {url} answered GET {path} with"
                           f" {response.headers.get('content-type', 'a body')} that is not the"
                           f" {kind.__name__} {self.name} serves there; the address may name"
                           " another server")
        return body
