"""HTTP client to the API, used by the web interface and the Telegram bot. Neither holds a rule:
the API checks everything."""

from __future__ import annotations

from typing import Any

import httpx2


class ApiError(Exception):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def _message(response: httpx2.Response) -> str:
    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        detail = response.text
    if isinstance(detail, list):  # FastAPI validation errors
        return "Requête invalide : " + "; ".join(str(d.get("msg", d)) for d in detail)
    return str(detail)


class ApiClient:
    def __init__(self, client: httpx2.Client) -> None:
        self._client = client

    @classmethod
    def connect(cls, base_url: str, timeout: float = 120) -> ApiClient:
        """A question on CPU can take tens of seconds: generous timeout."""
        return cls(httpx2.Client(base_url=base_url, timeout=timeout))

    def _send(
        self,
        method: str,
        path: str,
        token: str | None = None,
        bot_key: str | None = None,
        **kwargs: Any,
    ) -> Any:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        if bot_key:
            headers["X-Bot-Key"] = bot_key
        response = self._client.request(method, path, headers=headers, **kwargs)
        if response.status_code != 200:
            raise ApiError(response.status_code, _message(response))
        return response

    def health(self) -> dict[str, Any]:
        result: dict[str, Any] = self._send("GET", "/health").json()
        return result

    def login(self, username: str, password: str) -> dict[str, Any]:
        response = self._send(
            "POST", "/v1/auth/login", data={"username": username, "password": password}
        )
        result: dict[str, Any] = response.json()
        return result

    def ask(
        self, token: str, question: str, photo: tuple[str, bytes, str] | None = None
    ) -> dict[str, Any]:
        files = {"photo": photo} if photo else None
        response = self._send("POST", "/v1/ask", token, data={"question": question}, files=files)
        result: dict[str, Any] = response.json()
        return result

    @staticmethod
    def element_path(ref: dict[str, Any]) -> str:
        return f"/v1/elements/{ref['document_id']}/{ref['document_version']}/{ref['element_id']}"

    def element(self, token: str, ref: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = self._send("GET", self.element_path(ref), token).json()
        return result

    def element_image(self, token: str, ref: dict[str, Any]) -> bytes:
        content: bytes = self._send("GET", self.element_path(ref) + "/image", token).content
        return content

    def upload(
        self,
        token: str,
        pdf: tuple[str, bytes],
        title: str,
        version: str,
        family: str,
        models: str,
        groups: list[str],
    ) -> dict[str, Any]:
        response = self._send(
            "POST",
            "/v1/documents",
            token,
            data={
                "title": title,
                "version": version,
                "family": family,
                "models": models,
                "access_groups": groups,
            },
            files={"file": (pdf[0], pdf[1], "application/pdf")},
        )
        result: dict[str, Any] = response.json()
        return result

    def history(self, token: str, equipment_id: str) -> dict[str, Any]:
        path = f"/v1/equipment/{equipment_id}/history"
        result: dict[str, Any] = self._send("GET", path, token).json()
        return result

    def open_tickets(self, token: str, equipment_id: str) -> dict[str, Any]:
        path = f"/v1/equipment/{equipment_id}/tickets"
        result: dict[str, Any] = self._send("GET", path, token).json()
        return result

    def pending_ticket(self, token: str, request_id: str) -> dict[str, Any]:
        result: dict[str, Any] = self._send("GET", f"/v1/tickets/{request_id}", token).json()
        return result

    def decide(self, token: str, request_id: str, decision: dict[str, Any]) -> dict[str, Any]:
        """approve (with the content hash read), edit (new title and description) or reject."""
        path = f"/v1/tickets/{request_id}/decision"
        result: dict[str, Any] = self._send("POST", path, token, json=decision).json()
        return result

    # --- V4: Telegram accounts ------------------------------------------------------------

    def link_code(self, token: str) -> dict[str, Any]:
        result: dict[str, Any] = self._send("POST", "/v1/link-codes", token).json()
        return result

    def unlink_telegram(self, token: str) -> dict[str, Any]:
        result: dict[str, Any] = self._send("DELETE", "/v1/links/telegram", token).json()
        return result

    def bot_link(self, bot_key: str, telegram_id: str, code: str) -> dict[str, Any]:
        body = {"telegram_id": telegram_id, "code": code}
        result: dict[str, Any] = self._send(
            "POST", "/v1/bot/link", bot_key=bot_key, json=body
        ).json()
        return result

    def bot_token(self, bot_key: str, telegram_id: str) -> str:
        """A short access token of the user linked to this Telegram account."""
        body = {"telegram_id": telegram_id}
        response = self._send("POST", "/v1/bot/token", bot_key=bot_key, json=body)
        token: str = response.json()["access_token"]
        return token
