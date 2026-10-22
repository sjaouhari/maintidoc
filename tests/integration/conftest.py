"""Integration tests need the compose stack (`make up`) and the secrets from .env."""

import os
import socket

import pytest

from maintidoc.config import REPO_ROOT, Settings, load_settings


def _load_dotenv() -> None:
    """Minimal .env reader for the tests (the services themselves get it from Compose)."""
    path = REPO_ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def _port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1):
            return True
    except OSError:
        return False


@pytest.fixture(scope="session")
def stack_settings() -> Settings:
    _load_dotenv()
    for name, port in (("Qdrant", 6333), ("PostgreSQL", 5432), ("MinIO", 9000)):
        if not _port_open("127.0.0.1", port):
            pytest.skip(f"{name} is not reachable on port {port}: run `make up` first")
    return load_settings()
