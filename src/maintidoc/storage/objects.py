"""File storage behind a small interface: MinIO (any S3-compatible server) or memory (tests).

Only the plain S3 API is used, so another S3-compatible server can replace MinIO (D-021).
"""

from __future__ import annotations

import io
from typing import Protocol

from minio import Minio
from minio.error import S3Error

from maintidoc.config import Settings, get_secret


class ObjectStore(Protocol):
    def put(self, key: str, data: bytes, content_type: str) -> None: ...

    def get(self, key: str) -> bytes: ...

    def exists(self, key: str) -> bool: ...


class MemoryObjectStore:
    def __init__(self) -> None:
        self.objects: dict[str, tuple[bytes, str]] = {}

    def put(self, key: str, data: bytes, content_type: str) -> None:
        self.objects[key] = (data, content_type)

    def get(self, key: str) -> bytes:
        return self.objects[key][0]

    def exists(self, key: str) -> bool:
        return key in self.objects


class MinioObjectStore:
    def __init__(self, client: Minio, bucket: str) -> None:
        self.client, self.bucket = client, bucket
        if not client.bucket_exists(bucket):
            client.make_bucket(bucket)

    def put(self, key: str, data: bytes, content_type: str) -> None:
        self.client.put_object(
            self.bucket, key, io.BytesIO(data), len(data), content_type=content_type
        )

    def get(self, key: str) -> bytes:
        response = self.client.get_object(self.bucket, key)
        try:
            data: bytes = response.read()
            return data
        finally:
            response.close()
            response.release_conn()

    def exists(self, key: str) -> bool:
        try:
            self.client.stat_object(self.bucket, key)
        except S3Error as error:
            if error.code in ("NoSuchKey", "NoSuchObject"):
                return False
            raise
        return True


def make_object_store(settings: Settings, bucket: str | None = None) -> MinioObjectStore:
    s = settings.services
    client = Minio(
        s.minio_endpoint,
        access_key=get_secret("MINIO_ROOT_USER").get_secret_value(),
        secret_key=get_secret("MINIO_ROOT_PASSWORD").get_secret_value(),
        secure=s.minio_secure,
    )
    return MinioObjectStore(client, bucket or s.minio_bucket)
