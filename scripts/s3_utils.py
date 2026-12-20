"""Yandex Object Storage (S3) helpers using boto3 with credentials strictly from environment variables."""

from __future__ import annotations

import os
import pathlib
from typing import Any

import boto3
from botocore.config import Config

DEFAULT_ENDPOINT = "https://storage.yandexcloud.net"
DEFAULT_BUCKET = "radaev-steam-ml-2026"


def get_s3_client():
    """Create boto3 S3 client for Yandex Object Storage using os.environ secrets."""
    access_key = os.environ.get("AWS_ACCESS_KEY_ID")
    secret_key = os.environ.get("AWS_SECRET_ACCESS_KEY")
    endpoint_url = os.environ.get("S3_ENDPOINT_URL", DEFAULT_ENDPOINT)

    if not access_key or not secret_key:
        raise RuntimeError(
            "AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY are not set in environment variables."
        )

    return boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="ru-central1",
        config=Config(retries={"max_attempts": 5, "mode": "standard"}),
    )


def get_bucket_name() -> str:
    return os.environ.get("S3_BUCKET", DEFAULT_BUCKET)


def get_path_size_bytes(path: str | pathlib.Path) -> int:
    p = pathlib.Path(path)
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def format_size_mb(size_bytes: int) -> float:
    return round(size_bytes / (1024 * 1024), 2)


def upload_file_to_s3(
    local_path: str | pathlib.Path,
    s3_key: str,
    bucket: str | None = None,
    s3_client=None,
) -> dict[str, Any]:
    client = s3_client or get_s3_client()
    bucket_name = bucket or get_bucket_name()
    p = pathlib.Path(local_path)
    client.upload_file(str(p), bucket_name, s3_key)
    return {
        "bucket": bucket_name,
        "s3_key": s3_key,
        "size_mb": format_size_mb(p.stat().st_size),
    }


def upload_directory_to_s3(
    local_dir: str | pathlib.Path,
    s3_prefix: str,
    bucket: str | None = None,
    s3_client=None,
    skip_hidden: bool = True,
) -> dict[str, Any]:
    """Recursively upload a local directory (e.g. partitioned Parquet or Spark PipelineModel) to S3."""
    client = s3_client or get_s3_client()
    bucket_name = bucket or get_bucket_name()
    root = pathlib.Path(local_dir)
    prefix = s3_prefix.strip("/")

    uploaded = 0
    total_bytes = 0
    for f in sorted(root.rglob("*")):
        if not f.is_file():
            continue
        if skip_hidden and (f.name.startswith(".") or f.name.endswith(".crc")):
            continue
        rel = f.relative_to(root).as_posix()
        key = f"{prefix}/{rel}" if prefix else rel
        client.upload_file(str(f), bucket_name, key)
        uploaded += 1
        total_bytes += f.stat().st_size

    return {
        "bucket": bucket_name,
        "s3_prefix": prefix,
        "files_uploaded": uploaded,
        "total_mb": format_size_mb(total_bytes),
    }


def summarize_bucket_layers(bucket: str | None = None, s3_client=None) -> list[dict[str, Any]]:
    """Summarize object count and size per top-level layer (raw/, processed/, marts/, models/, etc.)."""
    client = s3_client or get_s3_client()
    bucket_name = bucket or get_bucket_name()
    paginator = client.get_paginator("list_objects_v2")

    layers: dict[str, dict[str, int]] = {}
    for page in paginator.paginate(Bucket=bucket_name):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            layer = key.split("/")[0] if "/" in key else "(root)"
            entry = layers.setdefault(layer, {"objects": 0, "bytes": 0})
            entry["objects"] += 1
            entry["bytes"] += int(obj["Size"])

    return [
        {"layer": layer, "objects": v["objects"], "size_mb": format_size_mb(v["bytes"])}
        for layer, v in sorted(layers.items())
    ]
