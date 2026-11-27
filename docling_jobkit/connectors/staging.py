"""Staged S3 source support for the RQ orchestrator.

When the RQ orchestrator runs with ``storage_backend="s3"``, files uploaded to
the API are staged in an S3-compatible bucket and the Redis queue record only
carries a lightweight reference (:class:`StagedS3FileSource`) instead of the
full base64-encoded file. The worker downloads the staged object into its
scratch directory, converts it, and deletes the staged object when the task
finishes (on success and on failure).

Credentials are never embedded in the queue record: the worker's processor
receives the orchestrator's staging coordinates (configured via environment
variables on both the API and the worker) and falls back to boto3's ambient
credential chain when no explicit keys are configured.
"""

from __future__ import annotations

import logging
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Iterator, Literal, Optional

from pydantic import BaseModel, Field
from typing_extensions import override

from docling.datamodel.base_models import DocumentStream
from docling.datamodel.service.sources import S3Coordinates

from docling_jobkit.connectors.errors import map_connector_authentication_errors
from docling_jobkit.connectors.s3.helper import (
    get_s3_connection,
    is_s3_authentication_error,
    is_s3_unavailable_error,
)
from docling_jobkit.connectors.source_processor import (
    BaseSourceProcessor,
    SourceDocumentRef,
)
from docling_jobkit.convert.materialization import (
    SourceLimitExceededError,
    normalize_max_file_size,
)

if TYPE_CHECKING:
    from mypy_boto3_s3 import S3Client

_log = logging.getLogger(__name__)

_map_staged_s3_errors = map_connector_authentication_errors(
    "S3",
    is_s3_authentication_error,
    source=True,
    source_kind="staged_s3",
    is_unavailable_error=is_s3_unavailable_error,
    unavailable_message="Staged object storage could not be reached.",
)


class S3StagingCoordinates(S3Coordinates):
    """S3 coordinates for the staging bucket.

    Same fields as :class:`S3Coordinates` but with an optional ``endpoint``:
    an empty endpoint resolves to the default AWS S3 endpoint via boto3.
    """

    endpoint: str = Field(
        default="",
        description=(
            "S3 service endpoint, without protocol. Leave empty to use the "
            "default AWS S3 endpoint resolution."
        ),
    )


class StagedS3FileSource(BaseModel):
    """Lightweight reference to a document staged in S3 by the ingestor.

    Carries only non-secret connection details; credentials are resolved on
    the worker from the orchestrator's staging coordinates or the ambient
    boto3 credential chain.
    """

    kind: Literal["staged_s3_file"] = "staged_s3_file"
    bucket: str = Field(description="S3 bucket holding the staged object")
    key: str = Field(description="Object key of the staged document")
    filename: str = Field(description="Original filename of the uploaded document")
    endpoint: str = Field(
        default="",
        description=(
            "S3 service endpoint, without protocol. Empty means the default "
            "AWS S3 endpoint resolution."
        ),
    )
    region: Optional[str] = Field(
        default=None,
        description="AWS region of the staging bucket, e.g. 'us-east-2'.",
    )
    verify_ssl: bool = Field(default=True, description="Use SSL/TLS for the S3 API")


class StagedS3FileIdentifier(BaseModel):
    key: str
    size: Optional[int] = None
    last_modified: Optional[datetime] = None


def staged_object_key(key_prefix: str, task_id: str, index: int, filename: str) -> str:
    """Deterministic staging key for a task's document.

    Layout: ``{key_prefix}/{task_id}/{index}/{filename}`` — the per-task prefix
    makes cleanup a single prefix delete, and the index disambiguates uploads
    that share a filename.
    """
    prefix = key_prefix.strip("/")
    base = f"{prefix}/{task_id}/{index}/" if prefix else f"{task_id}/{index}/"
    return f"{base}{Path(filename).name}"


def staged_task_prefix(key_prefix: str, task_id: str) -> str:
    """Prefix holding every staged object of a task."""
    base = key_prefix.strip("/")
    return f"{base}/{task_id}/" if base else f"{task_id}/"


def _coordinates_for(
    source: StagedS3FileSource,
    staging_coords: Optional[S3Coordinates],
) -> S3Coordinates:
    """Merge the staged reference with optional orchestrator credentials."""
    access_key = secret_key = None
    if staging_coords is not None:
        access_key = staging_coords.access_key
        secret_key = staging_coords.secret_key
    return S3Coordinates(
        endpoint=source.endpoint,
        verify_ssl=source.verify_ssl,
        region=source.region,
        access_key=access_key,
        secret_key=secret_key,
        bucket=source.bucket,
    )


def get_staging_client(coords: S3Coordinates) -> S3Client:
    """Create an S3 client for staging operations.

    Uses the credentials on ``coords`` when present, otherwise boto3's
    ambient credential chain (env vars, IAM role, ...).
    """
    client, _ = get_s3_connection(coords)
    return client


def upload_staged_document(
    client: S3Client,
    coords: S3StagingCoordinates,
    task_id: str,
    index: int,
    filename: str,
    data: bytes,
) -> StagedS3FileSource:
    """Upload document bytes to the staging bucket and return the queue ref."""
    key = staged_object_key(coords.key_prefix, task_id, index, filename)
    client.upload_fileobj(BytesIO(data), Bucket=coords.bucket, Key=key)
    _log.info("Staged document %s (%d bytes) for task %s", key, len(data), task_id)
    return StagedS3FileSource(
        bucket=coords.bucket,
        key=key,
        filename=Path(filename).name,
        endpoint=coords.endpoint,
        region=coords.region,
        verify_ssl=coords.verify_ssl,
    )


def delete_staged_sources(
    client: S3Client,
    sources: list[StagedS3FileSource],
) -> None:
    """Best-effort delete of staged objects. Errors are logged, not raised."""
    for source in sources:
        try:
            client.delete_object(Bucket=source.bucket, Key=source.key)
            _log.info("Deleted staged object s3://%s/%s", source.bucket, source.key)
        except Exception:
            _log.warning(
                "Failed to delete staged object s3://%s/%s",
                source.bucket,
                source.key,
                exc_info=True,
            )


def delete_staged_prefix(
    client: S3Client,
    coords: S3StagingCoordinates,
    task_id: str,
) -> None:
    """Best-effort delete of every staged object under a task's prefix."""
    task_prefix = staged_task_prefix(coords.key_prefix, task_id)
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=coords.bucket, Prefix=task_prefix):
        contents = page.get("Contents", [])
        if not contents:
            continue
        try:
            client.delete_objects(
                Bucket=coords.bucket,
                Delete={"Objects": [{"Key": obj["Key"]} for obj in contents]},
            )
            _log.info(
                "Deleted %d staged objects under s3://%s/%s",
                len(contents),
                coords.bucket,
                task_prefix,
            )
        except Exception:
            _log.warning(
                "Failed to delete staged objects under s3://%s/%s",
                coords.bucket,
                task_prefix,
                exc_info=True,
            )


def list_staged_task_groups(
    client: S3Client,
    coords: S3StagingCoordinates,
) -> Iterator[tuple[str, Optional[datetime]]]:
    """Yield ``(task_id, newest_last_modified)`` for each staged task group."""
    base = coords.key_prefix.strip("/")
    root_prefix = f"{base}/" if base else ""
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(
        Bucket=coords.bucket, Prefix=root_prefix, Delimiter="/"
    ):
        for common in page.get("CommonPrefixes", []):
            group_prefix: str = common["Prefix"]  # type: ignore[typeddict-item]
            task_id = group_prefix[len(root_prefix) :].strip("/")
            if not task_id:
                continue
            newest: Optional[datetime] = None
            for obj_page in paginator.paginate(
                Bucket=coords.bucket, Prefix=group_prefix
            ):
                for obj in obj_page.get("Contents", []):
                    last_modified = obj.get("LastModified")
                    if last_modified is not None and (
                        newest is None or last_modified > newest
                    ):
                        newest = last_modified
            yield task_id, newest


class StagedS3SourceProcessor(
    BaseSourceProcessor[StagedS3FileSource, StagedS3FileIdentifier]
):
    """Fetches a single staged S3 object as a converter input.

    Instantiated by the worker with the orchestrator's staging coordinates so
    the same credentials configured for the ingest side are used for the
    download. When no coordinates (or no explicit keys) are provided, boto3's
    ambient credential chain is used.
    """

    def __init__(
        self,
        source: StagedS3FileSource,
        *,
        staging_coords: Optional[S3Coordinates] = None,
    ):
        super().__init__(source)
        self._staged_source = source
        self._staging_coords = staging_coords
        self._client: Optional[S3Client] = None

    @classmethod
    def check_dependencies(cls) -> None:
        import boto3  # noqa: F401

    @classmethod
    def get_config_types(cls) -> tuple[type[BaseModel], ...]:
        return (StagedS3FileSource,)

    @_map_staged_s3_errors
    def _initialize(self):
        coords = _coordinates_for(self._staged_source, self._staging_coords)
        self._client = get_staging_client(coords)

    def _finalize(self):
        if self._client is not None:
            self._client.close()
            self._client = None

    @property
    def _s3_client(self) -> S3Client:
        if self._client is None:
            raise RuntimeError("StagedS3SourceProcessor not initialized")
        return self._client

    @_map_staged_s3_errors
    def _list_document_ids(self) -> Iterator[StagedS3FileIdentifier]:
        source = self._staged_source
        response = self._s3_client.head_object(Bucket=source.bucket, Key=source.key)
        yield StagedS3FileIdentifier(
            key=source.key,
            size=response.get("ContentLength"),
            last_modified=response.get("LastModified"),
        )

    @_map_staged_s3_errors
    def _fetch_document_by_id(
        self,
        identifier: StagedS3FileIdentifier,
        *,
        max_file_size: int | None = None,
    ) -> DocumentStream:
        limit = normalize_max_file_size(max_file_size)
        if (
            limit is not None
            and identifier.size is not None
            and identifier.size > limit
        ):
            raise SourceLimitExceededError(
                f"Source '{identifier.key}' exceeds max_file_size={limit} bytes"
            )

        source = self._staged_source
        buffer = BytesIO()
        try:
            self._s3_client.download_fileobj(
                Bucket=source.bucket, Key=identifier.key, Fileobj=buffer
            )
        except Exception:
            _log.warning(
                "Failed to download staged object s3://%s/%s",
                source.bucket,
                identifier.key,
                exc_info=True,
            )
            raise
        buffer.seek(0)
        return DocumentStream(name=source.filename, stream=buffer)

    def _fetch_documents(
        self, *, max_file_size: int | None = None
    ) -> Iterator[DocumentStream]:
        for identifier in self._list_document_ids():
            yield self._fetch_document_by_id(identifier, max_file_size=max_file_size)

    @override
    def _make_document_ref(
        self, identifier: StagedS3FileIdentifier, source_index: int
    ) -> SourceDocumentRef[StagedS3FileIdentifier]:
        return SourceDocumentRef(
            id=identifier,
            source_index=source_index,
            source_uri=f"s3://{self._staged_source.bucket}/{identifier.key}",
            filename=self._staged_source.filename,
        )

    def _count_documents(self) -> int:
        return 1
