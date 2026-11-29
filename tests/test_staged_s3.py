"""Tests for the S3 staging backend of the RQ orchestrator."""

import base64
import json
from datetime import datetime, timedelta, timezone
from io import BytesIO
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError

from docling.datamodel.base_models import DocumentStream
from docling.datamodel.service.targets import InBodyTarget

from docling_jobkit.connectors.staging import (
    S3StagingCoordinates,
    StagedS3FileIdentifier,
    StagedS3FileSource,
    StagedS3SourceProcessor,
    delete_staged_prefix,
    delete_staged_sources,
    list_staged_task_groups,
    staged_object_key,
    staged_task_prefix,
    upload_staged_document,
)
from docling_jobkit.convert.source_expansion import expand_task_sources
from docling_jobkit.datamodel.task import Task
from docling_jobkit.orchestrators.rq.orchestrator import (
    RQOrchestrator,
    RQOrchestratorConfig,
)
from docling_jobkit.orchestrators.rq.worker import (
    _delete_staged_sources,
    _prepare_convert_sources,
)


def _staging_coords(**overrides: Any) -> S3StagingCoordinates:
    defaults: dict[str, Any] = {
        "endpoint": "127.0.0.1:9000",
        "verify_ssl": False,
        "access_key": "minioadmin",
        "secret_key": "minioadmin",
        "bucket": "staging-bucket",
        "key_prefix": "staging/",
    }
    defaults.update(overrides)
    return S3StagingCoordinates(**defaults)


# ---------------------------------------------------------------- key layout


def test_staged_object_key_layout():
    assert (
        staged_object_key("staging/", "task-1", 0, "folder/doc.pdf")
        == "staging/task-1/0/doc.pdf"
    )


def test_staged_object_key_without_prefix():
    assert staged_object_key("", "task-1", 2, "doc.pdf") == "task-1/2/doc.pdf"


def test_staged_task_prefix():
    assert staged_task_prefix("staging/", "task-1") == "staging/task-1/"
    assert staged_task_prefix("", "task-1") == "task-1/"


# ------------------------------------------------------------- staging I/O


def test_upload_staged_document_returns_reference():
    client = MagicMock()
    coords = _staging_coords()
    data = b"pdf-bytes"

    ref = upload_staged_document(client, coords, "task-1", 3, "doc.pdf", data)

    client.upload_fileobj.assert_called_once()
    args, kwargs = client.upload_fileobj.call_args
    assert kwargs["Bucket"] == "staging-bucket"
    assert kwargs["Key"] == "staging/task-1/3/doc.pdf"
    buffer = args[0]
    assert buffer.read() == data

    assert isinstance(ref, StagedS3FileSource)
    assert ref.bucket == "staging-bucket"
    assert ref.key == "staging/task-1/3/doc.pdf"
    assert ref.filename == "doc.pdf"
    # No credentials are ever embedded in the queue reference.
    assert "access_key" not in ref.model_dump()
    assert "secret_key" not in ref.model_dump()


def test_delete_staged_sources_is_best_effort():
    client = MagicMock()
    failing = StagedS3FileSource(bucket="b", key="k1", filename="a.pdf")
    working = StagedS3FileSource(bucket="b", key="k2", filename="b.pdf")
    client.delete_object.side_effect = [
        ClientError(
            error_response={"Error": {"Code": "AccessDenied", "Message": "no"}},
            operation_name="DeleteObject",
        ),
        None,
    ]

    # Must not raise even though the first delete failed.
    delete_staged_sources(client, [failing, working])

    assert client.delete_object.call_count == 2


def test_delete_staged_prefix_deletes_all_task_objects():
    client = MagicMock()
    client.get_paginator.return_value.paginate.return_value = [
        {"Contents": [{"Key": "staging/task-1/0/a.pdf"}]},
        {
            "Contents": [
                {"Key": "staging/task-1/1/b.pdf"},
                {"Key": "staging/task-1/2/c.pdf"},
            ]
        },
    ]

    delete_staged_prefix(client, _staging_coords(), "task-1")

    deleted_keys: list[str] = []
    for call in client.delete_objects.call_args_list:
        deleted_keys.extend(obj["Key"] for obj in call.kwargs["Delete"]["Objects"])
    assert deleted_keys == [
        "staging/task-1/0/a.pdf",
        "staging/task-1/1/b.pdf",
        "staging/task-1/2/c.pdf",
    ]


def test_list_staged_task_groups_returns_ids_and_age():
    client = MagicMock()
    old = datetime(2026, 1, 1, tzinfo=timezone.utc)
    new = datetime.now(timezone.utc)

    def paginate(Bucket, Prefix, Delimiter=None):
        del Bucket
        if Delimiter == "/":
            return [
                {
                    "CommonPrefixes": [
                        {"Prefix": "staging/task-old/"},
                        {"Prefix": "staging/task-new/"},
                    ]
                }
            ]
        if Prefix == "staging/task-old/":
            return [{"Contents": [{"LastModified": old}]}]
        if Prefix == "staging/task-new/":
            return [{"Contents": [{"LastModified": new}]}]
        return []

    client.get_paginator.return_value.paginate.side_effect = paginate

    groups = dict(list_staged_task_groups(client, _staging_coords()))

    assert set(groups) == {"task-old", "task-new"}
    assert groups["task-old"] == old
    assert groups["task-new"] == new


# ------------------------------------------------- staged source processor


def _staged_ref() -> StagedS3FileSource:
    return StagedS3FileSource(
        bucket="staging-bucket",
        key="staging/task-1/0/doc.pdf",
        filename="doc.pdf",
        endpoint="127.0.0.1:9000",
        verify_ssl=False,
    )


def test_staged_processor_fetch_document():
    processor = StagedS3SourceProcessor(_staged_ref(), staging_coords=_staging_coords())
    processor._client = MagicMock()
    processor._client.download_fileobj.side_effect = lambda **kwargs: kwargs[
        "Fileobj"
    ].write(b"pdf-bytes")

    doc = processor._fetch_document_by_id(
        StagedS3FileIdentifier(key="staging/task-1/0/doc.pdf", size=9)
    )

    assert isinstance(doc, DocumentStream)
    assert doc.name == "doc.pdf"
    assert doc.stream.read() == b"pdf-bytes"
    _, kwargs = processor._client.download_fileobj.call_args
    assert kwargs["Bucket"] == "staging-bucket"
    assert kwargs["Key"] == "staging/task-1/0/doc.pdf"


def test_staged_processor_rejects_oversized_document():
    processor = StagedS3SourceProcessor(_staged_ref())
    processor._client = MagicMock()

    from docling_jobkit.convert.materialization import SourceLimitExceededError

    with pytest.raises(SourceLimitExceededError, match="max_file_size=8"):
        processor._fetch_document_by_id(
            StagedS3FileIdentifier(key="k", size=9), max_file_size=8
        )

    processor._client.download_fileobj.assert_not_called()


def test_staged_processor_document_ref_uri():
    processor = StagedS3SourceProcessor(_staged_ref())
    ref = processor._make_document_ref(
        StagedS3FileIdentifier(key="staging/task-1/0/doc.pdf"), source_index=0
    )
    assert ref.source_uri == "s3://staging-bucket/staging/task-1/0/doc.pdf"
    assert ref.filename == "doc.pdf"


def test_staged_processor_count_documents():
    processor = StagedS3SourceProcessor(_staged_ref())
    assert processor._count_documents() == 1


# ------------------------------------------------------ task serialization


def test_task_roundtrip_preserves_staged_source():
    task = Task(
        task_id="task-1",
        sources=[_staged_ref()],
        target=InBodyTarget(),
    )
    task_data = task.model_dump(mode="json", serialize_as_any=True)
    rebuilt = Task.model_validate(task_data)
    assert type(rebuilt.sources[0]) is StagedS3FileSource
    # Queue records must not contain credentials.
    assert "access_key" not in json.dumps(task_data)
    assert "secret_key" not in json.dumps(task_data)


# --------------------------------------------------- orchestrator behaviour


def test_config_requires_staging_coords_for_s3_backend():
    with pytest.raises(ValueError, match="staging_s3_coords"):
        RQOrchestratorConfig(storage_backend="s3")


def test_config_accepts_s3_backend_with_coords():
    config = RQOrchestratorConfig(
        storage_backend="s3", staging_s3_coords=_staging_coords()
    )
    assert config.storage_backend == "s3"


@pytest.mark.asyncio
async def test_rq_enqueue_stages_document_stream_in_s3(
    monkeypatch: pytest.MonkeyPatch,
):
    config = RQOrchestratorConfig(
        storage_backend="s3", staging_s3_coords=_staging_coords()
    )
    orchestrator = RQOrchestrator(config=config)
    captured: dict[str, object] = {}

    class FakeQueue:
        def enqueue(self, *args, **kwargs):
            captured["kwargs"] = kwargs

    async def _noop(*args, **kwargs):
        return None

    s3_client = MagicMock()
    monkeypatch.setattr(orchestrator, "_get_staging_client", lambda: s3_client)
    orchestrator._rq_queue = FakeQueue()
    monkeypatch.setattr(orchestrator, "init_task_tracking", _noop)
    monkeypatch.setattr(orchestrator, "_store_task_in_redis", _noop)

    doc = DocumentStream(name="doc.pdf", stream=BytesIO(b"pdf-bytes"))
    task = await orchestrator.enqueue(
        sources=[doc],
        convert_options=None,
        target=InBodyTarget(),
    )

    # The uploaded bytes must not be part of the queue payload.
    task_data = captured["kwargs"]["kwargs"]["task_data"]
    assert "base64_string" not in json.dumps(task_data)
    assert len(task.sources) == 1
    staged = task.sources[0]
    assert isinstance(staged, StagedS3FileSource)
    assert staged.key.startswith("staging/")
    assert staged.filename == "doc.pdf"
    s3_client.upload_fileobj.assert_called_once()


@pytest.mark.asyncio
async def test_rq_enqueue_redis_backend_keeps_base64_payload(
    monkeypatch: pytest.MonkeyPatch,
):
    orchestrator = RQOrchestrator(config=RQOrchestratorConfig())
    captured: dict[str, object] = {}

    class FakeQueue:
        def enqueue(self, *args, **kwargs):
            captured["kwargs"] = kwargs

    async def _noop(*args, **kwargs):
        return None

    orchestrator._rq_queue = FakeQueue()
    monkeypatch.setattr(orchestrator, "init_task_tracking", _noop)
    monkeypatch.setattr(orchestrator, "_store_task_in_redis", _noop)

    doc = DocumentStream(name="doc.pdf", stream=BytesIO(b"pdf-bytes"))
    await orchestrator.enqueue(
        sources=[doc],
        convert_options=None,
        target=InBodyTarget(),
    )

    task_data = captured["kwargs"]["kwargs"]["task_data"]
    assert (
        task_data["sources"][0]["base64_string"]
        == base64.b64encode(b"pdf-bytes").decode()
    )


# --------------------------------------------------------- worker behaviour


def test_worker_delete_staged_sources_noop_on_redis_backend():
    config = RQOrchestratorConfig()
    task = Task(task_id="task-1", sources=[_staged_ref()], target=InBodyTarget())

    # Must not raise and must not touch any S3 client (backend is redis).
    _delete_staged_sources(config, task)


def test_worker_delete_staged_sources_on_s3_backend(
    monkeypatch: pytest.MonkeyPatch,
):
    config = RQOrchestratorConfig(
        storage_backend="s3", staging_s3_coords=_staging_coords()
    )
    task = Task(task_id="task-1", sources=[_staged_ref()], target=InBodyTarget())

    client = MagicMock()
    monkeypatch.setattr(
        "docling_jobkit.orchestrators.rq.worker.get_staging_client",
        lambda coords: client,
    )

    _delete_staged_sources(config, task)

    client.delete_object.assert_called_once_with(
        Bucket="staging-bucket", Key="staging/task-1/0/doc.pdf"
    )


def test_worker_delete_staged_sources_survives_client_errors(
    monkeypatch: pytest.MonkeyPatch,
):
    config = RQOrchestratorConfig(
        storage_backend="s3", staging_s3_coords=_staging_coords()
    )
    task = Task(task_id="task-1", sources=[_staged_ref()], target=InBodyTarget())

    def _boom(coords):
        raise RuntimeError("no connection")

    monkeypatch.setattr(
        "docling_jobkit.orchestrators.rq.worker.get_staging_client", _boom
    )

    _delete_staged_sources(config, task)


def test_prepare_convert_sources_passes_staging_coords(
    monkeypatch: pytest.MonkeyPatch,
):
    task = Task(task_id="task-1", sources=[_staged_ref()], target=InBodyTarget())
    seen_kwargs: list[dict[str, Any]] = []

    def fake_expand(task, **kwargs):
        seen_kwargs.append(kwargs)
        return [], None

    monkeypatch.setattr(
        "docling_jobkit.orchestrators.rq.worker.expand_task_sources", fake_expand
    )

    _prepare_convert_sources(task, staging_coords=_staging_coords())

    assert seen_kwargs == [
        {
            "max_file_size": None,
            "allow_external_plugins": False,
            "source_processor_kwargs": {"staging_coords": _staging_coords()},
        }
    ]


def test_prepare_convert_sources_without_staging_coords(
    monkeypatch: pytest.MonkeyPatch,
):
    task = Task(task_id="task-1", sources=[_staged_ref()], target=InBodyTarget())
    seen_kwargs: list[dict[str, Any]] = []

    def fake_expand(task, **kwargs):
        seen_kwargs.append(kwargs)
        return [], None

    monkeypatch.setattr(
        "docling_jobkit.orchestrators.rq.worker.expand_task_sources", fake_expand
    )

    _prepare_convert_sources(task)

    assert seen_kwargs == [
        {
            "max_file_size": None,
            "allow_external_plugins": False,
            "source_processor_kwargs": None,
        }
    ]


def test_expand_task_sources_materializes_staged_source():
    task = Task(
        task_id="task-1",
        sources=[_staged_ref()],
        target=InBodyTarget(),
    )

    class FakeClient:
        def head_object(self, Bucket, Key):
            del Bucket, Key
            return {"ContentLength": 9, "LastModified": datetime.now(timezone.utc)}

        def download_fileobj(self, Bucket, Key, Fileobj):
            del Bucket, Key
            Fileobj.write(b"pdf-bytes")

        def close(self):
            pass

    def _fake_initialize(self):
        self._client = FakeClient()

    with patch.object(StagedS3SourceProcessor, "_initialize", _fake_initialize):
        with patch.object(StagedS3SourceProcessor, "_finalize", lambda self: None):
            convert_sources, headers = expand_task_sources(
                task,
                source_processor_kwargs={"staging_coords": _staging_coords()},
            )

    assert headers is None
    assert len(convert_sources) == 1
    assert isinstance(convert_sources[0], DocumentStream)
    assert convert_sources[0].name == "doc.pdf"
    assert convert_sources[0].stream.read() == b"pdf-bytes"


# ----------------------------------------------------------- staging reaper


class FakeAsyncRedis:
    def __init__(self) -> None:
        self.data: dict[str, str] = {}
        self.published: list[tuple[str, str]] = []
        self.set_calls: list[tuple[str, int]] = []

    async def publish(self, channel: str, message: str) -> None:
        self.published.append((channel, message))

    async def scan(self, cursor: int = 0, match: str = "", count: int = 0):
        del match, count
        return 0, list(self.data.keys())

    async def get(self, key: str):
        return self.data.get(key)

    async def exists(self, key: str) -> bool:
        return key in self.data

    async def set(self, key: str, value: str, ex: int | None = None) -> None:
        self.data[key] = value
        self.set_calls.append((key, ex or 0))


class FakeJob:
    def __init__(self) -> None:
        self.deleted = False

    def delete(self) -> None:
        self.deleted = True


def _pending_task_payload(
    task_id: str, *, created_at: datetime, staged: bool = True
) -> str:
    sources = (
        [
            StagedS3FileSource(
                bucket="staging-bucket",
                key=f"staging/{task_id}/0/doc.pdf",
                filename="doc.pdf",
            ).model_dump()
        ]
        if staged
        else []
    )
    task = Task(
        task_id=task_id,
        sources=sources,  # type: ignore[list-item]
        target=InBodyTarget(),
        created_at=created_at,
    )
    data = task.model_dump(mode="json", serialize_as_any=True)
    data["task_status"] = "pending"
    return json.dumps(data)


@pytest.fixture
def s3_orchestrator(monkeypatch: pytest.MonkeyPatch) -> RQOrchestrator:
    config = RQOrchestratorConfig(
        storage_backend="s3",
        staging_s3_coords=_staging_coords(),
        staging_max_age_hours=36.0,
        staging_ttl_hours=48.0,
    )
    orchestrator = RQOrchestrator(config=config)
    orchestrator._async_redis_conn = FakeAsyncRedis()
    fake_job = FakeJob()
    monkeypatch.setattr(
        "docling_jobkit.orchestrators.rq.orchestrator.Job.fetch",
        lambda *args, **kwargs: fake_job,
    )
    staging_client = MagicMock()
    monkeypatch.setattr(
        orchestrator,
        "_get_staging_client",
        lambda: staging_client,
    )
    return orchestrator


@pytest.mark.asyncio
async def test_reaper_fails_stale_queued_task(
    s3_orchestrator: RQOrchestrator,
    monkeypatch: pytest.MonkeyPatch,
):
    redis_conn: FakeAsyncRedis = s3_orchestrator._async_redis_conn
    old = datetime.now(timezone.utc) - timedelta(hours=40)
    redis_conn.data["docling:tasks:task-old:metadata"] = _pending_task_payload(
        "task-old", created_at=old
    )
    fresh = datetime.now(timezone.utc) - timedelta(hours=1)
    redis_conn.data["docling:tasks:task-fresh:metadata"] = _pending_task_payload(
        "task-fresh", created_at=fresh
    )

    deleted_prefixes: list[str] = []
    monkeypatch.setattr(
        "docling_jobkit.orchestrators.rq.orchestrator.delete_staged_prefix",
        lambda client, coords, task_id: deleted_prefixes.append(task_id),
    )

    await s3_orchestrator._reap_stale_staged_tasks()

    # Stale task was deleted from S3 and marked FAILURE.
    assert deleted_prefixes == []
    updated = json.loads(redis_conn.data["docling:tasks:task-old:metadata"])
    assert updated["task_status"] == "failure"
    assert "staged too long" in updated["error_message"]
    assert len(redis_conn.published) == 1
    # Fresh task was left alone.
    fresh_data = json.loads(redis_conn.data["docling:tasks:task-fresh:metadata"])
    assert fresh_data["task_status"] == "pending"


@pytest.mark.asyncio
async def test_reaper_deletes_staged_sources_of_stale_task(
    s3_orchestrator: RQOrchestrator,
):
    redis_conn: FakeAsyncRedis = s3_orchestrator._async_redis_conn
    old = datetime.now(timezone.utc) - timedelta(hours=40)
    redis_conn.data["docling:tasks:task-old:metadata"] = _pending_task_payload(
        "task-old", created_at=old
    )

    client = s3_orchestrator._get_staging_client()
    await s3_orchestrator._reap_stale_task(
        json.loads(redis_conn.data["docling:tasks:task-old:metadata"])
    )

    client.delete_object.assert_called_once_with(
        Bucket="staging-bucket", Key="staging/task-old/0/doc.pdf"
    )


@pytest.mark.asyncio
async def test_reaper_ignores_completed_tasks(
    s3_orchestrator: RQOrchestrator,
):
    redis_conn: FakeAsyncRedis = s3_orchestrator._async_redis_conn
    old = datetime.now(timezone.utc) - timedelta(hours=40)
    payload = _pending_task_payload("task-old", created_at=old)
    data = json.loads(payload)
    data["task_status"] = "success"
    redis_conn.data["docling:tasks:task-old:metadata"] = json.dumps(data)

    await s3_orchestrator._reap_stale_staged_tasks()

    assert redis_conn.published == []
    assert (
        json.loads(redis_conn.data["docling:tasks:task-old:metadata"])["task_status"]
        == "success"
    )


@pytest.mark.asyncio
async def test_orphan_sweep_deletes_only_unknown_old_groups(
    s3_orchestrator: RQOrchestrator,
    monkeypatch: pytest.MonkeyPatch,
):
    redis_conn: FakeAsyncRedis = s3_orchestrator._async_redis_conn
    old = datetime.now(timezone.utc) - timedelta(hours=50)
    fresh = datetime.now(timezone.utc)
    redis_conn.data["docling:tasks:task-known:metadata"] = _pending_task_payload(
        "task-known", created_at=datetime.now(timezone.utc)
    )

    groups = [
        ("task-orphan", old),
        ("task-fresh", fresh),
        ("task-known", old),
    ]
    monkeypatch.setattr(
        "docling_jobkit.orchestrators.rq.orchestrator.list_staged_task_groups",
        lambda client, coords: groups,
    )

    deleted_prefixes: list[str] = []
    monkeypatch.setattr(
        "docling_jobkit.orchestrators.rq.orchestrator.delete_staged_prefix",
        lambda client, coords, task_id: deleted_prefixes.append(task_id),
    )

    await s3_orchestrator._sweep_orphaned_staging()

    assert deleted_prefixes == ["task-orphan"]


@pytest.mark.asyncio
async def test_task_metadata_ttl_covers_staging_lifetime(
    s3_orchestrator: RQOrchestrator,
):
    task = Task(task_id="task-1", target=InBodyTarget())
    await s3_orchestrator._store_task_in_redis(task)

    redis_conn: FakeAsyncRedis = s3_orchestrator._async_redis_conn
    (key, ttl) = redis_conn.set_calls[-1]
    assert key == "docling:tasks:task-1:metadata"
    # 48h staging TTL beats the default 4h results TTL.
    assert ttl == 48 * 3600


# ------------------------------------------------------- public URI mapping


def test_source_to_public_uri_for_staged_source():
    from docling_jobkit.datamodel.exportable_document import source_to_public_uri

    assert (
        source_to_public_uri(_staged_ref())
        == "s3://staging-bucket/staging/task-1/0/doc.pdf"
    )
