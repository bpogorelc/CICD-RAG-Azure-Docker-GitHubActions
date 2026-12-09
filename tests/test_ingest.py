import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from azure.core.exceptions import HttpResponseError, ResourceNotFoundError

from wine_rag import index_schema
from wine_rag.config import Settings
from wine_rag.wine_data import EMBEDDING_TEXT_VERSION

REPO_ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("ingest", REPO_ROOT / "scripts" / "ingest_hybrid_index.py")
ingest = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ingest)

SETTINGS = Settings.from_env({"EMBEDDING_DEPLOYMENT": "test-embedding", "EMBEDDING_DIMENSIONS": "4",
                              "HYBRID_SEARCH_INDEX_NAME": "wines-test"})


def ok(key):
    return SimpleNamespace(key=key, succeeded=True, status_code=201, error_message=None)


def failed(key, status):
    return SimpleNamespace(key=key, succeeded=False, status_code=status, error_message="boom")


@pytest.fixture
def small_csv(tmp_path):
    path = tmp_path / "wines.csv"
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["", "name", "grape", "region", "variety", "rating", "notes"])
        for i in range(7):
            writer.writerow([i, f"Producer {i} Pinot Noir 2016", "", "Willamette Valley, Oregon", "Red Wine",
                             "90.0", "Cherry."])
    return path


def make_args(csv_path, tmp_path, **overrides):
    values = dict(csv=csv_path, index=None, limit=None, batch_size=3, reset_checkpoint=False, dry_run=False,
                  create_only=False, checkpoint=tmp_path / "checkpoint.json")
    values.update(overrides)
    return SimpleNamespace(**values)


def missing_index_client():
    client = MagicMock()
    client.get_index.side_effect = ResourceNotFoundError("not found")
    return client


def uploading_search_client():
    client = MagicMock()
    client.merge_or_upload_documents.side_effect = lambda documents: [ok(d["id"]) for d in documents]
    return client


def test_creates_index_and_uploads_in_batches(small_csv, tmp_path, fake_embedder):
    index_client, search_client = missing_index_client(), uploading_search_client()

    summary = ingest.run(make_args(small_csv, tmp_path), SETTINGS, index_client=index_client,
                         search_client=search_client, embedder=fake_embedder, sleep=lambda s: None)

    created = index_client.create_index.call_args.args[0]
    assert created.name == "wines-test"
    vector_field = next(fld for fld in created.fields if fld.name == "content_vector")
    assert vector_field.vector_search_dimensions == 4
    assert [len(c) for c in fake_embedder.calls] == [3, 3, 1]
    assert fake_embedder.calls[0][0].startswith("Wine: Producer 0 Pinot Noir 2016\nGrape: Pinot Noir")
    uploaded = [d for call in search_client.merge_or_upload_documents.call_args_list for d in call.kwargs["documents"]]
    assert [d["id"] for d in uploaded] == [str(i) for i in range(7)]
    assert all(len(d["content_vector"]) == 4 for d in uploaded)
    assert summary["uploaded"] == 7 and summary["failed"] == 0 and summary["index_created"] is True


def test_limit_selects_first_rows(small_csv, tmp_path, fake_embedder):
    search_client = uploading_search_client()
    summary = ingest.run(make_args(small_csv, tmp_path, limit=4), SETTINGS, index_client=missing_index_client(),
                         search_client=search_client, embedder=fake_embedder, sleep=lambda s: None)
    assert summary["wines"] == 4 and summary["uploaded"] == 4


def test_resume_skips_ids_in_checkpoint(small_csv, tmp_path, fake_embedder):
    args = make_args(small_csv, tmp_path)
    search_client = MagicMock()
    calls = {"n": 0}

    def flaky(documents):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt  # simulate the process being stopped mid-run
        return [ok(d["id"]) for d in documents]

    search_client.merge_or_upload_documents.side_effect = flaky
    with pytest.raises(KeyboardInterrupt):
        ingest.run(args, SETTINGS, index_client=missing_index_client(), search_client=search_client,
                   embedder=fake_embedder, sleep=lambda s: None)
    assert json.loads(args.checkpoint.read_text())["done_ids"] == ["0", "1", "2"]

    existing = MagicMock()
    existing.get_index.return_value = index_schema.build_index("wines-test", "test-embedding", 4,
                                                               EMBEDDING_TEXT_VERSION)
    fake_embedder.calls.clear()
    summary = ingest.run(args, SETTINGS, index_client=existing, search_client=uploading_search_client(),
                         embedder=fake_embedder, sleep=lambda s: None)
    assert summary["skipped_from_checkpoint"] == 3 and summary["uploaded"] == 4
    assert summary["index_created"] is False
    existing.create_index.assert_not_called()
    assert sum(len(c) for c in fake_embedder.calls) == 4  # nothing re-embedded


def test_checkpoint_with_other_embedding_settings_is_refused(small_csv, tmp_path, fake_embedder):
    args = make_args(small_csv, tmp_path, limit=1)
    ingest.run(args, SETTINGS, index_client=missing_index_client(), search_client=uploading_search_client(),
               embedder=fake_embedder, sleep=lambda s: None)
    other = Settings.from_env({"EMBEDDING_DEPLOYMENT": "other-model", "EMBEDDING_DIMENSIONS": "4",
                               "HYBRID_SEARCH_INDEX_NAME": "wines-test"})
    with pytest.raises(ingest.IngestError, match="embedding_deployment"):
        ingest.run(args, other, index_client=missing_index_client(), search_client=uploading_search_client(),
                   embedder=fake_embedder, sleep=lambda s: None)


def test_existing_legacy_index_is_never_modified(small_csv, tmp_path, fake_embedder):
    legacy = MagicMock()
    legacy.get_index.return_value = SimpleNamespace(name="demo-index", description=None, fields=[
        SimpleNamespace(name=n, vector_search_dimensions=None)
        for n in ["id", "name", "grape", "region", "variety", "rating", "notes", "content"]
    ])
    search_client = uploading_search_client()
    with pytest.raises(ingest.IngestError, match="missing field 'content_vector'"):
        ingest.run(make_args(small_csv, tmp_path, index="demo-index"), SETTINGS, index_client=legacy,
                   search_client=search_client, embedder=fake_embedder, sleep=lambda s: None)
    legacy.create_index.assert_not_called()
    legacy.create_or_update_index.assert_not_called()
    legacy.delete_index.assert_not_called()
    search_client.merge_or_upload_documents.assert_not_called()
    assert fake_embedder.calls == []


def test_dimension_mismatch_with_existing_index_is_refused():
    existing = index_schema.build_index("wines-test", "test-embedding", 1536, EMBEDDING_TEXT_VERSION)
    problems = index_schema.compatibility_problems(existing, "test-embedding", 4, EMBEDDING_TEXT_VERSION)
    assert any("1536 dimensions" in p for p in problems)


def test_transient_failures_are_retried():
    client = MagicMock()
    throttled = HttpResponseError(message="throttled")
    throttled.status_code = 503
    client.merge_or_upload_documents.side_effect = [
        throttled,                                    # whole request fails
        [ok("1"), failed("2", 429), failed("3", 400)],  # per-document results
        [ok("2")],                                    # retry of the throttled document only
    ]
    docs = [{"id": "1"}, {"id": "2"}, {"id": "3"}]
    succeeded, bad = ingest.upload_documents(client, docs, sleep=lambda s: None)
    assert succeeded == {"1", "2"}
    assert set(bad) == {"3"}
    assert client.merge_or_upload_documents.call_args_list[-1].kwargs["documents"] == [{"id": "2"}]


def test_create_only_embeds_and_uploads_nothing(small_csv, tmp_path, fake_embedder):
    index_client, search_client = missing_index_client(), uploading_search_client()
    summary = ingest.run(make_args(small_csv, tmp_path, create_only=True), SETTINGS, index_client=index_client,
                         search_client=search_client, embedder=fake_embedder, sleep=lambda s: None)
    assert summary["index_created"] is True
    index_client.create_index.assert_called_once()
    assert fake_embedder.calls == []
    search_client.merge_or_upload_documents.assert_not_called()


def test_dry_run_makes_no_calls(small_csv, tmp_path):
    summary = ingest.run(make_args(small_csv, tmp_path, dry_run=True), SETTINGS)
    assert summary["wines"] == 7 and summary["with_grape"] == 7
    assert not (tmp_path / "checkpoint.json").exists()


def test_cli_rejects_bad_limit():
    with pytest.raises(SystemExit):
        ingest.parse_args(["--limit", "0"])
