"""Public acquisition, isolation, provenance and offline score replay."""

from contextlib import closing
import socket

import pytest
from pydantic import ValidationError

from scientisttwo.live import download_sets as ds, public_data
from scientisttwo.live.audit import audit_live
from scientisttwo.research.contracts import DownloadTasks, paper_supplementary_schema
from scientisttwo.research.score_replay import matches
from scientisttwo.store import Store, IntegrityError, canonical, digest
from test_benchmark_grid import grid_config, runner_for

URL = "https://data.example.org/public.csv"
DATA = b"color,answer,extra\nred-source,0,private\nblue-source,1,private\n"
MAPPING = [{"source": "color", "destination": "X"}, {"source": "answer", "destination": "Y"}]


def source(**kwargs):
    return ds.Download(
        **{
            "url": URL,
            "train_cell": "left",
            "dataset": "Sample",
            "columns": MAPPING,
            "format": "csv",
            **kwargs,
        }
    )


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/hosts",
        "https://host:5555/file",
        "http://site.net",
        "https://user@site.net",
        URL + "?api_key=bad",
        URL + "\nheader",
    ],
)
def test_invalid_download_url(url):
    with pytest.raises(ValidationError):
        source(url=url)


@pytest.mark.parametrize(
    "ip",
    [
        "127.0.0.1",
        "::1",
        "169.254.169.254",
        "192.168.1.1",
        "224.0.0.1",
        "::ffff:127.0.0.1",
        "100.64.0.1",
        "10.0.0.1",
    ],
)
def test_reject_mixed_dns_before_connecting(ip, monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *a, **kw: [(2, 1, 6, "", ("1.1.1.1", 443)), (2, 1, 6, "", (ip, 443))],
    )
    with pytest.raises(ValueError, match="Non-public"):
        public_data.addresses("example.org")


def test_labeled_transfer_binds_source_and_replays_without_network(tmp_path, monkeypatch):
    cfg = grid_config(tmp_path)
    spec = source()
    calls = []

    def fetch(url, **kw):
        calls.append(url)
        return DATA

    monkeypatch.setattr(public_data, "download", fetch)
    with closing(Store(tmp_path / "run")) as store:
        runner = runner_for(store, cfg, monkeypatch)
        before = store.get("prepared/full")
        for _ in range(2):
            ds.acquire(store, runner.adapter, spec, runner.budget.remaining)
        assert calls == [URL]
        group = ds.resolve(store, spec.name)
        assert digest(DATA) in group.description
        path = store.root / "review-data" / spec.name
        assert (path / "public/test.csv").read_text() == "ID,X\n3,red-source\n4,blue-source\n"
        assert (path / "answers/labels.csv").read_text() == "ID,Y\n3,0\n4,1\n"
        monkeypatch.setattr(public_data, "download", lambda *a, **kw: pytest.fail("refetched"))
        key = "method/0/rebuttal/0/matched/1/review-set/" + spec.name
        candidate = runner.adapter.baseline()
        result = runner.execute(key, candidate, "rebuttal", seeds=[33])
        assert result.status == "success", result.reason
        assert store.get("prepared/full") == before
        with pytest.raises(IntegrityError):
            runner.execute(key, candidate, "full")
        protocol = store.json(result.protocol_ref)
        replay = runner.execute(
            "paper-recheck/" + digest(canonical(result)), candidate, "rebuttal", seeds=[33]
        )
        assert matches(cfg, result, replay, protocol=protocol, store=store)
        assert audit_live(store.root)["status"] == "pass"
        (path / "answers/labels.csv").write_text("tamper")
        assert audit_live(store.root)["status"] == "fail"
        with pytest.raises(ValueError):
            ds.resolve(store, spec.name)


@pytest.mark.parametrize("kind", ["tsv", "csv", "json", "jsonl"])
def test_external_train_and_validation_split(tmp_path, monkeypatch, kind):
    import json

    rows = [{"color": str(i), "answer": i % 2} for i in range(30)]
    if kind in ("csv", "tsv"):
        sep = "," if kind == "csv" else "\t"
        content = sep.join(rows[0]) + "\n" + "\n".join(sep.join(map(str, r.values())) for r in rows)
    else:
        content = json.dumps(rows) if kind == "json" else "\n".join(map(json.dumps, rows))
    spec = source(format=kind, train_cell=None)
    monkeypatch.setattr(public_data, "download", lambda *a, **kw: content.encode())
    with closing(Store(tmp_path / "run")) as store:
        runner = runner_for(store, grid_config(tmp_path), monkeypatch)
        ds.acquire(store, runner.adapter, spec, runner.budget.remaining)
        assert ds.resolve(store, spec.name)
        root = store.root / "review-data" / spec.name
        assert len((root / "public/train.csv").read_text().splitlines()) == 25
        assert len((root / "public/test.csv").read_text().splitlines()) == 7
        assert len((root / "answers/labels.csv").read_text().splitlines()) == 7


def test_bad_data_stays_unfulfilled_without_replacing_source(tmp_path, monkeypatch):
    with closing(Store(tmp_path / "run")) as store:
        runner = runner_for(store, grid_config(tmp_path), monkeypatch)
        spec = source()
        monkeypatch.setattr(public_data, "download", lambda *a, **kw: b"<html>failure</html>")
        ds.acquire(store, runner.adapter, spec, runner.budget.remaining)
        assert ds.resolve(store, spec.name) is None
        with pytest.raises(IntegrityError):
            ds.review_adapter(runner.adapter, spec.name, store)


def test_schema_and_download_id_binding(tmp_path):
    cfg = grid_config(tmp_path)
    assert paper_supplementary_schema(cfg.workflow, downloads=True) is DownloadTasks
    assert (
        paper_supplementary_schema(cfg.workflow, recorded_schema=DownloadTasks.model_json_schema())
        is DownloadTasks
    )
    spec = source()
    task = dict(
        id="t",
        concern_ids=["a"],
        purpose="test",
        seed_count=1,
        execution_kind="repeat",
        diagnostics=[dict(kind="metric", metric="accuracy")],
        download=spec.model_dump(),
    )
    from scientisttwo.backends import StructuredOutputCodec

    assert StructuredOutputCodec(DownloadTasks.model_json_schema()).wire_schema
    designs = DownloadTasks(plans=[task])
    assert ds.plan_fields(designs.plans[0])["review_set"] == spec.name
    with pytest.raises(ValidationError):
        DownloadTasks(plans=[dict(task, review_set="left")])


def test_download_planner_and_coder_replay(tmp_path, monkeypatch):
    from test_scientisttwo_v1 import make
    from scientisttwo.live.adapters import load_development

    cfg = grid_config(tmp_path)
    ctrl, store, _ = make(tmp_path / "planner", rebuttal=True)
    try:
        ctrl.allow_network_literature = True
        ctrl.adapter = load_development(cfg.native, cfg.development)
        ctrl.config = ctrl.config.model_copy(update={"development": cfg.development})
        spec = source()
        monkeypatch.setattr(public_data, "download", lambda *a, **kw: DATA)
        ds.acquire(store, ctrl.adapter, spec, lambda: 90)
        key = "method/0/rebuttal/0"
        best = {
            "candidate": {
                "command": ["python", "train.py"],
                "description": "Frozen",
                "files": [{"path": "train.py", "content": "pass"}],
            }
        }
        parent = {
            **best["candidate"],
            "new_files": [],
            "parent_source_ref": "artifacts/" + "a" * 64 + ".json",
        }
        monkeypatch.setattr(ctrl, "parent_input", lambda _: (None, None, None, parent))
        seen = []

        def respond(role, inputs):
            seen.append(role)
            if role == "rebuttal_planner":
                assert inputs["action_contract"]["downloads"]["target"] == "Y"
                return dict(
                    plans=[
                        dict(
                            id="transfer",
                            concern_ids=["question"],
                            purpose="Evaluate transfer",
                            seed_count=1,
                            execution_kind="repeat",
                            download=spec.model_dump(),
                            diagnostics=[dict(kind="metric", metric="accuracy")],
                        )
                    ]
                )
            assert inputs["review_evaluation"]["data_source"] == URL
            assert "answers" not in inputs["review_evaluation"]
            return dict(
                action="ReuseSnapshot",
                parent_source_ref=parent["parent_source_ref"],
                command=parent["command"],
                seeds=[123],
                description="Frozen",
            )

        ctrl.backend.responder = respond
        for _ in range(2):
            contract = {
                **ctrl.supplementary_contract([123]),
                "review_sets": ctrl.adapter.grid.review_catalog(),
            }
            inp = dict(
                action_contract=contract,
                concerns=[dict(id="question", review_key=key, text="Transfer?")],
            )
            result = ctrl.research_supplementary_plans(key, best, inp, [123], contract["metrics"])
            assert result.plans[0].review_set == spec.name
            assert spec.name in inp["action_contract"]["review_sets"]
            assert (
                spec.name
                not in store.json(store.get("raw_request/" + key + "/plans"))["inputs"][
                    "action_contract"
                ]["review_sets"]
            )
        assert seen == ["rebuttal_planner", "rebuttal_coder"]
    finally:
        store.close()


def test_separate_training_url_and_transient_retry(tmp_path, monkeypatch):
    spec = source(train_cell=None, train_url=URL + ".train")
    seen = []

    def fetch(url, **kw):
        seen.append(url)
        if len(seen) <= 3:
            raise TimeoutError
        return DATA if url == URL else DATA.replace(b"source", b"train")

    monkeypatch.setattr(public_data, "download", fetch)
    with closing(Store(tmp_path / "run")) as store:
        runner = runner_for(store, grid_config(tmp_path), monkeypatch)
        ds.acquire(store, runner.adapter, spec, runner.budget.remaining)
        assert seen == [URL] * 4 + [spec.train_url]
        assert ds.resolve(store, spec.name)
        path = store.root / "review-data" / spec.name / "public"
        assert "red-train" in (path / "train.csv").read_text()
        assert "red-source" in (path / "test.csv").read_text()


def test_redirect_cannot_change_to_local_resource(monkeypatch):
    from unittest.mock import MagicMock

    client = MagicMock()
    response = client.getresponse.return_value.__enter__.return_value
    response.status = 302
    response.getheader.return_value = "file:///private/sample.csv"
    monkeypatch.setattr(public_data.http.client, "HTTPSConnection", lambda *a, **kw: client)
    monkeypatch.setattr(public_data, "connect", lambda *a: MagicMock())
    with pytest.raises(ValueError):
        public_data.download(URL, seconds=5)
    assert client.request.call_count == 1
