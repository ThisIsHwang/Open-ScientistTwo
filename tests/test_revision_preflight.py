"""Quota preflights precede durable search admission, including on retries."""

from contextlib import closing
from unittest.mock import Mock, call

import pytest

from scientisttwo.research import literature
from scientisttwo.research.index_transport import OPENALEX, SEMANTIC_SCHOLAR
from scientisttwo.research.scholarpeer.search import ScholarSearch
from scientisttwo.revision import ledger
from scientisttwo.store import Store

URL = OPENALEX + "?search=example"
COUNT = "research/literature/request_count"


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "check_allowance", Mock())
    monkeypatch.setattr(ledger, "public_transport", Mock())
    monkeypatch.setattr(literature.time, "sleep", lambda _: None)
    with closing(Store(tmp_path)) as store:
        yield store


def client(store):
    config = literature.LiteratureConfig(providers=["openalex_s2"])
    return literature._Requests(store, config, ledger.guarded_transport)


def test_denied_before_search_can_resume_and_replay_without_duplicate_checks(store):
    ledger.check_allowance.side_effect = [RuntimeError("quota"), None]
    ledger.public_transport.side_effect = [
        literature.HTTPResponse(200, b'{"results":[]}'),
        literature.HTTPResponse(200, b'{"data":[]}'),
    ]

    def search(replay=False):
        run = ScholarSearch(store, "2025-06-03", provider="openalex_s2", replay=replay,
                            allow_network=not replay, transport=ledger.guarded_transport)
        return run._one("example", None, 1)

    with pytest.raises(RuntimeError, match="quota"):
        search()
    ledger.public_transport.assert_not_called()
    assert not store.db.execute("SELECT 1 FROM metadata").fetchone()
    with pytest.raises(ValueError, match="Missing frozen"):
        search(replay=True)
    assert search() == search() == search(replay=True) == []
    assert store.get(COUNT) == 2
    assert ledger.check_allowance.call_count == 2
    assert [c.args[0].partition("?")[0] for c in ledger.public_transport.call_args_list] == [
        OPENALEX, SEMANTIC_SCHOLAR
    ]


def test_denied_retry_preserves_only_unspent_attempt_after_definitive_response(store):
    ledger.check_allowance.side_effect = [None, RuntimeError("quota"), None]
    ledger.public_transport.side_effect = [
        literature.HTTPResponse(429, b""), literature.HTTPResponse(503, b"")
    ]
    with pytest.raises(RuntimeError, match="quota"):
        client(store).get(URL)
    assert store.get(COUNT) == ledger.public_transport.call_count == 1
    receipt = client(store).get(URL)
    assert (receipt["attempts"], receipt["http_status"]) == (2, 503)
    assert client(store).get(URL) == receipt
    assert store.get(COUNT) == ledger.public_transport.call_count == 2
    assert ledger.check_allowance.call_count == 3


@pytest.mark.parametrize("error", [RuntimeError("interrupted"), TimeoutError()])
def test_unconfirmed_search_is_never_reauthorized_on_resume(store, error):
    ledger.check_allowance.side_effect = [None, RuntimeError("quota")]
    ledger.public_transport.side_effect = error
    with pytest.raises(RuntimeError, match="quota|interrupted"):
        client(store).get(URL)
    checked = ledger.check_allowance.call_count
    assert client(store).get(URL)["status"] == "unknown_completion"
    assert ledger.check_allowance.call_count == checked
    assert store.get(COUNT) == ledger.public_transport.call_count == 1


def test_dynamic_mock_transport_does_not_opt_into_preflight(store):
    send = Mock(return_value=literature.HTTPResponse(200, b"{}"))
    config = literature.LiteratureConfig(providers=["openalex_s2"])
    literature._Requests(store, config, send).get(URL)
    assert send.mock_calls == [
        call(URL, timeout=config.request_timeout_seconds, max_bytes=config.max_document_bytes)
    ]
