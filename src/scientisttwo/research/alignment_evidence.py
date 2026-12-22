"""Share the Writer's frozen non-final provenance with the code auditor."""

from ..integrations.paperorchestra.controller_writer import authoritative_evidence_inventory
from ..integrations.paperorchestra.writer_context import verify_context_method_fact
from ..store import IntegrityError, canonical


def alignment_evidence(store, ledger):
    if ledger.get("includes_final") is not False:
        raise IntegrityError("Final scoring data cannot enter alignment review")
    fact = ledger["entries"].get("method:writer_context")
    context = {}
    if fact is not None:
        verify_context_method_fact(store, fact, ledger["observations"])
        context = store.json(fact["evidence_ref"])
    return {
        "evidence_inventory": authoritative_evidence_inventory(ledger),
        "method_protocol_context": context,
        "research_history": ledger.get("research_history", {}).get("entries", {}),
        "evidence_scope": (
            "Check the frozen inventory, original protocols, execution_and_source and history alongside "
            "the selected implementation. Inspect training_executions receipts separately from evaluator "
            "elapsed time and optional paired timing_refs. A recorded hash identifies a file or tree, "
            "but does not establish the contents of omitted code. History records support only the "
            "recorded decisions, hypotheses and linked measurements. Do not infer unseen cell scores "
            "from means or treat derived statistics as independent verification. Flag any unsupported claim."
        ),
    }


def verify_alignment_evidence(store, ledger, sent, *, required=False):
    if required or "evidence_scope" in sent:
        expected = alignment_evidence(store, ledger)
        if canonical({k: sent.get(k) for k in expected}) != canonical(expected):
            raise IntegrityError("Alignment evidence differs from the frozen Writer context")
