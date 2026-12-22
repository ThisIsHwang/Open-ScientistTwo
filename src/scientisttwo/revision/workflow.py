"""Separate existing-paper entry point, with the original ScholarPeer schedule."""
from pathlib import Path
from types import SimpleNamespace

from ..live.adapters import implementation_identity
from ..live.output_contracts import AgentOutputError
from ..research.live_pilot_cli import locked_store
from ..research.paper import MetaVerdict, PAPER_PROMPTS
from ..research.reviews import validate_live_review_scale
from ..research.scholarpeer.search import ScholarSearch
from ..research.scholarpeer.workflow import CALLS, run_review
from ..store import IntegrityError, canonical, digest, file_digest
from .ledger import Ledger, guarded_transport, publish, write
from .stages import compile_once, experiment_cycle, revise, visible


def bind(store, inputs, resume_with_fix):
    identity = dict(protocol="existing-paper-v1", project=inputs.identity, threshold=8)
    if store.verify():
        raise IntegrityError("Damaged revision ledger")
    if not store.get("revision/input"):
        if store.db.execute("SELECT 1 FROM metadata LIMIT 1").fetchone():
            raise IntegrityError("Use a fresh directory for an existing-paper run")
        store.set("revision/input", store.put_json(identity))
    if store.json(store.get("revision/input")) != identity:
        raise IntegrityError("Project, protocol or budget changed on resume")
    files = implementation_identity()
    files.update({"revision/" + p.name: file_digest(p) for p in Path(__file__).parent.glob("*.py")})
    versions = store.get("revision/versions", [])
    if not versions or store.json(versions[-1]) != files:
        if versions and not resume_with_fix:
            raise IntegrityError("Source changed. Use the previous version or an explicit --resume-with-fix.")
        store.set("revision/versions", versions + [store.put_json(files)])


def review_submission(ledger, folder, key, tex, pdf):
    job = ledger.config.job(tex)
    paper = SimpleNamespace(title=job.title, abstract=SimpleNamespace(text=job.abstract))
    binding = dict(tex=digest(tex.encode()), pdf=digest(pdf), submission=digest(canonical(job)))
    ref = ledger.store.put_json(binding, "existing-submission")

    def validate(review):
        if validate_live_review_scale(review) or not 1 <= review.score <= 10:
            raise AgentOutputError("ScholarPeer requires a score out of 10")

    with locked_store(folder / "search") as searches:
        if searches.verify():
            raise IntegrityError("Damaged search cache")

        def evaluate(replay):
            search = ScholarSearch(searches, job.cutoff_date, replay=replay, allow_network=not replay,
                                   remaining=ledger.budget.remaining, provider=job.search_provider,
                                   transport=guarded_transport if ledger.config.free_index_only else None,
                                   max_requests=200)
            return run_review(key, job, paper, tex, search, ledger.ask, validate, ref)[1]

        trace = evaluate(False)
        count = len(ledger.budget.summary())
        ledger.replay = True
        try:
            if evaluate(True) != trace or len(trace["calls"]) != CALLS or len(ledger.budget.summary()) != count:
                raise IntegrityError("ScholarPeer review did not replay exactly")
        finally:
            ledger.replay = False
    ledger.store.set(key + "/scholarpeer", ledger.store.put_json(trace))
    publish(folder / "scholarpeer.json", canonical(trace))
    verdict = ledger.ask(key + "/meta", "paper_meta", dict(
        instruction=PAPER_PROMPTS["paper_meta"], manuscript=dict(title=job.title, abstract=job.abstract,
                                                                 format="existing LaTeX", **binding),
        review=trace["review"], scholarpeer_ref=ledger.store.put_json(trace),
        authoritative_manuscript=dict(latex=tex, binding=binding)), MetaVerdict)
    return dict(binding=binding, review=trace["review"], meta=verdict.model_dump(),
                offline_replay=True, calls=CALLS, synthetic=ledger.backend.synthetic)


def run(store, inputs, backend, worker, *, resume_with_fix=False):
    bind(store, inputs, resume_with_fix)
    ledger = Ledger(store, inputs.config, backend)
    history = []
    scores = []
    tex = inputs.tex
    pdf = compile_once(ledger, worker, tex)
    index = 0
    while True:
        inputs.check()
        key = f"round-{index:03d}"
        folder = store.root / key
        if folder.is_symlink():
            raise IntegrityError("Invalid round directory")
        folder.mkdir(exist_ok=True)
        publish(folder / "manuscript.tex", tex.encode())
        publish(folder / "manuscript.pdf", pdf)
        identity = "reviewed/" + digest(visible(tex).encode())
        if store.get(identity) not in (None, key):
            raise IntegrityError("Cannot rescore a prior submission")
        store.set(identity, key)
        report_key = key + "/verdict"
        if store.get(report_key):
            record = store.json(store.get(report_key))
        else:
            record = review_submission(ledger, folder, key, tex, pdf)
            store.set(report_key, store.put_json(record))
        if (record["binding"]["tex"] != digest(tex.encode()) or record["binding"]["pdf"] != digest(pdf)
                or record["synthetic"] != backend.synthetic or not record["offline_replay"]
                or record["review"]["score_scale"] != 10 or record["calls"] != CALLS):
            raise IntegrityError("Review does not match the submitted artifacts")
        publish(folder / "review.json", canonical(record))
        trace = store.json(store.get(key + "/scholarpeer"))
        if trace["review"] != record["review"]:
            raise IntegrityError("ScholarPeer verdict changed")
        publish(folder / "scholarpeer.json", canonical(trace))
        scores.append(dict(round=index, score=record["review"]["score"], meta=record["meta"]["decision"],
                           **record["binding"]))
        write(store.root / "scores.json", scores)
        if scores[-1]["score"] >= 8:
            ledger.status("fixture_complete" if backend.synthetic else "threshold_reached", scores=scores)
            return scores
        next_key = key + "/revision"
        if not store.get(next_key):
            evidence, limits = experiment_cycle(ledger, inputs, worker, folder, key, tex, record["review"],
                                                record["meta"], history)
            new_tex, new_pdf = revise(ledger, inputs, worker, folder, key, tex, record["review"],
                                      record["meta"], evidence, limits)
            if digest(pdf) == digest(new_pdf):
                raise IntegrityError("Unchanged PDF")
            checkpoint = dict(source=store.put(new_tex.encode(), "tex"), pdf=store.put(new_pdf, "pdf"),
                              evidence=store.put_json(evidence), verdict=store.get(report_key))
            store.set(next_key, store.put_json(checkpoint))
        checkpoint = store.json(store.get(next_key))
        if checkpoint["verdict"] != store.get(report_key):
            raise IntegrityError("Revision parent changed")
        history.extend(dict(id=item["id"], question=item["question"], valid=item["valid"])
                       for item in store.json(checkpoint["evidence"]))
        tex = store.read(checkpoint["source"]).decode()
        pdf = store.read(checkpoint["pdf"])
        index += 1
