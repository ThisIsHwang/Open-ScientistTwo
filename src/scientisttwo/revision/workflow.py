"""Separate existing-paper entry point, with the original ScholarPeer schedule."""
from contextlib import contextmanager, nullcontext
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


def sources():
    files = implementation_identity()
    files.update({"revision/" + p.name: file_digest(p) for p in Path(__file__).parent.glob("*.py")})
    return files


@contextmanager
def offline(ledger):
    previous = ledger.replay
    ledger.replay = True
    try:
        yield
    finally:
        ledger.replay = previous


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
    files = sources()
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

    frozen = ledger.store.get(key + "/scholarpeer")
    search_dir = folder / "search"
    if search_dir.is_symlink() or (search_dir / "campaign.sqlite").is_symlink():
        raise IntegrityError("Invalid search directory")
    if ledger.replay and not frozen:
        raise IntegrityError("Missing review trace")
    if frozen and not (search_dir / "campaign.sqlite").is_file():
        raise IntegrityError("Missing search checkpoint")
    with locked_store(search_dir) as searches:
        if searches.verify():
            raise IntegrityError("Damaged search cache")

        def evaluate(replay):
            search = ScholarSearch(searches, job.cutoff_date, replay=replay, allow_network=not replay,
                                   remaining=None if replay else ledger.budget.remaining, provider=job.search_provider,
                                   transport=guarded_transport if ledger.config.free_index_only else None,
                                   max_requests=200)
            return run_review(key, job, paper, tex, search, ledger.ask, validate, ref)[1]

        # A crash after review and before meta-review must not cause fresh
        # search requests or a second opinion on an unchanged submission.
        trace = ledger.store.json(frozen) if frozen else evaluate(False)
        count = len(ledger.budget.summary())
        with offline(ledger):
            if evaluate(True) != trace or len(trace["calls"]) != CALLS or len(ledger.budget.summary()) != count:
                raise IntegrityError("ScholarPeer review did not replay exactly")
    if not frozen:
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
    scores_path = store.root / "scores.json"
    tex = inputs.tex
    if store.get("round-000/verdict") and not store.get("compiled/" + digest(tex.encode())):
        raise IntegrityError("Missing original compile checkpoint")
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
            with offline(ledger):
                expected = review_submission(ledger, folder, key, tex, pdf)
            if canonical(record) != canonical(expected):
                raise IntegrityError("Review or meta-review checkpoint changed")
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
        # Reconstruct the prefix in memory. Do not truncate the published
        # trajectory while replaying the first rounds of a long campaign.
        if not store.get(f"round-{index + 1:03d}/verdict"):
            write(scores_path, scores)
        if scores[-1]["score"] >= 8:
            ledger.status("fixture_complete" if backend.synthetic else "threshold_reached", scores=scores)
            return scores
        next_key = key + "/revision"
        saved = store.get(next_key)
        with offline(ledger) if saved else nullcontext():
            evidence, limits = experiment_cycle(ledger, inputs, worker, folder, key, tex, record["review"],
                                                record["meta"], history)
            new_tex, new_pdf = revise(ledger, inputs, worker, folder, key, tex, record["review"],
                                      record["meta"], evidence, limits)
        if digest(pdf) == digest(new_pdf):
            raise IntegrityError("Unchanged PDF")
        checkpoint = dict(source=store.put(new_tex.encode(), "tex"), pdf=store.put(new_pdf, "pdf"),
                          evidence=store.put_json(evidence), verdict=store.get(report_key))
        if saved:
            if store.json(saved) != checkpoint:
                raise IntegrityError("Revision parent, evidence or compiled output changed")
        else:
            store.set(next_key, store.put_json(checkpoint))
        history.extend(dict(id=item["id"], question=item["question"], valid=item["valid"])
                       for item in store.json(checkpoint["evidence"]))
        tex, pdf = new_tex, new_pdf
        index += 1
