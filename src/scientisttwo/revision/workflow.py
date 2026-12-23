"""Separate existing-paper entry point, with the original ScholarPeer schedule."""
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

from ..backends import strict_json_loads
from ..live.adapters import implementation_identity
from ..live.output_contracts import AgentOutputError
from ..models import Profile
from ..research.harness import StudyHarness
from ..research.live_pilot_cli import locked_store
from ..research.paper import MetaVerdict, PAPER_PROMPTS
from ..research.reviews import validate_live_review_scale
from ..research.scholarpeer.search import ScholarSearch
from ..research.scholarpeer.workflow import CALLS, run_review
from ..store import IntegrityError, canonical, digest, file_digest
from .paths import method_name, result_name, verify_resolution
from .ledger import Ledger, guarded_transport, publish, write, verify_operations
from .extension import activate, verify_extension
from .numeric import POLICY, NumericalMismatch, bind_numbers
from .reconcile import recover
from .refinement import refine_method
from .stages import compile_once, experiment_cycle, revise, visible


PAPER = Profile.named("paper")
SCHEDULE = dict(version="existing-paper-review-v2", threshold=PAPER.review_threshold,
                peer_rounds=PAPER.peer_rounds, meta_rounds=PAPER.meta_rounds,
                ablation_rounds=PAPER.ablation_rounds)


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


def bind(store, inputs, resume_with_fix, *, verify_numbers=False):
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
    changed = not versions or store.json(versions[-1]) != files
    if changed and versions and not resume_with_fix:
        raise IntegrityError("Source changed. Use the previous version or an explicit --resume-with-fix.")
    # The input identity stays fixed. On an explicit v1 upgrade, retain old
    # intermediate meta calls and any rebuttals already started, exactly once.
    schedule = store.get("revision/schedule")
    if not schedule:
        if versions and (not resume_with_fix or "revision/refinement.py" in store.json(versions[-1])):
            raise IntegrityError("Missing revision schedule")
        def started(stage):
            return sorted(row["key"].split("/")[2] for row in store.db.execute(
                "SELECT key FROM metadata WHERE key GLOB ?", (f"request/model/round-*/{stage}/0",))
                if len(row["key"].split("/")) == 5)
        schedule = store.put_json(dict(policy=SCHEDULE, prior_meta=started("meta"),
                                       prior_rebuttals=started("plan")))
        store.set("revision/schedule", schedule)
    if store.json(schedule)["policy"] != SCHEDULE:
        raise IntegrityError("Revision schedule changed")
    if not store.get(POLICY):
        if versions and "revision/numeric.py" in store.json(versions[-1]):
            raise IntegrityError("Missing numerical verification policy")
        historical = [r["key"].split("/")[0] for r in store.db.execute(
            "SELECT key FROM metadata WHERE key GLOB 'round-???/revision' ORDER BY key")]
        store.set(POLICY, store.put_json(dict(historical=historical)))
    bind_numbers(store, verify_numbers, store.json(versions[-1]) if versions else {})
    if changed:
        from .supervision import BOUND, direct_prefix
        if (resume_with_fix and versions and store.get(BOUND)
                and "revision/supervision.py" not in store.json(versions[-1])):
            direct_prefix(store, verify_operations(store), migrate=True)
        store.set("revision/versions", versions + [store.put_json(files)])
    return store.json(schedule)


def review_submission(ledger, folder, key, tex, pdf, *, final_peer, historical_meta):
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
    if getattr(ledger.backend, "cached_literature_only", False) and not frozen:
        raise RuntimeError("Fresh peer review needs the configured literature indexes")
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
    meta = None
    if historical_meta or StudyHarness.at_meta(trace["review"]["score"], final_peer):
        verdict = ledger.ask(key + "/meta", "paper_meta", dict(
            instruction=PAPER_PROMPTS["paper_meta"], manuscript=dict(title=job.title, abstract=job.abstract,
                                                                     format="existing LaTeX", **binding),
            review=trace["review"], scholarpeer_ref=ledger.store.put_json(trace),
            authoritative_manuscript=dict(latex=tex, binding=binding)), MetaVerdict)
        meta = verdict.model_dump()
    return dict(binding=binding, review=trace["review"], meta=meta,
                offline_replay=True, calls=CALLS, synthetic=ledger.backend.synthetic)


def finish(ledger, scores, key, outcome):
    """Keep the last reviewed submission, including a non-accepting decision."""
    store = ledger.store
    result = dict(outcome=outcome, submission=scores[-1], verdict=store.get(key + "/verdict"),
                  schedule=store.get("revision/schedule"), refinement=store.get(key + "/" + method_name(store, key)),
                  synthetic=ledger.backend.synthetic)
    ref = store.put_json(result)
    if store.get("revision/" + result_name(store)) not in (None, ref):
        raise IntegrityError("Terminal revision outcome changed")
    publish(store.root / (result_name(store) + ".json"), canonical(result))
    store.set("revision/" + result_name(store), ref)
    stage = "fixture_complete" if ledger.backend.synthetic else outcome
    ledger.status("coe_pending" if ledger.historical is not None else stage, outcome=outcome, scores=scores)
    return scores


def refine(ledger, inputs, worker, folder, key, tex, review, meta, history, *, saved):
    """Seal the comparison and attribution results before a method redraft."""
    store = ledger.store
    previous = store.get(key + "/" + method_name(store, key))
    if (saved or store.get("revision/" + result_name(store))) and not previous:
        raise IntegrityError("Missing method comparison")
    with offline(ledger) if previous else nullcontext():
        evidence, limits = refine_method(ledger, inputs, worker, folder, key, tex, review, meta, history)
    if evidence and not all(item["valid"] for item in evidence):
        raise IntegrityError("Unverified method evidence")
    decision = dict(verdict=store.get(key + "/verdict"), evidence=evidence, limits=limits,
                    promoted=bool(evidence))
    if previous and store.json(previous) != decision:
        raise IntegrityError("Method comparison changed")
    publish(folder / (method_name(store, key) + "-checkpoint.json"), canonical(decision))
    if not previous:
        store.set(key + "/" + method_name(store, key), store.put_json(decision))
    return evidence, limits


def run_schedule(store, inputs, backend, worker, *, resume_with_fix=False, historical=None):
    schedule = bind(store, inputs, resume_with_fix)
    from .continuation import configure
    configure(store, worker)
    verify_resolution(store, inputs)
    ledger = Ledger(store, inputs.config, backend)
    ledger.historical = historical
    if historical is None and store.get("revision/coe-boundary"):
        from .screening import enable
        ledger.historical = enable(store, verify_operations(store))
    ledger.extension = verify_extension(store, inputs, verify_operations(store))
    ledger.replay = bool(store.get("revision/" + result_name(store)))
    study = StudyHarness(store)
    history = []
    scores = []
    scores_path = store.root / "scores.json"
    tex = inputs.tex
    if store.get("round-000/verdict") and not store.get("compiled/" + digest(tex.encode())):
        raise IntegrityError("Missing original compile checkpoint")
    pdf = compile_once(ledger, worker, tex)
    index = peer = methods = 0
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
        final_peer = peer >= PAPER.peer_rounds and key not in schedule["prior_rebuttals"]
        options = dict(final_peer=final_peer, historical_meta=key in schedule["prior_meta"])
        if store.get(report_key):
            record = store.json(store.get(report_key))
            with offline(ledger):
                expected = review_submission(ledger, folder, key, tex, pdf, **options)
            if canonical(record) != canonical(expected):
                raise IntegrityError("Review or meta-review checkpoint changed")
        else:
            record = review_submission(ledger, folder, key, tex, pdf, **options)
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
        score = record["review"]["score"]
        at_meta = study.peer(key, score, final_peer, record) == "meta_review"
        verdict = record["meta"]["decision"] if record["meta"] else None
        scores.append(dict(round=index, score=score, meta=verdict, peer_round=peer,
                           method_round=methods, meta_for_decision=at_meta,
                           **record["binding"]))
        # Reconstruct the prefix in memory. Do not truncate the published
        # trajectory while replaying the first rounds of a long campaign.
        if not store.get(f"round-{index + 1:03d}/verdict"):
            if scores_path.is_symlink():
                raise IntegrityError("Unsafe score history path")
            if ledger.replay and scores_path.exists():
                # Frozen verdicts have sorted JSON keys. Do not reserialize the
                # score file (and change its digest) when resuming only CoE.
                if canonical(strict_json_loads(scores_path.read_text())) != canonical(scores):
                    raise IntegrityError("Score history differs from frozen reviews")
            else:
                write(scores_path, scores)
        next_key = key + "/revision"
        saved = store.get(next_key)
        args = (inputs, worker, folder, key, tex, record["review"], record["meta"], history)
        if at_meta:
            action = study.meta(key, verdict, methods, PAPER.meta_rounds, record)
            if action == "audit":
                return finish(ledger, scores, key, "meta_accepted")
            if action == "refinement_limit":
                return finish(ledger, scores, key, action)
            evidence, limits = refine(ledger, *args, saved=saved)
            if not evidence:
                return finish(ledger, scores, key, "retained_incumbent")
            methods += 1
            peer = 0
        else:
            with offline(ledger) if saved else nullcontext():
                evidence, limits = experiment_cycle(ledger, *args)
            if ledger.extension and ledger.extension["round"] == key:
                inputs, worker = activate(inputs, worker, ledger.extension)
            peer += 1
        with offline(ledger) if saved else nullcontext():
            try:
                new_tex, new_pdf = revise(ledger, inputs, worker, folder, key, tex, record["review"],
                                          record["meta"], evidence, limits)
            except NumericalMismatch as failure:
                new_tex, new_pdf, evidence = recover(ledger, inputs, worker, folder, key, tex, evidence, failure)
        if digest(pdf) == digest(new_pdf):
            raise IntegrityError("Unchanged PDF")
        checkpoint = dict(source=store.put(new_tex.encode(), "tex"), pdf=store.put(new_pdf, "pdf"),
                          evidence=store.put_json(evidence), verdict=store.get(report_key))
        if at_meta:
            checkpoint["method"] = store.get(key + "/" + method_name(store, key))
        if saved:
            if store.json(saved) != checkpoint:
                raise IntegrityError("Revision parent, evidence or compiled output changed")
        else:
            store.set(next_key, store.put_json(checkpoint))
        if at_meta:
            # A later rebuttal must be able to run the promoted method, even
            # though the original frozen archive predates that implementation.
            history.extend(evidence)
        else:
            history.extend(dict(id=item["id"], question=item["question"], valid=item["valid"])
                           for item in evidence)
        tex, pdf = new_tex, new_pdf
        index += 1


def run(store, inputs, backend, worker, *, resume_with_fix=False, continue_edits=False,
        correction_threshold=None):
    """Both revision CLI entry points finish with a separately bound post-hoc report."""
    from .coe import audit
    from .screening import enable
    bind(store, inputs, resume_with_fix)
    historical = enable(store, verify_operations(store))
    scores = run_schedule(store, inputs, backend, worker, historical=historical)
    audit(store, inputs, backend, worker, historical, continue_edits=continue_edits,
          correction_threshold=correction_threshold)
    return scores
