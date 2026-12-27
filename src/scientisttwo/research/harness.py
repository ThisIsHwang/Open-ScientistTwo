"""Decide the next action inside one study from the last validated observation.

Workers propose and critique. This policy has no model, process, network, grading
or budget authority. Its actions dispatch the existing stage implementations.
Never use a routing receipt as an execution receipt.
"""
from ..models import Profile
from ..store import IntegrityError, canonical, digest

PAPER = Profile.named("paper")
PREFIX = "study/decision/"


class StudyHarness:
    def __init__(self, store):
        self.store = store

    def choose(self, key, stage, action, evidence, **facts):
        """Recompute on replay, binding even rejected alternatives to their evidence."""
        route = dict(step=key, stage=stage, action=action, facts=facts,
                     evidence_sha256=digest(canonical(evidence)))
        name = PREFIX + key
        prior = self.store.get(name)
        if prior is not None:
            if self.store.json(prior) != route:
                raise IntegrityError("Study decision differs from verified evidence: " + key)
        else:
            ref = self.store.put_json(route, "study-decision")
            self.store.set(name, ref)
            self.store.set("study/latest", ref)
        return action

    def limitations(self, index, rounds, assessment):
        action = "generate_seeds" if assessment.relevant else "extract" if index+1 < rounds else "stop"
        return self.choose(f"verify/{index}", "limitations", action, assessment, round=index, limit=rounds)

    def seed(self, key, proposed, assessment, checked):
        accepted = (assessment is not None and checked["assessment"]["seed_decision"] == "Accept"
                    and assessment.novelty_score > 0)
        return self.choose(key, "novelty", "keep_seed" if accepted else "regenerate",
                           [proposed.model_dump(), checked, assessment.model_dump() if assessment else None])

    def selection(self, selected, eligible, trials):
        if selected.selected_id not in eligible:
            from ..live.output_contracts import AgentOutputError
            raise AgentOutputError("Selector chose an invalid or numerically inferior candidate")
        self.choose("selection", "selection", "ablate", [selected.model_dump(), trials],
                    selected=selected.selected_id, eligible=eligible)
        return next(t for t in trials if t["id"] == selected.selected_id)

    def baseline(self, phase, observation, last):
        action = "search" if last else "reproduce_full"
        if observation.status != "success":
            action = "stop"
        return self.choose("baseline/" + phase, "baseline", action, observation, phase=phase)

    def candidate(self, key, phase, observation, comparison, verdict, attempt, retries, *, compliant=True):
        if phase not in ("subset", "full") or verdict.decision not in ("Bad", "Engineer", "Good"):
            raise IntegrityError("Unknown search stage or critic action")
        valid = compliant and observation.status == "success" and comparison["improved"]
        if not compliant:
            action = "reject"
        elif verdict.decision == "Engineer" and attempt < retries:
            action = "repair"
        elif verdict.decision == "Good" and valid:
            action = "run_full" if phase == "subset" else "retain_candidate"
        else:
            action = "reject"
        return self.choose(key, phase, action, [observation.model_dump(), comparison, verdict.model_dump()],
                           verdict=verdict.decision, compliant=compliant, improved=bool(valid),
                           attempt=attempt, retries=retries)

    def search(self, index, rounds, target, successes, trials, deferred):
        stop = deferred or index+1 >= rounds or len(successes) >= target
        action = "evolve"
        if stop:
            action = "select" if successes else "no_result"
        return self.choose(f"search/{index}", "search", action, trials,
                           successes=[t["id"] for t in successes], target=target, deferred=deferred)

    def attribution(self, key, critique, cycle, limit, incumbent, controls):
        supported = bool(critique.supporting_control_ids)
        if critique.decision == "Reject":
            action = "reject"
        elif critique.decision == "Refine" and cycle < limit:
            action = "refine_method"
        else:
            action = "draft" if supported or critique.decision == "Refine" else "reject"
        return self.choose(key, "ablation", action, [critique.model_dump(), incumbent,
                           [c.model_dump() for c in controls]], supported=supported, cycle=cycle, limit=limit)

    def comparison(self, key, incumbent, trial, improved, compliant=True):
        adopt = (compliant and improved and trial["decision"]["decision"] == "Good"
                 and trial["result"]["status"] == "success")
        return self.choose(key + "/promotion", "method_comparison", "repeat_ablation" if adopt else "retain",
                           [incumbent, trial], improved=bool(improved), compliant=compliant)

    @staticmethod
    def at_meta(score, last):
        return last or score >= PAPER.review_threshold

    def peer(self, key, score, last, review):
        action = "meta_review" if self.at_meta(score, last) else "rebuttal"
        return self.choose(key + "/route", "peer_review", action, review, score=score, last=last)

    def meta(self, key, verdict, cycle, limit, review):
        if verdict == "Accept":
            action = "audit"
        elif verdict in ("Refine", "ReviseMethod"):
            action = "refine_method" if cycle < limit else "refinement_limit"
        else:
            raise IntegrityError("Unknown meta-review action")
        return self.choose(key + "/meta-route", "meta_review", action, review,
                           verdict=verdict, cycle=cycle, limit=limit)

    def integrity(self, key, report):
        # The independent post-hoc score replay is separate from manuscript validation.
        from .paper import finding_cleared
        ready = (finding_cleared(report["alignment"]) and not report["score_review_error"]
                 and not report["citations"]["corrections"] and report["mechanical_status"] == "pass"
                 and report["specification"] and report["pdf_ref"])
        return self.choose("integrity/" + key, "manuscript_integrity", "freeze" if ready else "correct",
                           report, citation_issues=len(report["citations"]["corrections"]),
                           alignment_issues=len(report["alignment"]["corrections"]),
                           numeric_issue=bool(report["score_review_error"]))

    def supplement(self, key, execution, judgment, last):
        """Rejection never exposes an execution as a measurement to the draft."""
        if execution.get("screening"):
            cause = "specification"
        elif not execution["ok"]:
            cause = "execution"
        elif judgment is None or not judgment.valid:
            cause = "evidence"
        else:
            cause = None
        action = "admit" if cause is None else "withhold" if last else "repair"
        return self.choose(key, "supplement", action,
                           [execution, judgment.model_dump() if judgment else None], cause=cause)


def latest(store):
    ref = store.get("study/latest")
    if ref:
        decision = store.json(ref)
        if ref != store.get(PREFIX + decision["step"]):
            raise IntegrityError("Invalid study status")
        return decision


def history(store):
    """Return decisions in commit order without exposing prompts or research materials."""
    for row in store.db.execute(
        "SELECT key FROM metadata WHERE key GLOB 'study/decision/*' ORDER BY rowid"
    ):
        ref = store.get(row["key"])
        decision = store.json(ref)
        if PREFIX + decision["step"] != row["key"]:
            raise IntegrityError("Invalid study decision reference")
        yield decision
