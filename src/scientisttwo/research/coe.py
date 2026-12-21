"""Read-only, post-hoc ScientistTwo §4.2 verdict on the final submission."""

from .paper import FINAL_CORRECTION, FINAL_REVIEW, finding_cleared

DIMENSIONS = ("score_verification", "specification_compliance",
              "reference_verification", "method_code_alignment")


def result_stands(outcomes):
    """All four outcomes must be explicit passes on the retained result."""
    return all(outcomes.get(name) == "pass" for name in DIMENSIONS)


def _finding(decision):
    if not decision or not isinstance(decision.get("supported"), bool):
        return "unverified"
    return "pass" if finding_cleared(decision) else "fail"


def _compliance(store, review):
    observed, screens = review["observed"], review["screens"]
    selected = review["candidate_id"]
    if (selected not in observed or observed.keys() != screens.keys()
            or not review["specification"] or screens[selected] != review["specification"]):
        return "unverified"
    for name, ref in screens.items():
        if not ref or ref != store.get("paper/rules/" + name):
            return "unverified"
        check = store.json(ref)
        observation = store.json(observed[name])
        if (check["observation_id"] != name or name != observation["id"]
                or check["protocol_hash"] != observation["protocol_hash"]
                or check["code_ref"] != observation["code_ref"]):
            return "unverified"
        status = _finding(check.get("decision"))
        if status != "pass":
            return status
    return "pass"


def assess(store, verified_replays):
    """Summarize existing reports. Never route a campaign or run an experiment."""
    reports = [ref for stage in (FINAL_REVIEW, FINAL_CORRECTION)
               if (ref := store.get("paper/integrity/" + stage))]
    outcomes = dict.fromkeys(DIMENSIONS, "unverified")
    result = store.get("paper/result") or {}
    current = store.get("paper/current_integrity")
    score = store.get("paper/score_replay")
    state = store.get("paper/posthoc-status")
    if state == "failed":
        outcomes["score_verification"] = "fail"
    if reports:
        review = store.json(reports[-1])
        citations = review["citations"]
        outcomes["specification_compliance"] = _compliance(store, review)
        if citations.get("corrections"):
            outcomes["reference_verification"] = "fail"
        elif citations.get("cited_count") and citations["cited_count"] == len(citations["verified"]):
            outcomes["reference_verification"] = _finding(citations.get("review"))
        outcomes["method_code_alignment"] = _finding(review.get("alignment"))
        if review.get("score_review_error"):
            outcomes["method_code_alignment"] = "fail"
        if (state == "pass" and verified_replays and score and store.get("paper/posthoc-complete") == score
                and reports[-1] == current == result.get("integrity_ref") == store.json(score)["integrity_ref"]
                and review["bundle_ref"] == result["bundle_ref"] == store.get("research_final_bundle")
                and reports[0] == store.get("paper/integrity/" + FINAL_REVIEW)
                and review["alignment_key"] == (FINAL_CORRECTION if len(reports) == 2 else FINAL_REVIEW) + "/alignment"):
            outcomes["score_verification"] = "pass"
    return {"result_stands": result_stands(outcomes), "coe_checks": outcomes, "coe_report_refs": reports}
