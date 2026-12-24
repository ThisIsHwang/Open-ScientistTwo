"""Cross-release discovery and receipt-bound reuse of approved discovery programs."""
from collections import defaultdict
import re

from ..integrations.paperorchestra.cli import readonly_campaign
from ..research.paper import finding_cleared
from ..store import IntegrityError, canonical, digest
from .coverage import spans
from .discovery import read_prefix
from .ledger import verify_operations


def enabled(ledger):
    versions = ledger.store.get("revision/versions", [])
    return bool(versions and "revision/release_trace.py" in ledger.store.json(versions[0]))


def alternatives(records):
    """Use logical file suffixes across containers. No claim follows from a name match."""
    groups = defaultdict(list)
    for i, (arc, key, entry, _) in enumerate(records):
        path = entry or key
        if path.endswith((".csv", ".csv.gz", ".tsv", ".json", ".py")):
            groups[arc, "/".join(path.removesuffix(".gz").split("/")[-2:])].append(i)
    return {i: group for group in groups.values() if len(group) > 1 for i in group}


def variations(paper, records, task):
    families = alternatives(records)
    examples = {}
    seen = set()
    for i in task.files:
        if i not in families or records[i][0] != task.archive:
            continue
        # Distinct prefixes before duplicates. Do not infer a release date from file order.
        for j in families[i]:
            if len(examples) >= 40 or len(seen) >= 200:
                return examples
            if j in seen:
                continue
            seen.add(j)
            row = records[j]
            text = read_prefix(paper.archives[task.archive], row, 900)
            if text:
                group = digest(text.encode())
                item = examples.setdefault(group, dict(prefix=text, candidates=[]))
                item["candidates"].append([j, row[1], row[2]])
    return examples


def quotations(tex, findings):
    """Locate the actual claim and neighboring table headings using the sealed review's IDs."""
    numbers = spans(tex)
    chunks = {}
    for text in findings:
        for part in re.findall(r"(?:\bIDs?\s+|^)([\d, –\-]+)", text):
            for raw in re.findall(r"\d+", part)[:8]:
                i = int(raw)
                if i >= len(numbers):
                    continue
                pos = numbers[i]["start"]
                if any(abs(pos - loc) < 900 for loc in chunks):
                    continue
                chunks[pos] = tex[max(pos-950, 0):pos+1100]
                if len(chunks) >= 12:
                    break
            if len(chunks) >= 12:
                break
        if len(chunks) >= 12:
            break
    return list(chunks.values())


def inherit(path, paper, ref, synthetic, outputs, retained):
    """One follow-on after a completed audit. Read registered programs, never supplied scripts."""
    with readonly_campaign(path) as old:
        source = old.get("revision/reconnected-audit")
        if not source or old.verify():
            raise IntegrityError("Expected a sealed evidence audit")
        result = old.json(source)
        identity = old.json(result["project"])["project"]
        if (result["project"] != old.get("revision/input") or identity.get("refined_audit") != ref
                or result["synthetic"] != synthetic or result["parent"] != ref or "evidence_parent" in identity
                or result["audited"] != dict(tex=digest(paper.tex.encode()), pdf=digest(paper.pdf))
                or not (outputs.keys() | retained.keys()) <= result["executions"].keys()
                or (path / "coe.json").read_bytes() != canonical(result)):
            raise IntegrityError("Expected the first evidence audit of this exact manuscript")
        report = old.json(result["report"])
        if report["binding"] != result["audited"] or report["scores"] != result["scores"]:
            raise IntegrityError("Inconsistent prior evidence report")
        rows = {row["key"]: row for row in verify_operations(old)}
        accepted, disputed = {}, {}
        for name, row in result["executions"].items():
            if not row["reproduced"]:
                raise IntegrityError("A failed reproduction requires investigation")
            if not finding_cleared(row["specification"]):
                disputed[name] = row["specification"]
            if name in outputs or name in retained:
                # Re-execute original programs. An older replacement may concern a different release.
                continue
            matches = [k for k, op in rows.items() if op["result_ref"] == row["replay"]
                       and re.fullmatch(r"experiment/probe-\d+-\d+", k)]
            if len(matches) != 1 or name in disputed:
                raise IntegrityError("Expected one screened discovery program")
            key = matches[0]
            request = old.json(old.get("request/" + key))
            task = request["task"]
            a, b = old.json(row["replay"]), old.json(row["repeat"])
            verdicts = [old.json(op["result_ref"])["payload"] for k, op in rows.items()
                        if k.startswith("model/" + key.removeprefix("experiment/") + "/specification/") and op["status"] == "success"]
            if (not a["ok"] or not b["ok"] or a["source"] != row["source"]
                    or canonical(a["output"]) != canonical(b["output"])
                    or rows[key + "/repeat"]["result_ref"] != row["repeat"]
                    or old.json(old.get("request/" + key + "/repeat")) != request
                    or verdicts != [row["specification"]] or task["archive"] != row["archive"]
                    or task["inventory"] != digest(canonical(paper.archives[row["archive"]].files))):
                raise IntegrityError("Changed prior evidence")
            accepted[name] = dict(code=request["code"], task=task, output=a["output"])
        findings = list(dict.fromkeys((report.get("alignment") or {}).get("corrections", [])
                                      + (report.get("numerical_review") or {}).get("corrections", [])))
        return source, accepted, disputed, findings, old.json(result["scores"]["details"])
