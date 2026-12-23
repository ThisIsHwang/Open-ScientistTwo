"""Validate pre-authorized diagnostic archives and preserve earlier request contexts on replay."""
import ast
import re
import json

from ..store import IntegrityError, canonical, digest
from .project import inventory, public_text
from .ledger import publish

KEY = "revision/continuation-v1"


def read_package(root):
    package = root / "continuation"
    files = inventory(package)
    if len(files) > 1000 or sum((package / name).stat().st_size for name in files) > 100_000_000:
        raise IntegrityError("Diagnostic package too large")
    config = json.loads(public_text((package / "manifest.json").read_text()))
    if set(config) != {"round", "parent", "task", "question", "compiler", "main_pages"}:
        raise IntegrityError("Unexpected diagnostic manifest fields")
    if (not re.fullmatch("round-[0-9]{3}", config["round"]) or
            type(config["main_pages"]) is not int or not 1 <= config["main_pages"] <= 99 or
            config["compiler"] not in ("pdflatex", "xelatex") or
            type(config["task"]) is not int or config["task"] < 1):
        raise IntegrityError("Invalid continuation settings")
    for name in files:
        if not name.endswith((".md", ".txt", ".py", ".json", ".csv")):
            raise IntegrityError("Diagnostics must be shareable text")
        public_text((package / name).read_text())
    return config, digest(canonical(files))


FIX = "revision/verified-replay-v1"


def checked_replay(root, index=1):
    folder = root / ("diagnostic-fix" if index == 1 else f"diagnostic-fix-{index}")
    files = inventory(folder)
    if set(files) != {"context.json", "methods.json", "replay.py"} or sum(
            (folder / k).stat().st_size for k in files) > 500_000:
        raise IntegrityError("Unexpected replay materials")
    from ..backends import strict_json_loads
    code = public_text((folder / "replay.py").read_text())
    ast.parse(code)
    context = strict_json_loads(public_text((folder / "context.json").read_text()))
    if not isinstance(context, dict) or context.get("native_forward") != strict_json_loads(
            public_text((folder / "methods.json").read_text())) or inventory(folder) != files:
        raise IntegrityError("Inconsistent replay source context")
    return code, context, digest(canonical(files))


def authorize_replay(store, worker, approval):
    chain = getattr(worker, "diagnostic_chain", [])
    if chain and chain[-1][2] == approval:
        return
    index = len(chain) + 1
    script, context, pin = checked_replay(store.root, index)
    marker = FIX if index == 1 else f"{FIX}/{index}"
    prior = (worker.package / "replay.py").read_text() if not chain else chain[-1][0]
    k = worker.continuation["round"]
    folder = store.root / k
    name = k + "/validation"
    stem = "validation"
    if index > 1:
        name += f"/attempt-{index-1}"
        stem += f"-attempt-{index-1}"
    result = json.loads((folder / (stem + ".json")).read_text())
    if (not approval or pin != approval or context.get("rejected") != result or result.get("ok") is not False
            or result.get("error") != "Specification violation" or result.get("screening", {}).get("supported") is not False
            or result.get("source") != digest(prior.encode())
            or digest(script.encode()) == result["source"]):
        raise IntegrityError("Expected the exact previously rejected replay and a reviewed correction")
    saved = store.get(marker)
    if saved != pin:
        raise IntegrityError("Changed approved replay source")
    worker.diagnostic_chain = chain + [(script, context, pin)]


def configure(store, worker):
    saved = store.get(KEY)
    if not saved:
        return
    cfg, fingerprint = read_package(store.root)
    k = cfg["round"]
    if saved != fingerprint:
        raise IntegrityError("Diagnostic package fingerprint mismatch")
    verdict = store.get(k + "/verdict")
    if not verdict or store.json(verdict)["binding"]["tex"] != cfg["parent"]:
        raise IntegrityError("Expected a reviewed parent with matching source")
    worker.continuation = cfg
    worker.package = store.root / "continuation"
    worker.package_hash = fingerprint
    worker.diagnostic_chain = []
    marker = FIX
    while store.get(marker):
        n = len(worker.diagnostic_chain)
        authorize_replay(store, worker, store.get(marker))
        if len(worker.diagnostic_chain) != n+1:
            raise IntegrityError("Repeated diagnostic repair")
        marker = f"{FIX}/{n+2}"


def exact_paths(names, paths):
    """Split a quoted list only if every resulting entry is a distinct exact path."""
    clean, bad = [], []
    for name in names:
        parts = [name] if name in paths else [p.strip().strip(chr(34)+chr(39))
                                              for p in name.split(",")]
        if not parts or not all(p in paths for p in parts):
            bad.append(name)
            continue
        clean.extend(parts)
    return list(dict.fromkeys(clean)), bad


def file_feedback(inputs, names, previous):
    paths, missing = exact_paths(names, inputs.files)
    binary = [p for p in paths if p not in inputs.catalog]
    return paths, dict(previous, requested_paths=paths, unresolved=missing, runtime_only=binary,
                       reason="Use only listed paths. Non-text files including NPZ are accessible at "
                              "/src with Python. Never request their text. Missing files are not supplied. "
                              "Keep prior criticism and repair the program.")


def serialize_integers(code, error):
    """Only re-run an unequivocal NumPy integer serialization failure under a new key."""
    if not re.search(r"TypeError: Object of type u?int(?:8|16|32|64) is not JSON serializable\s*$",
                     error.get("stderr", "")) or error.get("code") != 1:
        return None
    tree = ast.parse(code)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and isinstance(n.func.value, ast.Name) and n.func.value.id == "json"
             and n.func.attr in ("dumps", "dump") and not any(
                 kw.arg in (None, "default", "cls") for kw in n.keywords)]
    if not calls or "_revision_json_int" in code:
        return None
    # Insert a typed encoder only on the failing line. Leave every other
    # serialization call (in particular the experiment's hashing) untouched.
    positions = re.findall(r'File "<stdin>", line ([0-9]+)', error["stderr"])
    if positions:
        line = int(positions[-1])
        calls = [n for n in calls if n.lineno <= line <= n.end_lineno]
    if len(calls) != 1:
        return None
    call = calls[0]
    lines = code.encode().splitlines(keepends=True)
    data = code.encode()
    end = sum(map(len, lines[:call.end_lineno-1])) + call.end_col_offset - 1
    separator = b"" if data[:end].rstrip().endswith(b",") else b", "
    data = data[:end] + separator + b"default=_revision_json_int" + data[end:]
    # Leave any module docstring and future statements first.
    offset = 0
    for i, node in enumerate(tree.body):
        if ((not i and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant))
                or isinstance(node, ast.ImportFrom) and node.module == "__future__"):
            offset = sum(map(len, lines[:node.end_lineno]))
        else:
            break
    helper = b"""def _revision_json_int(value):
    import numpy
    if isinstance(value, numpy.integer):
        return int(value)
    raise TypeError("Unsupported JSON value: " + type(value).__name__)

"""
    source = (data[:offset] + helper + data[offset:]).decode()
    ast.parse(source)
    return source


def supplement(ledger, worker, folder, key, review, task, judgment):
    """A separate offline measurement and independent critic. No promotion by default."""
    cfg = worker.continuation
    if read_package(ledger.store.root)[1] != worker.package_hash:
        raise IntegrityError("Changed diagnostic materials")
    package = worker.package
    name = key + "/validation"
    script = public_text((package / "replay.py").read_text())
    from .screening import candidate
    binding = dict(question=cfg["question"], diagnostic_digest=worker.package_hash, parent=cfg["parent"],
                   protocol=(package / "protocol.md").read_text())
    publish(folder / "validation.py", script.encode())
    worker.mount_package = True
    try:
        result = candidate(ledger, name, worker, script, binding)
    finally:
        worker.mount_package = False
    publish(folder / "validation.json", canonical(result))
    check_file = "validation-check.json"
    for index, (script, context, pin) in enumerate(getattr(worker, "diagnostic_chain", []), 1):
        if result["ok"] or result != context["rejected"]:
            raise IntegrityError("Unexpected diagnostic rejection")
        name = f"{key}/validation/attempt-{index}"
        binding = dict(binding, correction=pin, evidence_context=context)
        publish(folder / f"validation-attempt-{index}.py", script.encode())
        result = candidate(ledger, name, worker, script, binding)
        publish(folder / f"validation-attempt-{index}.json", canonical(result))
        check_file = f"validation-attempt-{index}-check.json"
    if not result["ok"] or result["source"] != digest(script.encode()):
        raise RuntimeError("Diagnostic verification did not complete")
    if read_package(ledger.store.root)[1] != worker.package_hash:
        raise IntegrityError("Diagnostic inputs changed during verification")
    check = ledger.ask(name + "/check", "experiment_critic", dict(
        instruction="Assess the independent diagnostic and its evidence. Reject invented observations, "
        "selection of agreeable outcomes, invalid calculations or overclaiming. Judge whether the "
        "checks are scientifically valid, including negative results. State the exact scope and "
        "remaining limitations. A sample cannot establish equivalence on untested items.",
        review=review, task=task.model_dump(), diagnostic=binding, code=script, execution=result,
        protocol=(package / "protocol.md").read_text(), collector=(package / "verify.py").read_text(),
        example=json.loads(next(iter(sorted((package / "receipts").glob("*.json")))).read_text())
    ), judgment)
    publish(folder / check_file, canonical(check))
    if not check.valid:
        return dict(id=name, question=cfg["question"], valid=False, reason=check.explanation)
    return dict(id=name, question=cfg["question"], valid=True, method=(package / "protocol.md").read_text(),
                source=result["source"], measured=result["output"], interpretation_limits=check.explanation)
