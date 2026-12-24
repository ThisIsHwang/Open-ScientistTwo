"""A separate post-hoc ledger for a fixed manuscript and a frozen reproduction package."""
from copy import copy

from pydantic import Field

from ..backends import strict_json_loads
from ..models import Record
from ..research.coe import result_stands
from ..store import IntegrityError, canonical, digest
from . import partitions
from .coe import _outcomes, _review
from .coverage import Measurement
from .dispatch import enable_high
from .ledger import Ledger, publish, verify_operations
from .project import Inputs, inventory, public_text
from .sandbox import Worker
from .screening import rules
from .workflow import bind


class Trial(Record):
    archive: str
    program: str
    task: dict
    expected: str | None = None
    dependencies: list[str] = Field(default_factory=list)


class Package(Record):
    tex: str
    pdf: str
    trials: dict[str, Trial] = Field(min_length=1)
    authorities: dict[str, str] = Field(default_factory=dict)
    bindings: list[Measurement] = Field(default_factory=list)


class Frozen(Inputs):
    def __init__(self, manifest, *, campaign=None):
        super().__init__(manifest, campaign=campaign)
        self.bundle = self.root / "bundle"
        self.identity["bundle"] = inventory(self.bundle)
        self.plan = Package.model_validate(strict_json_loads(self.text("audit.json")))
        self.pdf = (self.paper / "manuscript.pdf").read_bytes()
        if (digest(self.tex.encode()) != self.plan.tex or digest(self.pdf) != self.plan.pdf
                or not self.pdf.startswith(b"%PDF-") or b"%%EOF" not in self.pdf[-1024:]):
            raise IntegrityError("Wrong manuscript or PDF")
        root = self.root / "archives"
        if root.is_symlink():
            raise ValueError("Unsafe archive root")
        self.archives = {"materials": self}
        self.identity["archives"] = {}
        if root.exists():
            for path in sorted(root.iterdir()):
                if path.name.startswith(".") or path.name in self.archives:
                    raise ValueError("Invalid archive name")
                archive = copy(self)
                archive.data = path
                archive.files = inventory(path)
                archive.catalog = list(archive.files)
                self.archives[path.name] = archive
                self.identity["archives"][path.name] = archive.files
        for name, trial in self.plan.trials.items():
            if not name or not trial.task or trial.archive not in self.archives:
                raise ValueError("Expected a named trial with a task and a known archive")
            self.text(trial.program)
            for path in trial.dependencies:
                self.dependency(trial, path)
            if trial.expected is not None:
                strict_json_loads(self.text(trial.expected))
        if {t.archive for t in self.plan.trials.values()} != self.archives.keys():
            raise ValueError("Every frozen archive must have a reproduction task")

    def text(self, name):
        if name not in self.identity["bundle"]:
            raise ValueError("Unknown reproduction file")
        return public_text((self.bundle / name).read_text())

    def dependency(self, trial, path):
        archive = self.archives[trial.archive]
        if path not in archive.files:
            raise ValueError("Unknown program dependency")
        return public_text((archive.data / path).read_text())

    def check(self):
        super().check()
        if inventory(self.bundle) != self.identity["bundle"]:
            raise IntegrityError("Reproduction package changed")


def execute(ledger, inputs, worker=Worker, *, previous=None, support=None, issues=None):
    artifacts, checks = {}, {}
    for index, (name, trial) in enumerate(inputs.plan.trials.items()):
        archive = inputs.archives[trial.archive]
        runner = worker(archive)
        code = inputs.text(trial.program)
        dependencies = {p: inputs.dependency(trial, p) for p in trial.dependencies}
        task = dict(scope=trial.task, archive=trial.archive, inventory=digest(canonical(archive.files)),
                    dependencies=dependencies)
        key = f"reaudit/trial-{index}"
        replay = ledger.experiment(key, runner, code, task)
        row = dict(replay=ledger.store.put_json(replay), reproduced=False, specification=None,
                   archive=trial.archive, source=replay["source"])
        checks[name] = row
        if not replay["ok"]:
            continue
        if previous is not None:
            expected = previous[name]
            row["expected"] = ledger.store.put_json(expected)
            if trial.expected and canonical(expected) != canonical(strict_json_loads(inputs.text(trial.expected))):
                raise IntegrityError("Prior output differs from supplied expectation")
        elif trial.expected is None:
            repeat = ledger.experiment(key + "/repeat", runner, code, task)
            row["repeat"] = ledger.store.put_json(repeat)
            expected = repeat.get("output") if repeat["ok"] else None
        else:
            expected = strict_json_loads(inputs.text(trial.expected))
            row["expected"] = ledger.store.put_json(expected)
        row["reproduced"] = canonical(replay["output"]) == canonical(expected)
        scope = task
        if issues and name in issues:
            scope = dict(task, prior_finding=issues[name], independent_evidence={
                k: v["output"] for k, v in support.items()}, context=(
                "Additional screened programs were executed independently. Use them to resolve external "
                "provenance questions only. They do not excuse an implementation error, a violated task "
                "constraint or a missing calculation the candidate itself was required to perform."))
        row["specification"] = rules(ledger, key, scope, code, replay["output"], archive)
        artifacts[name] = dict(code=code, task=task, output=replay["output"])
    return artifacts, checks


def run(store, inputs, backend, *, worker=Worker, resume_with_fix=False, partition_discarded=None):
    bind(store, inputs, resume_with_fix)
    rows = verify_operations(store)
    if partition_discarded is not None:
        if not resume_with_fix:
            raise ValueError("Inspect the discarded request and use --resume-with-fix")
        partitions.confirm(store, rows, partition_discarded)
    enable_high(store, rows)
    ledger = Ledger(store, inputs.config, backend)
    sealed = store.get("revision/reaudit")
    ledger.replay = bool(sealed)
    artifacts, checks = execute(ledger, inputs, worker)
    report = _review(ledger, inputs, store.root, "reaudit", inputs.tex, inputs.pdf, artifacts, checks,
                     authorities=inputs.plan.authorities, pinned=[b.model_dump() for b in inputs.plan.bindings])
    outcomes = _outcomes(report, artifacts, checks)
    for archive in inputs.archives.values():
        archive.check()
    verify_operations(store)
    result = dict(audited=report["binding"], coe_checks=outcomes, result_stands=result_stands(outcomes),
                  report=store.put_json(report), scores=report["scores"], executions=checks,
                  project=store.get("revision/input"), synthetic=backend.synthetic)
    ref = store.put_json(result)
    if sealed and sealed != ref:
        raise IntegrityError("Re-audit changed on replay")
    publish(store.root / "coe.json", canonical(result))
    store.set("revision/reaudit", ref)
    ledger.status("coe_complete", coe_checks=outcomes, result_stands=result["result_stands"],
                  audited=result["audited"])
    return result
