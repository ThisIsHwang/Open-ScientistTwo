"""Local revision bridge to the same isolated workspace and staged receipt as the paper relay."""
from copy import copy
from pathlib import Path

from ..backends import BackendError, strict_json_loads
from ..process import run_process
from ..research import paper_tools
from ..research.event_capture import ToolEventCapture
from ..store import IntegrityError, canonical, digest


def verify(payload, record):
    names = record.get("tools", []) if isinstance(record, dict) else []
    if (not isinstance(names, list) or not names or any(n not in paper_tools.TOOLS for n in names)
            or "stage_artifact" not in names
            or not set(names[:names.index("stage_artifact")]).intersection({"read_file", "search_text"})
            or record.get("artifact_sha256") != digest(canonical(payload))):
        raise IntegrityError("Missing or invalid workload repair trace")


def invoke(backend, role, inputs, schema):
    agent = copy(backend)
    trace = {}

    def execute(argv, timeout, *, stdin):
        folder = Path(argv[argv.index("--cd") + 1])
        output = Path(argv[argv.index("--output-last-message") + 1])
        wire = strict_json_loads(Path(argv[argv.index("--output-schema") + 1]).read_text())
        args = paper_tools.prepare(folder, argv, inputs, wire)
        raw = run_process(args, timeout, stdin=stdin, stdout_capture=ToolEventCapture)
        if not (raw.code or raw.timed_out or raw.limit_exceeded or raw.stdout_truncated or raw.stderr_truncated):
            try:
                staged, receipt = paper_tools.resolve(folder, output.read_text(), raw.stdout)
            except (OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
                raise BackendError("Missing or invalid structured workload receipt") from exc
            trace.update(receipt)
            output.write_text(staged)
        return raw

    agent.paper_harness = True
    agent.executor = execute
    result = agent.invoke(role, inputs, schema)
    verify(result.payload, trace)
    return result.model_copy(update=dict(usage=dict(result.usage, workspace=trace)))
