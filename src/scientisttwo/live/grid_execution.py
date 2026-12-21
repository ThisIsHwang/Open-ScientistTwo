"""Isolated launches and auditable seed-level evidence for benchmark cells."""
from pathlib import Path

from ..artifacts import freeze_bundle
from ..benchmarks.files import verify_tree
from ..store import IntegrityError, canonical, digest
from .benchmark_grid import verify_observation
from .workspace import artifact_contracts, execution_descriptor


def _stage(identifier, cell, seed):
    return "dev-" + digest(canonical([identifier, cell, seed]))[:24]


def _seal_receipts(runner, result, seed, cells):
    # This is a grouping of real receipts, never a substitute execution job.
    store = runner.store
    receipts = [store.json(item["receipt_ref"]) for item in cells]
    # Preserve each complete raw log in its individual receipt. Do not multiply
    # the existing log allowance by the number of cells in a seed.
    limit = runner.spec.resources.log_max_bytes
    per_cell = max(1, limit // len(cells))
    log = b"\n".join((b"[" + cell["cell"].encode() + b"]\n" + store.read(value["log_ref"]))[-per_cell:]
                     for cell, value in zip(cells, receipts, strict=True))[-limit:]
    return store.put_json({
        "kind": "benchmark_grid", "cells": cells, "seed": seed,
        "protocol_hash": result.protocol_hash, "observation_id": result.id,
        "seconds": sum(entry["seconds"] for entry in receipts),
        "returncode": receipts[-1]["returncode"],
        "timed_out": receipts[-1]["timed_out"],
        "log_ref": store.put(log, "log", "grid-execution-logs"),
    }, "benchmark-seed-receipts")


def run_grid_seed(runner, result, candidate, prepared, seed, workspace):
    adapter = runner.adapter
    cells = adapter.grid.selected(result.phase)
    receipts, seconds = [], []
    try:
        for cell in cells:
            runner.budget.remaining()
            state = adapter.cell_state(prepared, cell)
            verify_tree(state["public"], state["files"])
            work = workspace / cell.id
            process, receipt = runner._launch_candidate(
                result, candidate, adapter.cell_adapter, state, seed,
                _stage(result.id, cell.id, seed), work, adapter.root,
            )
            receipts.append({"cell": cell.id, "receipt_ref": receipt})
            if process.code or process.timed_out:
                result.status = "timeout" if process.timed_out else "execution_failed"
                result.reason = f"Benchmark cell {cell.id} failed; no aggregate score"
                return None
            runner._check_source(result, work)
            seconds.append(process.seconds)
    finally:
        if receipts:
            result.log_refs.append(_seal_receipts(runner, result, seed, receipts))
    contracts = artifact_contracts(adapter, prepared)
    runner.budget.remaining()
    bundle = freeze_bundle(runner.store, workspace, contracts)
    metrics = adapter.score_cells(result.phase, prepared, workspace, seconds)
    runner.budget.remaining()
    if freeze_bundle(runner.store, workspace, contracts) != bundle:
        raise IntegrityError("Benchmark artifacts changed during scoring")
    result.metric_rows.extend({"cell": cell.id, "seed": seed, "metrics": score}
                              for cell, score in zip(cells, metrics, strict=True))
    result.bundle_refs.append(bundle)
    result.prediction_refs.append(bundle)
    result.artifact_refs.append({name: f["ref"] for name, f in runner.store.json(bundle)["files"].items()})
    return adapter.grid.combine(result.phase, adapter.config, metrics)


def grid_receipts(store, observation, index, seed):
    """Bind a grouped receipt to the individual jobs, without reading any logs."""
    ref = observation.log_refs[index]
    group = store.json(ref)
    protocol = store.json(observation.protocol_ref)
    grid = protocol.get("benchmark_grid", {})
    expected = grid.get("cells", [])
    actual = [item["cell"] for item in group["cells"]]
    if (group.get("kind") != "benchmark_grid" or group.get("seed") != seed
            or group.get("observation_id") != observation.id
            or group.get("protocol_hash") != observation.protocol_hash
            or grid.get("sha256") != observation.benchmark_grid_sha256 or not actual
            or actual != expected[:len(actual)] or observation.status == "success" and actual != expected):
        raise IntegrityError("Benchmark receipt grid or observation differs")
    receipts = []
    for item in group["cells"]:
        receipt = store.json(item["receipt_ref"])
        job = store.json(receipt["job_ref"])
        if (receipt["stage"] != _stage(observation.id, item["cell"], seed)
                or job["seed"] != seed or job["execution"] != protocol["execution"][index]
                or observation.status == "success" and (
                    receipt["timed_out"] or receipt["returncode"] or receipt.get("limit_exceeded"))):
            raise IntegrityError("Benchmark launch does not match its declared cell or seed")
        receipts.append(receipt)
    if (group["seconds"] != sum(entry["seconds"] for entry in receipts)
            or group["returncode"] != receipts[-1]["returncode"]
            or group["timed_out"] != receipts[-1]["timed_out"]):
        raise IntegrityError("Benchmark seed receipt differs from its cell launches")
    return receipts


def audit_grid_protocol(config, adapter, prepared, protocol, result):
    grid = adapter.grid
    adapter.validate_partition(result.phase, prepared)
    verify_observation(config, result, grid, seeds=protocol["seeds"])
    expected = grid.protocol(result.phase, prepared["benchmark_grid_sha256"])
    if (protocol.get("benchmark_grid") != expected
            or protocol["execution"] != [execution_descriptor(adapter, prepared, s) for s in protocol["seeds"]]
            or protocol["artifacts"] != [s.model_dump(mode="json") for s in artifact_contracts(adapter, prepared)]
            or result.evaluation_refs or result.timing_refs or result.prediction_refs != result.bundle_refs):
        raise IntegrityError("Grid prediction, launch or protocol binding differs")


def audit_grid_seed(store, adapter, prepared, protocol, result, index, workspace):
    seed = protocol["seeds"][index]
    receipts = grid_receipts(store, result, index, seed)
    cells = adapter.grid.selected(result.phase)
    command = store.json(result.source_tree_ref)["command"]
    for cell, receipt in zip(cells, receipts, strict=True):
        public = Path(prepared["public"]) / cell.id
        if (f"{public}:/data/public:ro" not in receipt["argv"]
                or store.json(receipt["job_ref"])["command"] != command
                or receipt["image_id"] != protocol["runtime"]["images"]["execution"]):
            raise IntegrityError("Grid executable, image or cell input mount differs")
    metrics = adapter.score_cells(result.phase, prepared, workspace, [r["seconds"] for r in receipts])
    rows = [{"cell": cell.id, "seed": seed, "metrics": score}
            for cell, score in zip(cells, metrics, strict=True)]
    if rows != result.metric_rows[index * len(cells):(index + 1) * len(cells)]:
        raise IntegrityError("Stored benchmark cell metrics differ from sealed predictions")
    return adapter.grid.combine(result.phase, adapter.config, metrics)
