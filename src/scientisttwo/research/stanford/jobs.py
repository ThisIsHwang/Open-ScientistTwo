"""One external evaluation per frozen manuscript. Never feed its results to the researchers."""

from contextlib import closing
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

from ...backends import BackendError, CodexBackend, strict_json_loads
from ...live.adapters import implementation_identity
from ...live.runtime import Budget, LiveBudgetExhausted
from ...store import IntegrityError, Store, digest
from ..live_pilot_cli import locked_store
from ..policy import PAPER_PROFILE
from ..review_dispatch import dispatcher
from .calibration import Fit
from .hosted import hosted
from .retrieval import Retrieval, check_pdf, send
from .review import MAX_CALLS, review

LIMITS = dict(
    campaign_seconds=14400, max_calls=MAX_CALLS, max_experiments=0, token_stop_threshold=2_000_000
)
KEY = "paper/stanford"
RESULT = "stanford/result"
JOB = "stanford/job"


def readiness():
    return {
        "codex": {
            k: bool(os.environ.get(k, "").strip())
            for k in ("TAVILY_API_KEY", "VISION_AGENT_API_KEY")
        },
        "website": {"PAPERREVIEW_EMAIL": bool(os.environ.get("PAPERREVIEW_EMAIL", "").strip())},
        "codex_limits": LIMITS,
        "upload": "Choose --allow-ade-upload for Codex or --allow-stanford-upload for the website",
    }


def execute(
    store,
    pdf,
    *,
    backend=None,
    allow_ade_upload=False,
    allow_stanford_upload=False,
    allow_network=False,
    calibration=None,
    transport=send,
    polls=61,
):
    """The two upload capabilities never imply each other."""
    if not allow_network or allow_ade_upload == allow_stanford_upload:
        raise ValueError(
            "Authorize literature networking and exactly one review upload destination"
        )
    if allow_ade_upload and (
        backend is None or (backend.name != "codex" and not backend.synthetic)
    ):
        raise ValueError("The reconstructed reviewer requires Codex")
    if allow_stanford_upload and (backend is not None or calibration is not None):
        raise ValueError("The hosted reviewer supplies its own score")
    check_pdf(pdf)
    if store.get("live_spec_ref") or store.get("live_state") or store.verify():
        raise IntegrityError("Use a separate intact Stanford review directory")
    manifest = {
        "pdf_sha256": digest(pdf),
        "venue": "ICLR",
        "mode": "codex" if allow_ade_upload else "website",
        "model": backend.model if backend else None,
        "effort": "max" if backend else None,
        "synthetic": backend.synthetic if backend else False,
        "calibration": calibration.model_dump() if calibration else None,
        "limits": LIMITS if backend else None,
        "implementation": implementation_identity(),
    }
    job = store.get(JOB)
    if job is None:
        if store.db.execute("SELECT 1 FROM metadata LIMIT 1").fetchone():
            raise IntegrityError("Directory contains another job")
        store.put(pdf, "pdf", "held-out-submission")
        job = store.put_json(manifest, "stanford-job")
        store.set(JOB, job)
    elif store.json(job) != manifest:
        raise IntegrityError("Stanford submission, model or calibration changed on resume")
    if store.get(RESULT):
        return verified(store, manifest["pdf_sha256"])
    if allow_stanford_upload:
        result = hosted(store, pdf, transport=transport, polls=polls)
        if result is None:
            return None
        store.set(
            "website/response",
            store.put_json(
                {
                    "job_ref": job,
                    "receipt_sha256": store.get("website/token_sha256"),
                    "review": result,
                },
                "website-response",
            ),
        )
        operations = []
    else:
        budget = Budget(store, SimpleNamespace(**LIMITS))
        retrieval = Retrieval(store, budget.remaining, transport)
        result = review(pdf, retrieval, dispatcher(store, backend, budget), calibration)
        operations = budget.summary()
    receipt = {
        "job_ref": job,
        "status": "complete",
        **{k: manifest[k] for k in ("pdf_sha256", "mode", "model", "effort", "synthetic")},
        "calls": len(operations),
        "tokens": sum(r["tokens"] for r in operations),
        **result,
    }
    store.set(RESULT, store.put_json(receipt, "stanford-result"))
    return receipt


def verified(store, pdf_sha256):
    if store.verify() or not store.get(RESULT):
        raise IntegrityError("Missing or modified held-out evaluation")
    receipt = store.json(store.get(RESULT))
    job = store.json(store.get(JOB))
    if (
        receipt["job_ref"] != store.get(JOB)
        or receipt["pdf_sha256"] != pdf_sha256
        or any(
            receipt[k] != job[k]
            for k in ("pdf_sha256", "mode", "model", "effort", "synthetic", "venue")
        )
    ):
        raise IntegrityError("Held-out manuscript binding changed")
    pdf = store.read(f"artifacts/{pdf_sha256}.pdf")
    if digest(pdf) != pdf_sha256:
        raise IntegrityError("Submission artifact changed")
    if job["mode"] == "codex":
        from ..audit import _agent

        calibration = Fit.model_validate(job["calibration"]) if job["calibration"] else None
        rows = Budget(store, SimpleNamespace(**LIMITS)).summary()
        if (
            len(rows) != receipt["calls"]
            or any(r["status"] != "success" for r in rows)
            or sum(r["tokens"] for r in rows) != receipt["tokens"]
        ):
            raise IntegrityError("Held-out accounting changed")

        def replay(key, role, inputs, schema):
            request, raw = _agent(store, key)
            if request != {
                "role": role,
                "model": job["model"],
                "inputs": inputs,
                "schema": schema.model_json_schema(),
            }:
                raise IntegrityError("Held-out review request changed")
            return schema.model_validate(raw)

        expected = review(pdf, Retrieval(store, None, None), replay, calibration)
        if any(receipt.get(k) != v for k, v in expected.items()):
            raise IntegrityError("Reconstructed evidence or score changed")
    elif (
        job["mode"] != "website"
        or not store.get("website/token_sha256")
        or receipt.get("source") != "https://paperreview.ai"
        or receipt["calls"]
        or not store.get("website/response")
        or store.json(store.get("website/response"))
        != {
            "job_ref": store.get(JOB),
            "receipt_sha256": store.get("website/token_sha256"),
            "review": {
                k: receipt.get(k) for k in ("source", "venue", "review", "score", "accepted")
            },
        }
    ):
        raise IntegrityError("Missing website submission receipt")
    path = store.root / "stanford.json"
    if path.exists() and (path.is_symlink() or strict_json_loads(path.read_text()) != receipt):
        raise IntegrityError("Exported held-out review changed")
    return receipt


def run_job(
    root,
    pdf,
    *,
    model,
    executable="codex",
    allow_ade_upload=False,
    allow_stanford_upload=False,
    allow_network=False,
    calibration_path=None,
    **kwargs,
):
    calibration = (
        Fit.model_validate(strict_json_loads(calibration_path.read_text()))
        if calibration_path
        else None
    )
    if allow_ade_upload and not model.strip():
        raise ValueError("Select a Codex model for the reconstructed reviewer")
    if root.is_symlink() or (
        root.exists()
        and (
            not root.is_dir() or (any(root.iterdir()) and not (root / "campaign.sqlite").is_file())
        )
    ):
        raise IntegrityError("Expected a new directory or an existing Stanford job")
    if allow_ade_upload and not (root / "campaign.sqlite").exists():
        missing = [key for key, ready in readiness()["codex"].items() if not ready]
        if missing:
            raise ValueError("Configure " + " and ".join(missing) + " before starting review")
    with locked_store(root) as store:
        backend = (
            CodexBackend(root / "agent", model, executable=executable, allow_live=True)
            if allow_ade_upload
            else None
        )
        receipt = execute(
            store,
            pdf,
            backend=backend,
            allow_ade_upload=allow_ade_upload,
            allow_stanford_upload=allow_stanford_upload,
            allow_network=allow_network,
            calibration=calibration,
            **kwargs,
        )
        if receipt:
            path = root / "stanford.json"
            payload = json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            if path.exists() and path.read_text() != payload:
                raise IntegrityError("Existing Stanford output differs from the saved result")
            if not path.exists():
                with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as fp:
                    fp.write(payload)
                Path(fp.name).replace(path)
        return receipt


def summary(receipt):
    return {
        k: receipt[k]
        for k in (
            "mode",
            "status",
            "pdf_sha256",
            "score",
            "accepted",
            "estimated_score",
            "scoring",
            "fit_sha256",
            "effort",
            "calls",
            "tokens",
            "synthetic",
        )
        if k in receipt
    }


def check_attached(store, pdf_sha256):
    status = store.get(KEY)
    if not status or status["status"] != "complete":
        return status
    directory = store.root / "stanford"
    if directory.is_symlink() or not (directory / "campaign.sqlite").is_file():
        raise IntegrityError("Missing isolated review directory")
    with closing(Store(directory)) as job:
        result = verified(job, pdf_sha256)
        if (
            result != store.json(status["receipt_ref"])
            or status != {**summary(result), "receipt_ref": status["receipt_ref"]}
            or result["synthetic"]
        ):
            raise IntegrityError("Attached Stanford evidence changed")
    return status


def after_freeze(
    store,
    config,
    *,
    allow_network,
    allow_ade_upload,
    allow_stanford_upload,
    calibration_path=None,
    executable="codex",
    **kwargs,
):
    """Called only from live run/resume, under the research campaign lock."""
    state = store.get("live_state", {})
    if (
        config.workflow.profile != PAPER_PROFILE
        or state.get("status") != "complete"
        or state.get("outcome") != "development_improvement"
    ):
        return None
    if not (store.get("paper/result") or store.get("live_frozen")) or store.get("live_backend", {}).get("synthetic") is not False:
        raise IntegrityError("A frozen, live manuscript is required for external review")
    integrity = store.json(store.get("paper/current_integrity"))
    bundle = store.json(store.get("research_manuscript_bundle"))
    if not bundle.get("pdf_ref") or bundle["pdf_ref"] != integrity["pdf_ref"]:
        raise IntegrityError("The reviewed PDF differs from the submission")
    pdf = store.read(bundle["pdf_ref"])
    sha = digest(pdf)
    if Path(bundle["pdf_ref"]).stem != sha:
        raise IntegrityError("Inconsistent submission digest")
    prior = check_attached(store, sha)
    if prior and prior["status"] == "complete":
        return prior
    if not (allow_ade_upload or allow_stanford_upload):
        status = prior or {"status": "awaiting_upload_permission", "pdf_sha256": sha}
    else:
        mode = "codex" if allow_ade_upload else "website"
        status = {"mode": mode, "status": "running", "pdf_sha256": sha}
        store.set(KEY, status)
        try:
            receipt = run_job(
                store.root / "stanford",
                pdf,
                model=config.model,
                executable=executable,
                allow_network=allow_network,
                allow_ade_upload=allow_ade_upload,
                allow_stanford_upload=allow_stanford_upload,
                calibration_path=calibration_path,
                **kwargs,
            )
            if receipt:
                status = {
                    **summary(receipt),
                    "receipt_ref": store.put_json(receipt, "held-out-stanford"),
                }
            else:
                status["status"] = "pending"
        except (OSError, ValueError, IntegrityError, BackendError, LiveBudgetExhausted) as error:
            status.update(status="blocked", reason=type(error).__name__)
            store.set(KEY, status)
            raise
    store.set(KEY, status)
    return status
