"""One URL into the existing paper controller, preserving its budgets and audit."""

from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Literal
from uuid import uuid4

import typer
from pydantic import Field, ValidationError

from ..backends import BackendError
from ..benchmarks.models import NativeResources
from ..live import cli as live
from ..live.models import LiveSpec
from ..models import Record
from ..process import run_process
from ..providers.config import ModelProvider
from ..research.literature import search_readiness
from ..research.policy import LOCAL_PAPER_MAX_TOKENS
from ..store import IntegrityError, Store, canonical
from .appendix import catalog
from .planning import Preparation, save
from .protocol import freeze
from .resources import Downloads
from .source import paper_link, read_paper, safe_url


class Profile(Record):
    version: Literal[1] = 1
    allow_live: Literal[True]
    allow_literature_network: Literal[True]
    image: str = Field(pattern=r"^sha256:[a-f0-9]{64}$")
    compiler_image: str = Field(pattern=r"^sha256:[a-f0-9]{64}$")
    model: str = Field(min_length=1, max_length=160, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    search: Literal["openalex_s2", "public"]
    max_calls: int = Field(ge=4)
    seconds: int = Field(gt=0)
    max_experiments: int = Field(gt=0)
    token_stop_threshold: int = Field(gt=0, le=LOCAL_PAPER_MAX_TOKENS)
    resources: NativeResources = Field(default_factory=NativeResources)
    libraries: list[str]
    asset_mb: int = Field(default=256, ge=1)


def profile_path():
    # Never load spending permissions from an untrusted project directory.
    return Path.home() / ".config" / "scientisttwo" / "from-url.json"


def load_profile():
    path = profile_path()
    if not path.is_file():
        raise ValueError(
            "Run scientisttwo url-setup --allow-live --allow-literature-network "
            "once to authorize budgets and pin workers, or use --inspect-only"
        )
    if path.is_symlink() or path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077:
        raise ValueError("URL authorization must be a private, user-owned regular file")
    return Profile.model_validate_json(path.read_bytes())


def local_image(image):
    if not shutil.which("docker"):
        mac = Path("/Applications/Docker.app/Contents/Resources/bin")
        if (mac / "docker").is_file():
            os.environ["PATH"] = str(mac) + os.pathsep + os.environ.get("PATH", "")
        else:
            raise ValueError("Docker is required. No images were pulled.")
    if not image or image.startswith("-"):
        raise ValueError("Invalid worker image")
    result = run_process(["docker", "image", "inspect", image, "--format", "{{.Id}}"], 15)
    if result.code or result.timed_out:
        raise ValueError(f"Local Docker image unavailable: {image}. See docs/from-url.md")
    return result.stdout.strip()


def probe_workers(execution, compiler):
    """Check local dependencies at enrollment before authorizing paid work."""

    def probe(image, command, role):
        result = run_process(
            [
                "docker",
                "run",
                "--rm",
                "--pull=never",
                "--network=none",
                "--read-only",
                "--security-opt",
                "no-new-privileges",
                "--cap-drop=ALL",
                "--user",
                "65534:65534",
                "--pids-limit",
                "64",
                "--memory",
                "512m",
                "--cpus",
                "1",
                "--tmpfs",
                "/tmp:rw,size=64m",
                "--entrypoint",
                "python",
                image,
                "-I",
                "-c",
                command,
            ],
            30,
        )
        if result.code or result.timed_out or result.stdout_truncated:
            raise ValueError(f"Local {role} failed its dependency check. See docs/from-url.md")
        return result.stdout

    libraries = json.loads(
        probe(
            execution,
            (
                "import json,importlib.util; "
                "print(json.dumps([m for m in ('numpy','pandas','scipy','sklearn','torch','transformers',"
                "'xgboost','catboost','lightgbm','tensorflow','fasttext','datasets','tokenizers','torchvision',"
                "'torchaudio','jax','gymnasium','mujoco','networkx','cvxpy','ot','faiss','PIL','cv2','pyarrow',"
                "'torch_geometric','timm','safetensors','diffusers','triton','accelerate','soundfile','h5py') "
                "if importlib.util.find_spec(m)]))"
            ),
            "experiment worker",
        )
    )
    probe(
        compiler,
        (
            "import shutil,subprocess,pymupdf,pypdf,cv2; "
            "assert shutil.which('pdflatex') and shutil.which('bibtex'); "
            "subprocess.run(['/usr/bin/python3','-I','-c','import matplotlib'],check=True)"
        ),
        "PDF worker",
    )
    return libraries


def configure(*, revoke, allow_live, allow_literature_network, image, compiler_image, **settings):
    path = profile_path()
    if revoke:
        path.unlink(missing_ok=True)
        live.emit({"status": "revoked", "path": str(path)})
        return
    if not allow_live or not allow_literature_network:
        raise ValueError("URL setup requires explicit --allow-live and --allow-literature-network")
    execution, compiler = local_image(image), local_image(compiler_image)
    profile = Profile(
        image=execution,
        compiler_image=compiler,
        libraries=probe_workers(execution, compiler),
        allow_live=True,
        allow_literature_network=True,
        **settings,
    )
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        out.write(canonical(profile))
    os.replace(out.name, path)
    live.emit({"status": "authorized", "path": str(path), "per_url": profile.model_dump()})


def preflight(profile):
    for image in (profile.image, profile.compiler_image):
        if local_image(image) != image:
            raise ValueError("Worker image differs from the authorized digest")
    if not live.check_provider(ModelProvider())["provider_ready"]:
        raise ValueError("Authenticate the local Codex CLI before starting URL research")
    if not search_readiness(profile.search).get("openalex_s2_configured", True):
        raise ValueError(
            "Configure OPENALEX_API_KEY and SEMANTIC_SCHOLAR_API_KEY or explicitly "
            "select --search public during url-setup"
        )


def make_study(root, preparation):
    profile = preparation.profile
    tokens = profile.token_stop_threshold - preparation.tokens
    if tokens <= 0:
        raise ValueError("No token allowance left after preparation")
    study = root / "study.json"
    live._freeze(
        native_manifest=root / "native.json",
        output=study,
        model=profile.model,
        max_calls=profile.max_calls - len(preparation.receipts),
        seconds=preparation.remaining(),
        development=root / "development.json",
        max_experiments=profile.max_experiments,
        call_seconds=None,
        token_stop_threshold=tokens,
        agent_output_retries=3,
        supplementary_seed_count=2,
        compiler_image=profile.compiler_image,
        paperorchestra_root=None,
        paperorchestra_swap_policy="deny",
        paper_problem=root / "problem.json",
    )
    return study


def launch(study, run):
    config = LiveSpec.model_validate_json(study.read_bytes())
    live.execute(config, run, allow_live=True, allow_literature_network=True)
    with closing(Store(run)) as store:
        state = store.get("live_state")
    if state["outcome"] == "development_improvement":
        live.verify_scores(run)
    live.audit(run)
    return state["outcome"]


def start(url, output, *, inspect_only, prepare_only, batch_profile=None):
    url = safe_url(url)
    profile = None if inspect_only else load_profile()
    if batch_profile is not None and profile != batch_profile:
        raise ValueError("URL settings changed during the batch. Stopping before another study.")
    if profile:
        preflight(profile)
    root = (output or Path("runs") / ("paper-" + uuid4().hex[:12])).absolute()
    if root.is_symlink() or root.exists():
        raise ValueError(
            "Use a fresh output directory. Resume an existing campaign with live resume."
        )
    root.mkdir(mode=0o700, parents=True)
    root = root.resolve()
    status = {"directory": str(root), "status": "fetching"}
    typer.echo(f"Paper study: {root}", err=True)
    try:
        save(root / "status.json", status)
        prep = Preparation(root, profile) if profile else None
        fetch = Downloads(
            prep.remaining if prep else lambda: 240, asset_mb=profile.asset_mb if profile else 256
        )
        paper = read_paper(root, url, fetch)
        save(root / "paper.json", paper)
        status.update(paper_url=url, pdf_sha256=paper["sha256"], pages=len(paper["pages"]))
        if original := paper.get("appendix"):
            status.update(
                benchmark_id=original["benchmark_id"],
                family=original["family"],
                title=original["title"],
                catalog_pdf_match=paper["sha256"] == original["pdf_sha256"],
            )
        if inspect_only:
            status.update(status="inspected", model_calls=0)
        else:
            status["status"] = "preparing"
            save(root / "status.json", status)
            design, dev, grid, receipt = prep.resolve(paper, fetch)
            freeze(root, design, paper, dev, grid, profile, receipt)
            study = make_study(root, prep)
            status.update(
                status="checking",
                adapter=dev.adapter,
                manifest=str(study),
                preparation_calls=len(prep.receipts),
                preparation_tokens=prep.tokens,
            )
            save(root / "status.json", status)
            live.check(study)
            status["status"] = "prepared"
            if not prepare_only:
                config = LiveSpec.model_validate_json(study.read_bytes())
                config.campaign_seconds = prep.remaining()
                save(study, config)
                status.update(status="running", campaign=str(root / "campaign"))
                save(root / "status.json", status)
                outcome = launch(study, root / "campaign")
                status.update(status="complete", outcome=outcome)
    except (typer.Exit, KeyboardInterrupt):
        status.update(status="stopped", stage=status["status"])
        raise
    except (BackendError, IntegrityError, OSError, ValueError) as error:
        reason = (
            "Invalid structured setup or benchmark input"
            if isinstance(error, ValidationError)
            else str(error)[:1800]
        )
        status.update(stage=status["status"], status="blocked", reason=reason)
        raise ValueError(reason) from error
    except Exception:
        status.update(stage=status["status"], status="failed")
        raise
    finally:
        save(root / "status.json", status)
    live.emit(status)
    return status


def start_appendix(url, output, *, inspect_only, prepare_only):
    """Opt-in fan-out. A failed paper never becomes a successful benchmark observation."""
    if paper_link(url) not in {
        "https://arxiv.org/pdf/2609.19644v1",
        "https://arxiv.org/pdf/2609.19644",
    }:
        raise ValueError("--appendix requires the ScientistTwo v1 report URL")
    papers, _ = catalog()
    root = (output or Path("runs") / ("appendix-" + uuid4().hex[:12])).absolute()
    if root.exists() or root.is_symlink():
        raise ValueError("Use a fresh directory for the Appendix A.1 batch")
    mode = "inspect" if inspect_only else "prepare" if prepare_only else "run"
    batch = {
        "report": "https://arxiv.org/abs/2609.19644v1",
        "directory": str(root),
        "mode": mode,
        "papers": len(papers),
        "results": {},
        "finished": False,
    }
    profile = None
    if not inspect_only:
        profile = load_profile()
        preflight(profile)
        batch["per_paper"] = profile.model_dump()
        typer.echo(
            f"Each of {len(papers)} papers has a separate budget. Up to "
            f"{profile.max_calls * len(papers)} model calls in total.",
            err=True,
        )
    root.mkdir(mode=0o700, parents=True)
    summary = root / "appendix.json"
    save(summary, batch)
    blocked = []
    for paper in papers:
        key = paper["benchmark_id"]
        directory = root / key
        try:
            result = start(
                paper["abstract"],
                directory,
                inspect_only=inspect_only,
                prepare_only=prepare_only,
                batch_profile=profile,
            )
        except (ValueError, typer.Exit):
            # A shared preflight failure (credentials, worker, etc.) stops the batch.
            # Preserve per-study errors and continue past unavailable experiments.
            status = directory / "status.json"
            if not status.is_file():
                raise
            result = json.loads(status.read_bytes())
            if result.get("status") not in {"blocked", "stopped"}:
                raise
            blocked.append(key)
        batch["results"][key] = result
        save(summary, batch)
    batch.update(finished=True, blocked=blocked)
    save(summary, batch)
    live.emit({"summary": str(summary), "attempted": len(batch["results"]), "blocked": blocked})
    if blocked:
        raise typer.Exit(code=1)
