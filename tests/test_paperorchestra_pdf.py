"""Synthetic transport tests for isolated PDF execution, without a TeX host fallback."""

import hashlib
import importlib.metadata
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from scientisttwo.integrations.paperorchestra.pdf_tools import ContainerPdfTools, PdfToolsError
from scientisttwo.integrations.paperorchestra.pdf_worker import (
    PDF_PACKAGES,
    _extract_text,
    _pdf_modules,
    _render_grids,
    _tex_input,
    run as worker_run,
)
from scientisttwo.process import ProcessResult


IMAGE = "sha256:" + "a" * 64


def metadata(payload):
    return {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


class FakeContainer:
    def __init__(self, mode="success"):
        self.mode, self.calls = mode, []

    def __call__(self, argv, timeout, **kwargs):
        self.calls.append((argv, timeout, kwargs))
        assert argv[0] in {"docker", "podman"}, "Generated TeX cannot execute on the host"
        if "inspect" in argv:
            return ProcessResult(0, "sha256:" + "b" * 64 if self.mode == "wrong-image" else IMAGE, "", 0.01)
        if "rm" in argv:
            return ProcessResult(0, "", "", 0.01)
        assert "run" in argv
        assert {"--pull=never", "--network=none", "--read-only", "--cap-drop=ALL",
                "--memory=768m", "--memory-swap=768m", "--pids-limit=64", "--cpus=1",
                "--ipc=none", "no-new-privileges", "65534:65534"} <= set(argv)
        assert "--gpus" not in argv and "--device" not in argv
        assert argv[-3:] == ["python", IMAGE, "/worker.py"]
        mounts = {item.split("target=")[1].split(",")[0]: Path(item.split("source=")[1].split(",")[0])
                  for item in argv if item.startswith("type=bind,")}
        assert set(mounts) == {"/input", "/output", "/control", "/worker.py"}
        assert kwargs["output_limits"].directories == (mounts["/output"],)
        assert kwargs["max_output_bytes"] == 65536
        if self.mode == "timeout":
            return ProcessResult(-9, "", "", timeout, timed_out=True)
        if self.mode == "disconnected":
            raise OSError("Synthetic unavailable transport")
        if self.mode == "quota":
            return ProcessResult(-9, "", "", 0.01, limit_exceeded="Synthetic quota failure")
        if self.mode == "failed":
            return ProcessResult(1, "", "Synthetic TeX error", 0.01)
        job = json.loads((mounts["/control"] / "job.json").read_text())
        output = mounts["/output"]
        payloads = {"compile": {"paper.pdf": b"%PDF-synthetic"},
                    "text": {"paper.txt": b"Real PDF tools are container-only.\n" * 4},
                    "render": {"grid_1.png": b"\x89PNG\r\n\x1a\nsynthetic1",
                               "grid_2.png": b"\x89PNG\r\n\x1a\nsynthetic2"}}[job["operation"]]
        if self.mode == "wrong-grid":
            payloads["grid_3.png"] = payloads.pop("grid_2.png")
        if self.mode == "bad-pdf":
            payloads = {"paper.pdf": b"This is not a PDF"}
        for name, payload in payloads.items():
            (output / name).write_bytes(payload)
        report = {"status": "success", "operation": job["operation"],
                  "outputs": {name: metadata(value) for name, value in payloads.items()}}
        if job["operation"] == "render":
            report["pdf_reader"] = dict(packages=PDF_PACKAGES, pages=5, grid=[2, 2], scale=2.0)
        if job["operation"] == "text":
            report["pdf_reader"] = dict(packages=PDF_PACKAGES, extractor="pymupdf",
                                        characters=len(payloads["paper.txt"]))
        if self.mode == "old-image":
            report.pop("pdf_reader")
        if self.mode == "bad-length":
            report["pdf_reader"]["characters"] += 1
        if self.mode == "tampered":
            (output / next(iter(payloads))).write_bytes(b"tampered")
        if self.mode == "symlink":
            (output / "escape").symlink_to(mounts["/input"])
        if self.mode != "no-receipt":
            (output / "result.json").write_text(json.dumps(report))
        return ProcessResult(0, "", "", 0.01)


def project(tmp_path):
    root = tmp_path / "paper"
    root.mkdir()
    (root / "main.tex").write_text(r"\documentclass{article}\begin{document}test\end{document}")
    return root


def test_compile_text_and_render_have_pinned_isolation_and_receipts(tmp_path):
    from scientisttwo.live.adapters import implementation_identity

    fake = FakeContainer()
    adapter = ContainerPdfTools(IMAGE, context="colima-scientisttwo", executor=fake)
    root = project(tmp_path)
    (root / "private.json").write_text("not a paper asset")
    pdf = root / "main.pdf"
    adapter.compile(root, pdf, "main.tex", 10)
    assert pdf.read_bytes() == b"%PDF-synthetic"
    assert adapter.text(pdf).startswith("Real PDF tools")
    rendered = adapter.render(pdf, root / "rendered")
    assert [path.name for path in rendered] == ["grid_1.png", "grid_2.png"]
    assert adapter.synthetic is False and adapter.isolation == "container"
    assert len(adapter.receipts) == 3
    digest = implementation_identity()["integrations/paperorchestra/pdf_worker.py"]
    assert all(receipt["worker_sha256"] == digest for receipt in adapter.receipts)
    assert all(item["status"] == "success" for item in adapter.receipts)
    assert "private.json" not in adapter.receipts[0]["inputs"]
    assert all(call[0][:3] == ["docker", "--context", "colima-scientisttwo"] for call in fake.calls)


def test_compile_accepts_the_official_upstream_filename_stem(tmp_path):
    root = project(tmp_path)
    (root / "main.tex").rename(root / "initial_draft.tex")
    adapter = ContainerPdfTools(IMAGE, executor=FakeContainer())
    adapter.compile(root, root / "initial_draft.pdf", "initial_draft", 10)
    assert (root / "initial_draft.pdf").read_bytes() == b"%PDF-synthetic"
    assert "initial_draft.tex" in adapter.receipts[0]["inputs"]


def test_explicit_staging_stays_inside_existing_workspace_and_is_removed(tmp_path):
    staging = tmp_path / "run"
    fake = FakeContainer()
    adapter = ContainerPdfTools(IMAGE, executor=fake, staging_root=staging)
    assert not staging.exists(), "Construction must not create the runtime output directory"
    staging.mkdir()
    root = project(tmp_path)
    adapter.compile(root, root / "main.pdf", "main", 10)
    run = next(argv for argv, _, _ in fake.calls if "run" in argv)
    source_mounts = [Path(item.split("source=")[1].split(",")[0])
                     for item in run if item.startswith("type=bind,") and "target=/worker.py" not in item]
    assert all(path.is_relative_to(staging) for path in source_mounts)
    assert not list(staging.iterdir()), "Temporary staging must be removed after the operation"


@pytest.mark.parametrize("kind", ["missing", "symlink", "symlink-parent", "regular-file"])
def test_invalid_staging_fails_before_container_admission(tmp_path, kind):
    staging = tmp_path / "staging"
    if kind == "symlink":
        staging.symlink_to(tmp_path, target_is_directory=True)
    elif kind == "symlink-parent":
        staging.symlink_to(tmp_path, target_is_directory=True)
        staging = staging / "nested"
        (tmp_path / "nested").mkdir()
    elif kind == "regular-file":
        staging.write_text("not a directory")
    fake = FakeContainer()
    adapter = ContainerPdfTools(IMAGE, executor=fake, staging_root=staging)
    with pytest.raises(PdfToolsError, match="staging root"):
        adapter.compile(project(tmp_path), tmp_path / "out.pdf", "main", 5)
    assert not fake.calls


@pytest.mark.parametrize("mode", ["wrong-image", "timeout", "quota", "failed", "disconnected",
                                  "no-receipt", "tampered", "symlink", "bad-pdf"])
def test_failures_have_no_host_fallback_or_published_pdf(tmp_path, mode):
    fake = FakeContainer(mode)
    adapter = ContainerPdfTools(IMAGE, executor=fake)
    root = project(tmp_path)
    target = tmp_path / "final.pdf"
    with pytest.raises(PdfToolsError):
        adapter.compile(root, target, "main.tex", 10)
    assert not target.exists()
    assert adapter.receipts[-1]["status"] == "failed"
    if mode in {"timeout", "quota", "disconnected"}:
        assert any("rm" in call[0] for call in fake.calls)
    assert all(call[0][0] == "docker" for call in fake.calls)


@pytest.mark.parametrize("options", [{"image_digest": "mutable:tag"},
                                      {"image_digest": IMAGE, "runtime": "host"},
                                      {"image_digest": IMAGE, "timeout_seconds": float("nan")},
                                      {"image_digest": IMAGE, "max_pages": 101},
                                      {"image_digest": IMAGE, "context": "x,y=/home"}])
def test_bad_runtime_configuration_fails_before_execution(options):
    with pytest.raises(ValueError):
        ContainerPdfTools(**options)


@pytest.mark.parametrize("kind", ["bytes", "files", "symlink", "traversal"])
def test_project_input_limits_prevent_container_admission(tmp_path, kind):
    fake = FakeContainer()
    root = project(tmp_path)
    options = {"max_input_bytes": 1} if kind == "bytes" else {"max_files": 1} if kind == "files" else {}
    if kind == "files":
        (root / "extra.tex").write_text("extra")
    if kind == "symlink":
        (root / "escape.tex").symlink_to(tmp_path / "elsewhere")
    adapter = ContainerPdfTools(IMAGE, executor=fake, **options)
    with pytest.raises(PdfToolsError):
        adapter.compile(root, tmp_path / "out.pdf", "../main.tex" if kind == "traversal" else "main.tex", 5)
    assert not fake.calls


def test_expired_budget_never_launches(tmp_path):
    fake = FakeContainer()
    adapter = ContainerPdfTools(IMAGE, executor=fake)
    adapter.deadline = 0
    with pytest.raises(PdfToolsError, match="deadline"):
        adapter.compile(project(tmp_path), tmp_path / "out.pdf", "main.tex", 5)
    assert not fake.calls


def test_output_page_count_is_checked_independently_of_worker(tmp_path):
    adapter = ContainerPdfTools(IMAGE, executor=FakeContainer(), max_pages=1)
    pdf = tmp_path / "in.pdf"
    pdf.write_bytes(b"%PDF-synthetic")
    with pytest.raises(PdfToolsError, match="page output contract"):
        adapter.render(pdf, tmp_path / "pages")
    assert not (tmp_path / "pages").exists()


def test_output_byte_limit_is_checked_independently_of_worker(tmp_path):
    adapter = ContainerPdfTools(IMAGE, executor=FakeContainer(), max_output_bytes=10)
    with pytest.raises(PdfToolsError, match="byte limit"):
        adapter.compile(project(tmp_path), tmp_path / "out.pdf", "main.tex", 5)
    assert not (tmp_path / "out.pdf").exists()


def test_failed_revision_preserves_existing_pdf(tmp_path):
    target = tmp_path / "out.pdf"
    target.write_bytes(b"%PDF-previous-best")
    adapter = ContainerPdfTools(IMAGE, executor=FakeContainer("failed"))
    with pytest.raises(PdfToolsError):
        adapter.compile(project(tmp_path), target, "main.tex", 5)
    assert target.read_bytes() == b"%PDF-previous-best"


def test_text_and_render_use_remaining_timeout(tmp_path):
    fake = FakeContainer()
    adapter = ContainerPdfTools(IMAGE, executor=fake)
    pdf = tmp_path / "input.pdf"
    pdf.write_bytes(b"%PDF-synthetic")
    adapter.text(pdf, timeout_seconds=2)
    adapter.render(pdf, tmp_path / "pages", timeout_seconds=3)
    runs = [(argv, timeout) for argv, timeout, _ in fake.calls if "run" in argv]
    assert runs[0][1] <= 2 and runs[1][1] <= 3


def test_worker_fixed_commands_disable_shell_escape_and_preserve_inputs(tmp_path):
    inputs, outputs, work = [tmp_path / item for item in ("input", "output", "work")]
    inputs.mkdir()
    outputs.mkdir()
    tex = b"synthetic source"
    (inputs / "main.tex").write_bytes(tex)
    job = {"schema_version": "paperorchestra-pdf-job-v1", "operation": "compile",
           "tex_name": "main.tex", "timeout_seconds": 10, "max_pages": 24,
           "max_output_bytes": 100000, "inputs": {"main.tex": metadata(tex)}}
    calls = []

    def execute(argv, **kwargs):
        calls.append(argv)
        assert kwargs["env"]["shell_escape"] == "0"
        assert kwargs["env"]["openin_any"] == "p"
        assert kwargs["env"]["openout_any"] == "p"
        assert kwargs["env"]["HOME"] == "/tmp"
        assert "-no-shell-escape" in argv or argv == ["bibtex", "main"]
        (work / "main.aux").write_text(r"\bibdata{references}")
        (work / "main.pdf").write_bytes(b"%PDF-synthetic")
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    result = worker_run(job, inputs, outputs, work, execute=execute)
    assert result["status"] == "success"
    assert len(calls) == 4 and calls[1] == ["bibtex", "main"]
    assert all(argv[-1] == "main.tex" for argv in calls if argv[0] == "pdflatex")
    assert (inputs / "main.tex").read_bytes() == tex
    assert json.loads((outputs / "result.json").read_text())["outputs"]["paper.pdf"] == metadata(b"%PDF-synthetic")


def test_unicode_glyphs_apply_on_every_tex_pass_without_changing_the_project(tmp_path):
    from scientisttwo.research.manuscript import _bib_key, _bibliography

    inputs, outputs, work = [tmp_path / name for name in ("inputs", "outputs", "work")]
    inputs.mkdir()
    outputs.mkdir()
    key = _bib_key("test")
    source = {"title": "A‐B and x ∤ y", "authors": ["Соколов, Ёж", "Łukasz Núñez"]}
    bib = _bibliography({"test": source}, ["test"]).encode()
    tex = (r"\cite{" + key + r"}\bibliography{references}").encode()
    files = {"main.tex": tex, "references.bib": bib}
    for name, contents in files.items():
        (inputs / name).write_bytes(contents)
    job = {"schema_version": "paperorchestra-pdf-job-v1", "operation": "compile",
           "tex_name": "main.tex", "timeout_seconds": 10, "max_pages": 24,
           "max_output_bytes": 100000, "inputs": {k: metadata(v) for k, v in files.items()}}

    def execute(argv, **kwargs):
        assert all((work / name).read_bytes() == contents for name, contents in files.items())
        assert kwargs["env"]["shell_escape"] == "0"
        if argv[0] == "pdflatex":
            assert "-no-shell-escape" in argv
            (work / "main.aux").write_text(r"\bibdata{references}" + "\n" + r"\citation{" + key + "}")
            (work / "main.pdf").write_bytes(b"%PDF-synthetic")
        else:
            assert argv == ["bibtex", "main"]
            (work / "main.bbl").write_text(r"\bibitem{" + key + "}")
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    report = worker_run(job, inputs, outputs, work, execute=execute)
    argv = [step["argv"] for step in report["commands"]]
    assert argv[0] == argv[2] == argv[3]
    arg = argv[0][-1]
    assert arg.isascii() and arg.endswith(r"\input{main.tex}")
    assert r"\ensuremath{\not\mid}" in arg
    for char in "СоклвЁж‐∤":
        code = f"{ord(char):04X}"
        assert arg.count(r"\DeclareUnicodeCharacter{" + code + "}") == 1
        assert arg.count("/ActualText <FEFF" + code + ">") == 1
    for slot in (83, 111, 107, 108, 118, 19, 25):
        assert rf"\stCyr\char{slot}\relax" in arg
    evidence = report["bibliography"]
    assert evidence["citation"] == evidence["bibitem"] == [key]
    assert evidence["databases"] == {"references.bib": metadata(bib)["sha256"]}
    assert all((inputs / name).read_bytes() == contents for name, contents in files.items())


def test_unicode_driver_is_bounded_and_ignores_untrusted_text(tmp_path):
    tex = tmp_path / "main.tex"
    tex.write_text("漢字 and José")
    (tmp_path / "image.png").write_bytes("С".encode())
    assert _tex_input(Path("main.tex"), tmp_path, ["main.tex", "image.png"]) == "main.tex"
    tex.write_text(" " * 65535 + "Я" * 10000 + r"\unknowncommand{payload}")
    arg = _tex_input(Path("main.tex"), tmp_path, ["main.tex"])
    assert arg.count(r"\DeclareUnicodeCharacter{042F}") == 1
    assert r"\stCyr\char23\relax" in arg
    assert "payload" not in arg and "unknowncommand" not in arg
    unsafe = r"x}\input{other.tex"
    (tmp_path / unsafe).write_bytes(tex.read_bytes())
    with pytest.raises(ValueError, match="Unsafe TeX input filename"):
        _tex_input(Path(unsafe), tmp_path, [unsafe])
    with pytest.raises(ValueError, match="Unregistered TeX input filename"):
        _tex_input(Path("absent.tex"), tmp_path, ["main.tex"])


@pytest.mark.parametrize("rule", [
    "toprule", "midrule", "bottomrule", "cmidrule", "morecmidrules", "addlinespace", "specialrule",
])
def test_table_rules_enable_a_single_package_guard_at_compile_time(tmp_path, rule):
    source = (r"\documentclass{article} % \usepackage{booktabs}" + "\r\n"
              r"\begin{document} \% " + "\\" + rule + r"\end{document}").encode()
    main = tmp_path / "draft.tex"
    main.write_bytes(source)
    assert _tex_input(Path(main.name), tmp_path, [main.name]) == (
        r"\AddToHook{begindocument/before}"
        r"{\IfPackageLoadedTF{booktabs}{}{\RequirePackage{booktabs}}}"
        r"\input{draft.tex}"
    )
    assert main.read_bytes() == source


@pytest.mark.parametrize("source", [
    r"\usepackage{booktabs}\begin{document}\toprule",
    r"\RequirePackage[2021/01/01]{array, booktabs, longtable}\begin{document}\midrule",
    "\\usepackage{\n array, % package list\n booktabs}\n\\begin{document}\\bottomrule",
    r"\begin{document}\toprules\bottomruleX\cmidrule@internal",
    r"\begin{document}\\toprule % \midrule",
    r"\begin{document}\verb|\toprule|\begin{verbatim}\midrule\end{verbatim}",
    r"\begin{document}\end{document}\midrule",
])
def test_explicit_packages_and_inactive_examples_leave_the_driver_unchanged(tmp_path, source):
    (tmp_path / "main.tex").write_text(source)
    (tmp_path / "template.tex").write_text(r"\midrule")
    assert _tex_input(Path("main.tex"), tmp_path, ["main.tex", "template.tex"]) == "main.tex"


def test_booktabs_and_unicode_use_the_same_untouched_entrypoint(tmp_path):
    (tmp_path / "main.tex").write_text(r"\begin{document}\toprule")
    (tmp_path / "references.bib").write_text("Автор")
    arg = _tex_input(Path("main.tex"), tmp_path, ["main.tex", "references.bib"])
    assert arg.count(r"\RequirePackage{booktabs}") == 1
    assert r"\DeclareUnicodeCharacter{0410}" in arg
    assert arg.count(r"\input") == 1 and arg.endswith(r"\input{main.tex}")


@pytest.mark.parametrize("mode", ["old-image", "wrong-grid"])
def test_render_requires_the_pinned_grid_contract(tmp_path, mode):
    pdf = tmp_path / "in.pdf"
    pdf.write_bytes(b"%PDF-synthetic")
    adapter = ContainerPdfTools(IMAGE, executor=FakeContainer(mode))
    with pytest.raises(PdfToolsError, match="reader receipt|invalid grid"):
        adapter.render(pdf, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_reader_requires_pinned_wheels_and_the_declared_character_count(tmp_path, monkeypatch):
    pdf = tmp_path / "in.pdf"
    pdf.write_bytes(b"%PDF-synthetic")
    with pytest.raises(PdfToolsError, match="text extraction receipt"):
        ContainerPdfTools(IMAGE, executor=FakeContainer("bad-length")).text(pdf)
    monkeypatch.setattr(importlib.metadata, "version", lambda _: "0.0")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    with pytest.raises(RuntimeError, match="Rebuild docker/paperorchestra"):
        _pdf_modules()


def test_pdf_packages_are_hash_pinned_for_both_linux_builds():
    recipe = (Path(__file__).parents[1] / "docker/paperorchestra/Dockerfile").read_text()
    for name, version in PDF_PACKAGES.items():
        line, = [line for line in recipe.splitlines() if f"'{name}=={version} " in line]
        assert line.count("--hash=sha256:") == (1 if name == "pypdf" else 2)
    assert "--require-hashes" in recipe and "--only-binary=:all:" in recipe


@pytest.mark.parametrize("length,raises", [(100, False), (99, False), (100, True)])
def test_load_paper_matches_upstream_fallback_and_page_concatenation(length, raises):
    def primary(_):
        if raises:
            raise ValueError("cannot open")
        return nullcontext([SimpleNamespace(get_text=lambda: "Α" * (length - 1)),
                            SimpleNamespace(get_text=lambda: "B")])

    def fallback(_):
        assert raises or length < 100
        return SimpleNamespace(pages=[SimpleNamespace(extract_text=lambda: "C" * 99),
                                      SimpleNamespace(extract_text=lambda: "D")])

    expected = ("C" * 99 + "D", "pypdf") if raises or length < 100 else ("Α" * 99 + "B", "pymupdf")
    assert _extract_text(None, SimpleNamespace(open=primary), fallback) == expected


def test_load_paper_rejects_two_short_extractions():
    page = SimpleNamespace(get_text=lambda: "x", extract_text=lambda: "y")
    with pytest.raises(ValueError, match="Text too short"):
        _extract_text(None, SimpleNamespace(open=lambda _: nullcontext([page])),
                      lambda _: SimpleNamespace(pages=[page]))


def test_pdf_grid_layout_and_blank_padding_are_upstream_compatible(tmp_path):
    import numpy as np

    class Page:
        def __init__(self, index):
            self.index, self.rect = index, self

        def __mul__(self, matrix):
            assert matrix == (2.0, 2.0)
            return SimpleNamespace(irect=SimpleNamespace(width=1, height=1))

        def get_pixmap(self, *, matrix):
            assert matrix == (2.0, 2.0)
            return SimpleNamespace(samples=bytes((self.index, 0, 100)), h=1, w=1, n=3)

    saved = {}
    document = [Page(i) for i in range(1, 6)]
    module = SimpleNamespace(open=lambda _: nullcontext(document), Matrix=lambda x, y: (x, y))
    cv2 = SimpleNamespace(COLOR_RGB2BGR=1, cvtColor=lambda image, mode: image[:, :, ::-1],
                          imwrite=lambda path, image: saved.update({Path(path).name: image}) is None)
    with pytest.raises(ValueError, match="page count"):
        _render_grids(None, tmp_path, 4, module, np, cv2)
    assert saved == {}
    assert _render_grids(None, tmp_path, 5, module, np, cv2) == 5
    assert list(saved) == ["grid_1.png", "grid_2.png"]
    assert saved["grid_1.png"].tolist() == [[[100, 0, 1], [100, 0, 2]], [[100, 0, 3], [100, 0, 4]]]
    white = [255, 255, 255]
    assert saved["grid_2.png"].tolist() == [[[100, 0, 5], white], [white, white]]
