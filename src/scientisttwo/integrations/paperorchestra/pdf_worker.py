"""Trusted fixed PDF worker. Invoked only inside the pinned offline container."""

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time


class CompilationFailure(RuntimeError):
    """The fixed TeX command ran but rejected the generated source."""


def _unicode_declarations(work, inputs):
    """Select glyphs in the pinned pdfLaTeX image without rewriting any source."""
    # AMS Washington Cyrillic (wncyr10) uses OT2 slots, not Unicode. Use
    # decimal slots explicitly to avoid font ligatures and transliteration.
    upper = "АБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯЁЊЉЏІЄЂЋЈ"
    slots = (65, 66, 86, 71, 68, 69, 17, 90, 73, 18, 75, 76, 77, 78, 79, 80,
             82, 83, 84, 85, 70, 72, 67, 81, 88, 87, 95, 89, 94, 3, 16, 23,
             19, 0, 1, 2, 4, 5, 6, 7, 74)
    glyphs = {"‐": "-", "∤": r"\ensuremath{\not\mid}"}
    for letter, slot in zip(upper, slots, strict=True):
        for char, offset in ((letter, 0), (letter.lower(), 32 if slot >= 65 else 8)):
            glyphs[char] = rf"\font\stCyr=wncyr10 at 1em\relax\stCyr\char{slot + offset}\relax"

    # Only fixed definitions can enter the command. Do not copy metadata or
    # arbitrary input bytes into TeX code. Other characters keep native behavior.
    used = set()
    for name in inputs:
        if Path(name).suffix.lower() in {".tex", ".bib"}:
            with (work / name).open(encoding="utf-8", errors="replace") as stream:
                for block in iter(lambda: stream.read(65536), ""):
                    used.update(glyphs.keys() & set(block))
    # PDF ActualText keeps copy/search and text extraction faithful to the source,
    # including for OT2 glyphs whose internal font names are Latin letters.
    return "".join(
        r"\DeclareUnicodeCharacter{%04X}{\mbox{\pdfliteral direct {/Span << /ActualText <FEFF%04X> >> BDC}"
        r"%s\pdfliteral direct {EMC}}}" % (ord(char), ord(char), glyphs[char])
        for char in sorted(used)
    )


def _booktabs_hook(main):
    """Check only the entrypoint. Classes may load booktabs indirectly."""
    # The worker is a single-file mount. Exclude comments, escaped control
    # symbols and examples here without evaluating any source as Python.
    rules = re.compile(rb"\\(?:toprule|midrule|bottomrule|cmidrule|specialrule|morecmidrules|addlinespace)"
                       rb"(?![A-Za-z@])")
    text = main.read_bytes()
    if not rules.search(text):
        return ""
    active = re.sub(
        rb"\\\\|\\%|%[^\r\n]*(?:\r\n?|\n)?|\\verb\*?([^A-Za-z\s])[^\r\n]*?\1"
        rb"|\\begin\{(verbatim\*?|Verbatim|lstlisting|minted)\}.*?\\end\{\2\}"
        rb"|\\end\{document\}.*", b"", text, flags=re.S)
    if not rules.search(active):
        return ""
    preamble = re.split(rb"\\begin\s*\{\s*document\s*\}", active, maxsplit=1)[0]
    packages = re.findall(rb"\\(?:usepackage|RequirePackage)\s*(?:\[[^]]*\]\s*)?\{([^}]*)\}", preamble)
    if any(item.strip() == b"booktabs" for group in packages for item in group.split(b",")):
        return ""
    # Use the kernel's actual package state after the preamble. This does
    # not change the manuscript, template, prompts or project manifest.
    return (r"\AddToHook{begindocument/before}"
            r"{\IfPackageLoadedTF{booktabs}{}{\RequirePackage{booktabs}}}")


def _tex_input(main, work, inputs):
    if str(main) not in inputs:
        raise ValueError("Unregistered TeX input filename")
    declarations = _unicode_declarations(work, inputs) + _booktabs_hook(work / main)
    if not declarations:
        return str(main)
    if not re.fullmatch(r"[A-Za-z0-9_./-]+", str(main)):
        raise ValueError("Unsafe TeX input filename")
    return declarations + r"\input{" + str(main) + "}"


def sha(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


# This single-file worker runs inside a digest-pinned image. Never import
# document readers in the controller or switch extractors for an old image.
PDF_PACKAGES = {"PyMuPDF": "1.27.2", "pypdf": "6.21.4", "numpy": "2.2.6",
                "opencv-python-headless": "4.12.0.88"}


def _pdf_modules():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    try:
        if any(importlib.metadata.version(k) != v for k, v in PDF_PACKAGES.items()):
            raise ImportError("incompatible PDF package versions")
        import cv2
        import numpy as np
        import pymupdf
        from pypdf import PdfReader
    except (ImportError, OSError) as exc:
        raise RuntimeError("Incompatible PDF image. Rebuild docker/paperorchestra/Dockerfile "
                           "with the pinned PyMuPDF, pypdf, NumPy and OpenCV wheels.") from exc
    cv2.setNumThreads(1)
    return pymupdf, PdfReader, np, cv2


def _extract_text(path, pymupdf, reader):
    """PaperOrchestra 4e3c0c0 load_paper defaults, including its size gate."""
    try:
        with pymupdf.open(path) as document:
            text = "".join(page.get_text() for page in document)
        if len(text) >= 100:
            return text, "pymupdf"
    except Exception:
        # Upstream retries with pypdf for both extraction errors and short text.
        pass
    text = "".join(page.extract_text() for page in reader(path).pages)
    if len(text) < 100:
        raise ValueError("Text too short")
    return text, "pypdf"


def _render_grids(path, output, limit, pymupdf, np, cv2):
    """Match pdf_to_grid_images at scale 2, retaining at most four pages."""
    with pymupdf.open(path) as document:
        pages = len(document)
        if not 0 < pages <= limit:
            raise ValueError("PDF page count exceeds the rendering limit")
        matrix = pymupdf.Matrix(2.0, 2.0)
        for start in range(0, pages, 4):
            images = []
            for index in range(start, min(start + 4, pages)):
                page = document[index]
                bounds = (page.rect * matrix).irect
                if not 0 < bounds.width * bounds.height <= 8_000_000:
                    raise ValueError("PDF page exceeds the isolated raster budget")
                pix = page.get_pixmap(matrix=matrix)
                images.append(np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n))
            while len(images) < 4:
                images.append(np.full_like(images[0], 255))
            grid = np.vstack((np.hstack(images[:2]), np.hstack(images[2:])))
            target = output / f"grid_{start // 4 + 1}.png"
            if not cv2.imwrite(str(target), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR)):
                raise RuntimeError("Failed to write PDF grid")
            del grid
        return pages


def bibliography_evidence(auxiliary, work, inputs):
    """Observe expanded TeX citations and BibTeX's actual output, never user-selected paths."""
    def read(path):
        if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_size > 4_000_000)):
            raise ValueError("Unsafe bibliography output")
        return path.read_bytes() if path.exists() else b""

    aux, bbl = read(auxiliary), read(auxiliary.with_suffix(".bbl"))
    text = aux.decode("utf-8", "replace")

    def fields(command):
        pattern = r"(?m)^[ \t]*\\" + command + r"\s*\{([^{}]*)\}"
        return sorted({key.strip() for group in re.findall(pattern, text)
                       for key in group.split(",") if key.strip()})

    databases = {}
    for db in fields("bibdata"):
        name = db if db.endswith(".bib") else db + ".bib"
        # Compare only the actual input names, never open a path supplied by TeX.
        if name in inputs and (work / name).is_file() and not (work / name).is_symlink():
            databases[name] = sha(work / name)
        else:
            databases[name] = None
    entries = re.split(r"(?m)^[ \t]*\\bibitem\b", bbl.decode("utf-8", "replace"))[1:]
    items = [match[1] if (match := re.match(r"\s*(?:\[.*?\]\s*)?\{([^{}]+)\}", entry, re.S))
             else "" for entry in entries]
    return {"citation": fields("citation"), "bibcite": fields("bibcite"),
            "bibitem": sorted(items), "databases": databases,
            "aux_sha256": hashlib.sha256(aux).hexdigest(), "bbl_sha256": hashlib.sha256(bbl).hexdigest()}


def run(job, inputs, output, work, execute=subprocess.run):
    if job.get("schema_version") != "paperorchestra-pdf-job-v1":
        raise ValueError("Unsupported PDF job")
    operation = job["operation"]
    if operation not in {"compile", "text", "render"}:
        raise ValueError("Unsupported PDF operation")
    timeout = job["timeout_seconds"]
    if not 0 < timeout <= 300 or not 0 < job["max_pages"] <= 100:
        raise ValueError("PDF job bounds exceeded")
    started = time.monotonic()
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/tmp", "TMPDIR": "/tmp",
           "TEXMFVAR": "/tmp/texmf-var", "TEXMFCONFIG": "/tmp/texmf-config",
           "openin_any": "p", "openout_any": "p", "shell_escape": "0",
           "SOURCE_DATE_EPOCH": "0", "FORCE_SOURCE_DATE": "1", "TZ": "UTC", "LANG": "C.UTF-8"}
    work.mkdir(parents=True, exist_ok=True)
    commands = []
    for name, metadata in job["inputs"].items():
        path = inputs / name
        if (path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(inputs.resolve())
                or path.stat().st_size != metadata["bytes"] or sha(path) != metadata["sha256"]):
            raise ValueError("PDF input snapshot verification failed")
        target = work / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)

    def command(argv):
        remaining = timeout - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError("PDF operation deadline exhausted")
        result = execute(argv, cwd=work, env=env, stdin=subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         timeout=remaining, check=False)
        commands.append({"argv": argv, "returncode": result.returncode})
        if result.returncode:
            # Logs are capped; generated source cannot cause unlimited response text.
            failure = CompilationFailure if operation == "compile" and result.returncode in (1, 2) else RuntimeError
            raise failure("PDF tool failed: " + (result.stderr + result.stdout)[-8192:].decode("utf-8", errors="replace"))
        return result

    if operation == "compile":
        main = Path(job["tex_name"])
        if main.is_absolute() or ".." in main.parts or main.suffix != ".tex":
            raise ValueError("Unsafe TeX main source")
        tex_command = ["pdflatex", "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error",
                       _tex_input(main, work, job["inputs"])]
        command(tex_command)
        stem = main.stem
        auxiliary = work / (stem + ".aux")
        if auxiliary.is_file() and b"\\bibdata{" in auxiliary.read_bytes():
            command(["bibtex", stem])
        command(tex_command)
        command(tex_command)
        pdf = work / (stem + ".pdf")
        if pdf.is_symlink() or not pdf.is_file() or pdf.stat().st_size > job["max_output_bytes"]:
            raise ValueError("Compiler did not produce a bounded regular PDF")
        shutil.copyfile(pdf, output / "paper.pdf")
    else:
        pymupdf, reader, np, cv2 = _pdf_modules()
        path = work / "paper.pdf"
        if operation == "text":
            text, engine = _extract_text(path, pymupdf, reader)
            (output / "paper.txt").write_bytes(text.encode("utf-8"))
            details = {"extractor": engine, "characters": len(text)}
        else:
            pages = _render_grids(path, output, job["max_pages"], pymupdf, np, cv2)
            details = {"pages": pages, "scale": 2.0, "grid": [2, 2]}
    artifacts = {}
    for path in sorted(output.iterdir()):
        if path.is_symlink() or not path.is_file():
            raise ValueError("PDF worker produced a nonregular output")
        artifacts[path.name] = {"bytes": path.stat().st_size, "sha256": sha(path)}
    if sum(item["bytes"] for item in artifacts.values()) > job["max_output_bytes"]:
        raise ValueError("PDF output byte quota exceeded")
    report = {"status": "success", "operation": operation, "commands": commands,
              "outputs": artifacts, "seconds": time.monotonic() - started}
    if operation == "compile":
        report["bibliography"] = bibliography_evidence(auxiliary, work, job["inputs"])
    else:
        report["pdf_reader"] = {"packages": PDF_PACKAGES, **details}
    (output / "result.json").write_text(json.dumps(report, sort_keys=True))
    return report


if __name__ == "__main__":
    try:
        job = json.loads(Path("/control/job.json").read_text())
        run(job, Path("/input"), Path("/output"), Path("/tmp/work"))
    except Exception as error:
        print(type(error).__name__ + ": " + str(error), file=__import__("sys").stderr)
        os._exit(65 if isinstance(error, CompilationFailure) else 1)
