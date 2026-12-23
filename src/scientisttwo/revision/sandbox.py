"""A fixed Docker command contract. Generated sources only enter through stdin."""
import base64
from pathlib import Path
import re
import uuid

from ..backends import strict_json_loads
from ..process import run_process
from ..store import digest
from .project import public_text


COMPILE = r"""
set -eu
cp -R /src/. .
cat > manuscript.tex
for pass in 1 2 3 4; do
    if [ "$pass" = 4 ] && [ ! -f manuscript.bbl ]; then break; fi
    # Two-column review styles can move line numbers into the text until
    # lineno has read the settled page and column assignments.
    if [ "$pass" -ge 3 ] && { [ ! -f manuscript.bbl ] || [ "$pass" -gt 3 ]; } && ! grep -q '^Package lineno Warning: Line number reference failed' manuscript.log; then
        break
    fi
    xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error manuscript.tex > /tmp/build-log ||
        { tail -40 /tmp/build-log >&2; exit 1; }
    if [ "$pass" = 1 ] && grep -qF '\bibdata{' manuscript.aux; then
        bibtex manuscript > /tmp/bibliography-log ||
            { tail -40 /tmp/bibliography-log >&2; exit 1; }
    fi
done
if grep -E '^Overfull|^Missing character|^Package lineno Warning: Line number reference failed|LaTeX Warning: (Reference|Citation|There were undefined)' manuscript.log >&2; then
    exit 1
fi
pdfinfo manuscript.pdf | grep '^Pages:'
base64 manuscript.pdf
"""


STABLE_COMPILE = r"""
set -eu
cp -R /src/. .
cat > manuscript.tex
for pass in 1 2 3 4 5 6; do
    xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error manuscript.tex > /tmp/build-log ||
        { tail -40 /tmp/build-log >&2; exit 1; }
    if [ "$pass" -ge 3 ] && cmp -s manuscript.aux prior.aux &&
       ! grep -q '^Package lineno Warning: Line number reference failed' manuscript.log; then
        break
    fi
    cp manuscript.aux prior.aux
done
if grep -E '^Overfull|^Missing character|^Package lineno Warning: Line number reference failed|LaTeX Warning: (Reference|Citation|There were undefined)' manuscript.log >&2; then
    exit 1
fi
pdfinfo manuscript.pdf | grep '^Pages:'
base64 manuscript.pdf
"""


class Worker:
    def __init__(self, inputs):
        self.inputs = inputs
        context = inputs.config.docker_context
        self.docker = ["docker"] + (["--context", context] if context else [])

    def check_local(self):
        result = run_process(self.docker + [
            "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"], 20)
        if result.code or not result.stdout.strip().startswith("unix://"):
            raise ValueError("Choose a local Docker context with a Unix socket")

    def run(self, path: Path, image, command, source, seconds, *, compiler=False):
        if "," in str(path) or not path.is_absolute():
            raise ValueError("Use a local absolute input path without commas")
        from contextlib import ExitStack
        with ExitStack() as stack:
            def mount(src, dst):
                if getattr(self, "native_volumes", False):
                    from .native_volume import verified_volume
                    return stack.enter_context(verified_volume(
                        self.docker, self.inputs.config.python_image, src, dst))
                return f"type=bind,src={src},dst={dst},readonly"
            return self._dispatch(path, image, command, source, seconds, compiler, mount)

    def _dispatch(self, path, image, command, source, seconds, compiler, mount):
        name = "scientisttwo-" + uuid.uuid4().hex
        argv = self.docker + [
            "run", "--rm", "-i", "--name", name, "--pull=never", "--network=none",
            "--cap-drop=ALL", "--security-opt=no-new-privileges", "--read-only",
            "--user", "65534:65534", "--memory=3g", "--cpus=2", "--pids-limit=128",
            "--tmpfs", "/tmp:rw,size=650m,mode=1777", "--tmpfs", "/work:rw,size=350m,mode=1777",
            "-w", "/work", "-e", "HOME=/tmp", "-e", "OPENBLAS_NUM_THREADS=1",
            "-e", "OMP_NUM_THREADS=1", "-e", "MKL_NUM_THREADS=1", "-e", "TEXMFVAR=/tmp/texvar",
            "-e", "TEXMFCONFIG=/tmp/texconfig", "-e", "openout_any=p",
            "--mount", mount(path, "/src"),
        ]
        if not compiler and getattr(self, "mount_package", False):
            if "," in str(self.package) or self.package.is_symlink():
                raise ValueError("Unsafe diagnostic package path")
            argv.extend(["--mount", mount(self.package, "/evidence")])
        if compiler and (self.inputs.root / "fonts").is_dir():
            argv.extend(["--mount", mount(self.inputs.root/"fonts", "/usr/local/share/fonts/project")])
        argv.extend(["--entrypoint", command[0], image, *command[1:]])
        try:
            result = run_process(argv, seconds, stdin=source,
                                 max_output_bytes=16000000 if compiler else 120000)
        except BaseException:
            run_process(self.docker + ["rm", "-f", name], 15)
            raise
        if result.timed_out:
            run_process(self.docker + ["rm", "-f", name], 15)
        if result.code == 125:
            raise RuntimeError("Local Docker dispatch failed: " + result.stderr[:500])
        return result

    def check(self):
        self.check_local()
        cfg = self.inputs.config
        # This local read-only probe has no model calls or experiment reservations.
        # A stalled container start says nothing about access to the mounted archive.
        for seconds in (30, 90):
            probe = self.run(self.inputs.data, cfg.python_image, ["python", "-I", "-B", "-"],
                             "import os; assert os.listdir('/src');print('ok')", seconds)
            if probe.timed_out:
                continue
            if probe.code or probe.stdout.strip() != "ok":
                raise RuntimeError("Python container could not verify the materials. Exit "
                                   + str(probe.code) + ": " + public_text(probe.stderr[-480:]))
            return
        raise RuntimeError("Docker readiness probe timed out twice. Inspect container startup "
                           "and retry the local preflight before reserving a live operation.")

    def compile(self, tex, seconds=180):
        cfg = self.inputs.config
        script = COMPILE
        constraint = getattr(self, "continuation", None)
        if constraint:
            script = STABLE_COMPILE.replace("xelatex -", constraint["compiler"] + " -")
            script = script.replace("base64 manuscript.pdf", r"""
pdftotext -raw manuscript.pdf - | awk '
BEGIN { RS="\f"; found=0 }
{
 preceding=0; n=split($0,lines,"\n")
 for (i=1; i<=n; i++) {
  sub(/^[0-9 ]+/, "", lines[i]); sub(/[0-9 ]+$/, "", lines[i])
  if (tolower(lines[i]) == "limitations") { found=NR+preceding; exit }
  if (lines[i] ~ /[^[:space:]]/) preceding=1
 }
}
END { print "Body:", found-1 }'
base64 manuscript.pdf""")
        result = self.run(self.inputs.paper, cfg.tex_image, ["sh", "-c", script],
                          tex, seconds, compiler=True)
        if result.timed_out:
            # This is not a deterministic TeX rejection. A resume must be
            # free to compile the identical source after Docker recovers.
            raise RuntimeError("Compilation timed out. Check the local worker and resume.")
        if result.code or result.stdout_truncated:
            raise ValueError("Compilation failed: " + result.stderr[-2400:])
        header, _, data = result.stdout.partition("\n")
        if not re.fullmatch(r"Pages:\s+\d+", header):
            raise ValueError("Missing verified PDF page count")
        if constraint:
            line, _, data = data.partition("\n")
            if not re.fullmatch(r"Body: [0-9]+", line):
                raise ValueError("Cannot locate a separate Limitations section")
            main = int(line.split()[-1])
            if main != constraint["main_pages"]:
                raise ValueError(f"Compiled {main} pages, require {constraint['main_pages']}. Rebalance the text.")
        pages = int(header.split()[-1])
        if cfg.pages and pages != cfg.pages:
            raise ValueError(f"Compiled {pages} pages, require {cfg.pages}. Rebalance the text.")
        pdf = base64.b64decode("".join(data.split()), validate=True)
        if not pdf.startswith(b"%PDF-") or b"%%EOF" not in pdf[-1024:]:
            raise ValueError("No complete PDF")
        return pdf

    def experiment(self, code, seconds):
        self.inputs.check()
        # A later CoE reproduction must receive exactly the same read-only
        # evidence as the registered script, without granting it to other jobs.
        if hasattr(self, "package_hash") and code in (
                (self.package / "replay.py").read_text(), getattr(self, "correction_script", None), *(item[0] for item in getattr(self, "diagnostic_chain", ()))):
            from .continuation import read_package
            from ..store import IntegrityError
            if read_package(self.package.parent)[1] != self.package_hash:
                raise IntegrityError("Changed diagnostic package before experiment")
            previous = getattr(self, "mount_package", False)
            self.mount_package = True
            try:
                result = self.run(self.inputs.data, self.inputs.config.python_image,
                                  ["python", "-I", "-B", "-"], code, seconds)
            finally:
                self.mount_package = previous
            if read_package(self.package.parent)[1] != self.package_hash:
                raise IntegrityError("Changed diagnostic package during experiment")
        else:
            result = self.run(self.inputs.data, self.inputs.config.python_image,
                              ["python", "-I", "-B", "-"], code, seconds)
        record = dict(source=digest(code.encode()), code=result.code, timeout=result.timed_out,
                      truncated=result.stdout_truncated or result.stderr_truncated,
                      stderr=public_text(result.stderr[-4000:]), ok=False)
        # Keep rejected stdout private, but distinguish actionable causes for the next coder.
        if result.timed_out:
            record["error"] = "Experiment timeout"
        elif result.code:
            record["error"] = "Experiment exited unsuccessfully"
        elif record["truncated"]:
            record["error"] = "Worker output truncated"
        elif len(result.stdout) > 40000:
            record["error"] = f"JSON output exceeds 40000 characters ({len(result.stdout)} captured)"
        else:
            try:
                data = strict_json_loads(public_text(result.stdout))
            except ValueError:
                record["error"] = "Expected one valid, shareable JSON object without auxiliary output"
            else:
                if not isinstance(data, dict) or not all(data.get(k) for k in ("results", "checks")):
                    record["error"] = "Expected a JSON object with nonempty results and checks"
                else:
                    record.update(ok=True, output=data)
        return record
