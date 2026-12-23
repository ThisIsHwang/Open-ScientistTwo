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
for pass in 1 2 3; do
    # Two-column review styles can move line numbers into the text until
    # lineno has read the settled page and column assignments.
    if [ "$pass" = 3 ] && ! grep -q '^Package lineno Warning: Line number reference failed' manuscript.log; then
        break
    fi
    xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error manuscript.tex > /tmp/build-log ||
        { tail -40 /tmp/build-log >&2; exit 1; }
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
        name = "scientisttwo-" + uuid.uuid4().hex
        argv = self.docker + [
            "run", "--rm", "-i", "--name", name, "--pull=never", "--network=none",
            "--cap-drop=ALL", "--security-opt=no-new-privileges", "--read-only",
            "--user", "65534:65534", "--memory=3g", "--cpus=2", "--pids-limit=128",
            "--tmpfs", "/tmp:rw,size=650m,mode=1777", "--tmpfs", "/work:rw,size=350m,mode=1777",
            "-w", "/work", "-e", "HOME=/tmp", "-e", "OPENBLAS_NUM_THREADS=1",
            "-e", "OMP_NUM_THREADS=1", "-e", "MKL_NUM_THREADS=1", "-e", "TEXMFVAR=/tmp/texvar",
            "-e", "TEXMFCONFIG=/tmp/texconfig", "-e", "openout_any=p",
            "--mount", f"type=bind,src={path},dst=/src,readonly",
        ]
        if compiler and (self.inputs.root / "fonts").is_dir():
            argv.extend(["--mount", f"type=bind,src={self.inputs.root}/fonts,"
                         "dst=/usr/local/share/fonts/project,readonly"])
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
        probe = self.run(self.inputs.data, cfg.python_image, ["python", "-I", "-B", "-"],
                         "import os; assert os.listdir('/src');print('ok')", 30)
        if probe.code or probe.stdout.strip() != "ok":
            raise RuntimeError("Python container cannot read the materials")

    def compile(self, tex, seconds=180):
        cfg = self.inputs.config
        result = self.run(self.inputs.paper, cfg.tex_image, ["sh", "-c", COMPILE],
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
        pages = int(header.split()[-1])
        if cfg.pages and pages != cfg.pages:
            raise ValueError(f"Compiled {pages} pages, require {cfg.pages}. Rebalance the text.")
        pdf = base64.b64decode("".join(data.split()), validate=True)
        if not pdf.startswith(b"%PDF-") or b"%%EOF" not in pdf[-1024:]:
            raise ValueError("No complete PDF")
        return pdf

    def experiment(self, code, seconds):
        self.inputs.check()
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
