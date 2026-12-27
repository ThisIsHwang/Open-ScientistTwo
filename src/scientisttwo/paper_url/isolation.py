"""Execute protocol code with a fixed argv, dedicated mounts and no network."""

from pathlib import Path
import re
import shutil
from uuid import uuid4

from ..backends import strict_json_loads
from ..process import OutputLimits, run_process
from ..runtime_profiles import enforce_gpu_allocation
from ..store import canonical


def isolated(worker, job, inputs, *, output=None, remaining=None):
    resources = worker.resources
    name = "scientisttwo-protocol-" + uuid4().hex
    if not re.fullmatch("sha256:[a-f0-9]{64}", worker.image):
        raise ValueError("Only a pinned local worker may run an experiment protocol")
    command = [
        "docker",
        "run",
        "-i",
        "--rm",
        "--pull=never",
        "--name",
        name,
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user=65534:65534",
        f"--memory={resources.memory_mb}m",
        f"--cpus={resources.cpus}",
        f"--pids-limit={resources.pids_limit}",
        f"--shm-size={resources.shm_mb}m",
        "--tmpfs",
        f"/tmp:rw,nosuid,size={resources.tmp_mb}m",
        "-w",
        "/tmp",
        "-e",
        "HOME=/tmp",
        "-e",
        "HF_HUB_OFFLINE=1",
        "-e",
        "HF_DATASETS_OFFLINE=1",
        "-e",
        f"OMP_NUM_THREADS={resources.threads}",
        "-e",
        f"OPENBLAS_NUM_THREADS={resources.threads}",
    ]
    if resources.gpus:
        command += ["--gpus", enforce_gpu_allocation(resources.gpus)]

    def mount(source, destination, mode):
        path = Path(source).absolute()
        if not path.exists() or path.is_symlink() or ":" in str(path):
            raise ValueError("Invalid protocol mount")
        command.extend(["-v", f"{path}:/{destination}:{mode}"])

    mount(Path(__file__).with_name("worker.py"), "worker.py", "ro")
    for destination, source in inputs.items():
        mount(source, destination, "ro")
    limits = None
    if output is not None:
        mount(output, "out", "rw")
        available = shutil.disk_usage(output).free - 256 * 1024**2
        if available < 1:
            raise ValueError("Insufficient disk space for protocol preparation")
        limits = OutputLimits(
            (output,), min(available, resources.output_max_bytes), resources.output_max_files
        )
    command.extend(["--entrypoint", "python", worker.image, "-I", "-B", "/worker.py"])
    timeout = resources.seconds if output else resources.grading_seconds
    if remaining is not None:
        timeout = min(timeout, remaining())
    result = None
    try:
        result = run_process(
            command, timeout, stdin=canonical(job), output_limits=limits, max_output_bytes=64_000
        )
    finally:
        if result is None or result.timed_out or result.limit_exceeded:
            run_process(["docker", "rm", "--force", name], 15)
    if result.timed_out or result.limit_exceeded:
        raise ValueError(f"Isolated {job['action']} exceeded the worker time or output allowance")
    if result.code or result.stdout_truncated:
        # Do not return data, labels, raw exceptions or program output to a model.
        frames = re.findall(r'File "/protocol.py", line (\d{1,6})', result.stderr)
        where = f" at protocol line {frames[-1]}" if frames else ""
        raise ValueError(f"Isolated {job['action']} failed{where} (exit {result.code})")
    try:
        return strict_json_loads(result.stdout)
    except (ValueError, RecursionError) as error:
        raise ValueError("Protocol must produce only the required structured result") from error
