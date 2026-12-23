"""Read-only inputs without Desktop host file sharing. No host paths in Docker mounts."""
import base64
import json
import uuid
from contextlib import contextmanager
from ..store import digest, IntegrityError
from ..process import run_process
from .project import inventory

# Only this constant trusted importer sees the writable, empty volume. The
# research runtime receives a different container with no writable archive.
IMPORT = """import sys,base64,json,hashlib,os
from pathlib import Path
root = Path('/stage')
os.umask(0o022)
assert not list(root.iterdir())
for line in sys.stdin.buffer:
    name, expected, encoded = json.loads(line)
    path = Path(name)
    assert not path.is_absolute() and '..' not in path.parts and str(path) == name
    path = root / path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        f.write(base64.b64decode(encoded,validate=True))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
actual = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
          for p in root.rglob('*') if p.is_file()}
print(hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest())
"""


def archive(root):
    files = inventory(root)
    lines = []
    for name, h in sorted(files.items()):
        data = (root / name).read_bytes()
        if digest(data) != h:
            raise IntegrityError("Staging source changed")
        lines.append(json.dumps([name,h,base64.b64encode(data).decode('ascii')]))
    return '\n'.join(lines)+'\n', digest(json.dumps(files,sort_keys=True).encode())


@contextmanager
def verified_volume(docker, image, root, destination):
    name = "scientisttwo-" + uuid.uuid4().hex
    stage = name+"-load"
    payload, fingerprint = archive(root)
    created = run_process(docker + ["volume","create","--driver","local","--label",
                                    "scientisttwo.temporary=true",name], 30)
    if created.code or created.timed_out or created.stdout.strip()!=name:
        raise RuntimeError("Could not provision an isolated volume")
    try:
        args = docker + ["run","--rm","-i","--name",stage,"--network=none","--user","0:0",
                         "--cap-drop=ALL","--security-opt=no-new-privileges","--pull=never",
                         "--read-only","--memory=1g","--pids-limit=16","--cpus=1",
                         "--mount",f"type=volume,src={name},dst=/stage,volume-nocopy",
                         "--entrypoint","python",image,"-I","-B","-c",IMPORT]
        try:
            r = run_process(args, 120, stdin=payload, max_output_bytes=4096)
        except BaseException:
            run_process(docker+["rm","-f",stage],15)
            raise
        if r.timed_out:
            run_process(docker+["rm","-f",stage],15)
        if r.code or r.timed_out or r.stdout.strip()!=fingerprint:
            raise IntegrityError("Isolated archive transfer failed verification")
        yield f"type=volume,src={name},dst={destination},readonly,volume-nocopy"
    finally:
        deleted = run_process(docker+["volume","rm",name],30)
        if deleted.code or deleted.timed_out:
            raise RuntimeError("Failed to remove temporary input volume "+name)
