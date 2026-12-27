"""Container entry point. Never import a generated protocol in the controller."""

import json
import math
from pathlib import Path
import runpy
import sys


def finite(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Non-finite prediction")
    return result


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Ambiguous prediction keys")
    return result


def predictions(path, indices):
    values = []
    with path.open(encoding="utf-8") as file:
        for index, line in zip(indices, file, strict=True):
            row = json.loads(
                line, object_pairs_hook=unique, parse_float=finite, parse_constant=finite
            )
            if (
                not isinstance(row, dict)
                or set(row) != {"id", "value"}
                or type(row["id"]) is not int
                or row["id"] != index
                or row["value"] is None
            ):
                raise ValueError("Expected exactly one ordered prediction per original case")
            values.append(row["value"])
    return values


def main():
    job = json.load(sys.stdin)
    protocol = runpy.run_path("/protocol.py")
    if job["action"] == "build":
        count = protocol["build"](
            job["cell"], Path("/sources"), Path("/out/public"), Path("/out/answers")
        )
        if type(count) is not int or count != job["cell"]["count"]:
            raise ValueError("Original instance count differs")
        result = {"count": count}
    else:
        public, answers = Path("/inputs"), Path("/answers")
        ids = json.loads((public / "cases.json").read_text())
        if job["action"] == "controls":
            result = []
            for good in (True, False):
                payload = Path(f"/tmp/{good}.bin") if job["binary"] else None
                values = protocol["control"](public, answers, ids, payload, good)
                if len(values) != len(ids) or (payload and not payload.stat().st_size):
                    raise ValueError("Incomplete scoring controls")
                result.append(
                    protocol["grade"](public, answers, ids, values, payload, 1.0 if good else 2.0)
                )
        elif job["action"] == "score":
            values = predictions(Path("/predictions.jsonl"), ids)
            payload = Path("/payload.bin") if job["binary"] else None
            result = protocol["grade"](public, answers, ids, values, payload, job["seconds"])
        else:
            raise ValueError("Unknown benchmark operation")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
