#!/usr/bin/env python3
"""Extract the 107 input titles from the original v1 PDF, checking every row."""

# /// script
# requires-python = ">=3.11"
# dependencies = ["pypdf==6.21.4"]
# ///
import argparse
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from pypdf import PdfReader


def extract(pdf):
    registry = (
        Path(__file__).resolve().parents[1] / "src/scientisttwo/research/benchmark_titles.json"
    )
    hashes = json.loads(registry.read_text())
    pages = PdfReader(pdf).pages
    found = []
    for prefix, page, table, start, end in [
        ("neurips25", 28, 12, 8, 45),
        ("iclr26", 28, 13, 50, 54),
        ("icml26", 29, 14, 4, 67),
    ]:
        lines = pages[page - 1].extract_text().splitlines()[start - 1 : end]
        for i, line in enumerate(lines, start=1):
            identifier = f"{prefix}-{i:02}"
            title = re.split(r" \([^()]*, 20\d\d\w?\)$", line)[0]
            text = unicodedata.normalize("NFKD", title).casefold()
            normalized = "".join(c for c in text if c.isalnum())
            if hashlib.sha256(normalized.encode()).hexdigest() != hashes[identifier]:
                raise ValueError(
                    f"PDF extraction mismatch at {identifier}. Use arXiv 2609.19644v1."
                )
            found.append(
                {"benchmark_id": identifier, "title": title, "page": page, "table": table, "row": i}
            )
    if len(found) != 107:
        raise ValueError("Incomplete roster")
    return found


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    print(json.dumps(extract(parser.parse_args().pdf), ensure_ascii=False, indent=2))
