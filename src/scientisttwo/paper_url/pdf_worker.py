"""Bounded text extraction child. Never open links, attachments or PDF actions."""

import json
from pathlib import Path
import resource
import sys

from pypdf import PdfReader


def main():
    resource.setrlimit(resource.RLIMIT_CPU, (45, 46))
    if sys.platform == "linux":
        resource.setrlimit(resource.RLIMIT_AS, (1536 * 1024**2,) * 2)
    reader = PdfReader(sys.argv[1])
    if reader.is_encrypted or len(reader.pages) > 250:
        raise ValueError("Encrypted or oversized paper")
    pages, links = [], []
    size = 0
    # Vector-heavy conference plots can exhaust the Python content-stream parser.
    # Keep URI annotation handling and the page/text bounds on both paths.
    fast = None
    if Path(sys.argv[1]).stat().st_size > 16 * 1024**2:
        import pypdfium2

        fast = pypdfium2.PdfDocument(sys.argv[1])
        if len(fast) != len(reader.pages):
            raise ValueError("PDF page trees disagree")
    for i, page in enumerate(reader.pages):
        if fast is None:
            text = page.extract_text() or ""
        else:
            item = fast[i]
            text = item.get_textpage().get_text_bounded()
            item.close()
        size += len(text)
        if size > 800_000:
            raise ValueError("Oversized paper text")
        pages.append(text)
        annotations = page["/Annots"] if "/Annots" in page else []
        for annotation in annotations if isinstance(annotations, list) else []:
            info = annotation.get_object()
            action = info.get("/A") if isinstance(info, dict) else None
            if action and isinstance(action.get_object(), dict):
                url = action.get_object().get("/URI")
                if isinstance(url, str) and len(url) <= 2048 and len(links) < 512:
                    links.append(url)
    print(json.dumps({"pages": pages, "links": links}, ensure_ascii=False))


if __name__ == "__main__":
    main()
