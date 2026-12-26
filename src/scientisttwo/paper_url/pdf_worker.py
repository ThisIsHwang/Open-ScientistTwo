"""Bounded text extraction child. Never open links, attachments or PDF actions."""

import json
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
    for page in reader.pages:
        text = page.extract_text() or ""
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
