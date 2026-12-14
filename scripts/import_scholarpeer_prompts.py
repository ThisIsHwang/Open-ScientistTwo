"""Verify or regenerate the ScholarPeer prompt asset from an arXiv v2 source tarball.

No TeX is executed and no archive entries are extracted to disk. See THIRD_PARTY_NOTICES.md.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import tarfile

TARGET = (
    Path(__file__).resolve().parents[1] / "src/scientisttwo/research/scholarpeer/templates.json"
)
SOURCE = "https://arxiv.org/src/2601.22638v2"
APPENDIX = "fd46dc5be9abf4ceca6a47a0dbaed3fab46e1149a125f5eb91ac3bb9952a1dfa"
# Indexes refer to the actual lstlisting environments, including system/user splits.
GROUPS = {
    "summary": ("G.1", 0),
    "literature": ("G.2", 1),
    "expand": ("G.3", 2),
    "historian": ("G.4", 3),
    "scout": ("G.5", 4),
    "novelty_questions": ("G.6", 5, 6),
    "other_questions": ("G.6", 7, 8),
    "novelty_answer": ("G.7", 9, 10),
    "other_answer": ("G.7", 11, 12),
    "review": ("G.8", 13),
    "hmax": ("H.1", 14, 15),
    "pairwise": ("H.2", 16, 17),
    "gains": ("H.3", 18, 19),
}


def convert(archive):
    with tarfile.open(archive, mode="r:gz") as tar:
        member = tar.getmember("files/appendix.tex")
        if not member.isfile() or member.size > 2_000_000:
            raise ValueError("Unexpected appendix member")
        raw = tar.extractfile(member).read()
    if hashlib.sha256(raw).hexdigest() != APPENDIX:
        raise ValueError("Wrong appendix. Use " + SOURCE)
    appendix = raw.decode().split(r"\section{Agent Prompts}", 1)[1]
    blocks = re.findall(r"\\begin\{lstlisting\}[^\n]*\n(.*?)\\end\{lstlisting\}", appendix, re.S)
    if len(blocks) != 20 or [i for _, *ids in GROUPS.values() for i in ids] != list(range(20)):
        raise ValueError("Prompt coverage mismatch")
    groups = {}
    for name, (section, *ids) in GROUPS.items():
        roles = ("system", "user") if len(ids) == 2 else ("user",)
        groups[name] = {
            "section": section,
            **{r: blocks[i] for r, i in zip(roles, ids, strict=True)},
        }
    payload = {
        "source": SOURCE,
        "appendix_sha256": APPENDIX,
        "title": "ScholarPeer: A Multi-Agent Framework for Automated Peer Review",
        "authors": "Palash Goyal, Mihir Parmar, Yiwen Song, Hamid Palangi, Tomas Pfister, Jinsung Yoon",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "changes": "Verbatim listing bodies grouped by role in JSON. Runtime substitutions and controller schemas are local.",
        "templates": groups,
    }
    return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = convert(args.archive)
    if args.write:
        TARGET.write_bytes(data)
    if TARGET.read_bytes() != data:
        parser.error("Bundled prompts differ from the pinned source")
    print("20 listings verified in 13 templates", hashlib.sha256(data).hexdigest())
