"""The same literal bibliography keys for the writer, binder and integrity review.

This is a scanner for the supported TeX commands, not a macro interpreter.
"""

import re

from ...store import IntegrityError, digest

BIBLIOGRAPHY_PROTOCOL = "expanded-tex-bibtex-v1"

# Consume escaped pairs first, so an even number of backslashes still leaves
# a real comment marker. Comments consume the line break as they do in TeX.
_COMMENT = re.compile(
    r"\\\\|\\%|%[^\r\n]*(?:\r\n?|\n)?|\\verb\*?(?P<delim>[^a-zA-Z\s])[^\r\n]*?(?P=delim)"
    r"|\\begin\{(?P<env>verbatim\*?|Verbatim|lstlisting|minted)\}.*?\\end\{(?P=env)\}"
    r"|\\end\{document\}.*", re.S)
_COMMAND = re.compile(
    r"\\\\|\\(?P<name>nocite|[Cc]ite[A-Za-z]*|(?:text|paren|auto|foot)cite|bibitem)"
    r"\*?(?:\s*\[[^\]]*\])*\s*\{(?P<keys>[^{}]*)\}"
)


def without_comments(latex):
    return _COMMENT.sub(lambda m: m[0] if m[0] in (r"\\", r"\%") else "", latex)


def citation_keys(latex, registered, *, inline_only=False):
    """Resolve active references. Only nocite's wildcard selects the entire registry."""
    result = set()
    for command in _COMMAND.finditer(without_comments(latex)):
        name = command["name"]
        if name in {None, "citestyle", "citetext"} or (inline_only and name in {"nocite", "bibitem"}):
            continue
        for key in command["keys"].split(","):
            key = key.strip()
            if name == "nocite" and key == "*":
                result.update(registered)
            else:
                result.add(key)
    return result


def compiled_bibliography(report, ledger, *, allow_repair=False):
    """Use the selected compiler's expanded keys, including custom citation macros."""
    from ...research.manuscript import _bib_key, _bibliography

    if report.get("controller_identity", {}).get("bibliography_protocol") != BIBLIOGRAPHY_PROTOCOL:
        return None, []
    selected = report["authoritative_compile"]
    for record in report["controller_pdf_receipts"]:
        request = record["request"]
        if request["operation"] != "compile":
            continue
        name = request["tex_name"]
        inputs = request["inputs"]
        name = name if name.endswith(".tex") else name + ".tex"
        receipt = record["receipt"]
        if (inputs.get(name, {}).get("sha256") != selected["source_tex_sha256"]
                or receipt["outputs"]["paper.pdf"]["sha256"] != selected["pdf_sha256"]):
            continue
        proof = receipt.get("worker_report", {}).get("bibliography")
        if not proof:
            raise IntegrityError("Missing expanded TeX bibliography proof")
        cited = set(proof["citation"])
        sources = ledger["sources"]
        if "*" in cited:
            cited.remove("*")
            cited.update(_bib_key(sid) for sid in sources)
        issues = []
        expected = digest(_bibliography(sources, sources).encode())
        if not proof["databases"] or any(
                sha != expected or inputs.get(path, {}).get("sha256") != sha
                for path, sha in proof["databases"].items()):
            issues.append("Use the supplied bibliography database without manual entries or substitutions.")
        if not cited or sorted(cited) != proof["bibcite"] or sorted(cited) != proof["bibitem"]:
            issues.append("Resolve all citations using the supplied bibliography and remove unmatched entries.")
        if issues and not allow_repair:
            raise IntegrityError("Unresolved compiled bibliography")
        return sorted(cited), issues
    raise IntegrityError("Selected compile has no bibliography receipt")
