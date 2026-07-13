"""
Export a run's synthesis to formats a literature review, grant application,
or due-diligence document actually gets attached as: BibTeX (for
Zotero/Mendeley/LaTeX) and DOCX (for anyone who has to hand it to a reviewer
who lives in Word).

python-docx is an optional dependency (`pip install researcher[export]`);
`to_bibtex` has no extra dependency at all.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from researcher.citations import extract_citations

_CITATION_INLINE = re.compile(r'\[([^\]]+)\]\((https?://[^\)]+)\)')
_BOLD = re.compile(r'\*\*([^*]+)\*\*')


def _guess_bibtex_key(display: str) -> str:
    """Derives a cite key like 'smith2020' from a citation's display text (e.g. 'Smith et al., 2020')."""
    m = re.match(r'([A-Za-z\-]+)', display)
    author = (m.group(1) if m else "ref").lower()
    year_m = re.search(r'(19|20)\d{2}', display)
    year = year_m.group(0) if year_m else "nd"
    return f"{author}{year}"


def _dedupe_key(key: str, seen: set[str]) -> str:
    if key not in seen:
        seen.add(key)
        return key
    suffix = 0
    candidate = key
    while candidate in seen:
        candidate = f"{key}{chr(ord('a') + suffix)}"
        suffix += 1
    seen.add(candidate)
    return candidate


def _bibtex_escape(value: str) -> str:
    return value.replace("{", "").replace("}", "")


def to_bibtex(synthesis_text: str, papers: Optional[list[dict]] = None) -> str:
    """
    Builds .bib content from every citation in the synthesis. Citations
    that match a paper in `papers` (typically papers_all.json) get a full
    @article entry; anything else falls back to a minimal @misc entry built
    from the inline citation text alone.
    """
    citations = extract_citations(synthesis_text)
    if not citations:
        return ""

    papers_by_url = {p["url"]: p for p in (papers or []) if p.get("url")}
    seen_keys: set[str] = set()
    entries: list[str] = []

    for c in citations:
        paper = papers_by_url.get(c["url"])
        key = _dedupe_key(_guess_bibtex_key(c["display_text"]), seen_keys)

        if paper:
            authors = " and ".join(paper.get("authors") or []) or "Unknown"
            title = _bibtex_escape(paper.get("title", ""))
            year = paper.get("year") or ""
            fields = [
                f"  author = {{{authors}}}",
                f"  title = {{{title}}}",
                f"  year = {{{year}}}",
            ]
            if paper.get("doi"):
                fields.append(f"  doi = {{{paper['doi']}}}")
            fields.append(f"  url = {{{c['url']}}}")
            entries.append(f"@article{{{key},\n" + ",\n".join(fields) + "\n}")
        else:
            entries.append(
                f"@misc{{{key},\n  note = {{{_bibtex_escape(c['display_text'])}}},\n  url = {{{c['url']}}}\n}}"
            )

    return "\n\n".join(entries) + "\n"


def _markdown_line_to_plain(line: str) -> str:
    plain = _CITATION_INLINE.sub(r'\1 (\2)', line)
    plain = _BOLD.sub(r'\1', plain)
    return plain


def to_docx(synthesis_text: str, output_path: Path, title: str = "") -> Path:
    """
    Converts the synthesis Markdown to a .docx: headings map to Word heading
    styles, citation links become "text (url)" plain text, everything else
    is a plain paragraph. Not full Markdown fidelity — just something a
    reviewer can open and comment on in Word.
    """
    from docx import Document  # optional dependency, imported lazily

    doc = Document()
    if title:
        doc.add_heading(title, level=0)

    for raw_line in synthesis_text.split("\n"):
        line = raw_line.strip()
        if not line or line == "---":
            continue
        if line.startswith("### "):
            doc.add_heading(_markdown_line_to_plain(line[4:]), level=3)
        elif line.startswith("## "):
            doc.add_heading(_markdown_line_to_plain(line[3:]), level=2)
        elif line.startswith("# "):
            doc.add_heading(_markdown_line_to_plain(line[2:]), level=1)
        elif line.startswith("> "):
            doc.add_paragraph(_markdown_line_to_plain(line[2:]))
        else:
            doc.add_paragraph(_markdown_line_to_plain(line))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    return output_path
