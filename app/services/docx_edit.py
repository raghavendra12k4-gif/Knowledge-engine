"""Small, reversible-ish helpers for editing DOCX paragraph text.

Editing the original binary is supported only at the paragraph-text level: each
paragraph's runs are collapsed to a single run carrying the new text.  Layout,
styles and non-paragraph content are preserved as much as python-docx allows.
"""

from __future__ import annotations

from pathlib import Path

from docx import Document


def read_paragraphs(path: Path | str) -> list[str]:
    document = Document(path)
    return [paragraph.text for paragraph in document.paragraphs]


def write_paragraphs(path: Path | str, paragraphs: list[str]) -> None:
    document = Document(path)
    for index, paragraph in enumerate(document.paragraphs):
        if index >= len(paragraphs):
            break
        for run in paragraph.runs:
            run.text = ""
        if paragraph.runs:
            paragraph.runs[0].text = paragraphs[index]
        else:
            paragraph.add_run(paragraphs[index])
    document.save(path)