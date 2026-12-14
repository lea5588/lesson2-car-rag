"""Splits documents into chunks. Each chunk keeps its own text and a copy of the document's metadata."""
from dataclasses import dataclass

from rag.loader import Doc


@dataclass
class Chunk:
    id: str            # "<doc id>#<number>", e.g. "of-210-city#2"
    doc_id: str
    text: str          # the original text, exactly as it will be shown to the model
    meta: dict


def chunk_fixed(doc: Doc, size: int = 350, overlap: int = 50) -> list[Chunk]:
    """Baseline: cut every `size` characters, with `overlap` characters repeated between neighbours."""
    chunks = []
    step = size - overlap
    for start in range(0, max(len(doc.text), 1), step):
        piece = doc.text[start:start + size]
        if piece.strip():
            chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, piece, dict(doc.meta)))
        if start + size >= len(doc.text):
            break
    return chunks

def chunk_by_headings(doc: Doc) -> list[Chunk]:
    lines = doc.text.splitlines()

    title = ""
    sections = []
    current_heading = ""
    current_lines = []

    for line in lines:
        if line.startswith("# "):
            title = line[2:].strip()

        elif line.startswith("## "):
            if current_lines or current_heading:
                sections.append((current_heading, current_lines))

            current_heading = line[3:].strip()
            current_lines = []

        else:
            current_lines.append(line)

    if current_lines or current_heading:
        sections.append((current_heading, current_lines))

    chunks = []

    for heading, content_lines in sections:
        section_text = "\n".join(content_lines).strip()

        if heading:
            path = f"{title} › {heading}"
        else:
            path = title

        text = f"{path}\n{section_text}"

        meta = dict(doc.meta)
        meta["section"] = heading

        if section_text:
            chunks.append(
                Chunk(f"{doc.id}#{len(chunks)}", doc.id, text, meta)
            )

    return chunks