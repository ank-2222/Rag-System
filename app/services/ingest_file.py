import tempfile
from typing import Dict, List
import re
import camelot
import pymupdf4llm

from app.llm.gemini import extract_keywords_and_summary, flatten_table


def _build_metadata_and_upsert(
    collection,
    filename: str,
   sections: List[Dict] = None,
) -> dict:
    ids: List[str] = []
    documents: List[str] = []
    metadatas: List[dict] = []

    for i, s in enumerate(sections):
        chunk_id = f"{filename}_chunk_{i}"
        ids.append(chunk_id)
        documents.append(s["text"])
        keywords_and_summary = extract_keywords_and_summary(s["text"])
        metadatas.append(
            {
                "section_title": s["title"],
                "start_line": s["start_line"],
                "keywords": keywords_and_summary["keywords"],
                "summary": keywords_and_summary["summary"]
            }
        )

    if ids:
        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    return {
        "chunks_stored": len(ids),
        "sections": [m["section_title"] for m in metadatas],
    }

def chunk_by_caps_headers(text: str, min_alpha=3, upper_frac=0.6) -> List[Dict]:
    """
    Split `text` into chunks. A header is a line that (after removing leading
    numbering/bullets) is mostly UPPERCASE. Returns list of dicts:
    {'title': <first header line or "INTRO">, 'text': <chunk text>, 'start_line': int}.
    """
    lines = text.splitlines()
    header_idxs = []

    for i, raw in enumerate(lines):
        s = raw.strip()
        if not s:
            continue

        # Remove common leading numbering/bullets (e.g. "1.", "I.", "-", "•")
        s_clean = re.sub(r'^[\dIVXLCDMivxlcdm\.\)\-\s\u2022]*', '', s)

        # Count alphabetic characters and uppercase letters
        alpha = sum(1 for c in s_clean if c.isalpha())
        upper = sum(1 for c in s_clean if c.isupper())

        # Heuristics: enough letters, large fraction uppercase, and equals uppercased form
        if alpha >= min_alpha and upper / max(alpha, 1) >= upper_frac and s_clean == s_clean.upper():
            header_idxs.append(i)

    chunks = []
    if not header_idxs:
        chunks.append({"title": "INTRO", "text": text.strip(), "start_line": 0})
        return chunks

    # intro chunk (everything before first detected header)
    first_header = header_idxs[0]
    if first_header > 0:
        intro_text = "\n".join(lines[:first_header]).strip()
        if intro_text:
            chunks.append({"title": "INTRO", "text": intro_text, "start_line": 0})

    # header-led chunks
    for idx, h in enumerate(header_idxs):
        start = h
        end = header_idxs[idx + 1] if idx + 1 < len(header_idxs) else len(lines)
        chunk_text = "\n".join(lines[start:end]).strip()
        title_line = lines[start].strip()
        chunks.append({"title": title_line, "text": chunk_text, "start_line": start})

    return chunks
def ingest_pdf_to_chroma(collection, filename: str, file_bytes: bytes) -> dict:
    """Extract PDF, parse to markdown, chunk by headers, flatten tables, embed and store in Chroma."""

 
    with open("input.pdf", "wb") as f:
        f.write(file_bytes)
    
    md = pymupdf4llm.to_text("input.pdf")
    with open("parsed_output.txt", "w", encoding="utf-8") as f:
        f.write(md)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    try:
        with open(tmp.name, "wb") as f:
            f.write(file_bytes)
        tmp.close()

        all_tables = []
        table_pages = {}

        try:
            tables = camelot.read_pdf(tmp.name, pages="all", flavor="lattice")
            with open("parsed_output.txt", "a", encoding="utf-8") as f:
                f.write("\n\nTABLE DATA\n\n")
            for t in tables:
                table_data = flatten_table(t.df.values.tolist())
                with open("parsed_output.txt", "a", encoding="utf-8") as f:
                    f.write("\n\n" + table_data + "\n\n")
        except Exception as e:
            print(f"Table extraction failed: {e}")
    finally:
        pass

    with open("parsed_output.txt", "r", encoding="utf-8") as f:
        doc = f.read()
    sections = chunk_by_caps_headers(doc)

    return _build_metadata_and_upsert(
        collection, filename, sections
    )
