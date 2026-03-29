import json
import re
from typing import List

from google import genai
from app.config.config import GEMINI_API_KEY, GEMINI_MODEL

_client: genai.Client | None = None


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client


def generate_text(prompt: str, model: str = GEMINI_MODEL) -> str:
    client = _get_client()
    response = client.models.generate_content(model=model, contents=prompt)
    return response.text


def flatten_table(table: List[List[str]]) -> str:
    """Convert a raw PDF table into flat, human-readable text using Gemini."""
    if not table:
        return ""

    csv_lines = []
    for row in table:
        cells = [str(cell).strip().replace("\n", " ") if cell else "" for cell in row]
        csv_lines.append(", ".join(cells))
    csv_text = "\n".join(csv_lines)

    prompt = (
        "Convert the following table (CSV-like rows, first row is likely the header) "
        "into a concise, human-readable text description. For each data row, write a "
        "short sentence relating the column headers to their values. "
        "Return only the text, no JSON or extra commentary:\n\n" + csv_text
    )

    try:
        out = generate_text(prompt)
        if out and out.strip():
            return out.strip()
    except Exception as e:
        print(f"LLM table flattening failed: {e}")

    # Fallback: pipe-joined rows
    rows = []
    for row in table:
        cells = [str(cell).strip().replace("\n", " ") if cell else "" for cell in row]
        rows.append(" | ".join(cells))
    return "\n".join(rows)


def extract_keywords_and_summary(text: str, max_keywords: int = 20) -> List[str]:
    """Extract keywords and summary from text using Gemini, with heuristic fallback."""
    if not text or not text.strip():
        return []
    prompt = (
        "Given the following text, extract the most important keywords (4+ letters) and a 1-2 sentence summary. "
        "Return a JSON object with 'keywords' as a list of keywords and 'summary' as the text summary.\n\n"
        + text
    )

    try:
        output = generate_text(prompt)
        cleaned = output.strip()
        # Strip markdown code fences if present
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            keywords = parsed.get("keywords", [])
            summary = parsed.get("summary", "")
            return {
                "keywords": [str(k).strip().lower() for k in keywords if str(k).strip()][:max_keywords],
                "summary": summary
            }
    except Exception as e:
        print(f"Gemini keyword extraction failed: {e}")

    # Heuristic fallback
    words = re.findall(r"\b[a-zA-Z]{4,}\b", text.lower())
    freq: dict[str, int] = {}
    for w in words:
        freq[w] = freq.get(w, 0) + 1
    sorted_kw = sorted(freq.items(), key=lambda x: x[1], reverse=True)
    return {
        "keywords": [k for k, _ in sorted_kw[:max_keywords]],
        "summary": ""
    }
