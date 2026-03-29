import re
from typing import List, Dict


def extract_markdown_tables(text: str) -> List[List[Dict]]:
    """Extract markdown tables from text and return as list of table objects.

    Each table is a list of dicts mapping header → cell value.
    Returns empty list if no tables found.
    """
    pattern = r"(\|.+\|)\n(\|[-: |]+\|)\n((?:\|.+\|\n?)+)"
    tables = []
    for m in re.finditer(pattern, text):
        header_line = m.group(1)
        data_block = m.group(3).strip().split("\n")

        headers = [h.strip() for h in header_line.split("|")[1:-1]]
        rows = []
        for line in data_block:
            cells = [c.strip() for c in line.split("|")[1:-1]]
            if len(cells) == len(headers):
                rows.append(dict(zip(headers, cells)))
        if rows:
            tables.append(rows)
    return tables
