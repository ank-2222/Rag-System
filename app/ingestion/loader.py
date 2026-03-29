from dataclasses import dataclass, field
from typing import List



@dataclass
class PageData:
    page_num: int
    text: str
    raw_tables: List[List[List[str]]] = field(default_factory=list)

