"""TypedDict span models placeholder."""

from typing import TypedDict

class SpanModel(TypedDict, total=False):
    name: str
    duration_ms: int
