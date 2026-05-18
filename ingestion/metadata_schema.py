"""Canonical chunk metadata schema placeholder."""

from typing import TypedDict

class ChunkMetadata(TypedDict, total=False):
    source: str
    url: str
    title: str
