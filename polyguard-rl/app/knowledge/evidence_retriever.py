"""Evidence retrieval service."""

from __future__ import annotations

from app.knowledge.literature_index import search_literature


def retrieve_evidence(query: str, top_k: int = 3) -> list[dict[str, str]]:
    return search_literature(query=query, top_k=top_k)
