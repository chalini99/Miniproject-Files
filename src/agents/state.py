
"""State definition for the agentic search workflow."""

from typing import TypedDict


class SearchAgentState(TypedDict, total=False):
    query: str
    mode: str
    top_k: int
    answer: str
    citations: list[str]
    abstained: bool
    error: str
    retrieved_documents: list[dict]
    total_candidates: int
    timings: dict[str, float]
    generation_error: bool
    generation_error_detail: str | None
    fallback_used: bool
    reason: str | None
    citation_validation_error: bool
    generation_time_ms: float
    retry_time_ms: float
    total_generation_time_ms: float
    retry_count: int
    prompt_characters: int
    prompt_preparation_time_ms: float
    generation_error_type: str | None
