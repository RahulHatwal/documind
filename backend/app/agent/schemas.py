"""Structured-output schemas. Each has a `reasoning` field first so the model
thinks (chain-of-thought) before committing to the verdict field."""

from typing import Literal

from pydantic import BaseModel, Field


class GuardrailVerdict(BaseModel):
    reasoning: str = Field(description="Brief step-by-step reasoning about the user's intent.")
    category: Literal["safe", "prompt_injection", "off_topic", "harmful"]


class RewrittenQuery(BaseModel):
    reasoning: str = Field(description="What the user is really asking, resolving pronouns from history.")
    standalone_question: str = Field(description="Self-contained question, no references to chat history.")
    search_queries: list[str] = Field(
        description="1-3 search queries. Split multi-part questions into one query per part. Keep exact identifiers (IDs, codes, names) verbatim.",
    )  # 1-3 enforced in code: array length keywords are not portable across structured-output backends


class ChunkGrade(BaseModel):
    reasoning: str = Field(description="Step-by-step: what the question needs vs what the passage contains.")
    relevant: bool = Field(description="True if the passage helps answer the question.")


class SelfCheck(BaseModel):
    reasoning: str = Field(description="Check each claim in the answer against the sources.")
    grounded: bool = Field(description="True if every factual claim is supported by a cited source.")
    unsupported_claims: list[str] = Field(default_factory=list)
