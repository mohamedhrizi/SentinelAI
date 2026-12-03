"""Structured outputs the LLM must produce (validated by Pydantic, enforced via JSON schema)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class QueryPlan(BaseModel):
    hypotheses: list[str] = Field(
        description="1-3 short hypotheses about what activity could produce this evidence")
    queries: list[str] = Field(
        description="2-3 search queries describing adversary behavior in MITRE ATT&CK vocabulary")


class TechniqueMapping(BaseModel):
    technique_id: str = Field(description="ATT&CK ID copied exactly from the candidate list, e.g. T1046")
    name: str
    confidence: Literal["low", "medium", "high"]
    rationale: str = Field(description="which evidence supports this technique")


class InvestigationReport(BaseModel):
    verdict: Literal["malicious", "suspicious", "benign"]
    confidence: Literal["low", "medium", "high"]
    summary: str = Field(description="2-3 sentence summary for a SOC analyst")
    attack_hypothesis: str = Field(description="most likely activity, e.g. 'TCP SYN flood against one host'")
    key_evidence: list[str] = Field(description="specific feature values that support the verdict")
    techniques: list[TechniqueMapping] = Field(
        description="0-3 best-matching techniques, ONLY from the candidate list")
    recommended_actions: list[str] = Field(description="2-5 concrete next steps for the analyst")
    false_positive_considerations: list[str] = Field(
        description="benign explanations that could also fit the evidence")
