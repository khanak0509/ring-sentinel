from typing import List, Literal

from pydantic import BaseModel


class RingFlagExplanation(BaseModel):
    cluster_id: str
    risk_score: float
    primary_evidence: List[str]
    recommended_action: Literal["auto_hold", "manual_review", "monitor"]
