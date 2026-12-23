import json
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI
from pydantic import BaseModel

from graph.cluster_frame import extract_cluster_features
from modeling.cluster_classifier import load_classifier, predict_cluster_scores
from explanation.explainer import explain_cluster
from explanation.schemas import RingFlagExplanation
from api.audit_log import append_audit_entry

import pandas as pd


app = FastAPI(title="Ring Sentinel", description="Fraud ring detection advisory API")


MODEL_DIR = Path("models")

# {model_name: (classifier, feature_columns, threshold)}
_models = {}


def _load_models():
    if not _models:
        with open(MODEL_DIR / "threshold.json") as f:
            thresholds = json.load(f)
        _models.update({
            name: (*load_classifier(MODEL_DIR / f"{name}.pkl"), selected["threshold"])
            for name, selected in thresholds.items()
        })
    return _models


class AccountSignals(BaseModel):
    account_id: str
    device_fingerprint: str
    ip_subnet: str
    bank_account_last4: str
    phone_prefix: str
    signup_timestamp: str
    first_transaction_timestamp: str
    cashback_claimed_at: Optional[str] = ""
    cashback_withdrawn_at: Optional[str] = ""
    subsequent_activity_count: int = 0


class BatchRequest(BaseModel):
    accounts: List[AccountSignals]


class ClusterResult(BaseModel):
    cluster_id: str
    member_account_ids: List[str]
    risk_score: float
    flagged: bool
    flagged_by: List[str]
    explanation: RingFlagExplanation


class BatchResponse(BaseModel):
    clusters: List[ClusterResult]


@app.post("/evaluate", response_model=BatchResponse)
def evaluate_batch(request: BatchRequest):
    models = _load_models()

    accounts_df = pd.DataFrame(
        [acct.model_dump() for acct in request.accounts],
        columns=list(AccountSignals.model_fields),
    )

    cluster_features_list = extract_cluster_features(accounts_df)

    # no linked accounts means no clusters, and the model can't score zero rows
    scores = {}
    if cluster_features_list:
        feature_frame = pd.DataFrame(cluster_features_list)
        scores = {
            name: predict_cluster_scores(clf, feature_frame, feature_columns)
            for name, (clf, feature_columns, _) in models.items()
        }

    results = []
    for idx, cf in enumerate(cluster_features_list):
        # structure is harder to fake than timing, so either model can flag
        flagged_by = [name for name, (_, _, threshold) in models.items() if scores[name][idx] >= threshold]
        flagged = bool(flagged_by)
        risk_score = float(scores["full_feature"][idx])
        explanation = explain_cluster(cf, risk_score, flagged)

        results.append(ClusterResult(
            cluster_id=cf.cluster_component_id,
            member_account_ids=cf.member_account_ids,
            risk_score=risk_score,
            flagged=flagged,
            flagged_by=flagged_by,
            explanation=explanation,
        ))

    response = BatchResponse(clusters=results)

    append_audit_entry(
        request_payload={"account_count": len(request.accounts)},
        response_payload={
            "clusters": [
                {
                    "cluster_id": cluster.cluster_id,
                    "member_account_ids": cluster.member_account_ids,
                    "risk_score": cluster.risk_score,
                    "flagged": cluster.flagged,
                    "flagged_by": cluster.flagged_by,
                    "primary_evidence": cluster.explanation.primary_evidence,
                    "recommended_action": cluster.explanation.recommended_action,
                }
                for cluster in results
            ]
        },
    )

    return response


@app.get("/health")
def health_check():
    return {"status": "ok"}
