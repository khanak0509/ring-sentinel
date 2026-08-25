import json
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI
from pydantic import BaseModel

from graph.identity_graph import build_identity_graph, extract_connected_components
from graph.cluster_features import compute_all_cluster_features
from modeling.cluster_classifier import load_classifier, predict_cluster_scores
from explanation.explainer import explain_cluster
from explanation.schemas import RingFlagExplanation
from api.audit_log import append_audit_entry

import pandas as pd


app = FastAPI(title="Ring Sentinel", description="Fraud ring detection advisory API")


MODEL_PATH = Path("models/full_feature.pkl")
THRESHOLD_PATH = Path("models/threshold.json")

_clf = None
_feature_columns = None
_threshold = None


def _load_model():
    global _clf, _feature_columns, _threshold
    if _clf is None:
        _clf, _feature_columns = load_classifier(MODEL_PATH)
        with open(THRESHOLD_PATH) as f:
            _threshold = json.load(f)["full_feature"]["threshold"]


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
    explanation: RingFlagExplanation


class BatchResponse(BaseModel):
    clusters: List[ClusterResult]


@app.post("/evaluate", response_model=BatchResponse)
def evaluate_batch(request: BatchRequest):
    _load_model()

    accounts_df = pd.DataFrame([acct.model_dump() for acct in request.accounts])

    graph = build_identity_graph(accounts_df)
    components = extract_connected_components(graph)
    cluster_features_list = compute_all_cluster_features(components, graph, accounts_df)

    feature_rows = []
    for cf in cluster_features_list:
        feature_rows.append({
            "cluster_component_id": cf.cluster_component_id,
            "cluster_size": cf.cluster_size,
            "edge_density": cf.edge_density,
            "signal_type_count": cf.signal_type_count,
            "dominant_signal_type": cf.dominant_signal_type,
            "signup_time_spread_hours": cf.signup_time_spread_hours,
            "fraction_with_single_transaction": cf.fraction_with_single_transaction,
            "median_hours_from_claim_to_withdrawal": cf.median_hours_from_claim_to_withdrawal,
            "fraction_dormant_after_withdrawal": cf.fraction_dormant_after_withdrawal,
        })

    feature_frame = pd.DataFrame(feature_rows)
    scores = predict_cluster_scores(_clf, feature_frame, _feature_columns)

    results = []
    for idx, cf in enumerate(cluster_features_list):
        risk_score = float(scores[idx])
        flagged = risk_score >= _threshold
        explanation = explain_cluster(cf, risk_score)

        results.append(ClusterResult(
            cluster_id=cf.cluster_component_id,
            member_account_ids=cf.member_account_ids,
            risk_score=risk_score,
            flagged=flagged,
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
