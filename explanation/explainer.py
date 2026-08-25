import sys

from graph.cluster_features import ClusterFeatures
from explanation.schemas import RingFlagExplanation


def build_explanation_prompt_data(cluster_features: ClusterFeatures, risk_score: float) -> dict:
    return {
        "cluster_id": cluster_features.cluster_component_id,
        "risk_score": f"{risk_score:.4f}",
        "cluster_size": str(cluster_features.cluster_size),
        "edge_density": f"{cluster_features.edge_density:.3f}",
        "signal_type_count": str(cluster_features.signal_type_count),
        "dominant_signal_type": cluster_features.dominant_signal_type,
        "signup_time_spread_hours": f"{cluster_features.signup_time_spread_hours:.1f}",
        "fraction_with_single_transaction": f"{cluster_features.fraction_with_single_transaction:.2f}",
        "median_hours_from_claim_to_withdrawal": f"{cluster_features.median_hours_from_claim_to_withdrawal:.2f}",
        "fraction_dormant_after_withdrawal": f"{cluster_features.fraction_dormant_after_withdrawal:.2f}",
    }


def explain_cluster(cluster_features: ClusterFeatures, risk_score: float) -> RingFlagExplanation:
    prompt_data = build_explanation_prompt_data(cluster_features, risk_score)

    try:
        explanation = _explain_with_langchain(prompt_data)
        print("explain_cluster path=langchain", file=sys.stderr)
        return explanation
    except Exception as exc:
        print(
            f"explain_cluster path=rule_based fallback: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return _explain_rule_based(prompt_data)


def _explain_with_langchain(prompt_data: dict) -> RingFlagExplanation:
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_openai import ChatOpenAI

    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You are a fraud analyst assistant. Given the computed features of an account cluster, "
            "produce a structured explanation for why this cluster was flagged. "
            "Reference ONLY the numeric values provided below. Never invent evidence. "
            "Each item in primary_evidence should cite a specific computed feature and its value, "
            "for example: 'All 5 accounts signed up within a 0.4 hour window' or "
            "'4 accounts share the same bank_account_last4'."
        )),
        ("human", (
            "Cluster {cluster_id} scored {risk_score} risk.\n"
            "Features:\n"
            "- cluster_size: {cluster_size}\n"
            "- edge_density: {edge_density}\n"
            "- signal_type_count: {signal_type_count}\n"
            "- dominant_signal_type: {dominant_signal_type}\n"
            "- signup_time_spread_hours: {signup_time_spread_hours}\n"
            "- fraction_with_single_transaction: {fraction_with_single_transaction}\n"
            "- median_hours_from_claim_to_withdrawal: {median_hours_from_claim_to_withdrawal}\n"
            "- fraction_dormant_after_withdrawal: {fraction_dormant_after_withdrawal}\n\n"
            "Produce the explanation."
        )),
    ])

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    chain = prompt | llm.with_structured_output(RingFlagExplanation)
    return chain.invoke(prompt_data)


def _explain_rule_based(prompt_data: dict) -> RingFlagExplanation:
    evidence = []
    risk_score = float(prompt_data["risk_score"])
    cluster_size = int(prompt_data["cluster_size"])
    edge_density = float(prompt_data["edge_density"])
    signup_spread = float(prompt_data["signup_time_spread_hours"])
    single_txn_frac = float(prompt_data["fraction_with_single_transaction"])
    withdrawal_hours = float(prompt_data["median_hours_from_claim_to_withdrawal"])
    dormant_frac = float(prompt_data["fraction_dormant_after_withdrawal"])
    dominant_signal = prompt_data["dominant_signal_type"]

    if edge_density > 0.5:
        evidence.append(
            f"{cluster_size} accounts share identity signals with edge density {edge_density:.3f}, "
            f"primarily linked by {dominant_signal}"
        )

    if signup_spread < 24:
        evidence.append(
            f"All {cluster_size} accounts signed up within a {signup_spread:.1f} hour window"
        )

    if single_txn_frac > 0.7:
        evidence.append(
            f"{single_txn_frac:.0%} of accounts have only a single qualifying transaction"
        )

    if 0 < withdrawal_hours < 2:
        evidence.append(
            f"Median time from cashback claim to withdrawal is {withdrawal_hours:.2f} hours"
        )

    if dormant_frac > 0.7:
        evidence.append(
            f"{dormant_frac:.0%} of accounts went dormant after withdrawing cashback"
        )

    if not evidence:
        evidence.append(f"Cluster of {cluster_size} accounts with risk score {risk_score:.4f}")

    if risk_score >= 0.85:
        action = "auto_hold"
    elif risk_score >= 0.5:
        action = "manual_review"
    else:
        action = "monitor"

    return RingFlagExplanation(
        cluster_id=prompt_data["cluster_id"],
        risk_score=risk_score,
        primary_evidence=evidence,
        recommended_action=action,
    )
