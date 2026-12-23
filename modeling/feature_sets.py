STRUCTURAL_FEATURES = [
    "cluster_size",
    "edge_density",
    "signal_type_count",
    "multi_signal_edge_fraction",
]

BEHAVIORAL_FEATURES = [
    "signup_time_spread_hours",
    "signup_time_iqr_hours",
    "fraction_with_single_transaction",
    "median_subsequent_activity",
    "fraction_claimed_cashback",
    "median_hours_from_first_txn_to_claim",
    "median_hours_from_claim_to_withdrawal",
    "withdrawal_time_iqr_hours",
    "fraction_dormant_after_withdrawal",
]

FULL_FEATURES = STRUCTURAL_FEATURES + BEHAVIORAL_FEATURES
