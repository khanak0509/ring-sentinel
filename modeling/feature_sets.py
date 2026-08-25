STRUCTURAL_FEATURES = [
    "cluster_size",
    "edge_density",
    "signal_type_count",
]

FULL_FEATURES = STRUCTURAL_FEATURES + [
    "signup_time_spread_hours",
    "fraction_with_single_transaction",
    "median_hours_from_claim_to_withdrawal",
    "fraction_dormant_after_withdrawal",
]
