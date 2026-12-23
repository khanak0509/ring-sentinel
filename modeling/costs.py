import numpy as np
import pandas as pd

from config import (
    FRICTION_COST_PER_LEGIT_ACCOUNT,
    PAYOUT_LOSS_PER_RING_ACCOUNT,
    REVIEW_COST_PER_CLUSTER,
)


def value_of_flagging(
    cluster_frame: pd.DataFrame,
    friction_cost: float = FRICTION_COST_PER_LEGIT_ACCOUNT,
) -> np.ndarray:
    """Rupees gained (or lost) by flagging each cluster, compared with ignoring it."""
    return (
        cluster_frame["ring_member_count"] * PAYOUT_LOSS_PER_RING_ACCOUNT
        - cluster_frame["legit_member_count"] * friction_cost
        - REVIEW_COST_PER_CLUSTER
    ).to_numpy(dtype=float)


def net_value(cluster_frame: pd.DataFrame, flagged, **costs) -> float:
    return float(value_of_flagging(cluster_frame, **costs)[np.asarray(flagged, dtype=bool)].sum())
