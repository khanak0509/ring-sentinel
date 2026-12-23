import numpy as np
import pandas as pd
from typing import Dict
from data_generation.identity_pool import IdentityPool, IDENTITY_SIGNALS, draw_legit_activity
from config import (
    ACTIVE_RING_FRACTION,
    BRIDGED_RING_FRACTION,
    LIGHT_USER_FRACTION,
    PATIENT_RING_FRACTION,
    RING_MEMBER_CLAIM_RATE,
    RING_SIZE_RANGE,
    STAGGERED_RING_FRACTION,
)


TIGHT_BURST_SIGNUP_WINDOW_HOURS = 3.0
STAGGERED_SIGNUP_WINDOW_HOURS = 21 * 24.0


def draw_ring_signup_subtype(
    rng: np.random.Generator,
    staggered_fraction: float = STAGGERED_RING_FRACTION,
) -> bool:
    return bool(rng.random() < staggered_fraction)


def draw_ring_signup_offset_hours(rng: np.random.Generator, is_staggered: bool) -> float:
    window_hours = STAGGERED_SIGNUP_WINDOW_HOURS if is_staggered else TIGHT_BURST_SIGNUP_WINDOW_HOURS
    return float(rng.uniform(0, window_hours))


def _add_hours(timestamp: np.datetime64, hours: float) -> np.datetime64:
    return timestamp + np.timedelta64(int(hours * 3600), "s")


def _draw_signals(shared_values: Dict[str, str], identity_pool: IdentityPool) -> Dict[str, str]:
    return {
        sig: shared_values[sig] if sig in shared_values else identity_pool.draw_unique(sig)
        for sig in IDENTITY_SIGNALS
    }


def _ring_member_behavior(rng, signup_ts, is_patient: bool, is_active: bool) -> dict:
    # a patient ring moves at the pace of a normal household
    txn_range, claim_range, withdraw_range = (
        ((1, 72), (0.5, 48), (12, 240)) if is_patient else ((0.1, 2.0), (0.05, 0.5), (0.1, 1.0))
    )
    first_txn_ts = _add_hours(signup_ts, rng.uniform(*txn_range))
    claimed = withdrawn = ""
    if rng.random() < RING_MEMBER_CLAIM_RATE:
        claimed = _add_hours(first_txn_ts, rng.uniform(*claim_range))
        withdrawn = _add_hours(claimed, rng.uniform(*withdraw_range))

    activity = int(rng.integers(1, 15)) if is_active else int(rng.choice([0, 0, 0, 1]))
    return {
        "signup_timestamp": str(signup_ts),
        "first_transaction_timestamp": str(first_txn_ts),
        "cashback_claimed_at": str(claimed),
        "cashback_withdrawn_at": str(withdrawn),
        "subsequent_activity_count": activity,
    }


def _bridged_user_behavior(rng, year_start) -> dict:
    signup_ts = _add_hours(year_start, rng.uniform(0, 365 * 24))
    first_txn_ts = _add_hours(signup_ts, rng.uniform(0.5, 168))
    claimed = withdrawn = ""
    if rng.random() > 0.35:
        claimed = _add_hours(first_txn_ts, rng.uniform(0.1, 96))
        withdrawn = _add_hours(claimed, rng.uniform(0.4, 504))
    return {
        "signup_timestamp": str(signup_ts),
        "first_transaction_timestamp": str(first_txn_ts),
        "cashback_claimed_at": str(claimed),
        "cashback_withdrawn_at": str(withdrawn),
        "subsequent_activity_count": draw_legit_activity(rng, 100, LIGHT_USER_FRACTION),
    }


def generate_rings(
    ring_count: int,
    identity_pool: IdentityPool,
    rng: np.random.Generator,
    size_range: tuple = RING_SIZE_RANGE,
    staggered_fraction: float = STAGGERED_RING_FRACTION,
) -> pd.DataFrame:
    accounts = []
    year_start = np.datetime64("2024-01-01T00:00:00")

    for ring_idx in range(ring_count):
        ring_size = int(rng.integers(size_range[0], size_range[1] + 1))
        ring_id = f"ring_{ring_idx:04d}"
        ring_start = _add_hours(year_start, rng.uniform(0, 365 * 24))

        is_staggered = draw_ring_signup_subtype(rng, staggered_fraction)
        is_patient = bool(rng.random() < PATIENT_RING_FRACTION)
        is_active = bool(rng.random() < ACTIVE_RING_FRACTION)
        is_bridged = bool(rng.random() < BRIDGED_RING_FRACTION)
        tactics = [
            name
            for name, used in (("patient", is_patient), ("active", is_active), ("bridged", is_bridged))
            if used
        ]

        # never share all 4 signals
        shared_signal_count = int(rng.integers(1, len(IDENTITY_SIGNALS)))
        shared_signals = [str(s) for s in rng.choice(IDENTITY_SIGNALS, size=shared_signal_count, replace=False)]
        shared_values = {sig: identity_pool.draw_shared(sig) for sig in shared_signals}

        labels = {
            "ring_id": ring_id,
            "cluster_id": None,
            "hub_id": None,
            "ring_subtype": "staggered" if is_staggered else "tight_burst",
            "ring_tactics": "|".join(tactics) or "none",
        }

        for account_idx in range(ring_size):
            signup_ts = _add_hours(ring_start, draw_ring_signup_offset_hours(rng, is_staggered))
            accounts.append({
                "account_id": f"{ring_id}_acc_{account_idx:03d}",
                **_draw_signals(shared_values, identity_pool),
                **_ring_member_behavior(rng, signup_ts, is_patient, is_active),
                **labels,
                "population_type": "ring",
                "is_ring_member": True,
            })

        if is_bridged:
            bridge_signal = shared_signals[0]
            for bridge_idx in range(int(rng.integers(1, 3))):
                accounts.append({
                    "account_id": f"{ring_id}_acc_real_{bridge_idx}",
                    **_draw_signals({bridge_signal: shared_values[bridge_signal]}, identity_pool),
                    **_bridged_user_behavior(rng, year_start),
                    **labels,
                    "population_type": "bridged_user",
                    "is_ring_member": False,
                })

    return pd.DataFrame(accounts)
