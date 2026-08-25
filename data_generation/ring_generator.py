import numpy as np
import pandas as pd
from typing import Dict
from data_generation.identity_pool import IdentityPool, IDENTITY_SIGNALS
from config import RING_SIZE_RANGE, STAGGERED_RING_FRACTION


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


def generate_rings(
    ring_count: int,
    identity_pool: IdentityPool,
    rng: np.random.Generator,
    size_range: tuple = RING_SIZE_RANGE,
    staggered_fraction: float = STAGGERED_RING_FRACTION,
) -> pd.DataFrame:
    accounts = []
    base_time = np.datetime64("2024-01-15T08:00:00")

    for ring_idx in range(ring_count):
        ring_size = rng.integers(size_range[0], size_range[1] + 1)
        ring_id = f"ring_{ring_idx:04d}"

        is_staggered = draw_ring_signup_subtype(rng, staggered_fraction)
        ring_subtype = "staggered" if is_staggered else "tight_burst"

        # never share all 4 signals
        max_shared_signals = min(3, len(IDENTITY_SIGNALS) - 1)
        shared_signal_count = int(rng.integers(1, max_shared_signals + 1))
        shared_signals = list(rng.choice(IDENTITY_SIGNALS, size=shared_signal_count, replace=False))
        shared_values = {sig: identity_pool.draw_shared(sig) for sig in shared_signals}

        for account_idx in range(ring_size):
            account_id = f"{ring_id}_acc_{account_idx:03d}"

            signals: Dict[str, str] = {}
            for sig in IDENTITY_SIGNALS:
                if sig in shared_values:
                    signals[sig] = shared_values[sig]
                else:
                    signals[sig] = identity_pool.draw_unique(sig)

            offset_hours = draw_ring_signup_offset_hours(rng, is_staggered)
            signup_ts = base_time + np.timedelta64(int(offset_hours * 3600), "s")

            txn_delay_hours = rng.uniform(0.1, 2.0)
            first_txn_ts = signup_ts + np.timedelta64(int(txn_delay_hours * 3600), "s")

            claim_delay_hours = rng.uniform(0.05, 0.5)
            cashback_claimed = first_txn_ts + np.timedelta64(int(claim_delay_hours * 3600), "s")

            withdrawal_delay_hours = rng.uniform(0.1, 1.0)
            cashback_withdrawn = cashback_claimed + np.timedelta64(int(withdrawal_delay_hours * 3600), "s")

            subsequent_activity = int(rng.choice([0, 0, 0, 1], size=1)[0])

            accounts.append({
                "account_id": account_id,
                "device_fingerprint": signals["device_fingerprint"],
                "ip_subnet": signals["ip_subnet"],
                "bank_account_last4": signals["bank_account_last4"],
                "phone_prefix": signals["phone_prefix"],
                "signup_timestamp": str(signup_ts),
                "first_transaction_timestamp": str(first_txn_ts),
                "cashback_claimed_at": str(cashback_claimed),
                "cashback_withdrawn_at": str(cashback_withdrawn),
                "subsequent_activity_count": subsequent_activity,
                "ring_id": ring_id,
                "cluster_id": None,
                "hub_id": None,
                "population_type": "ring",
                "ring_subtype": ring_subtype,
                "is_ring_member": True,
            })

    return pd.DataFrame(accounts)
