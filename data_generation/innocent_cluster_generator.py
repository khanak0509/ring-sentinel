import numpy as np
import pandas as pd
from data_generation.identity_pool import IdentityPool, IDENTITY_SIGNALS, draw_legit_activity
from config import (
    FAST_WITHDRAWING_CLUSTER_FRACTION,
    INNOCENT_CLUSTER_SIZE_RANGE,
    JOINED_TOGETHER_CLUSTER_FRACTION,
    LIGHT_USER_FRACTION,
)
from data_generation.ring_generator import (
    draw_ring_signup_subtype,
    draw_ring_signup_offset_hours,
)


def generate_innocent_clusters(
    cluster_count: int,
    identity_pool: IdentityPool,
    rng: np.random.Generator,
    size_range: tuple = INNOCENT_CLUSTER_SIZE_RANGE,
) -> pd.DataFrame:
    accounts = []
    base_time = np.datetime64("2024-01-01T00:00:00")

    for cluster_idx in range(cluster_count):
        cluster_size = rng.integers(size_range[0], size_range[1] + 1)
        cluster_id = f"innocent_{cluster_idx:04d}"

        shared_signal_count = rng.integers(1, 3)
        shared_signals = list(rng.choice(IDENTITY_SIGNALS, size=shared_signal_count, replace=False))
        shared_values = {sig: identity_pool.draw_shared(sig) for sig in shared_signals}

        is_fast_withdrawing = rng.random() < FAST_WITHDRAWING_CLUSTER_FRACTION
        joined_together = rng.random() < JOINED_TOGETHER_CLUSTER_FRACTION
        is_staggered_signup = is_fast_withdrawing and draw_ring_signup_subtype(rng)
        cluster_signup_start = base_time + np.timedelta64(int(rng.uniform(0, 365) * 86400), "s")

        for account_idx in range(cluster_size):
            account_id = f"{cluster_id}_acc_{account_idx:03d}"

            signals = {}
            for sig in IDENTITY_SIGNALS:
                if sig in shared_values:
                    signals[sig] = shared_values[sig]
                else:
                    signals[sig] = identity_pool.draw_unique(sig)

            if is_fast_withdrawing:
                offset_hours = draw_ring_signup_offset_hours(rng, is_staggered_signup)
                signup_ts = cluster_signup_start + np.timedelta64(int(offset_hours * 3600), "s")
            elif joined_together:
                signup_ts = cluster_signup_start + np.timedelta64(int(rng.uniform(0, 72) * 3600), "s")
            else:
                offset_days = rng.uniform(0, 180)
                signup_ts = base_time + np.timedelta64(int(offset_days * 86400), "s")

            txn_delay_hours = rng.uniform(1, 72)
            first_txn_ts = signup_ts + np.timedelta64(int(txn_delay_hours * 3600), "s")

            if is_fast_withdrawing:
                claim_delay_hours = rng.uniform(0.05, 0.5)
                cashback_claimed = first_txn_ts + np.timedelta64(int(claim_delay_hours * 3600), "s")
                withdrawal_delay_hours = rng.uniform(0.1, 1.0)
                cashback_withdrawn = cashback_claimed + np.timedelta64(int(withdrawal_delay_hours * 3600), "s")
                subsequent_activity = int(rng.choice([0, 0, 0, 1], size=1)[0])
            else:
                claims_cashback = rng.random() > 0.3
                if claims_cashback:
                    claim_delay_hours = rng.uniform(0.1, 48)
                    cashback_claimed = first_txn_ts + np.timedelta64(int(claim_delay_hours * 3600), "s")
                    withdrawal_delay_hours = rng.uniform(0.5, 168)
                    cashback_withdrawn = cashback_claimed + np.timedelta64(int(withdrawal_delay_hours * 3600), "s")
                else:
                    cashback_claimed = None
                    cashback_withdrawn = None
                subsequent_activity = draw_legit_activity(rng, 50, LIGHT_USER_FRACTION)

            accounts.append({
                "account_id": account_id,
                "device_fingerprint": signals["device_fingerprint"],
                "ip_subnet": signals["ip_subnet"],
                "bank_account_last4": signals["bank_account_last4"],
                "phone_prefix": signals["phone_prefix"],
                "signup_timestamp": str(signup_ts),
                "first_transaction_timestamp": str(first_txn_ts),
                "cashback_claimed_at": str(cashback_claimed) if cashback_claimed else "",
                "cashback_withdrawn_at": str(cashback_withdrawn) if cashback_withdrawn else "",
                "subsequent_activity_count": subsequent_activity,
                "ring_id": None,
                "cluster_id": cluster_id,
                "hub_id": None,
                "population_type": "innocent_cluster",
                "ring_subtype": None,
                "ring_tactics": None,
                "is_ring_member": False,
            })

    return pd.DataFrame(accounts)
