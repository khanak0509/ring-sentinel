import numpy as np
import pandas as pd
from data_generation.identity_pool import IdentityPool, draw_legit_activity
from config import CGNAT_HUB_SIZE_RANGE, FAST_WITHDRAWING_CLUSTER_FRACTION, LIGHT_USER_FRACTION
from data_generation.ring_generator import (
    draw_ring_signup_subtype,
    draw_ring_signup_offset_hours,
)


def generate_cgnat_hubs(
    hub_count: int,
    identity_pool: IdentityPool,
    rng: np.random.Generator,
    size_range: tuple = CGNAT_HUB_SIZE_RANGE,
) -> pd.DataFrame:
    accounts = []
    base_time = np.datetime64("2024-01-01T00:00:00")

    for hub_idx in range(hub_count):
        hub_size = rng.integers(size_range[0], size_range[1] + 1)
        hub_id = f"cgnat_{hub_idx:04d}"
        shared_ip = identity_pool.draw_shared("ip_subnet")
        is_fast_withdrawing = rng.random() < FAST_WITHDRAWING_CLUSTER_FRACTION
        is_staggered_signup = False
        hub_signup_start = None
        if is_fast_withdrawing:
            is_staggered_signup = draw_ring_signup_subtype(rng)
            hub_signup_start = base_time + np.timedelta64(int(rng.uniform(0, 365) * 86400), "s")

        for account_idx in range(hub_size):
            account_id = f"{hub_id}_acc_{account_idx:03d}"

            device_fp = identity_pool.draw_unique("device_fingerprint")
            bank_last4 = identity_pool.draw_unique("bank_account_last4")
            phone_pref = identity_pool.draw_unique("phone_prefix")

            if is_fast_withdrawing:
                offset_hours = draw_ring_signup_offset_hours(rng, is_staggered_signup)
                signup_ts = hub_signup_start + np.timedelta64(int(offset_hours * 3600), "s")
            else:
                offset_days = rng.uniform(0, 365)
                signup_ts = base_time + np.timedelta64(int(offset_days * 86400), "s")

            txn_delay_hours = rng.uniform(0.5, 240)
            first_txn_ts = signup_ts + np.timedelta64(int(txn_delay_hours * 3600), "s")

            if is_fast_withdrawing:
                claim_delay_hours = rng.uniform(0.05, 0.5)
                cashback_claimed = first_txn_ts + np.timedelta64(int(claim_delay_hours * 3600), "s")
                withdrawal_delay_hours = rng.uniform(0.1, 1.0)
                cashback_withdrawn = cashback_claimed + np.timedelta64(int(withdrawal_delay_hours * 3600), "s")
                subsequent_activity = int(rng.choice([0, 0, 0, 1], size=1)[0])
            else:
                claims_cashback = rng.random() > 0.4
                if claims_cashback:
                    claim_delay_hours = rng.uniform(0.1, 72)
                    cashback_claimed = first_txn_ts + np.timedelta64(int(claim_delay_hours * 3600), "s")
                    withdrawal_delay_hours = rng.uniform(0.3, 336)
                    cashback_withdrawn = cashback_claimed + np.timedelta64(int(withdrawal_delay_hours * 3600), "s")
                else:
                    cashback_claimed = None
                    cashback_withdrawn = None
                subsequent_activity = draw_legit_activity(rng, 80, LIGHT_USER_FRACTION)

            accounts.append({
                "account_id": account_id,
                "device_fingerprint": device_fp,
                "ip_subnet": shared_ip,
                "bank_account_last4": bank_last4,
                "phone_prefix": phone_pref,
                "signup_timestamp": str(signup_ts),
                "first_transaction_timestamp": str(first_txn_ts),
                "cashback_claimed_at": str(cashback_claimed) if cashback_claimed else "",
                "cashback_withdrawn_at": str(cashback_withdrawn) if cashback_withdrawn else "",
                "subsequent_activity_count": subsequent_activity,
                "ring_id": None,
                "cluster_id": None,
                "hub_id": hub_id,
                "population_type": "cgnat_hub",
                "ring_subtype": None,
                "ring_tactics": None,
                "is_ring_member": False,
            })

    return pd.DataFrame(accounts)
