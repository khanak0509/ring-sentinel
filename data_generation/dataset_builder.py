import argparse
import numpy as np
import pandas as pd
from pathlib import Path

from config import (
    DEFAULT_SEED,
    INDEPENDENT_USER_COUNT,
    INNOCENT_CLUSTER_COUNT,
    INNOCENT_CLUSTER_SIZE_RANGE,
    CGNAT_HUB_COUNT,
    CGNAT_HUB_SIZE_RANGE,
    RING_COUNT,
    RING_SIZE_RANGE,
    STAGGERED_RING_FRACTION,
    TRAIN_RATIO,
    VALIDATION_RATIO,
)
from data_generation.identity_pool import IdentityPool
from data_generation.ring_generator import generate_rings
from data_generation.innocent_cluster_generator import generate_innocent_clusters
from data_generation.cgnat_hub_generator import generate_cgnat_hubs


def _generate_independent_users(
    count: int,
    identity_pool: IdentityPool,
    rng: np.random.Generator,
) -> pd.DataFrame:
    accounts = []
    base_time = np.datetime64("2024-01-01T00:00:00")

    for i in range(count):
        account_id = f"indep_{i:05d}"
        offset_days = rng.uniform(0, 365)
        signup_ts = base_time + np.timedelta64(int(offset_days * 86400), "s")

        txn_delay_hours = rng.uniform(0.5, 168)
        first_txn_ts = signup_ts + np.timedelta64(int(txn_delay_hours * 3600), "s")

        claims_cashback = rng.random() > 0.35
        if claims_cashback:
            claim_delay_hours = rng.uniform(0.1, 96)
            cashback_claimed = first_txn_ts + np.timedelta64(int(claim_delay_hours * 3600), "s")
            withdrawal_delay_hours = rng.uniform(0.4, 504)
            cashback_withdrawn = cashback_claimed + np.timedelta64(int(withdrawal_delay_hours * 3600), "s")
        else:
            cashback_claimed = None
            cashback_withdrawn = None

        subsequent_activity = int(rng.integers(0, 100))

        accounts.append({
            "account_id": account_id,
            "device_fingerprint": identity_pool.draw_unique("device_fingerprint"),
            "ip_subnet": identity_pool.draw_unique("ip_subnet"),
            "bank_account_last4": identity_pool.draw_unique("bank_account_last4"),
            "phone_prefix": identity_pool.draw_unique("phone_prefix"),
            "signup_timestamp": str(signup_ts),
            "first_transaction_timestamp": str(first_txn_ts),
            "cashback_claimed_at": str(cashback_claimed) if cashback_claimed else "",
            "cashback_withdrawn_at": str(cashback_withdrawn) if cashback_withdrawn else "",
            "subsequent_activity_count": subsequent_activity,
            "ring_id": None,
            "cluster_id": None,
            "hub_id": None,
            "population_type": "independent",
            "ring_subtype": None,
            "is_ring_member": False,
        })

    return pd.DataFrame(accounts)


def _assign_group_key(row: pd.Series) -> str:
    if row["ring_id"] is not None and str(row["ring_id"]) != "" and str(row["ring_id"]) != "None":
        return f"ring:{row['ring_id']}"
    if row["cluster_id"] is not None and str(row["cluster_id"]) != "" and str(row["cluster_id"]) != "None":
        return f"cluster:{row['cluster_id']}"
    if row["hub_id"] is not None and str(row["hub_id"]) != "" and str(row["hub_id"]) != "None":
        return f"hub:{row['hub_id']}"
    return f"indep:{row['account_id']}"


DATA_COLUMNS = [
    "account_id",
    "device_fingerprint",
    "ip_subnet",
    "bank_account_last4",
    "phone_prefix",
    "signup_timestamp",
    "first_transaction_timestamp",
    "cashback_claimed_at",
    "cashback_withdrawn_at",
    "subsequent_activity_count",
]

GROUND_TRUTH_COLUMNS = [
    "account_id",
    "is_ring_member",
    "population_type",
    "ring_subtype",
]


def build_dataset(seed: int = DEFAULT_SEED, output_dir: str = "data"):
    rng = np.random.default_rng(seed)
    identity_pool = IdentityPool(rng)

    rings_df = generate_rings(RING_COUNT, identity_pool, rng, RING_SIZE_RANGE, STAGGERED_RING_FRACTION)
    innocent_df = generate_innocent_clusters(INNOCENT_CLUSTER_COUNT, identity_pool, rng, INNOCENT_CLUSTER_SIZE_RANGE)
    cgnat_df = generate_cgnat_hubs(CGNAT_HUB_COUNT, identity_pool, rng, CGNAT_HUB_SIZE_RANGE)
    independent_df = _generate_independent_users(INDEPENDENT_USER_COUNT, identity_pool, rng)

    full_df = pd.concat([rings_df, innocent_df, cgnat_df, independent_df], ignore_index=True)
    full_df["group_key"] = full_df.apply(_assign_group_key, axis=1)

    unique_groups = full_df["group_key"].unique()
    rng.shuffle(unique_groups)

    n_groups = len(unique_groups)
    train_end = int(n_groups * TRAIN_RATIO)
    val_end = int(n_groups * (TRAIN_RATIO + VALIDATION_RATIO))

    train_groups = set(unique_groups[:train_end])
    val_groups = set(unique_groups[train_end:val_end])
    held_out_groups = set(unique_groups[val_end:])

    train_df = full_df[full_df["group_key"].isin(train_groups)]
    val_df = full_df[full_df["group_key"].isin(val_groups)]
    held_out_df = full_df[full_df["group_key"].isin(held_out_groups)]

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_df[DATA_COLUMNS].to_csv(out_path / "train.csv", index=False)
    val_df[DATA_COLUMNS].to_csv(out_path / "validation.csv", index=False)
    held_out_df[DATA_COLUMNS].to_csv(out_path / "held_out.csv", index=False)

    train_df[GROUND_TRUTH_COLUMNS].to_csv(out_path / "ground_truth_train.csv", index=False)
    val_df[GROUND_TRUTH_COLUMNS].to_csv(out_path / "ground_truth_validation.csv", index=False)
    held_out_df[GROUND_TRUTH_COLUMNS].to_csv(out_path / "ground_truth_held_out.csv", index=False)

    print(f"Dataset built: {len(train_df)} train, {len(val_df)} validation, {len(held_out_df)} held-out accounts")
    print(f"Output directory: {out_path.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=str, default="data")
    args = parser.parse_args()
    build_dataset(seed=args.seed, output_dir=args.output_dir)
