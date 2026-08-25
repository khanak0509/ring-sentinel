import hashlib
import subprocess
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).parent.parent


def _run_dataset_builder(seed, output_dir):
    subprocess.run(
        [sys.executable, "-m", "data_generation.dataset_builder", "--seed", str(seed), "--output-dir", str(output_dir)],
        cwd=str(PROJECT_ROOT),
        check=True,
        capture_output=True,
    )


def _file_hash(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


class TestReproducibility:
    def test_identical_outputs_with_same_seed(self, tmp_path):
        dir_a = tmp_path / "run_a"
        dir_b = tmp_path / "run_b"
        dir_a.mkdir()
        dir_b.mkdir()

        _run_dataset_builder(42, dir_a)
        _run_dataset_builder(42, dir_b)

        for filename in ["train.csv", "held_out.csv", "validation.csv",
                         "ground_truth_train.csv", "ground_truth_validation.csv",
                         "ground_truth_held_out.csv"]:
            hash_a = _file_hash(dir_a / filename)
            hash_b = _file_hash(dir_b / filename)
            assert hash_a == hash_b, f"{filename} differs between two runs with the same seed"


class TestSplitIntegrity:
    def test_no_group_straddles_splits(self, tmp_path):
        _run_dataset_builder(42, tmp_path)

        train = pd.read_csv(tmp_path / "train.csv")
        val_gt = pd.read_csv(tmp_path / "ground_truth_validation.csv")
        held_gt = pd.read_csv(tmp_path / "ground_truth_held_out.csv")

        def extract_group_key(account_id):
            if account_id.startswith("ring_"):
                parts = account_id.split("_acc_")
                return f"ring:{parts[0]}"
            elif account_id.startswith("innocent_"):
                parts = account_id.split("_acc_")
                return f"cluster:{parts[0]}"
            elif account_id.startswith("cgnat_"):
                parts = account_id.split("_acc_")
                return f"hub:{parts[0]}"
            else:
                return f"indep:{account_id}"

        train_groups = set(train["account_id"].apply(extract_group_key))
        val_groups = set(val_gt["account_id"].apply(extract_group_key))
        held_out_groups = set(held_gt["account_id"].apply(extract_group_key))

        train_val_overlap = train_groups & val_groups
        train_held_overlap = train_groups & held_out_groups
        val_held_overlap = val_groups & held_out_groups

        named_train_val = {g for g in train_val_overlap if not g.startswith("indep:")}
        named_train_held = {g for g in train_held_overlap if not g.startswith("indep:")}
        named_val_held = {g for g in val_held_overlap if not g.startswith("indep:")}

        assert len(named_train_val) == 0, f"Groups in both train and validation: {named_train_val}"
        assert len(named_train_held) == 0, f"Groups in both train and held-out: {named_train_held}"
        assert len(named_val_held) == 0, f"Groups in both validation and held-out: {named_val_held}"
