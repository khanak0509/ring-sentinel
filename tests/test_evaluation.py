import numpy as np
import pandas as pd
import pytest

from data_generation.dataset_builder import DATA_COLUMNS, generate_splits
from eval_harness.detectors import fit_baselines, fit_models
from eval_harness.metrics import evaluate_flags
from graph.cluster_frame import build_labeled_cluster_frame
from modeling.baselines import fit_best_single_feature_rule
from modeling.costs import net_value
from modeling.feature_sets import FULL_FEATURES


@pytest.fixture(scope="module")
def splits():
    return generate_splits(seed=101)


@pytest.fixture(scope="module")
def frames(splits):
    return {name: build_labeled_cluster_frame(split, split) for name, split in splits.items()}


def test_labels_are_not_served_as_data_or_features():
    labels = {"ring_id", "population_type", "ring_subtype", "ring_tactics", "is_ring_member"}
    assert labels.isdisjoint(DATA_COLUMNS)
    assert (labels | {"is_ring_cluster", "ring_member_count", "legit_member_count"}).isdisjoint(FULL_FEATURES)


def test_every_evasion_tactic_is_generated(splits):
    tactics = "|".join(splits["train"]["ring_tactics"].dropna())
    for tactic in ("none", "patient", "active", "bridged"):
        assert tactic in tactics


def test_single_feature_rule_finds_the_separating_cut():
    frame = pd.DataFrame({
        "useless": [1.0, 1.0, 1.0, 1.0],
        "useful": [1.0, 2.0, 8.0, 9.0],
        "ring_member_count": [5, 5, 0, 0],
        "legit_member_count": [0, 0, 5, 5],
    })
    rule = fit_best_single_feature_rule(frame, ["useless", "useful"])

    assert (rule.feature, rule.cut, rule.flag_below) == ("useful", 2.0, True)


def test_evaluate_flags_on_perfect_detector(frames):
    held_out = frames["held_out"]
    result = evaluate_flags(held_out, held_out["is_ring_cluster"])

    assert (result["precision"], result["recall"], result["false_positives"]) == (1.0, 1.0, 0)
    assert result["innocent_fpr"] == result["cgnat_fpr"] == 0.0


def test_served_detector_beats_every_baseline(frames):
    train, validation, held_out = frames["train"], frames["validation"], frames["held_out"]
    model_value = net_value(held_out, fit_models(train, validation, seed=101)["combined"](held_out))
    baseline_values = {
        name: net_value(held_out, detect(held_out)) for name, detect in fit_baselines(train, validation).items()
    }

    assert np.isfinite(model_value)
    assert model_value > max(baseline_values.values()), baseline_values
