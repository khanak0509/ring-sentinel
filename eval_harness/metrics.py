import pandas as pd
from typing import Dict

# precision is meaningless on all-negative slices (innocent / cgnat) so we
# report fpr there. recall is the useful number on all-positive ring subtypes.


def overall_precision_recall(
    predictions: pd.DataFrame,
    ground_truth: pd.DataFrame,
) -> Dict[str, float]:
    merged = predictions.merge(ground_truth, on="cluster_component_id")
    tp = (merged["flagged"] & merged["is_ring_cluster"]).sum()
    fp = (merged["flagged"] & ~merged["is_ring_cluster"]).sum()
    fn = (~merged["flagged"] & merged["is_ring_cluster"]).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return {"precision": precision, "recall": recall}


def segmented_false_positive_rate(
    predictions: pd.DataFrame,
    ground_truth: pd.DataFrame,
    population_type: str,
) -> float:
    merged = predictions.merge(ground_truth, on="cluster_component_id")
    segment = merged[merged["population_type"] == population_type]

    if len(segment) == 0:
        return 0.0

    false_positives = segment["flagged"].sum()
    return false_positives / len(segment)


def segmented_recall(
    predictions: pd.DataFrame,
    ground_truth: pd.DataFrame,
    ring_subtype: str,
) -> float:
    merged = predictions.merge(ground_truth, on="cluster_component_id")
    segment = merged[merged["ring_subtype"] == ring_subtype]

    if len(segment) == 0:
        return 0.0

    true_positives = segment["flagged"].sum()
    return true_positives / len(segment)
