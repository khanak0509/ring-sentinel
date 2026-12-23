from typing import Dict

import numpy as np
import pandas as pd

from modeling.costs import net_value

# precision is meaningless on all-negative slices (innocent / cgnat) so we
# report fpr there. recall is the useful number on all-positive ring slices.

RING_SLICES = ("basic", "staggered", "patient", "active", "bridged", "patient_and_active")


def ring_slice_mask(frame: pd.DataFrame, slice_name: str) -> np.ndarray:
    is_ring = frame["is_ring_cluster"].astype(bool)
    tactics = frame["ring_tactics"].fillna("")
    if slice_name == "basic":
        mask = (tactics == "none") & (frame["ring_subtype"] == "tight_burst")
    elif slice_name == "staggered":
        mask = frame["ring_subtype"] == "staggered"
    elif slice_name == "patient_and_active":
        mask = tactics.str.contains("patient") & tactics.str.contains("active")
    else:
        mask = tactics.str.contains(slice_name)
    return (is_ring & mask).to_numpy()


def _rate(flagged: np.ndarray, mask: np.ndarray) -> float:
    return float(flagged[mask].mean()) if mask.any() else float("nan")


def evaluate_flags(frame: pd.DataFrame, flagged) -> Dict[str, float]:
    flagged = np.asarray(flagged, dtype=bool)
    is_ring = frame["is_ring_cluster"].to_numpy(dtype=bool)
    population = frame["population_type"].to_numpy()

    result = {
        "precision": _rate(is_ring, flagged),
        "recall": _rate(flagged, is_ring),
        "false_positives": int((flagged & ~is_ring).sum()),
        "innocent_fpr": _rate(flagged, population == "innocent_cluster"),
        "cgnat_fpr": _rate(flagged, population == "cgnat_hub"),
        "net_value": net_value(frame, flagged),
    }
    for slice_name in RING_SLICES:
        result[f"recall_{slice_name}"] = _rate(flagged, ring_slice_mask(frame, slice_name))
    return result
