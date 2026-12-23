"""Simple detectors the model has to beat to be worth shipping."""
import warnings
from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from modeling.costs import value_of_flagging


# numpy on macOS Accelerate raises false matmul warnings; inputs and outputs are finite
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning, module="sklearn")


def flag_everything(cluster_frame: pd.DataFrame) -> np.ndarray:
    return np.ones(len(cluster_frame), dtype=bool)


def flag_fast_withdrawal(cluster_frame: pd.DataFrame) -> np.ndarray:
    hours = cluster_frame["median_hours_from_claim_to_withdrawal"]
    return hours.between(0, 1).to_numpy()


@dataclass
class SingleFeatureRule:
    feature: str
    cut: float
    flag_below: bool

    def flag(self, cluster_frame: pd.DataFrame) -> np.ndarray:
        values = cluster_frame[self.feature].to_numpy(dtype=float)
        return values <= self.cut if self.flag_below else values >= self.cut


def fit_best_single_feature_rule(cluster_frame: pd.DataFrame, features: List[str]) -> SingleFeatureRule:
    """Try every feature, cut and direction; keep the rule with the best net value."""
    values_if_flagged = value_of_flagging(cluster_frame)
    best_rule, best_value = None, -np.inf
    for feature in features:
        for cut in np.unique(cluster_frame[feature].to_numpy(dtype=float)):
            for flag_below in (True, False):
                rule = SingleFeatureRule(feature, float(cut), flag_below)
                value = values_if_flagged[rule.flag(cluster_frame)].sum()
                if value > best_value:
                    best_rule, best_value = rule, value
    return best_rule


def fit_logistic_regression(cluster_frame: pd.DataFrame, features: List[str]):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return model.fit(cluster_frame[features], cluster_frame["is_ring_cluster"].astype(int))
