from typing import Callable, Dict

import numpy as np
import pandas as pd

from config import DEFAULT_SEED
from modeling.baselines import (
    fit_best_single_feature_rule,
    fit_logistic_regression,
    flag_everything,
    flag_fast_withdrawal,
)
from modeling.cluster_classifier import predict_cluster_scores, train_cluster_classifier
from modeling.feature_sets import FULL_FEATURES
from modeling.threshold_selection import choose_threshold
from modeling.train_models import MODEL_FEATURES


Detector = Callable[[pd.DataFrame], np.ndarray]


def thresholded(clf, features, threshold: float) -> Detector:
    return lambda frame: predict_cluster_scores(clf, frame, features) >= threshold


def with_combined(models: Dict[str, Detector]) -> Dict[str, Detector]:
    """Add the detector the API serves: flag when either model fires."""
    structural, full = models["structural_only"], models["full_feature"]
    return {**models, "combined": lambda frame: structural(frame) | full(frame)}


def fit_thresholded(clf, features, validation_frame: pd.DataFrame) -> Detector:
    scores = predict_cluster_scores(clf, validation_frame, features)
    return thresholded(clf, features, choose_threshold(validation_frame, scores)["threshold"])


def fit_baselines(train_frame: pd.DataFrame, validation_frame: pd.DataFrame) -> Dict[str, Detector]:
    # the rule has no separate threshold step, so it gets train and validation together
    rule = fit_best_single_feature_rule(pd.concat([train_frame, validation_frame]), FULL_FEATURES)
    return {
        "flag_everything": flag_everything,
        "withdraw_under_1h": flag_fast_withdrawal,
        "best_single_feature": rule.flag,
        "logistic_regression": fit_thresholded(
            fit_logistic_regression(train_frame, FULL_FEATURES), FULL_FEATURES, validation_frame
        ),
    }


def fit_models(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Detector]:
    return with_combined({
        name: fit_thresholded(train_cluster_classifier(train_frame, features, seed), features, validation_frame)
        for name, features in MODEL_FEATURES.items()
    })
