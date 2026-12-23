import pickle
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd


def _get_classifier(seed: int):
    # small trees and strong regularization: there are only a few hundred training clusters
    try:
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=150,
            max_depth=4,
            num_leaves=15,
            learning_rate=0.05,
            min_child_samples=10,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=seed,
            deterministic=True,
            force_row_wise=True,
            n_jobs=1,
            verbose=-1,
        )
    except ImportError:
        from sklearn.ensemble import GradientBoostingClassifier
        return GradientBoostingClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            min_samples_leaf=10,
            subsample=0.8,
            random_state=seed,
        )


def train_cluster_classifier(
    training_frame: pd.DataFrame,
    feature_columns: List[str],
    seed: int,
    model_path: Path = None,
) -> object:
    X = training_frame[feature_columns]
    y = training_frame["is_ring_cluster"].astype(int)

    clf = _get_classifier(seed)
    clf.fit(X, y)

    if model_path is not None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        with open(model_path, "wb") as f:
            pickle.dump({"model": clf, "feature_columns": feature_columns}, f)

    return clf


def load_classifier(model_path: Path):
    with open(model_path, "rb") as f:
        payload = pickle.load(f)
    return payload["model"], payload["feature_columns"]


def predict_cluster_scores(clf, feature_frame: pd.DataFrame, feature_columns: List[str]) -> np.ndarray:
    X = feature_frame[feature_columns]
    return clf.predict_proba(X)[:, 1]
