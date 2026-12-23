import argparse
from pathlib import Path

from config import DEFAULT_SEED
from graph.cluster_frame import load_cluster_frame
from modeling.cluster_classifier import train_cluster_classifier
from modeling.feature_sets import FULL_FEATURES, STRUCTURAL_FEATURES


MODEL_FEATURES = {
    "structural_only": STRUCTURAL_FEATURES,
    "full_feature": FULL_FEATURES,
}


def train_both_models(seed: int = DEFAULT_SEED, data_dir: str = "data", model_dir: str = "models"):
    training_frame = load_cluster_frame(data_dir, "train")
    print(f"Training frame: {len(training_frame)} clusters, {training_frame['is_ring_cluster'].sum()} ring clusters")

    for model_name, features in MODEL_FEATURES.items():
        model_path = Path(model_dir) / f"{model_name}.pkl"
        train_cluster_classifier(training_frame, features, seed, model_path)
        print(f"{model_name} model saved to {model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--model-dir", type=str, default="models")
    args = parser.parse_args()
    train_both_models(seed=args.seed, data_dir=args.data_dir, model_dir=args.model_dir)
