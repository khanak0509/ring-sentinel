"""Regenerate data, retrain and evaluate on several seeds, so results don't hang on one lucky split."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from data_generation.dataset_builder import generate_splits
from eval_harness.detectors import fit_baselines, fit_models
from eval_harness.metrics import evaluate_flags, ring_slice_mask
from eval_harness.plots import plot_net_value
from graph.cluster_frame import build_labeled_cluster_frame
from modeling.costs import net_value


OUTPUT_DIR = Path("eval_harness/output")
FRICTION_COSTS = (0.0, 50.0, 100.0, 200.0)
HIDDEN_TACTICS = ("patient", "active", "bridged")


def _without_tactic(frame: pd.DataFrame, tactic: str) -> pd.DataFrame:
    return frame[~ring_slice_mask(frame, tactic)].reset_index(drop=True)


def run_seed(seed: int) -> dict:
    frames = {
        name: build_labeled_cluster_frame(split, split)
        for name, split in generate_splits(seed).items()
    }
    train, validation, held_out = frames["train"], frames["validation"], frames["held_out"]
    detectors = {**fit_baselines(train, validation), **fit_models(train, validation, seed)}

    results, sensitivity = [], []
    for name, detect in detectors.items():
        flagged = detect(held_out)
        results.append({"seed": seed, "detector": name, **evaluate_flags(held_out, flagged)})
        for friction in FRICTION_COSTS:
            sensitivity.append({
                "seed": seed,
                "detector": name,
                "friction_cost": friction,
                "net_value": net_value(held_out, flagged, friction_cost=friction),
            })

    # how well do the models catch a tactic they never saw in training or validation?
    unseen = []
    for tactic in HIDDEN_TACTICS:
        blind = fit_models(_without_tactic(train, tactic), _without_tactic(validation, tactic), seed)
        mask = ring_slice_mask(held_out, tactic)
        row = {"seed": seed, "tactic": tactic}
        for name, detect in blind.items():
            row[f"{name}_seen"] = float(detectors[name](held_out)[mask].mean())
            row[f"{name}_unseen"] = float(detect(held_out)[mask].mean())
        unseen.append(row)

    return {"results": results, "sensitivity": sensitivity, "unseen": unseen}


def run_multi_seed(seeds, workers: int = 4) -> dict:
    with ProcessPoolExecutor(max_workers=workers) as pool:
        runs = list(pool.map(run_seed, seeds))
    return {key: pd.DataFrame([row for run in runs for row in run[key]]) for key in runs[0]}


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    grouped = results.drop(columns="seed").groupby("detector", sort=False)
    summary = grouped.mean()
    summary.insert(0, "net_value_std", grouped["net_value"].std())

    by_seed = results.pivot(index="seed", columns="detector", values="net_value")
    summary.insert(0, "seeds_combined_wins", by_seed.lt(by_seed["combined"], axis=0).sum())
    return summary.sort_values("net_value").reset_index()


def main(seeds, output_dir: Path = OUTPUT_DIR, workers: int = 4):
    tables = run_multi_seed(seeds, workers)
    summary = summarize(tables["results"])
    sensitivity = tables["sensitivity"].pivot_table(
        index="detector", columns="friction_cost", values="net_value", sort=False
    )
    unseen = tables["unseen"].drop(columns="seed").groupby("tactic", sort=False).mean()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tables["results"].to_csv(output_dir / "multi_seed_results.csv", index=False)
    summary.to_csv(output_dir / "multi_seed_summary.csv", index=False)
    sensitivity.to_csv(output_dir / "cost_sensitivity.csv")
    unseen.to_csv(output_dir / "unseen_tactics.csv")
    plot_net_value(tables["results"], output_dir / "net_value.png")

    print(f"=== {len(seeds)} seeds, held-out means ===")
    print(summary.to_string(index=False, float_format="%.3f"))
    print("\n=== Net value by friction cost per legit account ===")
    print(sensitivity.to_string(float_format="%.0f"))
    print("\n=== Recall on each tactic, when seen vs hidden from training ===")
    print(unseen.to_string(float_format="%.3f"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 11)))
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    main(args.seeds, args.output_dir, args.workers)
