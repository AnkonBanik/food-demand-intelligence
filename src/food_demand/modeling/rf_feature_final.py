"""RF-003 final evaluation on the reserved weeks 136-145.

The variant is read from the RF-003 summary and is used only if the
pre-declared selection rule adopted it. Results are saved once and
never overwritten.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from food_demand.data.loader import load_training_data
from food_demand.modeling.ml_config import MLConfig
from food_demand.modeling.rf_feature_experiment import (
    BASE_CANDIDATE,
    DEFAULT_OUTPUT_DIR,
    SUMMARY_FILENAME,
    evaluate_variant,
    prepare_window,
)
from food_demand.modeling.rf_final_evaluation import (
    BASELINE_REPORT,
    RF001_REPORT,
    compare_to_references,
    load_reference_metrics,
)
from food_demand.modeling.rf_tuning import CANDIDATES, SAMPLE_SIZE, write_json_new

EXPERIMENT_NAME = "rf003_final_evaluation"

DEFAULT_SUMMARY = DEFAULT_OUTPUT_DIR / SUMMARY_FILENAME
DEFAULT_OUTPUT = Path("data/processed/benchmarks/rf003_final.json")
RF002_FINAL_REPORT = Path("data/processed/benchmarks/rf002_final.json")

METRICS = ("mae", "rmse", "rmsle")


def load_adopted_variant(summary_path: Path) -> str:
    """Return the selected variant, or raise if it was not adopted."""
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))

    if not summary.get("adopt_selected"):
        raise ValueError(
            "The selection rule did not adopt a variant: "
            f"{summary.get('decision_reason')}"
        )

    return summary["selected_variant"]


def run_final_evaluation(
    df: pd.DataFrame,
    summary_path: Path = DEFAULT_SUMMARY,
    output_path: Path = DEFAULT_OUTPUT,
    baseline_path: Path = BASELINE_REPORT,
    rf001_path: Path = RF001_REPORT,
    rf002_path: Path = RF002_FINAL_REPORT,
    sample_size: int = SAMPLE_SIZE,
) -> dict:
    """Train the adopted variant and score it on weeks 136-145."""
    output_path = Path(output_path)

    if output_path.exists():
        raise FileExistsError(
            f"Final evaluation already exists and will not be "
            f"overwritten: {output_path}"
        )

    variant = load_adopted_variant(summary_path)
    params = CANDIDATES[BASE_CANDIDATE]

    # Default MLConfig window: train to week 135, validate 136-145.
    config = MLConfig(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        min_samples_leaf=params["min_samples_leaf"],
        n_jobs=2,
        random_state=42,
    )

    print(f"Adopted variant: {variant}")
    print("Preparing training sample and validation features...")
    prepared = prepare_window(df, config, sample_size)
    print(f"Training samples: {len(prepared['train']):,}")
    print(f"Validation rows: {len(prepared['validation']):,}")

    print("Training and scoring on the reserved weeks...")
    report = evaluate_variant(variant, 0, config, prepared)

    report["experiment"] = EXPERIMENT_NAME
    report["experiment_id"] = f"{variant}-FINAL"
    report["window"] = "final"
    report["comparison"] = compare_to_references(
        report["metrics"],
        {
            "baseline": load_reference_metrics(baseline_path),
            "RF-001": load_reference_metrics(rf001_path),
            "RF-002-C": load_reference_metrics(rf002_path),
        },
    )

    write_json_new(output_path, report)

    return report


def print_report(report: dict) -> None:
    metrics = report["metrics"]

    print(f"\n=== FINAL EVALUATION: {report['variant']} "
          f"(weeks {report['validation_start_week']}-"
          f"{report['validation_end_week']}) ===")
    print(f"MAE {metrics['mae']:.4f} | RMSE {metrics['rmse']:.4f} | "
          f"RMSLE {metrics['rmsle']:.4f}")

    for name, rows in report["comparison"].items():
        print(f"\nVersus {name}:")
        for metric in METRICS:
            row = rows[metric]
            print(
                f"  {metric.upper():<5} {row['reference']:>9.4f} -> "
                f"{row['final']:>9.4f}  ({row['improvement_pct']:+.2f}%)"
            )

    print("\nPositive percentages mean lower error than the reference.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run the RF-003 final evaluation on weeks 136-145."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    print("Loading historical dataset...")
    df = load_training_data(args.data_dir)

    report = run_final_evaluation(
        df, summary_path=args.summary, output_path=args.output
    )
    print_report(report)
    print(f"\nResults saved in: {args.output}")


if __name__ == "__main__":
    main()