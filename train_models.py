"""Train and save the shared global freight forecasting model."""

import time
from pathlib import Path
from typing import Dict

from model import build_global_training_data, metrics_frame, train_freight_model


DATA_PATH = Path(__file__).resolve().with_name("freightdata.csv")


def main() -> None:
    started = time.perf_counter()

    def report_progress(index: int, total: int, spec: Dict[str, str]) -> None:
        if index % 25 == 0 or index == total:
            print(
                f"Loaded {index:,}/{total:,} series "
                f"({spec['origin']} to {spec['destination']}, "
                f"{spec['vessel_type']}, {spec['cargo']})"
            )

    training_data = build_global_training_data(
        str(DATA_PATH),
        progress_callback=report_progress,
    )
    print(
        f"Built {len(training_data):,} historical observations; "
        "fitting one global model..."
    )
    bundle = train_freight_model(training_data)
    global_metrics = metrics_frame(bundle).loc[
        lambda rows: rows["Model"].eq("Global Freight Model")
    ].iloc[0]
    elapsed = time.perf_counter() - started
    print(
        f"Saved models/global_freight_model.joblib | "
        f"accuracy={global_metrics['Accuracy (%)']:.2f}% | "
        f"MAE=${global_metrics['Holdout MAE ($/MT)']:.2f}/MT | "
        f"last_data_date={bundle['last_data_date']} | elapsed={elapsed:.1f}s"
    )


if __name__ == "__main__":
    main()
