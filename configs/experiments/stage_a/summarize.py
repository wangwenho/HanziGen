"""Print the stage A results as a Markdown table.

    uv run python configs/experiments/stage_a/summarize.py exp-vq-a exp-vq-b

Training numbers come from MLflow (`mlruns.db`); wall time and GPU memory come from
`run.sh`, which records them in outputs/_experiments/stage_a/runs.tsv.
"""

import csv
import re
import sys
from pathlib import Path

from mlflow.tracking import MlflowClient

from hanzigen.models.factory import build_vqvae

TABLE = Path("outputs/_experiments/stage_a/runs.tsv")
HERE = Path("configs/experiments/stage_a")


def metric(client: MlflowClient, run_ids: list[str], key: str) -> list[float]:
    """Values by step. A resumed training is a new MLflow run, so merge them all."""
    values: dict[int, float] = {}
    for run_id in run_ids:
        for point in client.get_metric_history(run_id, key):
            values[point.step] = point.value
    return [values[step] for step in sorted(values)]


def timings(name: str) -> tuple[str, str, str]:
    """Wall time, GPU memory and status of `name`, over all its invocations."""
    if not TABLE.is_file():
        return "", "", ""
    with TABLE.open(encoding="utf-8") as file:
        rows = [
            row for row in csv.DictReader(file, delimiter="\t") if row["run"] == name
        ]
    if not rows:
        return "", "", ""
    hours = f"{sum(int(row['seconds']) for row in rows) / 3600:.2f}"
    gigabytes = f"{max(int(row['vram_mib']) for row in rows) / 1024:.2f}"
    resumed = " (resumed)" if len(rows) > 1 else ""
    return hours, gigabytes, rows[-1]["status"] + resumed


def main(names: list[str]) -> None:
    client = MlflowClient(tracking_uri="sqlite:///mlruns.db")
    experiment = client.get_experiment_by_name("hanzigen")
    if experiment is None:
        sys.exit("no MLflow experiment named hanzigen")

    print(
        "| run | params (M) | latent | codes | epochs | best val MSE (epoch) | "
        "last val MSE | last val quantization | hours | GPU GB | status |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for name in names:
        match = re.match(r"exp-(vq-[a-z])", name)
        if match is None:
            sys.exit(f"cannot tell which architecture {name} uses")
        model = build_vqvae(HERE / f"{match.group(1)}.json")
        params = sum(p.numel() for p in model.parameters()) / 1e6
        latent = model.config["latent_channels"]
        codes = model.config["num_vq_embeddings"]

        runs = client.search_runs(
            [experiment.experiment_id],
            filter_string=f"tags.mlflow.runName = '{name}-vqvae'",
            order_by=["attributes.start_time ASC"],
        )
        hours, gigabytes, status = timings(name)
        if not runs:
            print(
                f"| {name} | {params:.3f} | {latent} | {codes} | | | | | {hours} | {gigabytes} | {status or 'not run'} |"
            )
            continue
        run_ids = [run.info.run_id for run in runs]
        reconstruction = metric(client, run_ids, "val/reconstruction")
        quantization = metric(client, run_ids, "val/quantization")
        if not reconstruction:
            print(
                f"| {name} | {params:.3f} | {latent} | {codes} | 0 | | | | {hours} | {gigabytes} | {status} |"
            )
            continue
        best = min(reconstruction)
        print(
            f"| {name} | {params:.3f} | {latent} | {codes} | {len(reconstruction)} | "
            f"{best:.5f} ({reconstruction.index(best) + 1}) | {reconstruction[-1]:.5f} | "
            f"{quantization[-1]:.5f} | {hours} | {gigabytes} | {status} |"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
