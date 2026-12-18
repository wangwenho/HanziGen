"""Print the stage B results as Markdown tables.

    uv run python configs/experiments/stage_b/summarize.py exp-unet-l exp-unet-m

Training numbers come from MLflow (`mlruns.db`); wall time and GPU memory come from
`run.sh`, which records them in outputs/_experiments/stage_b/runs.tsv.
"""

import csv
import math
import sys
from pathlib import Path

from mlflow.tracking import MlflowClient

from hanzigen.config import load_config
from hanzigen.models.factory import build_unet

TABLE = Path("outputs/_experiments/stage_b/runs.tsv")
HERE = Path("configs/experiments/stage_b")
LATENT_CHANNELS = 4


def series(client: MlflowClient, run_ids: list[str], key: str) -> dict[int, float]:
    """Values by step. A resumed training is a new MLflow run, so merge them all."""
    values: dict[int, float] = {}
    for run_id in run_ids:
        for point in client.get_metric_history(run_id, key):
            values[point.step] = point.value
    return dict(sorted(values.items()))


def timings(name: str) -> tuple[str, str, str]:
    """Wall time, GPU memory and status of `name`, over all its invocations."""
    if not TABLE.is_file():
        return "", "", ""
    with TABLE.open(encoding="utf-8") as file:
        rows = [r for r in csv.DictReader(file, delimiter="\t") if r["run"] == name]
    if not rows:
        return "", "", ""
    hours = f"{sum(int(r['seconds']) for r in rows) / 3600:.2f}"
    gigabytes = f"{max(int(r['vram_mib']) for r in rows) / 1024:.2f}"
    resumed = " (resumed)" if len(rows) > 1 else ""
    return hours, gigabytes, rows[-1]["status"] + resumed


def main(names: list[str]) -> None:
    client = MlflowClient(tracking_uri="sqlite:///mlruns.db")
    experiment = client.get_experiment_by_name("hanzigen")
    if experiment is None:
        sys.exit("no MLflow experiment named hanzigen")

    rows, curves = [], {}
    for name in names:
        config = load_config(Path(f"outputs/{name}/ldm/config.yaml"))
        unet = build_unet(config.ldm.architecture, LATENT_CHANNELS)
        params = sum(p.numel() for p in unet.parameters()) / 1e6
        train = Path(f"outputs/{name}/splits/train.txt").read_text(encoding="utf-8")
        steps_per_epoch = math.ceil(len(train.split()) / config.ldm.batch_size)

        runs = client.search_runs(
            [experiment.experiment_id],
            filter_string=f"tags.mlflow.runName = '{name}-ldm'",
            order_by=["attributes.start_time ASC"],
        )
        hours, gigabytes, status = timings(name)
        run_ids = [run.info.run_id for run in runs]
        lpips = series(client, run_ids, "val/lpips")
        loss = series(client, run_ids, "val/loss")
        train_loss = series(client, run_ids, "train/loss")
        if not lpips:
            rows.append(
                f"| {name} | {params:.2f} | | | | | | {hours} | {gigabytes} | {status or 'not run'} |"
            )
            continue
        curves[name] = {round(s / steps_per_epoch): v for s, v in lpips.items()}
        epoch_of = curves[name]
        best_epoch = min(epoch_of, key=epoch_of.get)
        last = list(loss.values())[-1]
        last_train = list(train_loss.values())[-1]
        rows.append(
            f"| {name} | {params:.2f} | {epoch_of[best_epoch]:.5f} ({best_epoch}) | "
            f"{epoch_of[max(epoch_of)]:.5f} ({max(epoch_of)}) | {last:.5f} | "
            f"{last_train:.5f} | {len(lpips)} | {hours} | {gigabytes} | {status} |"
        )

    print(
        "| run | params (M) | best val/lpips (epoch) | last val/lpips (epoch) | "
        "last val/loss | last train/loss (last step) | evals | hours | GPU GB | status |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    print("\n".join(rows))

    if curves:
        epochs = sorted({e for curve in curves.values() for e in curve})
        print("\n`val/lpips` by epoch (64 validation glyphs, 50-step DDIM):\n")
        print("| epoch | " + " | ".join(curves) + " |")
        print("|---|" + "---|" * len(curves))
        for epoch in epochs:
            cells = (
                f"{curve[epoch]:.5f}" if epoch in curve else ""
                for curve in curves.values()
            )
            print(f"| {epoch} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main(sys.argv[1:])
