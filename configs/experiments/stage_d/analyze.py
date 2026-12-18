"""Read the stage D evaluations and apply the rules that were fixed beforehand.

    uv run python configs/experiments/stage_d/analyze.py

Run it from the repository root. `run.sh` calls it at the end; it can also be run
at any time on what has finished. Input: `outputs/_experiments/stage_d/eval/<run>/`
(one `evaluate.py` result per run: raw weights and the moving averages, 885
validation glyphs, DDIM noise seed 0) and, for the baseline, the three stage B
seed runs scored in `outputs/_experiments/stage_b/seeds/`. Output: `report.md` and
`report.json` next to the evaluations.

Rules (docs/v2_model_exp.md, section 5.4; decided before the runs):

* The one measure is the mean LPIPS over the 885 validation glyphs. PSNR, SSIM and
  topology match only show direction.
* Baseline: VQ-b, U-L (norm_num_groups 32), lr 5e-4, 200 epochs, three seeds.
* lr (3 seeds each): the lr is changed from 5e-4 only if the 95% interval of the
  difference to the baseline excludes 0 in BOTH the pooled and the Welch version,
  and the difference is an improvement. Otherwise 5e-4 stays.
* One-seed or two-seed variants (VQ-a, VQ-c, norm_num_groups 8, 100 and 400
  epochs, lr 3e-3): a change counts only if the mean differs from the baseline mean
  by more than 2% (about two standard deviations of one run against a mean of
  three). Otherwise the baseline stays.
* Moving averages: adopt only if one decay is better than the raw weights in at
  least 80% of the runs and the mean gain is at least 1%. The decay with the larger
  mean gain is chosen.
* Early stopping is not an experiment: the logged `val/lpips` curves (every 10
  epochs, 64 glyphs) are replayed with several patiences.

A diverged or failed run has no evaluation; it is listed as missing and counts as
worse. Every conclusion holds only at the settings of the run it was measured at:
everything except lr was measured at lr 5e-4.
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage_b"))
from seed_analysis import (  # ty: ignore[import-not-found]
    compare,
    excludes_zero,
    pooled_sd,
)

OUT = Path("outputs/_experiments/stage_d")
BASELINE_CSV = Path("outputs/_experiments/stage_b/seeds/eval_per_glyph.csv")
BASELINE_RUNS = ["exp-unet-l", "exp-unet-l-s2028", "exp-unet-l-s2029"]
LR_LABELS = {"lr3e4": "3e-4", "lr1e3": "1e-3"}
BASELINE_LR = "5e-4"
SINGLES = {
    "vqa": "VQ-a (2 channels, 64 codes)",
    "vqc": "VQ-c (wider, 4 channels, 1024 codes)",
    "g8": "norm_num_groups 8",
    "ep100": "100 epochs",
    "ep400": "400 epochs",
    "lr3e3": "lr 3e-3 (edge probe)",
}
SINGLE_THRESHOLD = 0.02
EMA_RUNS_SHARE = 0.8
EMA_GAIN = 0.01
PATIENCES = (2, 3, 5)  # evaluations (10 epochs each) without a new best
EVAL_EVERY = 10
METRICS = ("lpips", "psnr", "ssim", "iou", "topology_match")


def read_scores(path: Path) -> dict[str, dict[str, float]]:
    """{run spec: mean of each metric over all glyphs} for noise seed 0, plus the
    held-out LPIPS under `lpips_held_out`."""
    values: dict[str, dict[str, list[float]]] = {}
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if int(row["seed"]) != 0 or row["run"] == "vq-floor":
                continue
            entry = values.setdefault(row["run"], {})
            for metric in METRICS:
                entry.setdefault(metric, []).append(float(row[metric]))
            if row["group"] == "held_out":
                entry.setdefault("lpips_held_out", []).append(float(row["lpips"]))
    return {
        run: {metric: float(np.mean(v)) for metric, v in entry.items()}
        for run, entry in values.items()
    }


def split_name(spec: str) -> tuple[str, int, str]:
    """`exp-d-lr3e4-s2027@0.999` into (`lr3e4`, 2027, `0.999`); raw weights: `raw`."""
    name, _, decay = spec.partition("@")
    found = re.fullmatch(r"exp-d-(.+)-s(\d+)", name)
    if not found:
        raise ValueError(f"not a stage D run name: {name}")
    return found[1], int(found[2]), decay or "raw"


def collect(out: Path) -> dict[str, dict[int, dict[str, dict[str, float]]]]:
    """{config: {seed: {variant: scores}}}."""
    found: dict[str, dict[int, dict[str, dict[str, float]]]] = {}
    for path in sorted((out / "eval").glob("*/eval_per_glyph.csv")):
        for spec, scores in read_scores(path).items():
            config, seed, variant = split_name(spec)
            found.setdefault(config, {}).setdefault(seed, {})[variant] = scores
    return found


def baseline_values(metric: str = "lpips") -> np.ndarray:
    scores = read_scores(BASELINE_CSV)
    return np.array([scores[run][metric] for run in BASELINE_RUNS])


def raw_values(found: dict, config: str, metric: str = "lpips") -> np.ndarray:
    seeds = found.get(config, {})
    return np.array(
        [seeds[s]["raw"][metric] for s in sorted(seeds) if "raw" in seeds[s]]
    )


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return [*lines, ""]


def lr_section(found: dict, summary: dict) -> list[str]:
    groups = {BASELINE_LR: baseline_values()}
    for config, label in LR_LABELS.items():
        groups[label] = raw_values(found, config)
    lines = ["## Learning rate (3 seeds each)", ""]
    incomplete = [k for k, v in groups.items() if len(v) != 3]
    if incomplete:
        lines += [
            f"Incomplete, not analysed: {', '.join(incomplete)} have fewer than 3 runs.",
            "",
        ]
        summary["lr"] = {"incomplete": incomplete}
        return lines
    pooled, df = pooled_sd(list(groups.values()))
    rows = [
        [
            label,
            ", ".join(f"{v:.5f}" for v in values),
            f"{values.mean():.5f}",
            f"{values.std(ddof=1):.5f}",
        ]
        for label, values in groups.items()
    ]
    lines += table(["lr", "seeds 2027 / 2028 / 2029", "mean", "s"], rows)
    lines += [f"Pooled s = {pooled:.5f} (df {df}).", ""]
    summary["lr"] = {"pooled_s": pooled, "groups": {}, "decision": BASELINE_LR}
    best, best_mean = BASELINE_LR, groups[BASELINE_LR].mean()
    rows = []
    for label in LR_LABELS.values():
        result = compare(groups[label], groups[BASELINE_LR], pooled, df)
        both = all(
            excludes_zero(result[v]["interval"]["95%"]) for v in ("pooled", "welch")
        )
        better = result["difference"] < 0
        verdict = (
            "better, both versions"
            if both and better
            else ("worse, both versions" if both else "not separable")
        )
        rows.append(
            [
                f"{label} - {BASELINE_LR}",
                f"{result['difference']:+.5f} ({100 * result['difference'] / groups[BASELINE_LR].mean():+.1f}%)",
                "[{:+.5f}, {:+.5f}]".format(*result["pooled"]["interval"]["95%"]),
                "[{:+.5f}, {:+.5f}]".format(*result["welch"]["interval"]["95%"]),
                verdict,
            ]
        )
        summary["lr"]["groups"][label] = {"result": result, "verdict": verdict}
        if both and better and groups[label].mean() < best_mean:
            best, best_mean = label, groups[label].mean()
    lines += table(["difference", "mean", "pooled 95%", "Welch 95%", "verdict"], rows)
    summary["lr"]["decision"] = best
    lines += [f"**Decision by the rule: lr {best}.**", ""]
    means = {k: v.mean() for k, v in groups.items()}
    order = sorted(means, key=lambda k: means[k])
    if order[0] in (LR_LABELS["lr3e4"], LR_LABELS["lr1e3"]):
        lines += [
            f"The lowest mean is at the edge of the grid ({order[0]}); the best lr may lie beyond it.",
            "",
        ]
    return lines


def singles_section(found: dict, summary: dict) -> list[str]:
    baseline = baseline_values()
    lines = [
        "## One-change variants against the baseline (lr 5e-4, 3 seeds)",
        "",
        (
            f"Baseline mean {baseline.mean():.5f}, s {baseline.std(ddof=1):.5f}. A change "
            f"counts if the mean differs by more than {SINGLE_THRESHOLD:.0%}."
        ),
        "",
    ]
    rows = []
    summary["singles"] = {}
    for config, title in SINGLES.items():
        values = raw_values(found, config)
        if not len(values):
            rows.append([title, "missing", "", "", "not run, failed or not evaluated"])
            continue
        relative = (values.mean() - baseline.mean()) / baseline.mean()
        if abs(relative) > SINGLE_THRESHOLD:
            verdict = "better, keep the change" if relative < 0 else "worse"
        else:
            verdict = "no difference beyond the threshold: baseline stays"
        rows.append(
            [
                title,
                ", ".join(f"{v:.5f}" for v in values),
                f"{values.mean():.5f}",
                f"{values.mean() - baseline.mean():+.5f} ({relative:+.1%})",
                verdict,
            ]
        )
        summary["singles"][config] = {
            "values": values.tolist(),
            "relative": float(relative),
            "verdict": verdict,
        }
    lines += table(["variant", "LPIPS (seeds)", "mean", "difference", "verdict"], rows)
    return lines


def others_section(found: dict) -> list[str]:
    rows = []
    lines = [
        "## Other measures, raw weights (mean over the runs of a configuration)",
        "",
    ]
    base = read_scores(BASELINE_CSV)
    rows.append(
        ["baseline (lr 5e-4)"]
        + [
            f"{np.mean([base[r][m] for r in BASELINE_RUNS]):.4f}"
            for m in (
                "lpips",
                "lpips_held_out",
                "psnr",
                "ssim",
                "iou",
                "topology_match",
            )
        ]
    )
    for config in [*LR_LABELS, *SINGLES]:
        seeds = found.get(config, {})
        runs = [seeds[s]["raw"] for s in seeds if "raw" in seeds[s]]
        if runs:
            rows.append(
                [config]
                + [
                    f"{np.mean([r[m] for r in runs]):.4f}"
                    for m in (
                        "lpips",
                        "lpips_held_out",
                        "psnr",
                        "ssim",
                        "iou",
                        "topology_match",
                    )
                ]
            )
    lines += table(
        [
            "configuration",
            "LPIPS",
            "LPIPS held-out",
            "PSNR",
            "SSIM",
            "IoU",
            "topology match",
        ],
        rows,
    )
    return lines


def ema_section(found: dict, summary: dict) -> list[str]:
    lines = ["## Moving averages against the raw weights (same run, paired)", ""]
    decays = sorted(
        {
            v
            for seeds in found.values()
            for s in seeds.values()
            for v in s
            if v != "raw"
        },
        key=float,
    )
    if not decays:
        return [*lines, "No moving average was evaluated.", ""]
    rows, gains = [], {d: [] for d in decays}
    for config, seeds in sorted(found.items()):
        for seed, variants in sorted(seeds.items()):
            if "raw" not in variants:
                continue
            raw = variants["raw"]["lpips"]
            row = [f"{config} s{seed}", f"{raw:.5f}"]
            for decay in decays:
                if decay in variants:
                    gain = (variants[decay]["lpips"] - raw) / raw
                    gains[decay].append(gain)
                    row.append(f"{variants[decay]['lpips']:.5f} ({gain:+.1%})")
                else:
                    row.append("missing")
            rows.append(row)
    lines += table(["run", "raw", *[f"EMA {d}" for d in decays]], rows)
    summary["ema"] = {}
    best, best_gain = None, 0.0
    for decay in decays:
        values = np.array(gains[decay])
        better = float((values < 0).mean()) if len(values) else 0.0
        mean = float(-values.mean()) if len(values) else 0.0  # positive = better
        summary["ema"][decay] = {
            "runs": len(values),
            "share_better": better,
            "mean_gain": mean,
        }
        lines.append(
            f"- EMA {decay}: better than raw in {better:.0%} of {len(values)} runs, "
            f"mean gain {mean:+.2%}."
        )
        if better >= EMA_RUNS_SHARE and mean >= EMA_GAIN and mean > best_gain:
            best, best_gain = decay, mean
    decision = f"adopt EMA {best}" if best else "do not adopt a moving average"
    summary["ema"]["decision"] = decision
    lines += [
        "",
        f"**Decision by the rule ({EMA_RUNS_SHARE:.0%} of runs, gain at least {EMA_GAIN:.0%}): {decision}.**",
        "",
    ]
    return lines


def curves(run: str, variant: str) -> list[float] | None:
    """The logged `val/lpips` (or the average's) every 10 epochs, from MLflow."""
    try:
        from mlflow.tracking import MlflowClient

        client = MlflowClient("sqlite:///mlruns.db")
        experiment = client.get_experiment_by_name("hanzigen")
        assert experiment is not None
        found = client.search_runs(
            [experiment.experiment_id],
            filter_string=f"tags.mlflow.runName = '{run}-ldm'",
        )
        metric = "val/lpips" if variant == "raw" else f"val/lpips_ema{variant}"
        history = sorted(
            client.get_metric_history(found[0].info.run_id, metric),
            key=lambda m: m.step,
        )
        return [m.value for m in history]
    except Exception as error:  # noqa: BLE001  the report must not depend on MLflow
        print(f"  no curve for {run} {variant}: {error}")
        return None


def replay(curve: list[float], patience: int) -> tuple[int, float]:
    """Stop after `patience` evaluations without a new best. Returns the number of
    evaluations done and the best value so far (what would be saved)."""
    best, since = float("inf"), 0
    for index, value in enumerate(curve, start=1):
        if value < best:
            best, since = value, 0
        else:
            since += 1
        if since >= patience:
            return index, best
    return len(curve), best


def stopping_section(found: dict, summary: dict) -> list[str]:
    lines = [
        "## Early stopping, replayed on the logged curves",
        "",
        (
            "`val/lpips` of the 64 tuning glyphs every 10 epochs. For each patience (in "
            "evaluations), the share of the epochs that would have been trained and the "
            "relative loss of the saved value against the best value of the whole run. "
            "The learning rate follows a cosine over all epochs, so a stop in the middle "
            "happens while the rate is still high."
        ),
        "",
    ]
    variants = [
        "raw",
        *sorted(
            {v for s in found.values() for e in s.values() for v in e if v != "raw"},
            key=float,
        ),
    ]
    rows, summary["stopping"] = [], {}
    for variant in variants:
        for patience in PATIENCES:
            shares, losses = [], []
            for config, seeds in found.items():
                for seed in seeds:
                    curve = curves(f"exp-d-{config}-s{seed}", variant)
                    if not curve:
                        continue
                    done, saved = replay(curve, patience)
                    shares.append(done / len(curve))
                    losses.append((saved - min(curve)) / min(curve))
            if shares:
                rows.append(
                    [
                        variant,
                        str(patience),
                        f"{np.mean(shares):.0%}",
                        f"{np.mean(losses):+.2%}",
                        f"{np.max(losses):+.2%}",
                        str(len(shares)),
                    ]
                )
                summary["stopping"][f"{variant}/{patience}"] = {
                    "epochs_share": float(np.mean(shares)),
                    "mean_loss": float(np.mean(losses)),
                }
    lines += table(
        ["weights", "patience", "epochs trained", "mean loss", "worst loss", "runs"],
        rows,
    )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dir", type=Path, default=OUT)
    args = parser.parse_args()

    found = collect(args.dir)
    summary: dict = {}
    lines = ["# Stage D hyperparameters (U-L, VQ-b baseline)", ""]
    done = sorted(f"{c} s{s}" for c, seeds in found.items() for s in seeds)
    lines += [f"Evaluated runs ({len(done)}): {', '.join(done) or 'none'}.", ""]
    lines += lr_section(found, summary)
    lines += singles_section(found, summary)
    lines += others_section(found)
    lines += ema_section(found, summary)
    lines += stopping_section(found, summary)
    (args.dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (args.dir / "report.json").write_text(
        json.dumps(summary, indent=2, default=float), encoding="utf-8"
    )
    print("\n".join(lines))
    print(f"Wrote {args.dir / 'report.md'} and report.json")


if __name__ == "__main__":
    main()
