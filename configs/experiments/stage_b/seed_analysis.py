"""Combine the stage B training seeds: noise estimate and size comparisons.

    uv run python configs/experiments/stage_b/seed_analysis.py --plot-only
    uv run python configs/experiments/stage_b/seed_analysis.py

Run it from the repository root, after `evaluate.py --seeds 1 --out
outputs/_experiments/stage_b/seeds ...` has scored the nine models (U-L, U-M and
U-S, each trained with `ldm.seed` 2027, 2028 and 2029). The input is that run's
`eval_per_glyph.csv`; the main metric is the mean LPIPS over the 885 validation
glyphs (DDIM noise seed 0), one number per trained model.

What it computes (docs/v2_model_exp.md section 5.5, decided before the results;
docs/experiment_reliability_methods.md for the formulas):

* per configuration: mean and standard deviation s over its seeds;
* the pooled standard deviation, df = N - k;
* for every pair of configurations, the difference of the means with a 95% and a
  90% interval, twice: with the pooled s (equal noise assumed) and with Welch's
  formula (no such assumption). When the two versions disagree, Welch decides;
* the pre-registered checks: the 95% interval excludes 0 (difference larger than
  about 2 sigma), the seed ranges do not overlap, and the held-out 821 glyphs and
  the topology match point the same way;
* cost columns (parameters, wall time, GPU memory) next to the differences.

It does NOT choose delta, the difference that is negligible in practice. It prints
the largest difference each interval still allows, in absolute and relative terms,
so that the decision can be made against them.

`--plot-only` draws the nine points and prints the per-configuration spread
without any test, to check that the three configurations are about equally noisy
before trusting the pooled version.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path("outputs/_experiments/stage_b/seeds")
RUNS_TSV = Path("outputs/_experiments/stage_b/runs.tsv")
SEED_SUFFIXES = ("", "-s2028", "-s2029")
LABELS = {"l": "U-L", "m": "U-M", "s": "U-S"}
TRAIN_SEEDS = (2027, 2028, 2029)
EPOCHS = 200
EDGE = 0.8  # only used to draw the plot
# Metrics other than LPIPS, with the direction in which a larger value is better.
AUXILIARY = {"psnr": True, "ssim": True, "iou": True, "topology_match": True}
LEVELS = {"95%": 0.975, "90%": 0.95}  # two-sided interval -> t quantile


def run_name(config: str, index: int) -> str:
    return f"exp-unet-{config}{SEED_SUFFIXES[index]}"


# --- input -------------------------------------------------------------------------


def read_glyph_scores(path: Path) -> dict[str, dict[str, dict[str, float]]]:
    """{run: {group: {metric: mean}}} for DDIM noise seed 0.

    Groups: `all` (885 glyphs) and `held_out` (821 glyphs not used to pick the best
    epoch). Also returns the glyph counts under the key `_n`."""
    sums: dict[str, dict[str, dict[str, list[float]]]] = {}
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if int(row["seed"]) != 0:
                continue
            groups = ("all", "held_out") if row["group"] == "held_out" else ("all",)
            for group in groups:
                for metric in ("lpips", *AUXILIARY):
                    sums.setdefault(row["run"], {}).setdefault(group, {}).setdefault(
                        metric, []
                    ).append(float(row[metric]))
    means = {
        run: {
            group: {metric: float(np.mean(v)) for metric, v in metrics.items()}
            for group, metrics in per_group.items()
        }
        for run, per_group in sums.items()
    }
    for run, per_group in sums.items():
        means[run]["_n"] = {g: len(m["lpips"]) for g, m in per_group.items()}
    return means


def read_costs() -> dict[str, dict[str, float]]:
    """Wall time (h) and GPU memory (GB) per run from run.sh's table."""
    costs: dict[str, dict[str, float]] = {}
    with RUNS_TSV.open(encoding="utf-8") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            if row["status"] != "ok":
                continue
            entry = costs.setdefault(row["run"], {"seconds": 0.0, "vram_mib": 0.0})
            entry["seconds"] += float(row["seconds"])
            entry["vram_mib"] = max(entry["vram_mib"], float(row["vram_mib"]))
    return costs


def collect(scores: dict) -> dict[str, dict]:
    """Per configuration: the per-seed values of every metric."""
    data = {}
    for config in LABELS:
        runs = [run_name(config, i) for i in range(len(SEED_SUFFIXES))]
        missing = [r for r in runs if r not in scores]
        if missing:
            raise SystemExit(f"no scores for {missing}")
        data[config] = {
            "runs": runs,
            "lpips": np.array([scores[r]["all"]["lpips"] for r in runs]),
            "lpips_held_out": np.array([scores[r]["held_out"]["lpips"] for r in runs]),
            **{
                metric: np.array([scores[r]["all"][metric] for r in runs])
                for metric in AUXILIARY
            },
            "n_glyphs": scores[runs[0]]["_n"]["all"],
            "n_held_out": scores[runs[0]]["_n"]["held_out"],
        }
    return data


# --- statistics --------------------------------------------------------------------


def spread(values: np.ndarray) -> tuple[float, float]:
    return float(values.mean()), float(values.std(ddof=1))


def pooled_sd(groups: list[np.ndarray]) -> tuple[float, int]:
    """Within-configuration standard deviation, df = N - k."""
    total = sum(float(((g - g.mean()) ** 2).sum()) for g in groups)
    df = sum(len(g) for g in groups) - len(groups)
    return math.sqrt(total / df), df


def interval(difference: float, se: float, df: float) -> dict[str, tuple[float, float]]:
    return {
        name: (
            difference - stats.t.ppf(q, df) * se,
            difference + stats.t.ppf(q, df) * se,
        )
        for name, q in LEVELS.items()
    }


def compare(
    first: np.ndarray, second: np.ndarray, pooled: float, pooled_df: int
) -> dict:
    """first - second, positive = `first` has the larger (worse) LPIPS."""
    n_first, n_second = len(first), len(second)
    difference = float(first.mean() - second.mean())

    pooled_se = pooled * math.sqrt(1 / n_first + 1 / n_second)
    pooled_result = {
        "se": pooled_se,
        "df": float(pooled_df),
        "interval": interval(difference, pooled_se, pooled_df),
    }

    v_first = first.var(ddof=1) / n_first
    v_second = second.var(ddof=1) / n_second
    welch_se = math.sqrt(v_first + v_second)
    welch_df = (v_first + v_second) ** 2 / (
        v_first**2 / (n_first - 1) + v_second**2 / (n_second - 1)
    )
    welch_result = {
        "se": welch_se,
        "df": float(welch_df),
        "interval": interval(difference, welch_se, welch_df),
    }
    return {"difference": difference, "pooled": pooled_result, "welch": welch_result}


def excludes_zero(low_high: tuple[float, float]) -> bool:
    return low_high[0] > 0 or low_high[1] < 0


def ranges_overlap(first: np.ndarray, second: np.ndarray) -> bool:
    return not (first.min() > second.max() or second.min() > first.max())


def direction_checks(first: dict, second: dict, sign: float) -> dict[str, bool]:
    """Does every other measure point the same way as the 885-glyph LPIPS?

    `sign` is +1 when `first` has the larger LPIPS (is worse). For LPIPS a larger
    value is worse; for PSNR, SSIM, IoU and topology match it is better."""
    checks = {
        "lpips_held_out": sign
        * (first["lpips_held_out"].mean() - second["lpips_held_out"].mean())
        > 0
    }
    for metric in AUXILIARY:
        change = first[metric].mean() - second[metric].mean()
        checks[metric] = sign * change < 0
    return checks


def judge(result: dict, first: dict, second: dict) -> dict:
    """Apply the pre-registered criteria to one pair; Welch decides on conflict."""
    sign = 1.0 if result["difference"] > 0 else -1.0
    overlap = ranges_overlap(first["lpips"], second["lpips"])
    checks = direction_checks(first, second, sign)
    required = {
        "held-out 821 glyphs": checks["lpips_held_out"],
        "topology match": checks["topology_match"],
    }
    consistent = all(required.values())
    verdicts = {}
    for version in ("pooled", "welch"):
        separated = excludes_zero(result[version]["interval"]["95%"])
        verdicts[version] = separated and not overlap and consistent
    decided = (
        verdicts["welch"]
        if verdicts["pooled"] != verdicts["welch"]
        else verdicts["pooled"]
    )
    return {
        "seed_ranges_overlap": overlap,
        "direction": checks,
        "required_direction_ok": required,
        "separable_pooled": verdicts["pooled"],
        "separable_welch": verdicts["welch"],
        "versions_agree": verdicts["pooled"] == verdicts["welch"],
        "separable": decided,
    }


# --- plot --------------------------------------------------------------------------


def plot(data: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.path import Path as MplPath

    def copy_path(self, memo=None):
        # matplotlib 3.10.1 on Python 3.14 recurses forever in Path.__deepcopy__
        # (any figure fails to draw). A plain copy of the arrays is enough here.
        new = self.__class__.__new__(self.__class__)
        new.__dict__.update(self.__dict__)
        new._vertices = self._vertices.copy()
        new._codes = None if self._codes is None else self._codes.copy()
        return new

    MplPath.__deepcopy__ = copy_path

    panels = [
        ("lpips", "LPIPS, 885 glyphs (lower is better)"),
        ("lpips_held_out", "LPIPS, 821 held-out glyphs"),
        ("topology_match", "topology match, 885 glyphs (higher is better)"),
    ]
    figure, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.2))
    markers = {2027: "o", 2028: "s", 2029: "^"}
    for axis, (metric, title) in zip(axes, panels, strict=True):
        for x, config in enumerate(LABELS):
            values = data[config][metric]
            for seed, value in zip(TRAIN_SEEDS, values, strict=True):
                axis.scatter(
                    x + (seed - 2028) * 0.06,
                    value,
                    marker=markers[seed],
                    s=55,
                    color=f"C{x}",
                    zorder=3,
                    label=f"seed {seed}" if x == 0 else None,
                )
            axis.hlines(values.mean(), x - EDGE / 2, x + EDGE / 2, color=f"C{x}", lw=2)
        # set_xticks with several ticks fails in matplotlib 3.10.1 on Python 3.14
        # (recursive deepcopy of a marker), so the labels are drawn as text.
        axis.set_xticks([])
        axis.set_xlim(-0.6, len(LABELS) - 0.4)
        for x, config in enumerate(LABELS):
            axis.text(
                x,
                -0.02,
                LABELS[config],
                transform=axis.get_xaxis_transform(),
                ha="center",
                va="top",
            )
        axis.set_title(title, fontsize=10)
        axis.grid(axis="y", alpha=0.3)
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("one point per trained model; bar = mean of 3 seeds")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    print(f"Wrote {path}")


def print_spread(data: dict) -> None:
    print("\nPer-configuration spread of the 885-glyph LPIPS (3 trained seeds each):")
    sds = {}
    for config, label in LABELS.items():
        values = data[config]["lpips"]
        mean, sd = spread(values)
        sds[config] = sd
        print(
            f"  {label}: values {', '.join(f'{v:.5f}' for v in values)}"
            f" | mean {mean:.5f} | s {sd:.5f} | range {values.max() - values.min():.5f}"
        )
    print(f"  largest s / smallest s = {max(sds.values()) / min(sds.values()):.2f}")


# --- report ------------------------------------------------------------------------


def format_pair(first: str, second: str, result: dict, verdict: dict) -> list[str]:
    d = result["difference"]
    lines = [
        f"### {first} - {second}",
        "",
        (
            f"Difference of mean LPIPS: {d:+.5f} "
            f"({'first is worse' if d > 0 else 'first is better'})."
        ),
        "",
        "| version | SE | df | 95% interval | 90% interval |",
        "|---|---|---|---|---|",
    ]
    for version, title in (("pooled", "pooled"), ("welch", "Welch")):
        item = result[version]
        low95, high95 = item["interval"]["95%"]
        low90, high90 = item["interval"]["90%"]
        lines.append(
            f"| {title} | {item['se']:.5f} | {item['df']:.2f} | "
            f"[{low95:+.5f}, {high95:+.5f}] | [{low90:+.5f}, {high90:+.5f}] |"
        )
    lines += [
        "",
        (
            "- 95% interval excludes 0: pooled "
            f"{excludes_zero(result['pooled']['interval']['95%'])}, Welch "
            f"{excludes_zero(result['welch']['interval']['95%'])}."
        ),
        f"- Seed ranges overlap: {verdict['seed_ranges_overlap']}.",
        "- Same direction as the 885-glyph LPIPS: "
        + ", ".join(f"{name} {ok}" for name, ok in verdict["direction"].items())
        + " (required: held-out LPIPS and topology match).",
        f"- Pre-registered criteria met: pooled {verdict['separable_pooled']}, "
        f"Welch {verdict['separable_welch']}; "
        + (
            "the two versions agree."
            if verdict["versions_agree"]
            else "**the two versions disagree, so Welch decides.**"
        ),
        f"- **Verdict: {'separable' if verdict['separable'] else 'not separable (treated as a tie; take the smaller)'}.**",
        "",
    ]
    return lines


def write_report(data: dict, out: Path) -> dict:
    costs = read_costs()
    params = json.loads((out / "eval.json").read_text(encoding="utf-8"))["params_m"]
    lines = [
        "# Stage B training seeds: LPIPS over 885 validation glyphs",
        "",
        (
            "Each number is the mean LPIPS of one trained model (best checkpoint, "
            "fp32, 50-step DDIM, sampler noise seed 0) over the same validation "
            "glyphs. Training seeds are `ldm.seed` 2027, 2028 and 2029; the VQ-VAE "
            f"and the split are the same. Glyphs: {data['s']['n_glyphs']} in all, "
            f"{data['s']['n_held_out']} held out. The glyph-sampling bootstrap is "
            "not used here: it has no training noise in it."
        ),
        "",
        "## Per configuration",
        "",
        "| config | params (M) | seed 2027 | seed 2028 | seed 2029 | mean | s | range |",
        "|---|---|---|---|---|---|---|---|",
    ]
    summary: dict = {"configs": {}}
    groups = []
    for config, label in LABELS.items():
        values = data[config]["lpips"]
        mean, sd = spread(values)
        groups.append(values)
        lines.append(
            f"| {label} | {params[data[config]['runs'][0]]:.2f} | "
            + " | ".join(f"{v:.5f}" for v in values)
            + f" | {mean:.5f} | {sd:.5f} | {values.max() - values.min():.5f} |"
        )
        summary["configs"][label] = {
            "mean": mean,
            "s": sd,
            "values": values.tolist(),
        }
    pooled, df = pooled_sd(groups)
    sds = [summary["configs"][label]["s"] for label in LABELS.values()]
    lines += [
        "",
        (
            f"Pooled s = {pooled:.5f} (df = {df}). Largest s / smallest s = "
            f"{max(sds) / min(sds):.2f}. The pooled version assumes equal noise in "
            "the three configurations; that is a hypothesis, and with three points "
            "per configuration it cannot be tested."
        ),
        "",
        "## Other measures (mean over 3 seeds; per-seed values in the json)",
        "",
        "| config | LPIPS held-out 821 | PSNR | SSIM | IoU | topology match |",
        "|---|---|---|---|---|---|",
    ]
    for config, label in LABELS.items():
        item = data[config]
        lines.append(
            f"| {label} | {item['lpips_held_out'].mean():.5f} | "
            f"{item['psnr'].mean():.3f} | {item['ssim'].mean():.5f} | "
            f"{item['iou'].mean():.5f} | {item['topology_match'].mean():.4f} |"
        )
        summary["configs"][label]["others"] = {
            metric: item[metric].tolist() for metric in ("lpips_held_out", *AUXILIARY)
        }
    lines += ["", "## Pairs", ""]

    pairs = [("s", "l"), ("s", "m"), ("m", "l")]
    summary["pairs"] = {}
    for first, second in pairs:
        result = compare(data[first]["lpips"], data[second]["lpips"], pooled, df)
        verdict = judge(result, data[first], data[second])
        key = f"{LABELS[first]} - {LABELS[second]}"
        lines += format_pair(LABELS[first], LABELS[second], result, verdict)
        summary["pairs"][key] = {"result": result, "verdict": verdict}

    # Decision material for delta. No delta is chosen here.
    lines += [
        "## Material for choosing delta (not a verdict)",
        "",
        (
            "A bound is the largest absolute LPIPS difference between the two "
            "configurations that the interval still allows at that level. If delta "
            "is larger than the 90% bound, the equivalence test passes. Relative "
            "values divide by the mean LPIPS of the second configuration. The cost "
            "columns are measured (runs.tsv)."
        ),
        "",
        "| pair | mean diff | relative | Welch 90% bound | pooled 90% bound | Welch 95% bound | pooled 95% bound |",
        "|---|---|---|---|---|---|---|",
    ]
    for first, second in pairs:
        key = f"{LABELS[first]} - {LABELS[second]}"
        result = summary["pairs"][key]["result"]
        reference = data[second]["lpips"].mean()

        def bound(version: str, level: str, result=result) -> float:
            low, high = result[version]["interval"][level]
            return max(abs(low), abs(high))

        lines.append(
            f"| {key} | {result['difference']:+.5f} | "
            f"{100 * result['difference'] / reference:+.2f}% | "
            f"{bound('welch', '90%'):.5f} ({100 * bound('welch', '90%') / reference:.1f}%) | "
            f"{bound('pooled', '90%'):.5f} ({100 * bound('pooled', '90%') / reference:.1f}%) | "
            f"{bound('welch', '95%'):.5f} ({100 * bound('welch', '95%') / reference:.1f}%) | "
            f"{bound('pooled', '95%'):.5f} ({100 * bound('pooled', '95%') / reference:.1f}%) |"
        )
    lines += [
        "",
        "| config | params (M) | mean wall time (h) | s per epoch | GPU memory (GB) | mean LPIPS |",
        "|---|---|---|---|---|---|",
    ]
    for config, label in LABELS.items():
        runs = data[config]["runs"]
        hours = np.mean([costs[r]["seconds"] for r in runs]) / 3600
        gigabytes = max(costs[r]["vram_mib"] for r in runs) / 1024
        lines.append(
            f"| {label} | {params[runs[0]]:.2f} | {hours:.2f} | "
            f"{3600 * hours / EPOCHS:.1f} | {gigabytes:.2f} | "
            f"{data[config]['lpips'].mean():.5f} |"
        )
        summary["configs"][label]["cost"] = {
            "params_m": params[runs[0]],
            "hours": float(hours),
            "vram_gb": float(gigabytes),
        }
    lines.append("")

    (out / "seed_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "seed_analysis.json").write_text(
        json.dumps(summary, indent=2, default=float), encoding="utf-8"
    )
    print(f"Wrote {out / 'seed_analysis.md'} and seed_analysis.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dir", type=Path, default=OUT)
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="draw the nine points and print each configuration's spread, no tests",
    )
    args = parser.parse_args()

    data = collect(read_glyph_scores(args.dir / "eval_per_glyph.csv"))
    plot(data, args.dir / "lpips_nine_points.png")
    print_spread(data)
    if not args.plot_only:
        write_report(data, args.dir)


if __name__ == "__main__":
    main()
