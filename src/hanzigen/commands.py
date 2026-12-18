"""What each command does.

Heavy modules are imported inside the functions so that `--help` stays fast.
"""

from hanzigen.config import Config


def fetch() -> None:
    from hanzigen.fonts.jigmo import ensure_jigmo

    print(f"Jigmo is ready in {ensure_jigmo()}")


def train_vqvae(config: Config) -> None:
    from hanzigen.training import run

    run.train_vqvae(config)


def train_ldm(config: Config) -> None:
    from hanzigen.training import run

    run.train_ldm(config)


def generate(config: Config) -> None:
    from hanzigen.inference import generate as inference

    inference.generate(config)


def analyze(config: Config) -> None:
    from hanzigen.fonts.coverage import analyze_coverage
    from hanzigen.fonts.jigmo import check_reference
    from hanzigen.fonts.stack import FontStack
    from hanzigen.paths import RunPaths
    from hanzigen.tables import print_coverage

    check_reference(config.font.reference)
    target = FontStack(config.font.target)
    reference = FontStack(config.font.reference)
    report = analyze_coverage(target, reference)
    output_dir = RunPaths(config.name).coverage_dir
    report.save(output_dir)

    for label, fonts, coverage in (
        ("Target:", target, report.target),
        ("Reference:", reference, report.reference),
    ):
        files = ", ".join(path.name for path in fonts.paths)
        print(f"{label:<11}{files} ({coverage.han:,} Chinese characters)")
    if report.trainable:
        print(f"Ready for training: {report.trainable:,} Chinese characters.")
    else:
        print(
            "Not usable: there is no Chinese character that both this font and "
            "the reference font have, so there is nothing to learn from."
        )
    print()
    print_coverage(report.target.charsets, report.reference.charsets)
    print()
    if report.trainable:
        print(
            "To choose which characters to generate, set `inference.charset` in "
            "your config to a name from the first column."
        )
    print(f"Character lists: {output_dir / 'target'}, {output_dir / 'reference'}")
