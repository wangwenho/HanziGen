"""What the fonts have, and what `generate` would draw."""

from hanzigen.charsets import load_charset
from hanzigen.config import Config
from hanzigen.fonts.coverage import analyze_coverage, plan_generation
from hanzigen.fonts.jigmo import ensure_reference
from hanzigen.fonts.stack import FontStack, open_target
from hanzigen.fonts.table import print_coverage
from hanzigen.package.volumes import packageable_fonts
from hanzigen.paths import RunPaths
from hanzigen.terminal import done, hint, plural, say, warn


def analyze(config: Config, full: bool = True) -> bool:
    """Report the coverage; return whether there is anything to learn from.

    `full` adds the table of every charset.
    """

    ensure_reference(config.font.reference)
    target = open_target(config.font.target)
    reference = FontStack(config.font.reference)
    configured = [path.as_posix() for path in config.generate.charsets]
    report = analyze_coverage(target, reference, configured)
    output_dir = RunPaths(config.name).analyze_dir
    report.save(output_dir, keep=configured)

    say(
        "analyze",
        f"{_names(target)}: {plural(report.target.han, 'Chinese character')}, "
        f"{report.trainable:,} to learn from",
    )
    say(
        "analyze",
        f"reference {_names(reference)}: "
        f"{plural(report.reference.han, 'Chinese character')}",
    )
    if not report.trainable:
        warn(
            "analyze",
            "not usable: no Chinese character is in both fonts, so there is "
            "nothing to learn from",
        )
        return False
    if full:
        try:
            packageable_fonts(target)
        except ValueError as error:
            warn("analyze", str(error))
        print_coverage(report.target.charsets, report.reference.charsets)
    _print_generation_plan(config, target, reference)
    if full:
        done("analyze", output_dir)
        hint(
            "analyze",
            "to draw others, put data/charsets/<charset> in generate.charsets",
        )
    return True


def _names(fonts: FontStack) -> str:
    return ", ".join(path.name for path in fonts.paths)


def _print_generation_plan(
    config: Config, target: FontStack, reference: FontStack
) -> None:
    """What `generate` would do with the charsets of the config."""

    charsets = config.generate.charsets
    plan = plan_generation(
        load_charset(*charsets), target, reference, config.generate.missing_only
    )
    lists = charsets[0] if len(charsets) == 1 else f"{len(charsets)} lists"
    unknown = plan.asked - plan.drawable
    say(
        "analyze",
        f"generate.charsets ({lists}): {plural(plan.wanted, 'character')}, "
        f"{plan.drawable:,} to draw"
        + (f", {unknown:,} not in the reference font" if unknown else ""),
    )
