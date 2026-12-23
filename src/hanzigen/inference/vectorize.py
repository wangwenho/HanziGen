"""Trace the drawn glyphs into SVG outlines (see `outline`).

Every `glyphs/png/U+XXXX.png` becomes `glyphs/svg/U+XXXX.svg`. An SVG is traced
again if it is missing, older than its PNG, or the settings changed.
`vectorization.json` is there only when every SVG has been traced with the
settings it holds.
"""

from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
from PIL import Image

from hanzigen.config import Config, VectorizeConfig
from hanzigen.files import read_json, remove_unfinished, write_json, written_whole
from hanzigen.inference.outline import Tracing, to_svg, trace
from hanzigen.paths import RunPaths


def vectorize(config: Config) -> None:
    paths = RunPaths(config.name)
    images = sorted(paths.png_dir.glob("U+*.png"))
    if not images:
        raise FileNotFoundError(f"no glyphs in {paths.png_dir}. Run generate first.")
    output = paths.svg_dir
    output.mkdir(exist_ok=True)
    remove_unfinished(output)

    options = config.vectorize
    settings = options.model_dump(mode="json")
    record = paths.vectorization_record
    changed = not record.is_file() or read_json(record) != settings
    todo = []
    for image in images:
        svg = output / f"{image.stem}.svg"
        if (
            changed
            or not svg.is_file()
            or svg.stat().st_mtime_ns < image.stat().st_mtime_ns
        ):
            todo.append((image, svg))
    print(f"{len(todo):,} glyphs to trace, {len(images) - len(todo):,} up to date")
    # Stopped halfway, a change of settings would otherwise leave both kinds of
    # outline behind a record that still names the old settings.
    if changed:
        record.unlink(missing_ok=True)

    images, svgs = [image for image, _ in todo], [svg for _, svg in todo]
    if workers := config.hardware.num_workers:
        with ProcessPoolExecutor(workers) as pool:
            traced = pool.map(_trace, images, svgs, repeat(options), chunksize=16)
            _report(traced, len(todo))
    else:
        _report(map(_trace, images, svgs, repeat(options)), len(todo))
    write_json(record, settings)
    print(f"Outlines saved to {output}")


def _report(traced: Iterable[None], total: int) -> None:
    for count, _ in enumerate(traced, start=1):
        if count % 1000 == 0:
            print(f"{count:,}/{total:,}", flush=True)


def _trace(image: Path, svg: Path, options: VectorizeConfig) -> None:
    with Image.open(image) as opened:
        grey = np.asarray(opened.convert("L"))
    contours = trace(grey, Tracing(**options.model_dump()))
    height, width = grey.shape
    with written_whole(svg) as partial:
        partial.write_text(to_svg(contours, width, height), encoding="utf-8")
