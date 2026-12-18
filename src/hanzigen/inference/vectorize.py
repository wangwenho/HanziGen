"""Trace the drawn glyphs into SVG outlines (see `outline`).

Every `glyphs/png/U+XXXX.png` becomes `glyphs/svg/U+XXXX.svg`. An SVG is traced
again if it is missing, older than its PNG, or the settings changed.
"""

from pathlib import Path

import yaml
from torch.utils.data import DataLoader, Dataset
from torchvision.io import ImageReadMode, decode_image

from hanzigen.config import Config, VectorizeConfig
from hanzigen.inference.outline import Tracing, to_svg, trace
from hanzigen.paths import RunPaths
from hanzigen.training.record import save_record


def vectorize(config: Config) -> None:
    glyphs = RunPaths(config.name).glyphs_dir
    images = sorted((glyphs / "png").glob("U+*.png"))
    if not images:
        raise FileNotFoundError(f"no glyphs in {glyphs / 'png'}. Run generate first.")
    output = glyphs / "svg"
    output.mkdir(exist_ok=True)

    options = config.vectorize
    settings = options.model_dump(mode="json")
    record = glyphs / "vectorization.yaml"
    del settings["num_workers"]  # does not change the outlines
    changed = not record.is_file() or yaml.safe_load(record.read_text()) != settings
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

    # Worker processes trace in parallel; the loader only hands out the work.
    loader = DataLoader(
        _Tracing(todo, options),
        batch_size=None,
        num_workers=options.num_workers,
    )
    for count, _ in enumerate(loader, start=1):
        if count % 1000 == 0:
            print(f"{count:,}/{len(todo):,}", flush=True)
    save_record(settings, record)
    print(f"Outlines saved to {output}")


class _Tracing(Dataset[str]):
    """Item `i` traces the i-th image and writes its SVG."""

    def __init__(self, todo: list[tuple[Path, Path]], options: VectorizeConfig):
        self.todo = todo
        self.options = options

    def __len__(self) -> int:
        return len(self.todo)

    def __getitem__(self, index: int) -> str:
        image, svg = self.todo[index]
        _trace(image, svg, self.options)
        return svg.name


def _trace(image: Path, svg: Path, options: VectorizeConfig) -> None:
    grey = decode_image(str(image), mode=ImageReadMode.GRAY)[0].numpy()
    contours = trace(grey, Tracing(**options.model_dump(exclude={"num_workers"})))
    height, width = grey.shape
    # Written under another name first: a half written file would be kept.
    partial = svg.with_suffix(".part")
    partial.write_text(to_svg(contours, width, height), encoding="utf-8")
    partial.replace(svg)
