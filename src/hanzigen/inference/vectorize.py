"""Trace the drawn glyphs into SVG outlines (see `outline`).

Every `glyphs/png/U+XXXX.png` becomes `glyphs/svg/U+XXXX.svg`. An SVG is traced
again if it is missing, older than its PNG, or the settings changed.
"""

from pathlib import Path

from torch.utils.data import DataLoader, Dataset
from torchvision.io import ImageReadMode, decode_image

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

    # Worker processes trace in parallel; the loader only hands out the work.
    loader = DataLoader(
        _Tracing(todo, options),
        batch_size=None,
        num_workers=config.hardware.num_workers,
    )
    for count, _ in enumerate(loader, start=1):
        if count % 1000 == 0:
            print(f"{count:,}/{len(todo):,}", flush=True)
    write_json(record, settings)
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
    contours = trace(grey, Tracing(**options.model_dump()))
    height, width = grey.shape
    with written_whole(svg) as partial:
        partial.write_text(to_svg(contours, width, height), encoding="utf-8")
