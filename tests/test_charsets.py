from pathlib import Path
from typing import get_args

import pytest

from hanzigen.charsets.registry import (
    DATA_DIR,
    GROUPS,
    canonical,
    load_charset,
    load_parts,
    preset_tree,
    read_charset,
)
from hanzigen.config import Charset


@pytest.mark.parametrize(
    ("name", "codepoints"),
    [
        ("unicode", 102_998),
        ("unicode/core2020", 20_720),
        ("unicode/unihan", 102_998),
        ("unicode/unihan/basic", 20_992),
        ("unicode/unihan/ext_a", 6_592),
        ("tw", 30_278),
        ("tw/jf7000", 8_349),
        ("tw/jf7000/base", 6_373),
        ("tw/big5", 13_053),
        ("tw/big5/l1", 5_401),
        ("cn", 8_230),
        ("hk", 17_655),
        ("jp", 10_050),
        ("jp/jis", 10_050),
        ("jp/jis/l1", 2_965),
        ("jp/joyo", 2_136),
        ("kr", 4_900),
    ],
)
def test_preset_size(name: str, codepoints: int) -> None:
    assert len(load_charset(name)) == codepoints


def test_every_preset_in_the_config_has_a_file() -> None:
    for name in get_args(Charset):
        assert load_charset(name)


def test_every_data_file_can_be_chosen() -> None:
    files = {p.relative_to(DATA_DIR).with_suffix("") for p in DATA_DIR.rglob("*.txt")}

    assert {f.as_posix() for f in files} | set(GROUPS) == set(get_args(Charset))


def test_preset_tree_covers_every_preset() -> None:
    assert {name for name, _ in preset_tree()} == set(get_args(Charset))


def test_preset_tree_depth() -> None:
    depths = dict(preset_tree())

    assert (depths["jp"], depths["jp/jis"], depths["jp/jis/l1"]) == (0, 1, 2)


def test_group_is_split_into_its_files() -> None:
    assert list(load_parts(["tw/big5"])) == ["tw/big5/l1", "tw/big5/l2"]
    assert list(load_parts(["hk"])) == ["hk/big5/l1", "hk/big5/l2", "hk/hkscs/all"]
    assert list(load_parts(["jp/joyo"])) == ["jp/joyo/all"]


@pytest.mark.parametrize("level", ["l1", "l2"])
def test_both_copies_of_big5_are_identical(level: str) -> None:
    taiwan = DATA_DIR / "tw" / "big5" / f"{level}.txt"
    hong_kong = DATA_DIR / "hk" / "big5" / f"{level}.txt"

    assert hong_kong.read_bytes() == taiwan.read_bytes()


@pytest.mark.parametrize("region", ["unicode", "tw", "cn", "hk", "jp", "kr"])
def test_a_region_only_uses_its_own_folder(region: str) -> None:
    files = {p.relative_to(DATA_DIR) for p in (DATA_DIR / region).rglob("*.txt")}

    assert set(load_parts([region])) == {f.with_suffix("").as_posix() for f in files}


def test_every_file_is_at_the_same_depth() -> None:
    files = [p.relative_to(DATA_DIR) for p in DATA_DIR.rglob("*.txt")]

    assert {len(f.parts) for f in files} == {3}


def test_overlapping_charsets_are_merged() -> None:
    both = load_charset("jp/jis/l1", "jp/joyo")

    assert len(both) == len(set(both))
    assert len(both) < len(load_charset("jp/jis/l1")) + len(load_charset("jp/joyo"))


def test_canonical_maps_compatibility_ideographs() -> None:
    assert canonical(0xFA4C) == 0x793E
    assert canonical(0x793E) == 0x793E


def test_custom_file(tmp_path: Path) -> None:
    path = tmp_path / "chars.txt"
    path.write_text("二\n一\n\n一\n", encoding="utf-8")

    assert load_charset(path) == [ord("一"), ord("二")]


def test_custom_file_with_two_characters_on_a_line(tmp_path: Path) -> None:
    path = tmp_path / "chars.txt"
    path.write_text("一\n二三\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"chars\.txt:2"):
        read_charset(path)
