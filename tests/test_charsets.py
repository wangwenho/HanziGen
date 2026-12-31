"""The built-in character lists and reading them."""

from pathlib import Path

import pytest

from hanzigen.charsets import (
    CHARSETS_DIR,
    canonical,
    charset_tree,
    han_codepoints,
    load_charset,
    read_charset,
)

REGIONS = ("tw", "cn", "hk", "jp", "kr")


def built_in(name: str) -> list[Path]:
    """The lists of the folder called `name` in data/charsets/, or the list."""
    folder = CHARSETS_DIR / name
    if folder.is_dir():
        return sorted(folder.rglob("*.txt"))
    return [CHARSETS_DIR / f"{name}.txt"]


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
def test_built_in_size(name: str, codepoints: int) -> None:
    assert len(load_charset(*built_in(name))) == codepoints


def test_the_han_ideographs_are_those_of_unihan() -> None:
    assert han_codepoints() == set(load_charset(*built_in("unicode/unihan")))


def test_tree_lists_folders_before_what_they_hold() -> None:
    tree = charset_tree()

    names = list(tree)
    assert names.index("jp") < names.index("jp/jis") < names.index("jp/jis/l1")
    assert tree["tw/big5"] == [
        CHARSETS_DIR / "tw/big5/l1.txt",
        CHARSETS_DIR / "tw/big5/l2.txt",
    ]
    assert tree["jp/joyo"] == [CHARSETS_DIR / "jp/joyo/all.txt"]


def test_tree_adds_only_what_is_elsewhere(tmp_path: Path) -> None:
    mine = tmp_path / "mine.txt"
    mine.write_text("一\n", encoding="utf-8")

    tree = charset_tree([str(mine), str(CHARSETS_DIR / "jp/joyo/all.txt")])

    assert list(tree) == [*charset_tree(), str(mine)]


@pytest.mark.parametrize("level", ["l1", "l2"])
def test_both_copies_of_big5_are_identical(level: str) -> None:
    taiwan = CHARSETS_DIR / "tw" / "big5" / f"{level}.txt"
    hong_kong = CHARSETS_DIR / "hk" / "big5" / f"{level}.txt"

    assert hong_kong.read_bytes() == taiwan.read_bytes()


@pytest.mark.parametrize("region", REGIONS)
def test_every_region_has_a_folder(region: str) -> None:
    assert built_in(region)


def test_every_standard_is_a_folder() -> None:
    standards = [p for group in CHARSETS_DIR.iterdir() for p in group.iterdir()]

    assert all(path.is_dir() for path in standards)


@pytest.mark.parametrize(
    ("name", "characters"),
    [
        ("elements", 118),
        ("qianziwen", 1_000),
        ("repeats", 120),
    ],
)
def test_lists_to_try_things_with(name: str, characters: int) -> None:
    assert len(load_charset(CHARSETS_DIR / "topics" / name / "all.txt")) == characters


def test_the_list_that_is_yours_to_edit() -> None:
    path = CHARSETS_DIR / "custom" / "example" / "all.txt"

    assert load_charset(path) == sorted(map(ord, "南去經三國東來過五湖"))


def test_overlapping_charsets_are_merged() -> None:
    l1, joyo = built_in("jp/jis/l1"), built_in("jp/joyo")

    both = load_charset(*l1, *joyo)

    assert len(both) == len(set(both))
    assert len(both) < len(load_charset(*l1)) + len(load_charset(*joyo))


def test_canonical_maps_compatibility_ideographs() -> None:
    assert canonical(0xFA4C) == 0x793E
    assert canonical(0x793E) == 0x793E


def test_custom_file(tmp_path: Path) -> None:
    path = tmp_path / "chars.txt"
    path.write_text("二\n一\n\n一\n", encoding="utf-8")

    assert load_charset(path) == [ord("一"), ord("二")]


@pytest.mark.parametrize("name", ["nope.txt", "notes.md"])
def test_what_is_not_a_list_is_refused(tmp_path: Path, name: str) -> None:
    (tmp_path / "notes.md").write_text("一\n", encoding="utf-8")

    with pytest.raises(ValueError, match="not a .txt list"):
        load_charset(tmp_path / name)


def test_a_folder_is_not_a_list(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="is a folder"):
        load_charset(tmp_path)


def test_custom_file_with_two_characters_on_a_line(tmp_path: Path) -> None:
    path = tmp_path / "chars.txt"
    path.write_text("一\n二三\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"chars\.txt:2"):
        read_charset(path)
