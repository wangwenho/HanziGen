"""Files that are written whole or not at all."""

from pathlib import Path

import pytest

from hanzigen.files import read_json, remove_unfinished, write_json, written_whole


def test_a_file_appears_when_it_is_complete(tmp_path: Path) -> None:
    path = tmp_path / "glyph.png"

    with written_whole(path) as partial:
        partial.write_text("half")
        assert not path.exists()  # not yet: only the partial file is there
        partial.write_text("whole")

    assert path.read_text() == "whole"
    assert not partial.exists()


def test_a_stopped_write_leaves_the_earlier_file(tmp_path: Path) -> None:
    path = tmp_path / "training.json"
    write_json(path, {"epochs": 1})

    def stop_halfway() -> None:
        with written_whole(path) as partial:
            partial.write_text("{")
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        stop_halfway()

    assert read_json(path) == {"epochs": 1}


def test_a_folder_is_made_for_the_file(tmp_path: Path) -> None:
    write_json(tmp_path / "a" / "b.json", {"x": 1})

    assert read_json(tmp_path / "a" / "b.json") == {"x": 1}


def test_what_a_stopped_run_left_half_written_is_removed(tmp_path: Path) -> None:
    (tmp_path / "U+4E00.png").write_text("done")
    (tmp_path / "U+4E8C.png.part").write_text("half")

    remove_unfinished(tmp_path)

    assert [p.name for p in tmp_path.iterdir()] == ["U+4E00.png"]
