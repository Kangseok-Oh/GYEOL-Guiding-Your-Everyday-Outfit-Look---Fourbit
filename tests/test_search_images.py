"""B 상품 이미지 경로 변환 테스트."""

from pathlib import Path

import pytest

from src.search.images import product_image_file


def test_windows_and_posix_paths_resolve_the_same(tmp_path: Path) -> None:
    expected = tmp_path / "images" / "010" / "0108775015.jpg"
    assert product_image_file(tmp_path, ".\\images\\010\\0108775015.jpg") == expected
    assert product_image_file(tmp_path, "images/010/0108775015.jpg") == expected
    assert product_image_file(tmp_path, "./images/010/0108775015.jpg") == expected


def test_finds_existing_file_from_windows_path(tmp_path: Path) -> None:
    f = tmp_path / "images" / "010" / "a.jpg"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"x")
    assert product_image_file(tmp_path, ".\\images\\010\\a.jpg").is_file()


@pytest.mark.parametrize("bad", ["..\\secret.jpg", "images/../../x.jpg", "C:\\x.jpg", "/etc/x.jpg"])
def test_rejects_paths_outside_data_dir(tmp_path: Path, bad: str) -> None:
    with pytest.raises(ValueError):
        product_image_file(tmp_path, bad)
