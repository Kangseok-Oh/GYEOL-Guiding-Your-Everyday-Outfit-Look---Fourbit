"""상품 이미지 파일 경로.

products.parquet의 image_path는 윈도우 형식(예: ".\\images\\010\\0108775015.jpg")으로 들어 있다.
리눅스(Docker, CI)에서 그대로 이어 붙이면 파일 이름 하나로 읽혀 이미지를 찾지 못하므로,
구분자를 운영체제에 맞게 바꿔 paths.data_dir 아래 경로로 만든다. "/" 형식도 그대로 받는다.
"""

from pathlib import Path, PureWindowsPath


def product_image_file(image_root: Path, image_path: str) -> Path:
    """image_root(paths.data_dir) 기준 상품 이미지 경로. "\\"와 "/" 구분자를 모두 받는다."""
    path = PureWindowsPath(image_path)
    parts = [p for p in path.parts if p not in (".", "")]
    if path.drive or path.root or ".." in parts:
        raise ValueError(f"image_path는 data_dir 아래 상대 경로여야 한다: {image_path}")
    return image_root.joinpath(*parts)
