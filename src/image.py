from pathlib import Path
from collections.abc import Callable

import cv2

type Image = cv2.typing.MatLike


def process(f: Callable[[Image], Image], src: Path, dst: Path) -> None:
    assert src.is_dir(), 'src debe ser un directorio'

    dst.mkdir(parents=True, exist_ok=True)

    for file in src.iterdir():
        img = cv2.imread(str(file),  cv2.IMREAD_COLOR)
        cv2.imwrite(str(dst.joinpath(file.name)), f(img))
