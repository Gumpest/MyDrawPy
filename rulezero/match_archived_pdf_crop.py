#!/usr/bin/env python3
"""Apply the paper PDFs' final CropBox and render matching PNG previews.

The plotting scripts create the correct vector content.  The PDFs stored in
_CVPR_27__RuleZero.zip were then cropped without changing that content.  This
script reproduces that second step for the three generated paper figures.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
VENDOR = HERE.parent / "analysis" / "rule_first" / "majority100" / "vendor"
sys.path.insert(0, str(VENDOR))

import pymupdf


TARGETS = {
    "fig5_recursive_self_improvement.pdf": {
        "media": (1122.696044921875, 287.9681396484375),
        "crop": (3.140660047531128, 3.141143798828125,
                 1117.030029296875, 282.658721923828125),
    },
    "fig6_majority_vote_error_curve.pdf": {
        "media": (584.3994750976562, 296.3995056152344),
        "crop": (5.36338996887207, 6.1295166015625,
                 578.47998046875, 288.09051513671875),
    },
    "fig8_reward_surfaces.pdf": {
        "media": (514.7999877929688, 457.20001220703125),
        "crop": (0.0, 0.0, 514.7999877929688, 444.5440979003906),
    },
}


def close_enough(actual: float, expected: float, tolerance: float = 0.02) -> bool:
    return abs(actual - expected) <= tolerance


def crop_and_preview(pdf_path: Path, specification: dict) -> None:
    document = pymupdf.open(pdf_path)
    page = document[0]
    expected_width, expected_height = specification["media"]
    media = page.mediabox
    if not (
        close_enough(media.width, expected_width)
        and close_enough(media.height, expected_height)
    ):
        document.close()
        raise ValueError(
            f"Unexpected canvas for {pdf_path.name}: "
            f"{media.width:.4f} x {media.height:.4f} pt"
        )

    page.set_cropbox(pymupdf.Rect(*specification["crop"]))
    temporary = pdf_path.with_name(f".{pdf_path.stem}.cropped.tmp.pdf")
    document.save(temporary)
    document.close()
    os.replace(temporary, pdf_path)

    document = pymupdf.open(pdf_path)
    preview = document[0].get_pixmap(dpi=300, alpha=False)
    png_path = pdf_path.with_suffix(".png")
    preview.save(png_path)
    document.close()
    print(f"Matched paper crop: {pdf_path.name}")
    print(f"Rendered preview:   {png_path.name}")


def main() -> None:
    for filename, specification in TARGETS.items():
        pdf_path = HERE / filename
        if not pdf_path.exists():
            raise FileNotFoundError(pdf_path)
        crop_and_preview(pdf_path, specification)


if __name__ == "__main__":
    main()
