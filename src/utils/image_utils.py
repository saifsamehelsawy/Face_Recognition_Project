"""Image I/O and visualization helper utilities.

Note:
    All image processing operations must read from raw directories without modifying
    original files and write any derived outputs strictly under ``data/processed/`` or
    ``results/``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, Sequence

from PIL import Image, ImageDraw, ImageFont, ImageOps

DEFAULT_IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

_MODE_CHANNELS: dict[str, int] = {
    "1": 1,
    "L": 1,
    "P": 1,
    "RGB": 3,
    "RGBA": 4,
    "CMYK": 4,
    "YCbCr": 3,
    "LAB": 3,
    "HSV": 3,
    "I": 1,
    "F": 1,
}


def is_supported_image(
    path: str | Path,
    extensions: Iterable[str] = DEFAULT_IMAGE_EXTENSIONS,
) -> bool:
    """Check whether a file path has a supported image extension."""
    suffix = Path(path).suffix.lower()
    normalized = {ext.lower() for ext in extensions}
    return suffix in normalized


def get_mode_channels(mode: str) -> int | None:
    """Return the number of channels for a standard Pillow image mode."""
    return _MODE_CHANNELS.get(mode)


def create_contact_sheet(
    image_paths: Sequence[str | Path],
    output_path: str | Path = "results/figures/dataset_contact_sheet.jpg",
    columns: int = 6,
    thumb_size: tuple[int, int] = (240, 240),
    padding: int = 16,
    label_height: int = 40,
) -> Path:
    """Create a contact sheet grid of images for manual visual inspection.

    Opens each image individually at thumbnail size, preserves aspect ratio,
    annotates each tile with a 1-based index and filename, and never modifies
    source images.
    """
    if not image_paths:
        raise ValueError("Cannot create a contact sheet from an empty image list.")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    cell_w = thumb_size[0] + padding
    cell_h = thumb_size[1] + label_height + padding
    rows = math.ceil(len(image_paths) / columns)

    sheet_w = columns * cell_w + padding
    sheet_h = rows * cell_h + padding
    sheet = Image.new("RGB", (sheet_w, sheet_h), color=(245, 245, 245))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    for idx, img_path in enumerate(image_paths, start=1):
        path = Path(img_path)
        row = (idx - 1) // columns
        col = (idx - 1) % columns
        x0 = padding + col * cell_w
        y0 = padding + row * cell_h

        # Draw tile card background
        draw.rectangle(
            [x0, y0, x0 + thumb_size[0], y0 + thumb_size[1] + label_height],
            fill=(255, 255, 255),
            outline=(210, 210, 210),
        )

        try:
            with Image.open(path) as img:
                img = ImageOps.exif_transpose(img)
                if img.mode != "RGB":
                    img = img.convert("RGB")
                img.thumbnail(thumb_size, Image.Resampling.LANCZOS)
                paste_x = x0 + (thumb_size[0] - img.width) // 2
                paste_y = y0 + (thumb_size[1] - img.height) // 2
                sheet.paste(img, (paste_x, paste_y))
        except Exception:
            draw.text((x0 + 12, y0 + thumb_size[1] // 2), "UNREADABLE", fill=(200, 40, 40), font=font)

        name = path.name
        short_name = name if len(name) <= 32 else f"{name[:16]}...{name[-13:]}"
        label_line_1 = f"[{idx:02d}]"
        label_line_2 = short_name
        draw.text((x0 + 6, y0 + thumb_size[1] + 4), label_line_1, fill=(30, 30, 30), font=font)
        draw.text((x0 + 6, y0 + thumb_size[1] + 20), label_line_2, fill=(80, 80, 80), font=font)

    sheet.save(out, format="JPEG", quality=90)
    return out


def load_image(image_path: str | Path) -> Any:
    """Load an image from disk as an RGB Pillow Image."""
    path = Path(image_path)
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def save_processed_image(image: Any, output_path: str | Path) -> Path:
    """Save a processed image copy under ``data/processed/`` (planned for Phase 3).

    Raises:
        NotImplementedError: Placeholder until Phase 3 preprocessing is implemented.
    """
    raise NotImplementedError("Processed image saving will be implemented in Phase 3.")
