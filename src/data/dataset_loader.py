"""Dataset loading utilities for indexing raw images and reading metadata."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from src.utils.image_utils import DEFAULT_IMAGE_EXTENSIONS, is_supported_image


def list_image_files(
    directory: str | Path,
    extensions: tuple[str, ...] = DEFAULT_IMAGE_EXTENSIONS,
    recursive: bool = True,
) -> list[Path]:
    """List image files inside a directory without modifying any files.

    Args:
        directory: Root directory to scan.
        extensions: Allowed lowercase file extensions.
        recursive: Whether to search subdirectories recursively.

    Returns:
        Sorted list of matching image ``Path`` objects.

    Raises:
        FileNotFoundError: If ``directory`` does not exist.
    """
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    iterator = root.rglob("*") if recursive else root.iterdir()
    return sorted(
        path for path in iterator if path.is_file() and is_supported_image(path, extensions)
    )


def load_metadata(csv_path: str | Path = "data/metadata/dataset.csv") -> list[dict[str, str]]:
    """Load dataset metadata rows from CSV using Python's standard library.

    Args:
        csv_path: Path to ``dataset.csv``.

    Returns:
        List of row dictionaries keyed by CSV column names.

    Raises:
        FileNotFoundError: If ``csv_path`` does not exist.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Metadata CSV not found: {path}")

    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_dataset_split(*args: Any, **kwargs: Any) -> Any:
    """Load a specific dataset split (planned for Phase 2/6).

    Raises:
        NotImplementedError: Placeholder until dataset splitting is implemented.
    """
    raise NotImplementedError("Dataset split loading will be implemented in Phase 2/6.")
