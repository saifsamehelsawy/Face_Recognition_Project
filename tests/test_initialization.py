"""Initialization smoke tests for project structure, config, and metadata."""

from __future__ import annotations

from pathlib import Path

from src.data.data_validator import REQUIRED_METADATA_COLUMNS, validate_metadata_schema
from src.data.dataset_loader import list_image_files, load_metadata
from src.utils.logger import load_config


def test_config_loads_with_relative_paths() -> None:
    """Verify config/config.yaml loads and uses relative paths."""
    config = load_config("config/config.yaml")
    assert config["project"]["local_only"] is True
    assert not Path(config["paths"]["target_identity_dir"]).is_absolute()
    assert not Path(config["paths"]["metadata_csv"]).is_absolute()


def test_metadata_csv_schema_and_files_exist() -> None:
    """Verify dataset.csv has required columns and references existing raw images."""
    rows = load_metadata("data/metadata/dataset.csv")
    assert len(rows) > 0
    assert validate_metadata_schema(rows[0].keys())
    assert tuple(rows[0].keys())[: len(REQUIRED_METADATA_COLUMNS)] == REQUIRED_METADATA_COLUMNS

    for row in rows:
        assert Path(row["image_path"]).is_file()
        assert row["split"] == ""


def test_raw_target_identity_images_preserved() -> None:
    """Verify raw target identity images are present and readable."""
    images = list_image_files("data/raw/target_identity", recursive=False)
    assert len(images) >= 44
