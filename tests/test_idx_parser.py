"""Tests for the IDX binary format parser."""

import struct
import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.data.idx_parser import load_idx_images, load_idx_labels


def test_load_idx_images():
    """Test loading images from a minimal IDX3 file."""
    n_images = 5
    rows, cols = 28, 28
    pixels = np.random.randint(0, 256, size=(n_images, rows * cols), dtype=np.uint8)

    with tempfile.NamedTemporaryFile(suffix=".idx3", delete=False) as f:
        # Write header
        f.write(struct.pack(">IIII", 0x00000803, n_images, rows, cols))
        f.write(pixels.tobytes())
        tmp_path = Path(f.name)

    images = load_idx_images(tmp_path, n_images)

    assert images.shape == (n_images, 784)
    assert images.dtype == np.float32
    assert images.min() >= 0.0
    assert images.max() <= 1.0

    # Verify normalization
    expected = pixels.astype(np.float32) / 255.0
    np.testing.assert_allclose(images, expected, atol=1e-6)

    tmp_path.unlink()


def test_load_idx_labels():
    """Test loading labels from a minimal IDX1 file and one-hot encoding."""
    n_labels = 5
    raw_labels = np.array([0, 3, 7, 1, 9], dtype=np.uint8)

    with tempfile.NamedTemporaryFile(suffix=".idx1", delete=False) as f:
        f.write(struct.pack(">II", 0x00000801, n_labels))
        f.write(raw_labels.tobytes())
        tmp_path = Path(f.name)

    labels = load_idx_labels(tmp_path, n_labels)

    assert labels.shape == (n_labels, 10)
    assert labels.dtype == np.float32

    # Check one-hot encoding
    for i, label in enumerate(raw_labels):
        assert labels[i, label] == 1.0
        assert labels[i].sum() == 1.0

    tmp_path.unlink()


def test_load_idx_images_file_not_found():
    """Test that FileNotFoundError is raised for missing file."""
    with pytest.raises(FileNotFoundError):
        load_idx_images(Path("/nonexistent/file.idx3"), 10)


def test_load_idx_labels_file_not_found():
    """Test that FileNotFoundError is raised for missing file."""
    with pytest.raises(FileNotFoundError):
        load_idx_labels(Path("/nonexistent/file.idx1"), 10)


def test_load_idx_images_invalid_magic():
    """Test that ValueError is raised for invalid magic number."""
    with tempfile.NamedTemporaryFile(suffix=".idx3", delete=False) as f:
        f.write(struct.pack(">IIII", 0xDEADBEEF, 1, 28, 28))
        f.write(b"\x00" * 784)
        tmp_path = Path(f.name)

    with pytest.raises(ValueError, match="Invalid IDX3 magic number"):
        load_idx_images(tmp_path, 1)

    tmp_path.unlink()
