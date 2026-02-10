#!/usr/bin/env python3
"""Download the MNIST dataset.

Downloads the MNIST handwritten digit dataset and stores it in the
standard IDX binary format expected by both the Python and C implementations.

Usage:
    python scripts/download_data.py
    python scripts/download_data.py --data-dir /path/to/data
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/MNIST/raw",
        help="Directory to store MNIST data (default: data/MNIST/raw)",
    )
    args = parser.parse_args()

    from src.data.dataset import download_mnist_data

    data_path = download_mnist_data(args.data_dir)
    logger.info("MNIST data available at: %s", data_path)

    # Verify files
    expected = [
        "train-images-idx3-ubyte",
        "train-labels-idx1-ubyte",
        "t10k-images-idx3-ubyte",
        "t10k-labels-idx1-ubyte",
    ]
    for fname in expected:
        fpath = data_path / fname
        if fpath.exists():
            size_mb = fpath.stat().st_size / (1024 * 1024)
            logger.info("  %s (%.1f MB)", fname, size_mb)
        else:
            logger.warning("  %s MISSING", fname)


if __name__ == "__main__":
    main()
