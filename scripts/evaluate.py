#!/usr/bin/env python3
"""Evaluate a trained MNIST model from a GGUF file.

Loads a model in GGUF format and evaluates it on the MNIST test set,
reporting accuracy, loss, and optionally displaying sample predictions.

Usage:
    # Evaluate a trained model
    python scripts/evaluate.py --model models/mnist-fc-f32.gguf

    # Evaluate with custom data directory
    python scripts/evaluate.py --model models/mnist-cnn-f32.gguf --data-dir data/MNIST/raw

    # Evaluate without sample display
    python scripts/evaluate.py --model models/mnist-fc-f32.gguf --no-sample

    # Show all options
    python scripts/evaluate.py --help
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
        "--model",
        type=str,
        required=True,
        help="Path to the GGUF model file to evaluate",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/MNIST/raw",
        help="Directory containing MNIST test data in IDX format (default: data/MNIST/raw)",
    )
    parser.add_argument(
        "--no-sample",
        action="store_true",
        help="Skip printing a sample prediction",
    )

    args = parser.parse_args()

    logger.info("Starting MNIST evaluation")
    logger.info("Model: %s", args.model)

    from src.evaluation.evaluate import evaluate_gguf_model

    metrics = evaluate_gguf_model(
        model_path=args.model,
        data_dir=args.data_dir,
        print_sample=not args.no_sample,
    )

    print(f"\ntest_loss={metrics['test_loss']:.6f}+-{metrics['test_loss_unc']:.6f}")
    print(f"test_acc={100*metrics['test_accuracy']:.2f}+-{100*metrics['test_accuracy_unc']:.2f}%")


if __name__ == "__main__":
    main()
